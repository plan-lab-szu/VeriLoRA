#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "fr-tensor.cuh"
#include "g1-tensor.cuh"
#include "ioutils.cuh"
#include "proof-file-validation.cuh"

using namespace std;

namespace {

void check_g1_cuda(cudaError_t status, const char* context) {
    if (status != cudaSuccess) {
        throw std::runtime_error(
            std::string("G1Tensor: ") + context + ": " +
            cudaGetErrorString(status));
    }
}

size_t checked_byte_size(uint64_t count, size_t elem_size, const char* context) {
    if (count > std::numeric_limits<size_t>::max() / elem_size) {
        throw std::runtime_error(
            std::string("G1Tensor: ") + context + ": allocation size overflow");
    }
    return static_cast<size_t>(count) * elem_size;
}

template <typename T>
class DeviceBuffer {
 public:
    DeviceBuffer() = default;

    DeviceBuffer(uint64_t count, const char* context) {
        if (count == 0) return;
        const size_t bytes = checked_byte_size(count, sizeof(T), context);
        check_g1_cuda(cudaMalloc(reinterpret_cast<void**>(&ptr_), bytes),
                      context);
    }

    ~DeviceBuffer() noexcept {
        if (ptr_) cudaFree(ptr_);
    }

    DeviceBuffer(const DeviceBuffer&) = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;

    DeviceBuffer(DeviceBuffer&& other) noexcept : ptr_(other.ptr_) {
        other.ptr_ = nullptr;
    }

    DeviceBuffer& operator=(DeviceBuffer&& other) noexcept {
        if (this != &other) {
            if (ptr_) cudaFree(ptr_);
            ptr_ = other.ptr_;
            other.ptr_ = nullptr;
        }
        return *this;
    }

    T* get() const noexcept { return ptr_; }

    T* release() noexcept {
        T* out = ptr_;
        ptr_ = nullptr;
        return out;
    }

    void swap(DeviceBuffer& other) noexcept {
        std::swap(ptr_, other.ptr_);
    }

    void reset(T* ptr = nullptr) noexcept {
        if (ptr_) cudaFree(ptr_);
        ptr_ = ptr;
    }

 private:
    T* ptr_ = nullptr;
};

template <typename T>
std::vector<T> read_host_bin(const string& filename, const char* context) {
    std::ifstream input(filename, std::ios::binary | std::ios::ate);
    if (!input) {
        throw std::runtime_error(
            std::string("G1Tensor: ") + context + ": failed to open " + filename);
    }
    const std::streamoff byte_size = input.tellg();
    if (byte_size < 0 || static_cast<uint64_t>(byte_size) % sizeof(T) != 0) {
        throw std::runtime_error(
            std::string("G1Tensor: ") + context + ": invalid file size");
    }
    const uint64_t count = static_cast<uint64_t>(byte_size) / sizeof(T);
    if (count > std::numeric_limits<uint>::max()) {
        throw std::runtime_error(
            std::string("G1Tensor: ") + context + ": element count overflow");
    }
    const size_t bytes = checked_byte_size(count, sizeof(T), context);
    std::vector<T> host(static_cast<size_t>(count));
    input.seekg(0, std::ios::beg);
    if (!input) {
        throw std::runtime_error(
            std::string("G1Tensor: ") + context + ": seek failed on " + filename);
    }
    if (bytes > 0) {
        input.read(reinterpret_cast<char*>(host.data()), static_cast<std::streamsize>(bytes));
        if (!input || static_cast<size_t>(input.gcount()) != bytes) {
            throw std::runtime_error(
                std::string("G1Tensor: ") + context + ": short read on " + filename);
        }
    }
    if (input.peek() != std::ifstream::traits_type::eof()) {
        throw std::runtime_error(
            std::string("G1Tensor: ") + context + ": trailing bytes after expected size on " + filename);
    }
    return host;
}

template <typename T>
void save_device_bin(const string& filename, const T* src, uint count, const char* context) {
    const size_t bytes = checked_byte_size(count, sizeof(T), context);
    std::vector<char> host(bytes);
    if (bytes > 0) {
        check_g1_cuda(cudaMemcpy(host.data(), src, bytes, cudaMemcpyDeviceToHost),
                      context);
    }
    std::ofstream output(filename, std::ios::binary | std::ios::trunc);
    if (!output) {
        throw std::runtime_error(
            std::string("G1Tensor: ") + context + ": failed to open " + filename);
    }
    if (bytes > 0) {
        output.write(host.data(), static_cast<std::streamsize>(bytes));
    }
    output.flush();
    output.close();
    if (!output) {
        throw std::runtime_error(
            std::string("G1Tensor: ") + context + ": write/close failed on " + filename);
    }
}

uint g1_grid_size(uint n) {
    return static_cast<uint>((static_cast<uint64_t>(n) + G1NumThread - 1) / G1NumThread);
}

void check_kernel(const char* launch_ctx, const char* sync_ctx) {
    check_g1_cuda(cudaGetLastError(), launch_ctx);
    check_g1_cuda(cudaDeviceSynchronize(), sync_ctx);
}

}  // namespace


DEVICE Fp_t Fp_minus(Fp_t a) {
	return blstrs__fp__Fp_sub(blstrs__fp__Fp_ZERO, a);
}

DEVICE G1Affine_t G1Affine_minus(G1Affine_t a) {
	return {a.x, Fp_minus(a.y)};
}

DEVICE G1Jacobian_t G1Jacobian_minus(G1Jacobian_t a) {
	if (blstrs__fp__Fp_eq(a.z, blstrs__fp__Fp_ZERO)) {
		return blstrs__g1__G1Affine_ZERO;
	}
	return {a.x, Fp_minus(a.y), a.z};
}

ostream& operator<<(ostream& os, const Fp_t& x)
{
  os << "0x" << std::hex;
  for (uint i = 12; i > 0; -- i)
  {
    os << std::setfill('0') << std::setw(8) << x.val[i - 1];
  }
  return os << std::dec << std::setw(0) << std::setfill(' ');
}

ostream& operator<<(ostream& os, const G1Affine_t& g)
{
	os << "(" << g.x << ", " << g.y << ")";
	return os;
}

ostream& operator<<(ostream& os, const G1Jacobian_t& g)
{
	os << "(" << g.x << ", " << g.y <<  ", " << g.z << ")";
	return os;
}


G1Tensor::G1Tensor(uint size): size(size) {}

// Implement G1Affine

G1TensorAffine::G1TensorAffine(const G1TensorAffine& t): G1Tensor(t.size), gpu_data(nullptr)
{
    DeviceBuffer<G1Affine_t> buf(size, "affine copy cudaMalloc");
    if (size > 0) {
        check_g1_cuda(
            cudaMemcpy(buf.get(), t.gpu_data, checked_byte_size(size, sizeof(G1Affine_t), "affine copy"),
                       cudaMemcpyDeviceToDevice),
            "affine copy cudaMemcpy");
    }
    gpu_data = buf.release();
}

G1TensorAffine::G1TensorAffine(uint size): G1Tensor(size), gpu_data(nullptr)
{
    DeviceBuffer<G1Affine_t> buf(size, "affine alloc cudaMalloc");
    gpu_data = buf.release();
}

KERNEL void G1Affine_assign_broadcast(GLOBAL G1Affine_t* arr, GLOBAL G1Affine_t g, uint n)
{
	const uint gid = GET_GLOBAL_ID();
	if (gid >= n) return;
	arr[gid] = g;
}

G1TensorAffine::G1TensorAffine(uint size, const G1Affine_t& g): G1Tensor(size), gpu_data(nullptr)
{
    DeviceBuffer<G1Affine_t> buf(size, "affine broadcast cudaMalloc");
    if (size > 0) {
        G1Affine_assign_broadcast<<<g1_grid_size(size), G1NumThread>>>(buf.get(), g, size);
        check_kernel("G1Affine_assign_broadcast launch", "G1Affine_assign_broadcast synchronize");
    }
    gpu_data = buf.release();
}

G1TensorAffine::G1TensorAffine(uint size, const G1Affine_t* cpu_data): G1Tensor(size), gpu_data(nullptr)
{
    DeviceBuffer<G1Affine_t> buf(size, "affine host-init cudaMalloc");
    if (size > 0) {
        check_g1_cuda(
            cudaMemcpy(buf.get(), cpu_data, checked_byte_size(size, sizeof(G1Affine_t), "affine host-init"),
                       cudaMemcpyHostToDevice),
            "affine host-init cudaMemcpy");
    }
    gpu_data = buf.release();
}

G1TensorAffine::~G1TensorAffine()
{
    if (gpu_data) cudaFree(gpu_data);
    gpu_data = nullptr;
}

void G1TensorAffine::save(const string& filename) const
{
    save_device_bin(filename, gpu_data, size, "affine save");
}

G1TensorAffine::G1TensorAffine(const std::vector<G1Affine_t>& host_data)
    : G1Tensor(static_cast<uint>(host_data.size())), gpu_data(nullptr)
{
    DeviceBuffer<G1Affine_t> buf(size, "affine load cudaMalloc");
    if (size > 0) {
        check_g1_cuda(
            cudaMemcpy(buf.get(), host_data.data(),
                       checked_byte_size(size, sizeof(G1Affine_t), "affine load"),
                       cudaMemcpyHostToDevice),
            "affine load cudaMemcpy");
    }
    gpu_data = buf.release();
}

G1TensorAffine::G1TensorAffine(const string& filename)
    : G1TensorAffine([&]() {
          std::vector<G1Affine_t> host =
              read_host_bin<G1Affine_t>(filename, "affine load");
          for (const G1Affine_t& point : host) {
              const G1Jacobian_t lifted{point.x, point.y, G1_ONE};
              proof_file_validation::require_valid_g1(lifted);
          }
          return host;
      }())
{
}

G1Affine_t G1TensorAffine::operator()(uint idx) const
{
    if (idx >= size) throw std::out_of_range("G1TensorAffine: index out of range");
    G1Affine_t out{};
    check_g1_cuda(cudaMemcpy(&out, gpu_data + idx, sizeof(G1Affine_t), cudaMemcpyDeviceToHost),
                  "affine operator() cudaMemcpy");
    return out;
}

KERNEL void G1_affine_elementwise_minus(GLOBAL G1Affine_t* arr_in, GLOBAL G1Affine_t* arr_out, uint n)
{
    const uint gid = GET_GLOBAL_ID();
    if (gid >= n) return;
    arr_out[gid] = {arr_in[gid].x, blstrs__fp__Fp_sub(blstrs__fp__Fp_ZERO, arr_in[gid].y)};
}

G1TensorAffine G1TensorAffine::operator-() const
{
    G1TensorAffine out(size);
    if (size > 0) {
        G1_affine_elementwise_minus<<<g1_grid_size(size), G1NumThread>>>(gpu_data, out.gpu_data, size);
        check_kernel("G1_affine_elementwise_minus launch", "G1_affine_elementwise_minus synchronize");
    }
    return out;
}


// Implement G1TensorJacobian

G1TensorJacobian::G1TensorJacobian(const G1TensorJacobian& t): G1Tensor(t.size), gpu_data(nullptr)
{
    DeviceBuffer<G1Jacobian_t> buf(size, "copy cudaMalloc");
    if (size > 0) {
        check_g1_cuda(
            cudaMemcpy(buf.get(), t.gpu_data, checked_byte_size(size, sizeof(G1Jacobian_t), "copy"),
                       cudaMemcpyDeviceToDevice),
            "copy cudaMemcpy");
    }
    gpu_data = buf.release();
}

G1TensorJacobian::G1TensorJacobian(uint size): G1Tensor(size), gpu_data(nullptr)
{
    DeviceBuffer<G1Jacobian_t> buf(size, "alloc cudaMalloc");
    gpu_data = buf.release();
}

G1TensorJacobian::G1TensorJacobian(uint size, const G1Jacobian_t* cpu_data): G1Tensor(size), gpu_data(nullptr)
{
    DeviceBuffer<G1Jacobian_t> buf(size, "host-init cudaMalloc");
    if (size > 0) {
        check_g1_cuda(
            cudaMemcpy(buf.get(), cpu_data, checked_byte_size(size, sizeof(G1Jacobian_t), "host-init"),
                       cudaMemcpyHostToDevice),
            "host-init cudaMemcpy");
    }
    gpu_data = buf.release();
}

KERNEL void G1Jacobian_assign_broadcast(GLOBAL G1Jacobian_t* arr, G1Jacobian_t g, uint n)
{
    const uint gid = GET_GLOBAL_ID();
    if (gid >= n) return;
    arr[gid] = g;
}

G1TensorJacobian::G1TensorJacobian(uint size, const G1Jacobian_t& g): G1Tensor(size), gpu_data(nullptr)
{
    DeviceBuffer<G1Jacobian_t> buf(size, "broadcast cudaMalloc");
    if (size > 0) {
        G1Jacobian_assign_broadcast<<<g1_grid_size(size), G1NumThread>>>(buf.get(), g, size);
        check_kernel("G1Jacobian_assign_broadcast launch", "G1Jacobian_assign_broadcast synchronize");
    }
    gpu_data = buf.release();
}

KERNEL void G1_affine_to_jacobian(GLOBAL G1Affine_t* arr_affine, GLOBAL G1Jacobian_t* arr_jacobian, uint n)
{
    const uint gid = GET_GLOBAL_ID();
    if (gid >= n) return;
    arr_jacobian[gid] = {arr_affine[gid].x, arr_affine[gid].y, blstrs__fp__Fp_ONE};
}

G1TensorJacobian::G1TensorJacobian(const G1TensorAffine& affine_tensor): G1Tensor(affine_tensor.size), gpu_data(nullptr)
{
    DeviceBuffer<G1Jacobian_t> buf(size, "affine-to-jacobian cudaMalloc");
    if (size > 0) {
        G1_affine_to_jacobian<<<g1_grid_size(size), G1NumThread>>>(affine_tensor.gpu_data, buf.get(), size);
        check_kernel("G1_affine_to_jacobian launch", "G1_affine_to_jacobian synchronize");
    }
    gpu_data = buf.release();
}

G1TensorJacobian::~G1TensorJacobian()
{
    if (gpu_data) cudaFree(gpu_data);
    gpu_data = nullptr;
}

void G1TensorJacobian::save(const string& filename) const
{
    save_device_bin(filename, gpu_data, size, "jacobian save");
}

G1TensorJacobian::G1TensorJacobian(const std::vector<G1Jacobian_t>& host_data)
    : G1Tensor(static_cast<uint>(host_data.size())), gpu_data(nullptr)
{
    DeviceBuffer<G1Jacobian_t> buf(size, "jacobian load cudaMalloc");
    if (size > 0) {
        check_g1_cuda(
            cudaMemcpy(buf.get(), host_data.data(),
                       checked_byte_size(size, sizeof(G1Jacobian_t), "jacobian load"),
                       cudaMemcpyHostToDevice),
            "jacobian load cudaMemcpy");
    }
    gpu_data = buf.release();
}

G1TensorJacobian::G1TensorJacobian(const string& filename)
    : G1TensorJacobian([&]() {
          std::vector<G1Jacobian_t> host =
              read_host_bin<G1Jacobian_t>(filename, "jacobian load");
          for (const G1Jacobian_t& point : host) {
              proof_file_validation::require_valid_g1(point);
          }
          return host;
      }())
{
}

G1Jacobian_t G1TensorJacobian::operator()(uint idx) const
{
	if (idx >= size) throw std::out_of_range("G1TensorJacobian: index out of range");
	G1Jacobian_t out{};
	check_g1_cuda(cudaMemcpy(&out, gpu_data + idx, sizeof(G1Jacobian_t), cudaMemcpyDeviceToHost), "operator() cudaMemcpy");
	return out;
}

KERNEL void G1_jacobian_elementwise_minus(GLOBAL G1Jacobian_t* arr_in, GLOBAL G1Jacobian_t* arr_out, uint n)
{
    const uint gid = GET_GLOBAL_ID();
    if (gid >= n) return;
    arr_out[gid] = G1Jacobian_minus(arr_in[gid]);
}

G1TensorJacobian G1TensorJacobian::operator-() const
{
    G1TensorJacobian out(size);
    if (size > 0) {
        G1_jacobian_elementwise_minus<<<g1_grid_size(size), G1NumThread>>>(gpu_data, out.gpu_data, size);
        check_kernel("G1_jacobian_elementwise_minus launch", "G1_jacobian_elementwise_minus synchronize");
    }
    return out;
}

KERNEL void G1_jacobian_elementwise_add(GLOBAL G1Jacobian_t* arr1, GLOBAL G1Jacobian_t* arr2, GLOBAL G1Jacobian_t* arr_out, uint n)
{
    const uint gid = GET_GLOBAL_ID();
    if (gid >= n) return;
    arr_out[gid] = blstrs__g1__G1Affine_add(arr1[gid], arr2[gid]);
}

KERNEL void G1_jacobian_broadcast_add(GLOBAL G1Jacobian_t* arr, G1Jacobian_t x, GLOBAL G1Jacobian_t* arr_out, uint n)
{
    const uint gid = GET_GLOBAL_ID();
    if (gid >= n) return;
    arr_out[gid] = blstrs__g1__G1Affine_add(arr[gid], x);
}

KERNEL void G1_jacobian_elementwise_madd(GLOBAL G1Jacobian_t* arr1, GLOBAL G1Affine_t* arr2, GLOBAL G1Jacobian_t* arr_out, uint n)
{
    const uint gid = GET_GLOBAL_ID();
    if (gid >= n) return;
    arr_out[gid] = blstrs__g1__G1Affine_add_mixed(arr1[gid], arr2[gid]);
}

KERNEL void G1_jacobian_broadcast_madd(GLOBAL G1Jacobian_t* arr, G1Affine_t x, GLOBAL G1Jacobian_t* arr_out, uint n)
{
    const uint gid = GET_GLOBAL_ID();
    if (gid >= n) return;
    arr_out[gid] = blstrs__g1__G1Affine_add_mixed(arr[gid], x);
}

G1TensorJacobian G1TensorJacobian::operator+(const G1TensorJacobian& t) const
{
	if (size != t.size) throw std::runtime_error("Incompatible dimensions");
	G1TensorJacobian out(size);
	if (size > 0) {
		G1_jacobian_elementwise_add<<<g1_grid_size(size), G1NumThread>>>(gpu_data, t.gpu_data, out.gpu_data, size);
		check_kernel("G1_jacobian_elementwise_add launch", "G1_jacobian_elementwise_add synchronize");
	}
	return out;
}

G1TensorJacobian G1TensorJacobian::operator+(const G1TensorAffine& t) const
{
	if (size != t.size) throw std::runtime_error("Incompatible dimensions");
	G1TensorJacobian out(size);
	if (size > 0) {
		G1_jacobian_elementwise_madd<<<g1_grid_size(size), G1NumThread>>>(gpu_data, t.gpu_data, out.gpu_data, size);
		check_kernel("G1_jacobian_elementwise_madd launch", "G1_jacobian_elementwise_madd synchronize");
	}
	return out;
}

G1TensorJacobian G1TensorJacobian::operator+(const G1Jacobian_t& x) const
{
	G1TensorJacobian out(size);
	if (size > 0) {
		G1_jacobian_broadcast_add<<<g1_grid_size(size), G1NumThread>>>(gpu_data, x, out.gpu_data, size);
		check_kernel("G1_jacobian_broadcast_add launch", "G1_jacobian_broadcast_add synchronize");
	}
	return out;
}

G1TensorJacobian G1TensorJacobian::operator+(const G1Affine_t& x) const
{
	G1TensorJacobian out(size);
	if (size > 0) {
		G1_jacobian_broadcast_madd<<<g1_grid_size(size), G1NumThread>>>(gpu_data, x, out.gpu_data, size);
		check_kernel("G1_jacobian_broadcast_madd launch", "G1_jacobian_broadcast_madd synchronize");
	}
	return out;
}

G1TensorJacobian& G1TensorJacobian::operator+=(const G1TensorJacobian& t)
{
	if (size != t.size) throw std::runtime_error("Incompatible dimensions");
	if (size > 0) {
		DeviceBuffer<G1Jacobian_t> tmp(size, "operator+= cudaMalloc");
		G1_jacobian_elementwise_add<<<g1_grid_size(size), G1NumThread>>>(gpu_data, t.gpu_data, tmp.get(), size);
		check_kernel("G1_jacobian_elementwise_add launch", "G1_jacobian_elementwise_add synchronize");
		G1Jacobian_t* old_ptr = gpu_data;
		gpu_data = tmp.release();
		tmp.reset(old_ptr);
	}
	return *this;
}

G1TensorJacobian& G1TensorJacobian::operator+=(const G1TensorAffine& t)
{
	if (size != t.size) throw std::runtime_error("Incompatible dimensions");
	if (size > 0) {
		DeviceBuffer<G1Jacobian_t> tmp(size, "operator+= affine cudaMalloc");
		G1_jacobian_elementwise_madd<<<g1_grid_size(size), G1NumThread>>>(gpu_data, t.gpu_data, tmp.get(), size);
		check_kernel("G1_jacobian_elementwise_madd launch", "G1_jacobian_elementwise_madd synchronize");
		G1Jacobian_t* old_ptr = gpu_data;
		gpu_data = tmp.release();
		tmp.reset(old_ptr);
	}
	return *this;
}

G1TensorJacobian& G1TensorJacobian::operator+=(const G1Jacobian_t& x)
{
	if (size > 0) {
		DeviceBuffer<G1Jacobian_t> tmp(size, "operator+= broadcast cudaMalloc");
		G1_jacobian_broadcast_add<<<g1_grid_size(size), G1NumThread>>>(gpu_data, x, tmp.get(), size);
		check_kernel("G1_jacobian_broadcast_add launch", "G1_jacobian_broadcast_add synchronize");
		G1Jacobian_t* old_ptr = gpu_data;
		gpu_data = tmp.release();
		tmp.reset(old_ptr);
	}
	return *this;
}

G1TensorJacobian& G1TensorJacobian::operator+=(const G1Affine_t& x)
{
	if (size > 0) {
		DeviceBuffer<G1Jacobian_t> tmp(size, "operator+= broadcast affine cudaMalloc");
		G1_jacobian_broadcast_madd<<<g1_grid_size(size), G1NumThread>>>(gpu_data, x, tmp.get(), size);
		check_kernel("G1_jacobian_broadcast_madd launch", "G1_jacobian_broadcast_madd synchronize");
		G1Jacobian_t* old_ptr = gpu_data;
		gpu_data = tmp.release();
		tmp.reset(old_ptr);
	}
	return *this;
}

KERNEL void G1_jacobian_elementwise_sub(GLOBAL G1Jacobian_t* arr1, GLOBAL G1Jacobian_t* arr2, GLOBAL G1Jacobian_t* arr_out, uint n)
{
    const uint gid = GET_GLOBAL_ID();
    if (gid >= n) return;
    arr_out[gid] = blstrs__g1__G1Affine_add(arr1[gid], G1Jacobian_minus(arr2[gid]));
}

KERNEL void G1_jacobian_broadcast_sub(GLOBAL G1Jacobian_t* arr, G1Jacobian_t x, GLOBAL G1Jacobian_t* arr_out, uint n)
{
    const uint gid = GET_GLOBAL_ID();
    if (gid >= n) return;
    arr_out[gid] = blstrs__g1__G1Affine_add(arr[gid], G1Jacobian_minus(x));
}

KERNEL void G1_jacobian_elementwise_msub(GLOBAL G1Jacobian_t* arr1, GLOBAL G1Affine_t* arr2, GLOBAL G1Jacobian_t* arr_out, uint n)
{
    const uint gid = GET_GLOBAL_ID();
    if (gid >= n) return;
    arr_out[gid] = blstrs__g1__G1Affine_add_mixed(arr1[gid], G1Affine_minus(arr2[gid]));
}

KERNEL void G1_jacobian_broadcast_msub(GLOBAL G1Jacobian_t* arr, G1Affine_t x, GLOBAL G1Jacobian_t* arr_out, uint n)
{
    const uint gid = GET_GLOBAL_ID();
    if (gid >= n) return;
    arr_out[gid] = blstrs__g1__G1Affine_add_mixed(arr[gid], G1Affine_minus(x));
}

G1TensorJacobian G1TensorJacobian::operator-(const G1TensorJacobian& t) const
{
	if (size != t.size) throw std::runtime_error("Incompatible dimensions");
	G1TensorJacobian out(size);
	if (size > 0) {
		G1_jacobian_elementwise_sub<<<g1_grid_size(size), G1NumThread>>>(gpu_data, t.gpu_data, out.gpu_data, size);
		check_kernel("G1_jacobian_elementwise_sub launch", "G1_jacobian_elementwise_sub synchronize");
	}
	return out;
}

G1TensorJacobian G1TensorJacobian::operator-(const G1TensorAffine& t) const
{
	if (size != t.size) throw std::runtime_error("Incompatible dimensions");
	G1TensorJacobian out(size);
	if (size > 0) {
		G1_jacobian_elementwise_msub<<<g1_grid_size(size), G1NumThread>>>(gpu_data, t.gpu_data, out.gpu_data, size);
		check_kernel("G1_jacobian_elementwise_msub launch", "G1_jacobian_elementwise_msub synchronize");
	}
	return out;
}

G1TensorJacobian G1TensorJacobian::operator-(const G1Jacobian_t& x) const
{
	G1TensorJacobian out(size);
	if (size > 0) {
		G1_jacobian_broadcast_sub<<<g1_grid_size(size), G1NumThread>>>(gpu_data, x, out.gpu_data, size);
		check_kernel("G1_jacobian_broadcast_sub launch", "G1_jacobian_broadcast_sub synchronize");
	}
	return out;
}

G1TensorJacobian G1TensorJacobian::operator-(const G1Affine_t& x) const
{
	G1TensorJacobian out(size);
	if (size > 0) {
		G1_jacobian_broadcast_msub<<<g1_grid_size(size), G1NumThread>>>(gpu_data, x, out.gpu_data, size);
		check_kernel("G1_jacobian_broadcast_msub launch", "G1_jacobian_broadcast_msub synchronize");
	}
	return out;
}

G1TensorJacobian& G1TensorJacobian::operator-=(const G1TensorJacobian& t)
{
	if (size != t.size) throw std::runtime_error("Incompatible dimensions");
	if (size > 0) {
		DeviceBuffer<G1Jacobian_t> tmp(size, "operator-= cudaMalloc");
		G1_jacobian_elementwise_sub<<<g1_grid_size(size), G1NumThread>>>(gpu_data, t.gpu_data, tmp.get(), size);
		check_kernel("G1_jacobian_elementwise_sub launch", "G1_jacobian_elementwise_sub synchronize");
		G1Jacobian_t* old_ptr = gpu_data;
		gpu_data = tmp.release();
		tmp.reset(old_ptr);
	}
	return *this;
}

G1TensorJacobian& G1TensorJacobian::operator-=(const G1TensorAffine& t)
{
	if (size != t.size) throw std::runtime_error("Incompatible dimensions");
	if (size > 0) {
		DeviceBuffer<G1Jacobian_t> tmp(size, "operator-= affine cudaMalloc");
		G1_jacobian_elementwise_msub<<<g1_grid_size(size), G1NumThread>>>(gpu_data, t.gpu_data, tmp.get(), size);
		check_kernel("G1_jacobian_elementwise_msub launch", "G1_jacobian_elementwise_msub synchronize");
		G1Jacobian_t* old_ptr = gpu_data;
		gpu_data = tmp.release();
		tmp.reset(old_ptr);
	}
	return *this;
}

G1TensorJacobian& G1TensorJacobian::operator-=(const G1Jacobian_t& x)
{
	if (size > 0) {
		DeviceBuffer<G1Jacobian_t> tmp(size, "operator-= broadcast cudaMalloc");
		G1_jacobian_broadcast_sub<<<g1_grid_size(size), G1NumThread>>>(gpu_data, x, tmp.get(), size);
		check_kernel("G1_jacobian_broadcast_sub launch", "G1_jacobian_broadcast_sub synchronize");
		G1Jacobian_t* old_ptr = gpu_data;
		gpu_data = tmp.release();
		tmp.reset(old_ptr);
	}
	return *this;
}

G1TensorJacobian& G1TensorJacobian::operator-=(const G1Affine_t& x)
{
	if (size > 0) {
		DeviceBuffer<G1Jacobian_t> tmp(size, "operator-= broadcast affine cudaMalloc");
		G1_jacobian_broadcast_msub<<<g1_grid_size(size), G1NumThread>>>(gpu_data, x, tmp.get(), size);
		check_kernel("G1_jacobian_broadcast_msub launch", "G1_jacobian_broadcast_msub synchronize");
		G1Jacobian_t* old_ptr = gpu_data;
		gpu_data = tmp.release();
		tmp.reset(old_ptr);
	}
	return *this;
}

KERNEL void G1Jacobian_sum_reduction(GLOBAL G1Jacobian_t *arr, GLOBAL G1Jacobian_t *output, uint n) {
    extern __shared__ G1Jacobian_t g1sum_sdata[];

    unsigned int tid = threadIdx.x;
    unsigned int i = blockIdx.x * (2 * blockDim.x) + threadIdx.x;

    // Load input into shared memory
    g1sum_sdata[tid] = (i < n) ? arr[i] : blstrs__g1__G1Affine_ZERO;
    if (i + blockDim.x < n) g1sum_sdata[tid] = blstrs__g1__G1Affine_add(g1sum_sdata[tid], arr[i + blockDim.x]);

    __syncthreads();

    // Reduction in shared memory
    for (unsigned int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            g1sum_sdata[tid] = blstrs__g1__G1Affine_add(g1sum_sdata[tid], g1sum_sdata[tid + s]);
        }
        __syncthreads();
    }

    // Write the result for this block to output
    if (tid == 0) output[blockIdx.x] = g1sum_sdata[0];
}

G1Jacobian_t G1TensorJacobian::sum() const
{
    if (size == 0) throw std::runtime_error("G1TensorJacobian::sum: empty tensor");
    uint curSize = size;
    const uint64_t outCount = (static_cast<uint64_t>(size) + 1) / 2;
    DeviceBuffer<G1Jacobian_t> buf_input(size, "sum cudaMalloc input");
    DeviceBuffer<G1Jacobian_t> buf_output(outCount, "sum cudaMalloc output");
    check_g1_cuda(
        cudaMemcpy(buf_input.get(), gpu_data, checked_byte_size(size, sizeof(G1Jacobian_t), "sum"),
                   cudaMemcpyDeviceToDevice),
        "sum cudaMemcpy input");

    while (curSize > 1) {
        const uint gridSize = static_cast<uint>(
            (static_cast<uint64_t>(curSize) + 2ULL * G1NumThread - 1) / (2ULL * G1NumThread));
        G1Jacobian_sum_reduction<<<gridSize, G1NumThread, G1JacobianSharedMemorySize>>>(
            buf_input.get(), buf_output.get(), curSize);
        check_kernel("G1Jacobian_sum_reduction launch", "G1Jacobian_sum_reduction synchronize");
        buf_input.swap(buf_output);
        curSize = gridSize;
    }

    G1Jacobian_t finalSum{};
    check_g1_cuda(cudaMemcpy(&finalSum, buf_input.get(), sizeof(G1Jacobian_t), cudaMemcpyDeviceToHost),
                  "sum cudaMemcpy result");
    return finalSum;
}

DEVICE G1Jacobian_t G1Jacobian_mul(G1Jacobian_t a, Fr_t x) {
    G1Jacobian_t out = blstrs__g1__G1Affine_ZERO;
    #pragma unroll
    for (uint i = 0; i < 256; ++i) {
        if ((x.val[i / 32] >> (i % 32)) & 1U) out = blstrs__g1__G1Affine_add(out, a); // the i-th bit of x
        a = blstrs__g1__G1Affine_double(a); // (1 << i) * original_a
    }
    return out;
}


KERNEL void G1_jacobian_elementwise_mul(GLOBAL G1Jacobian_t* arr_g1, GLOBAL Fr_t* arr_fr, GLOBAL G1Jacobian_t* arr_out, uint n)
{
    const uint gid = GET_GLOBAL_ID();
    if (gid >= n) return;
    arr_out[gid] = G1Jacobian_mul(arr_g1[gid], arr_fr[gid]);
}

KERNEL void G1_jacobian_elementwise_mul_broadcast(GLOBAL G1Jacobian_t* arr_g1, GLOBAL Fr_t* arr_fr, GLOBAL G1Jacobian_t* arr_out, uint n, uint m)
{
    const uint gid = GET_GLOBAL_ID();
    if (gid >= m * n) return;
    arr_out[gid] = G1Jacobian_mul(arr_g1[gid % n], arr_fr[gid]);
}

G1TensorJacobian G1TensorJacobian::operator*(const FrTensor& scalar_tensor) const {
    if (size == 0 || scalar_tensor.size % size != 0) throw std::runtime_error("Incompatible dimensions");
    uint m = scalar_tensor.size / size;
    G1TensorJacobian out(scalar_tensor.size);  // output size will be same as scalar_tensor
    if (scalar_tensor.size > 0) {
        G1_jacobian_elementwise_mul_broadcast<<<g1_grid_size(scalar_tensor.size), G1NumThread>>>(
            gpu_data, scalar_tensor.gpu_data, out.gpu_data, size, m);
        check_kernel("G1_jacobian_elementwise_mul_broadcast launch",
                     "G1_jacobian_elementwise_mul_broadcast synchronize");
    }
    return out;
}

G1TensorJacobian& G1TensorJacobian::operator*=(const FrTensor& scalar_tensor) {
    if (size != scalar_tensor.size) throw std::runtime_error("Incompatible dimensions 01");
    if (size > 0) {
        DeviceBuffer<G1Jacobian_t> tmp(size, "operator*= cudaMalloc");
        G1_jacobian_elementwise_mul<<<g1_grid_size(size), G1NumThread>>>(
            gpu_data, scalar_tensor.gpu_data, tmp.get(), size);
        check_kernel("G1_jacobian_elementwise_mul launch",
                     "G1_jacobian_elementwise_mul synchronize");
        G1Jacobian_t* old_ptr = gpu_data;
        gpu_data = tmp.release();
        tmp.reset(old_ptr);
    }
    return *this;
}

KERNEL void G1_me_step(GLOBAL G1Jacobian_t *arr_in, GLOBAL G1Jacobian_t *arr_out, Fr_t x, uint in_size, uint out_size)
{
    const uint gid = GET_GLOBAL_ID();
    if (gid >= out_size) return;

    // Standard-Fr folding convention (matching multilinear-opening.cu):
    // arr_out[gid] = (1 - x) * arr_in[2*gid] + x * arr_in[2*gid + 1].
    uint gid0 = 2 * gid;
    uint gid1 = 2 * gid + 1;
    if (gid1 < in_size) {
        arr_out[gid] = blstrs__g1__G1Affine_add(
            arr_in[gid0],
            G1Jacobian_mul(
                blstrs__g1__G1Affine_add(arr_in[gid1], G1Jacobian_minus(arr_in[gid0])),
                x));
    } else if (gid0 < in_size) {
        arr_out[gid] = blstrs__g1__G1Affine_add(
            arr_in[gid0],
            G1Jacobian_minus(G1Jacobian_mul(arr_in[gid0], x)));
    } else {
        arr_out[gid] = blstrs__g1__G1Affine_ZERO;
    }
}

G1Jacobian_t G1_me(const G1TensorJacobian& t, vector<Fr_t>::const_iterator begin, vector<Fr_t>::const_iterator end)
{
    if (begin >= end) return t(0);
    G1TensorJacobian t_new((t.size + 1) / 2);
    G1_me_step<<<g1_grid_size(t_new.size), G1NumThread>>>(t.gpu_data, t_new.gpu_data, *begin, t.size, t_new.size);
    check_kernel("G1_me_step launch", "G1_me_step synchronize");
    return G1_me(t_new, begin + 1, end);
}

G1Jacobian_t G1TensorJacobian::operator()(const vector<Fr_t>& u) const
{
    const size_t log_dim = u.size();
    if (size == 0) throw std::runtime_error("Incompatible dimensions");
    if (log_dim == 0) {
        if (size != 1) throw std::runtime_error("Incompatible dimensions");
        return (*this)(0);
    }
    if (log_dim >= 32) throw std::runtime_error("Incompatible dimensions");
    const uint64_t lower = uint64_t(1) << (log_dim - 1);
    const uint64_t upper = uint64_t(1) << log_dim;
    if (static_cast<uint64_t>(size) <= lower || static_cast<uint64_t>(size) > upper) {
        throw std::runtime_error("Incompatible dimensions");
    }
    return G1_me(*this, u.begin(), u.end());
}

// blockdim.x == blockdim.y == TILE_WIDTH
// ncol_out == (ncol + blockdim.x - 1) / blockdim.x
KERNEL void G1Jacobian_rowwise_sum_reduction(const G1Jacobian_t* arr_in, G1Jacobian_t* arr_out, uint nrow, uint ncol, uint ncol_out)
{
    __shared__ G1Jacobian_t rwsum_data[TILE_WIDTH][TILE_WIDTH];

    auto row_id = blockIdx.y * TILE_WIDTH + threadIdx.y;
    auto row_tid = threadIdx.y;

    auto col_id = blockIdx.x * TILE_WIDTH + threadIdx.x;
    auto col_tid = threadIdx.x;

    // Load input into shared memory
    rwsum_data[row_tid][col_tid] = (row_id < nrow && col_id < ncol) ? arr_in[row_id * ncol + col_id] : blstrs__g1__G1Affine_ZERO;
    __syncthreads();

    for (unsigned int s = blockDim.x >> 1; s > 0; s >>= 1) {
        if (col_tid < s && col_id + s < ncol) {
            rwsum_data[row_tid][col_tid] = blstrs__g1__G1Affine_add(rwsum_data[row_tid][col_tid], rwsum_data[row_tid][col_tid + s]);
        }
        __syncthreads();
    }

    // Write the result for this block to output
    if (col_tid == 0 && row_id < nrow){
        arr_out[row_id * ncol_out + blockIdx.x] = rwsum_data[row_tid][0];
    }
}

G1TensorJacobian G1TensorJacobian::rowwise_sum(uint nrow, uint ncol) const
{
    const uint64_t total = static_cast<uint64_t>(nrow) * static_cast<uint64_t>(ncol);
    if (nrow == 0 || ncol == 0 || total != static_cast<uint64_t>(size)) {
        throw std::runtime_error("Incompatible dimensions");
    }
    uint curNumCol = ncol;
    uint nextNumCol = static_cast<uint>(
        (static_cast<uint64_t>(curNumCol) + G1RowwiseSumTileWidth - 1) / G1RowwiseSumTileWidth);
    const uint64_t nextTotal = static_cast<uint64_t>(nrow) * static_cast<uint64_t>(nextNumCol);

    DeviceBuffer<G1Jacobian_t> buf_input(total, "rowwise_sum cudaMalloc input");
    DeviceBuffer<G1Jacobian_t> buf_output(nextTotal, "rowwise_sum cudaMalloc output");
    check_g1_cuda(
        cudaMemcpy(buf_input.get(), gpu_data, checked_byte_size(total, sizeof(G1Jacobian_t), "rowwise_sum"),
                   cudaMemcpyDeviceToDevice),
        "rowwise_sum cudaMemcpy input");

    const uint gridDimY = static_cast<uint>(
        (static_cast<uint64_t>(nrow) + G1RowwiseSumTileWidth - 1) / G1RowwiseSumTileWidth);
    while (curNumCol > 1) {
        const uint gridDimX = static_cast<uint>(
            (static_cast<uint64_t>(curNumCol) + G1RowwiseSumTileWidth - 1) / G1RowwiseSumTileWidth);
        G1Jacobian_rowwise_sum_reduction<<<dim3(gridDimX, gridDimY),
                                           dim3(G1RowwiseSumTileWidth, G1RowwiseSumTileWidth)>>>(
            buf_input.get(), buf_output.get(), nrow, curNumCol, nextNumCol);
        check_kernel("G1Jacobian_rowwise_sum_reduction launch",
                     "G1Jacobian_rowwise_sum_reduction synchronize");
        buf_input.swap(buf_output);
        curNumCol = nextNumCol;
        nextNumCol = static_cast<uint>(
            (static_cast<uint64_t>(curNumCol) + G1RowwiseSumTileWidth - 1) / G1RowwiseSumTileWidth);
    }

    G1TensorJacobian out(nrow);
    check_g1_cuda(
        cudaMemcpy(out.gpu_data, buf_input.get(),
                   checked_byte_size(nrow, sizeof(G1Jacobian_t), "rowwise_sum output"),
                   cudaMemcpyDeviceToDevice),
        "rowwise_sum cudaMemcpy output");
    return out;
}
