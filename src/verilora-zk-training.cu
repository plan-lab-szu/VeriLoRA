#include "commitment.cuh"
#include "proof.cuh"
#include "rescaling.cuh"
#include "tlookup.cuh"
#include "zkfc.cuh"
#include "zk-relations.cuh"
#include "verify-timing.cuh"
#include "proof-transcript.cuh"
#include "multilinear-opening.cuh"

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <iomanip>
#include <fstream>
#include <functional>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using Clock = std::chrono::steady_clock;
constexpr uint Q = 1U << 16;
constexpr uint D = 4096;
constexpr uint FF = 11008;
constexpr uint HEADS = 32;
constexpr uint HD = 128;
constexpr uint RANK = 8;
constexpr uint LR_Q = 64;  // 1/1024 in Q16.
// Q/K RoPE scores in this deterministic LLaMA-7B fixture stay in this public
// Q16 interval after row-max subtraction.  The power-of-two table is shared
// by all heads.
constexpr uint EXP_TABLE = 8192;
constexpr int EXP_LOW = -8191;
// Representative Llama-2 layer-0 gate activations observed in Q16 are
// about [-2.21, 2.10] in Q16.  Keep a public power-of-two interval with ample
// headroom; lookup remains fail-closed outside it.
constexpr uint SILU_TABLE = 1U << 19;
constexpr int SILU_LOW = -(1 << 18);
// The optional Llama-2-7B Q16 snapshot uses rms_norm_eps=1e-5.  The
// denominator is represented
// as sum(x_q^2) + D * Q^2 * eps.
constexpr std::uint64_t RMS_EPS_DEN_RAW = 175921860ULL;

struct Metrics {
    double setup = 0;
    double fw_witness = 0;
    double fw_proof = 0;
    double fw_verify = 0;
    double bw_witness = 0;
    double bw_proof = 0;
    double bw_verify = 0;
    double update = 0;
    double update_proof = 0;
    double update_verify = 0;
    double commitment = 0;
    double opening = 0;
    double opening_verify = 0;
    double nonlinear_proof_verify = 0;
    std::uint64_t matmul_relations = 0;
    std::uint64_t sumcheck_polynomials = 0;
    std::uint64_t fw_verify_checks = 0;
    std::uint64_t bw_verify_checks = 0;
    std::uint64_t update_verify_checks = 0;
    std::uint64_t opening_verify_checks = 0;
    std::size_t peak_gpu = 0;
    RelationProofStats nonlinear_stats;
};

using uint128 = unsigned __int128;

double elapsed(Clock::time_point start) {
    cudaDeviceSynchronize();
    return std::chrono::duration<double>(Clock::now() - start).count();
}

void capture_immediate_verify(ImmediateVerifyStats& cursor, double& seconds,
                              std::uint64_t& checks) {
    const auto now = immediate_verify_stats();
    seconds += now.seconds - cursor.seconds;
    checks += now.checks - cursor.checks;
    cursor = now;
}

void sample_gpu(Metrics& m) {
    std::size_t free_bytes = 0, total_bytes = 0;
    if (cudaMemGetInfo(&free_bytes, &total_bytes) == cudaSuccess)
        m.peak_gpu = std::max(m.peak_gpu, total_bytes - free_bytes);
}

bool fr_equal(const Fr_t& a, const Fr_t& b) {
    for (int i = 0; i < 8; ++i) if (a.val[i] != b.val[i]) return false;
    return true;
}

void require_equal(const Fr_t& a, const Fr_t& b, const std::string& tag) {
    if (!fr_equal(a, b)) throw std::runtime_error(tag + " mismatch");
}

FrTensor constant_tensor(uint size, long value) {
    FrTensor out(size);
    cudaMemset(out.gpu_data, 0, sizeof(Fr_t) * size);
    out += Fr_t{static_cast<uint>(value), 0, 0, 0, 0, 0, 0, 0};
    return out;
}

std::string join_path(const std::string& root, const std::string& leaf) {
    if (root.empty()) return leaf;
    return root.back() == '/' ? root + leaf : root + "/" + leaf;
}

bool is_hex_string(const char* value, std::size_t length) {
    const std::string text = value ? std::string(value) : std::string();
    return text.size() == length &&
        std::all_of(text.begin(), text.end(),
                    [](unsigned char c) { return std::isxdigit(c); });
}

FrTensor load_q16_weight(const std::string& root,
                           const std::string& filename,
                           uint file_rows, uint file_cols,
                           bool transpose) {
    const std::string path = join_path(root, filename);
    std::ifstream input(path, std::ios::binary);
    if (!input.good())
        throw std::runtime_error("missing Q16 weight: " + path);
    FrTensor raw = FrTensor::from_int_bin(path);
    if (raw.size != file_rows * file_cols)
        throw std::runtime_error("Q16 weight shape mismatch: " + path);
    return transpose ? raw.transpose(file_rows, file_cols) : raw;
}

KERNEL void mismatch_kernel(const Fr_t* a, const Fr_t* b, uint n, int* bad) {
    const uint tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= n) return;
    for (int limb = 0; limb < 8; ++limb) {
        if (a[tid].val[limb] != b[tid].val[limb]) atomicExch(bad, 1);
    }
}

void require_tensor_equal(const FrTensor& a, const FrTensor& b,
                          const std::string& tag) {
    if (a.size != b.size) throw std::runtime_error(tag + " shape mismatch");
    int* d_bad = nullptr;
    int bad = 0;
    cudaMalloc(&d_bad, sizeof(int));
    cudaMemset(d_bad, 0, sizeof(int));
    mismatch_kernel<<<(a.size + 255) / 256, 256>>>(a.gpu_data, b.gpu_data,
                                                   a.size, d_bad);
    cudaDeviceSynchronize();
    cudaMemcpy(&bad, d_bad, sizeof(int), cudaMemcpyDeviceToHost);
    cudaFree(d_bad);
    if (bad) throw std::runtime_error(tag + " tensor mismatch");
}

bool nonlinear_tamper_is(const char* stage) {
    const char* value = std::getenv("VERILORA_NONLINEAR_TAMPER");
    return value && std::string(value) == stage;
}

bool commitment_tamper_is(const char* stage) {
    const char* value = std::getenv("VERILORA_COMMITMENT_TAMPER");
    return value && std::string(value) == stage;
}

void tamper_commitment(G1TensorJacobian& commitment) {
    commitment += G1Jacobian_generator;
    cudaDeviceSynchronize();
}

void tamper_first_host(FrTensor& tensor) {
    Fr_t value = tensor(0) + Fr_t{1, 0, 0, 0, 0, 0, 0, 0};
    cudaMemcpy(tensor.gpu_data, &value, sizeof(Fr_t), cudaMemcpyHostToDevice);
    cudaDeviceSynchronize();
}

void prove_matmul(const FrTensor& a, const FrTensor& b, const FrTensor& c,
                  uint m, uint k, uint n, Metrics& metrics,
                  const std::string& tag) {
    proof_transcript_absorb("relation", tag + "/matmul");
    proof_transcript_absorb_uint("matmul.m", m);
    proof_transcript_absorb_uint("matmul.k", k);
    proof_transcript_absorb_uint("matmul.n", n);
    if (a.size != m * k || b.size != k * n || c.size != m * n)
        throw std::runtime_error(tag + ": matrix shape mismatch");
    proof_transcript_absorb_tensor("matmul.left", a);
    proof_transcript_absorb_tensor("matmul.right", b);
    proof_transcript_absorb_tensor("matmul.output", c);
    try {
        zkFC relation(k, n, b);
        relation.prove(a, c);
    } catch (const std::exception& error) {
        throw std::runtime_error(tag + ": " + error.what());
    }
    ++metrics.matmul_relations;
    metrics.sumcheck_polynomials += ceilLog2(k);
}

std::array<std::uint16_t, 8> radix16_limbs(uint128 value) {
    std::array<std::uint16_t, 8> out{};
    for (uint i = 0; i < 8; ++i) {
        out[i] = static_cast<std::uint16_t>(value);
        value >>= 16;
    }
    return out;
}

FrTensor tensor_from_u128(const std::vector<uint128>& values) {
    std::vector<Fr_t> field(values.size());
    for (uint i = 0; i < values.size(); ++i)
        field[i] = relation_u128_to_fr(values[i]);
    return FrTensor(field.size(), field.data());
}

std::vector<std::array<std::uint16_t, 8>> limbs_for(
    const std::vector<uint128>& values) {
    std::vector<std::array<std::uint16_t, 8>> out(values.size());
    for (uint i = 0; i < values.size(); ++i) out[i] = radix16_limbs(values[i]);
    return out;
}

void prove_scalar_mul(const FrTensor& raw, const FrTensor& input,
                      uint multiplier, const std::string& tag) {
    proof_transcript_absorb("relation", tag + "/scalar-mul");
    proof_transcript_absorb_uint("scalar-mul.multiplier", multiplier);
    proof_transcript_absorb_tensor("scalar-mul.input", input);
    proof_transcript_absorb_tensor("scalar-mul.output", raw);
    ImmediateVerifyTimer timer;
    FrTensor expected = input * Fr_t{multiplier, 0, 0, 0, 0, 0, 0, 0};
    require_tensor_equal(raw, expected, tag);
    timer.stop();
}

void prove_commitment_opening(const Commitment& generators,
                              const FrTensor& tensor,
                              const G1TensorJacobian& commitment,
                              uint rows, uint cols,
                              const std::string& tag) {
    proof_transcript_absorb("relation", tag + "/commitment-opening");
    proof_transcript_absorb_uint("opening.rows", rows);
    proof_transcript_absorb_uint("opening.cols", cols);
    for (uint row = 0; row < commitment.size; ++row)
        proof_transcript_absorb_g1("opening.commitment", commitment(row));
    const auto ur = random_vec(ceilLog2(rows));
    const auto uc = random_vec(ceilLog2(cols));
    const auto point = concatenate<Fr_t>({uc, ur});
    std::vector<G1Jacobian_t> proof;
    const auto opened = prove_multilinear_opening(
        generators, tensor, commitment, point, proof);
    proof_transcript_absorb_fr("opening.claim", opened);
    proof_transcript_absorb_uint("opening.proof-size", proof.size());
    for (const G1Jacobian_t& element : proof)
        proof_transcript_absorb_g1("opening.proof-element", element);
    const auto expected = tensor.multi_dim_me({ur, uc}, {rows, cols});
    require_equal(opened, expected, tag);
    ImmediateVerifyTimer timer;
    if (!verify_multilinear_opening(
            generators, commitment, point, opened, proof))
        throw std::runtime_error(tag + ": multilinear opening rejected");
    timer.stop();
}

void prove_update_claim_opening(const Commitment& generators,
                                const FrTensor& tensor,
                                const G1TensorJacobian& commitment,
                                const std::vector<Fr_t>& point,
                                const Fr_t& expected,
                                const std::string& label) {
    std::vector<G1Jacobian_t> proof;
    const Fr_t opened = prove_multilinear_opening(
        generators, tensor, commitment, point, proof);
    require_equal(opened, expected, label + "/claim");
    proof_transcript_absorb_uint("update.opening." + label + ".size",
                                 proof.size());
    for (const G1Jacobian_t& element : proof)
        proof_transcript_absorb_g1("update.opening." + label + ".element",
                                    element);
    ImmediateVerifyTimer timer;
    if (!verify_multilinear_opening(
            generators, commitment, point, expected, proof))
        throw std::runtime_error(label + ": update opening rejected");
    timer.stop();
}

void absorb_commitment(const std::string& tag,
                       const G1TensorJacobian& commitment) {
    proof_transcript_absorb("commitment.label", tag);
    proof_transcript_absorb_uint("commitment.rows", commitment.size);
    for (uint row = 0; row < commitment.size; ++row)
        proof_transcript_absorb_g1("commitment.row", commitment(row));
}

void prove_add(const FrTensor& out, const FrTensor& a, const FrTensor& b,
               const std::string& tag) {
    proof_transcript_absorb("relation", tag + "/add");
    proof_transcript_absorb_tensor("add.output", out);
    proof_transcript_absorb_tensor("add.left", a);
    proof_transcript_absorb_tensor("add.right", b);
    const auto u = random_vec(ceilLog2(out.size));
    const Fr_t output_claim = out(u);
    const Fr_t left_claim = a(u);
    const Fr_t right_claim = b(u);
    proof_transcript_absorb_fr("add.output-claim", output_claim);
    proof_transcript_absorb_fr("add.left-claim", left_claim);
    proof_transcript_absorb_fr("add.right-claim", right_claim);
    ImmediateVerifyTimer timer;
    require_equal(output_claim, left_claim + right_claim, tag);
    timer.stop();
}

void prove_transpose(const FrTensor& a, const FrTensor& at,
                     uint rows, uint cols, const std::string& tag) {
    proof_transcript_absorb("relation", tag + "/transpose");
    proof_transcript_absorb_tensor("transpose.input", a);
    proof_transcript_absorb_tensor("transpose.output", at);
    const auto ur = random_vec(ceilLog2(rows));
    const auto uc = random_vec(ceilLog2(cols));
    const Fr_t input_claim = a.multi_dim_me({ur, uc}, {rows, cols});
    const Fr_t transposed_claim = at.multi_dim_me(
        {uc, ur}, {cols, rows});
    proof_transcript_absorb_fr("transpose.input-claim", input_claim);
    proof_transcript_absorb_fr("transpose.output-claim", transposed_claim);
    ImmediateVerifyTimer timer;
    require_equal(input_claim, transposed_claim, tag);
    timer.stop();
}

FrTensor rescale(Rescaling& rs, const FrTensor& raw, double& witness,
                 double& proof) {
    auto start = Clock::now();
    FrTensor out = rs(raw);
    witness += elapsed(start);
    start = Clock::now();
    rs.prove(raw, out);
    proof += elapsed(start);
    return out;
}

KERNEL void extract_sample_head_kernel(const Fr_t* input, Fr_t* head,
                                       uint sample, uint head_id, uint seq) {
    const uint tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= seq * HD) return;
    const uint row = tid / HD;
    const uint col = tid % HD;
    head[tid] = input[(sample * seq + row) * D + head_id * HD + col];
}

KERNEL void scatter_sample_head_kernel(const Fr_t* head, Fr_t* output,
                                       uint sample, uint head_id, uint seq) {
    const uint tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= seq * HD) return;
    const uint row = tid / HD;
    const uint col = tid % HD;
    output[(sample * seq + row) * D + head_id * HD + col] = head[tid];
}

FrTensor extract_sample_head(const FrTensor& input, uint sample, uint head,
                             uint seq) {
    FrTensor out(seq * HD);
    extract_sample_head_kernel<<<(out.size + 255) / 256, 256>>>(
        input.gpu_data, out.gpu_data, sample, head, seq);
    cudaDeviceSynchronize();
    return out;
}

void scatter_sample_head(const FrTensor& head, FrTensor& output, uint sample,
                         uint head_id, uint seq) {
    scatter_sample_head_kernel<<<(head.size + 255) / 256, 256>>>(
        head.gpu_data, output.gpu_data, sample, head_id, seq);
    cudaDeviceSynchronize();
}

KERNEL void rope_kernel(const Fr_t* input, Fr_t* output, uint tokens,
                        bool inverse) {
    const uint tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= tokens * D) return;
    const uint token = tid / D;
    const uint dim = tid % D;
    const uint within = dim % HD;
    const uint rope_half = HD / 2;
    const bool second_half = within >= rope_half;
    const uint lane = within % rope_half;
    const uint partner_dim =
        second_half ? dim - rope_half : dim + rope_half;
    const double theta = static_cast<double>(token % 64) /
                         std::pow(10000.0,
                                  2.0 * static_cast<double>(lane) / HD);
    const long c = llround(std::cos(theta) * Q);
    long s = llround(std::sin(theta) * Q);
    if (inverse) s = -s;
    const long x = scalar_to_long(input[tid]);
    const long partner =
        scalar_to_long(input[(tid / D) * D + partner_dim]);
    const long signed_s = second_half ? s : -s;
    const long numerator = x * c + partner * signed_s;
    const long rounding_half = Q / 2;
    long temp = (numerator + rounding_half) % static_cast<long>(Q);
    const long rem = (temp < 0 ? temp + Q : temp) - rounding_half;
    output[tid] = long_to_scalar((numerator - rem) / static_cast<long>(Q));
}

FrTensor rope(const FrTensor& input, uint tokens, bool inverse = false) {
    if (input.size != tokens * D)
        throw std::runtime_error(
            "RoPE input size must equal tokens times hidden dimension");
    FrTensor out(input.size);
    rope_kernel<<<(input.size + 255) / 256, 256>>>(input.gpu_data,
                                                   out.gpu_data, tokens,
                                                   inverse);
    cudaDeviceSynchronize();
    return out;
}

KERNEL void paired_lane_kernel(const Fr_t* input, Fr_t* paired, uint n) {
    const uint tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= n) return;
    const uint half = HD / 2;
    const uint within = tid % HD;
    const uint partner = within < half ? tid + half : tid - half;
    paired[tid] = input[partner];
}

void prove_rope(const FrTensor& input, const FrTensor& output, uint tokens,
                bool inverse, tLookupRange& /*u16_range*/, Metrics& metrics,
                const std::string& tag) {
    if (input.size != tokens * D || output.size != tokens * D)
        throw std::runtime_error(
            "RoPE proof tensors must equal tokens times hidden dimension");
    const uint n = input.size;
    if (n % HD != 0)
        throw std::runtime_error(
            "RoPE proof input must contain complete attention heads");
    std::vector<int> a_coeff(n), b_coeff(n);
    for (uint tid = 0; tid < n; ++tid) {
        const uint token = tid / D;
        const uint dim = tid % D;
        const uint within = dim % HD;
        const uint half = HD / 2;
        const uint lane = within % half;
        const double theta = static_cast<double>(token % 64) /
            std::pow(10000.0, 2.0 * static_cast<double>(lane) / HD);
        const long c = llround(std::cos(theta) * Q);
        long s = llround(std::sin(theta) * Q);
        if (inverse) s = -s;
        a_coeff[tid] = static_cast<int>(c);
        b_coeff[tid] = static_cast<int>(within < half ? -s : s);
    }
    FrTensor a(n, a_coeff.data()), b(n, b_coeff.data()), paired(n);
    paired_lane_kernel<<<(n + 255) / 256, 256>>>(input.gpu_data,
                                                  paired.gpu_data, n);
    cudaDeviceSynchronize();
    // HF Llama stores each head as [first half, second half].  Bind the
    // partner tensor to a swap of the half-selector while preserving the
    // token/head row and the lane inside that half.
    const uint head_rows = n / HD;
    proof_transcript_absorb_tensor("rope.input", input);
    proof_transcript_absorb_tensor("rope.paired", paired);
    const auto head_u = random_vec(ceilLog2(head_rows));
    const Fr_t half_u = random_vec(1)[0];
    const auto lane_u = random_vec(ceilLog2(HD / 2));
    const Fr_t one{1,0,0,0,0,0,0,0};
    const Fr_t paired_claim = paired.multi_dim_me(
        {head_u, {half_u}, lane_u}, {head_rows, 2, HD / 2});
    const Fr_t input_claim = input.multi_dim_me(
        {head_u, {one - half_u}, lane_u}, {head_rows, 2, HD / 2});
    proof_transcript_absorb_fr("rope.paired-claim", paired_claim);
    proof_transcript_absorb_fr("rope.input-claim", input_claim);
    ImmediateVerifyTimer pair_timer;
    require_equal(paired_claim, input_claim, tag + "/pair-permutation");
    pair_timer.stop();
    ++metrics.nonlinear_stats.linear_claims;
    FrTensor left = input * a;
    FrTensor right = paired * b;
    FrTensor raw = left + right;
    zkrel_prove_hadamard(left, input, a, metrics.nonlinear_stats,
                           tag + "/cos-product");
    zkrel_prove_hadamard(right, paired, b, metrics.nonlinear_stats,
                           tag + "/sin-product");
    zkrel_prove_linear_equal(raw, left + right, metrics.nonlinear_stats,
                               tag + "/rotation-sum");
    Rescaling rs(Q);
    FrTensor proved_output = rs(raw);
    rs.prove(raw, proved_output);
    zkrel_prove_linear_equal(output, proved_output,
                               metrics.nonlinear_stats, tag + "/output");
}

DEVICE long centered_div(long value, long divisor) {
    const long half = divisor / 2;
    long temp = (value + half) % divisor;
    const long rem = (temp < 0 ? temp + divisor : temp) - half;
    return (value - rem) / divisor;
}

KERNEL void rms_forward_kernel(const Fr_t* x, const Fr_t* gamma, Fr_t* inv,
                               Fr_t* y, uint rows) {
    const uint row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= rows) return;
    std::uint64_t sq = 0;
    for (uint j = 0; j < D; ++j) {
        const long v = scalar_to_long(x[row * D + j]);
        sq += static_cast<std::uint64_t>(v * v);
    }
    const double inv_q = static_cast<double>(Q) * Q * std::sqrt(double(D)) /
                         std::sqrt(static_cast<double>(sq + RMS_EPS_DEN_RAW));
    const long rinv = llround(inv_q);
    inv[row] = long_to_scalar(rinv);
    for (uint j = 0; j < D; ++j) {
        const long xv = scalar_to_long(x[row * D + j]);
        const long gv = scalar_to_long(gamma[j]);
        const long normalized = centered_div(xv * rinv, Q);
        y[row * D + j] = long_to_scalar(centered_div(normalized * gv, Q));
    }
}

FrTensor rms_forward(const FrTensor& x, const FrTensor& gamma, uint rows,
                     FrTensor& inv) {
    FrTensor y(rows * D);
    rms_forward_kernel<<<(rows + 127) / 128, 128>>>(
        x.gpu_data, gamma.gpu_data, inv.gpu_data, y.gpu_data, rows);
    cudaDeviceSynchronize();
    return y;
}

KERNEL void broadcast_rows_kernel(const Fr_t* row_values, Fr_t* out,
                                  uint rows, uint cols, bool by_row) {
    const uint tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid < rows * cols)
        out[tid] = by_row ? row_values[tid / cols] : row_values[tid % cols];
}

KERNEL void nonlinear_to_long_kernel(const Fr_t* input, long* output, uint n) {
    const uint tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid < n) output[tid] = scalar_to_long(input[tid]);
}

std::vector<long> nonlinear_to_longs(const FrTensor& input) {
    long* device = nullptr;
    std::vector<long> host(input.size);
    cudaMalloc(&device, sizeof(long) * input.size);
    nonlinear_to_long_kernel<<<(input.size + 255) / 256, 256>>>(
        input.gpu_data, device, input.size);
    cudaDeviceSynchronize();
    cudaMemcpy(host.data(), device, sizeof(long) * input.size,
               cudaMemcpyDeviceToHost);
    cudaFree(device);
    return host;
}

std::pair<FrTensor, FrTensor> lookup_with_context(
    tLookupRangeMapping& lookup, const FrTensor& input,
    const std::string& tag) {
    try {
        return lookup(input);
    } catch (const std::exception& error) {
        const auto values = nonlinear_to_longs(input);
        const auto bounds = std::minmax_element(values.begin(), values.end());
        throw std::runtime_error(tag + ": " + error.what() +
            " observed_q16=[" + std::to_string(*bounds.first) + "," +
            std::to_string(*bounds.second) + "]");
    }
}

void prove_rms_forward(const FrTensor& x, const FrTensor& gamma,
                       const FrTensor& inv, const FrTensor& y, uint rows,
                       tLookupRange& u16_range, Metrics& metrics,
                       const std::string& tag) {
    FrTensor squares = x * x;
    zkrel_prove_hadamard(squares, x, x, metrics.nonlinear_stats,
                           tag + "/squares");
    FrTensor ones = constant_tensor(D, 1);
    FrTensor sums = FrTensor::matmul(squares, ones, rows, D, 1);
    prove_matmul(squares, ones, sums, rows, D, 1, metrics,
                 tag + "/row-sum");
    FrTensor denominator = sums + relation_u128_to_fr(RMS_EPS_DEN_RAW);
    zkrel_prove_linear_equal(denominator,
        sums + relation_u128_to_fr(RMS_EPS_DEN_RAW), metrics.nonlinear_stats,
        tag + "/epsilon");

    const auto den_host = nonlinear_to_longs(denominator);
    const auto inv_host = nonlinear_to_longs(inv);
    std::vector<uint128> lower_slack(rows), upper_slack(rows);
    const uint128 target = uint128(4) * D * uint128(Q) * Q * Q * Q;
    for (uint i = 0; i < rows; ++i) {
        if (den_host[i] <= 0 || inv_host[i] <= 0)
            throw std::runtime_error(tag + ": non-positive inverse witness");
        const uint128 lo_i = uint128(2 * inv_host[i] - 1);
        const uint128 hi_i = uint128(2 * inv_host[i] + 1);
        const uint128 lower = lo_i * lo_i * uint128(den_host[i]);
        const uint128 upper = hi_i * hi_i * uint128(den_host[i]);
        if (lower > target || upper < target)
            throw std::runtime_error(tag + ": inverse-square interval");
        lower_slack[i] = target - lower;
        upper_slack[i] = upper - target;
    }
    FrTensor lo_slack = tensor_from_u128(lower_slack);
    FrTensor hi_slack = tensor_from_u128(upper_slack);
    std::vector<uint128> inv_unsigned(rows), den_unsigned(rows);
    for (uint i = 0; i < rows; ++i) {
        inv_unsigned[i] = static_cast<uint128>(inv_host[i]);
        den_unsigned[i] = static_cast<uint128>(den_host[i]);
    }
    zkrel_prove_radix16(inv, limbs_for(inv_unsigned), 2, u16_range,
                          metrics.nonlinear_stats, tag + "/inverse-range");
    zkrel_prove_radix16(denominator, limbs_for(den_unsigned), 4, u16_range,
                          metrics.nonlinear_stats, tag + "/denominator-range");
    FrTensor twice_inv = inv * Fr_t{2,0,0,0,0,0,0,0};
    FrTensor lo_factor = twice_inv - Fr_t{1,0,0,0,0,0,0,0};
    FrTensor hi_factor = twice_inv + Fr_t{1,0,0,0,0,0,0,0};
    FrTensor lo_square = lo_factor * lo_factor;
    FrTensor hi_square = hi_factor * hi_factor;
    zkrel_prove_hadamard(lo_square, lo_factor, lo_factor,
        metrics.nonlinear_stats, tag + "/inverse-lo-square");
    zkrel_prove_hadamard(hi_square, hi_factor, hi_factor,
        metrics.nonlinear_stats, tag + "/inverse-hi-square");
    FrTensor lower_product = lo_square * denominator;
    FrTensor upper_product = hi_square * denominator;
    zkrel_prove_hadamard(lower_product, lo_square, denominator,
        metrics.nonlinear_stats, tag + "/inverse-lo-product");
    zkrel_prove_hadamard(upper_product, hi_square, denominator,
        metrics.nonlinear_stats, tag + "/inverse-hi-product");
    FrTensor target_tensor = tensor_from_u128(std::vector<uint128>(rows, target));
    zkrel_prove_linear_equal(lower_product + lo_slack, target_tensor,
        metrics.nonlinear_stats, tag + "/inverse-lo-bound");
    zkrel_prove_linear_equal(target_tensor + hi_slack, upper_product,
        metrics.nonlinear_stats, tag + "/inverse-hi-bound");
    zkrel_prove_radix16(lo_slack, limbs_for(lower_slack), 6, u16_range,
                          metrics.nonlinear_stats, tag + "/inverse-lower");
    zkrel_prove_radix16(hi_slack, limbs_for(upper_slack), 6, u16_range,
                          metrics.nonlinear_stats, tag + "/inverse-upper");

    FrTensor inv_broadcast(rows * D), gamma_broadcast(rows * D);
    broadcast_rows_kernel<<<(y.size + 255) / 256, 256>>>(
        inv.gpu_data, inv_broadcast.gpu_data, rows, D, true);
    broadcast_rows_kernel<<<(y.size + 255) / 256, 256>>>(
        gamma.gpu_data, gamma_broadcast.gpu_data, rows, D, false);
    cudaDeviceSynchronize();
    FrTensor raw1 = x * inv_broadcast;
    zkrel_prove_hadamard(raw1, x, inv_broadcast,
                           metrics.nonlinear_stats, tag + "/x-inv");
    Rescaling rs1(Q), rs2(Q);
    FrTensor normalized = rs1(raw1);
    rs1.prove(raw1, normalized);
    FrTensor raw2 = normalized * gamma_broadcast;
    zkrel_prove_hadamard(raw2, normalized, gamma_broadcast,
                           metrics.nonlinear_stats, tag + "/gamma");
    FrTensor proved_y = rs2(raw2);
    rs2.prove(raw2, proved_y);
    zkrel_prove_linear_equal(y, proved_y, metrics.nonlinear_stats,
                               tag + "/output");
}

KERNEL void rms_backward_kernel(const Fr_t* x, const Fr_t* gamma,
                                const Fr_t* grad, const Fr_t* inv,
                                Fr_t* dx, uint rows) {
    const uint row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= rows) return;
    const long rinv = scalar_to_long(inv[row]);
    long dot = 0;
    for (uint j = 0; j < D; ++j) {
        const long xv = scalar_to_long(x[row * D + j]);
        const long gv = scalar_to_long(grad[row * D + j]);
        const long w = scalar_to_long(gamma[j]);
        const long gw = centered_div(gv * w, Q);
        dot += centered_div(gw * xv, Q);
    }
    const long inv2 = centered_div(rinv * rinv, Q);
    const long inv3 = centered_div(inv2 * rinv, Q);
    const long dot_mean = centered_div(dot, D);
    for (uint j = 0; j < D; ++j) {
        const long xv = scalar_to_long(x[row * D + j]);
        const long gv = scalar_to_long(grad[row * D + j]);
        const long w = scalar_to_long(gamma[j]);
        const long gw = centered_div(gv * w, Q);
        const long first = centered_div(rinv * gw, Q);
        const long xinv3 = centered_div(xv * inv3, Q);
        const long second = centered_div(xinv3 * dot_mean, Q);
        dx[row * D + j] = long_to_scalar(first - second);
    }
}

FrTensor rms_backward(const FrTensor& x, const FrTensor& gamma,
                      const FrTensor& grad, const FrTensor& inv, uint rows) {
    FrTensor dx(rows * D);
    rms_backward_kernel<<<(rows + 127) / 128, 128>>>(
        x.gpu_data, gamma.gpu_data, grad.gpu_data, inv.gpu_data,
        dx.gpu_data, rows);
    cudaDeviceSynchronize();
    return dx;
}

void prove_rms_backward(const FrTensor& x, const FrTensor& gamma,
                        const FrTensor& grad, const FrTensor& inv,
                        const FrTensor& dx, uint rows, Metrics& metrics,
                        const std::string& tag) {
    FrTensor gamma_broadcast(rows * D), inv_broadcast(rows * D);
    broadcast_rows_kernel<<<(dx.size + 255) / 256, 256>>>(
        gamma.gpu_data, gamma_broadcast.gpu_data, rows, D, false);
    broadcast_rows_kernel<<<(dx.size + 255) / 256, 256>>>(
        inv.gpu_data, inv_broadcast.gpu_data, rows, D, true);
    cudaDeviceSynchronize();
    Rescaling q1(Q), q2(Q), q3(Q), q4(Q), q5(Q), q6(Q), q7(Q), by_d(D);
    FrTensor gw_raw = grad * gamma_broadcast;
    zkrel_prove_hadamard(gw_raw, grad, gamma_broadcast,
                           metrics.nonlinear_stats, tag + "/grad-gamma");
    FrTensor gw = q1(gw_raw); q1.prove(gw_raw, gw);
    FrTensor dot_terms_raw = gw * x;
    zkrel_prove_hadamard(dot_terms_raw, gw, x,
                           metrics.nonlinear_stats, tag + "/dot-products");
    FrTensor dot_terms = q2(dot_terms_raw); q2.prove(dot_terms_raw, dot_terms);
    FrTensor ones = constant_tensor(D, 1);
    FrTensor dot = FrTensor::matmul(dot_terms, ones, rows, D, 1);
    prove_matmul(dot_terms, ones, dot, rows, D, 1, metrics, tag + "/dot-sum");
    FrTensor dot_mean = by_d(dot); by_d.prove(dot, dot_mean);
    FrTensor dot_broadcast(rows * D);
    broadcast_rows_kernel<<<(dx.size + 255) / 256, 256>>>(
        dot_mean.gpu_data, dot_broadcast.gpu_data, rows, D, true);
    FrTensor first_raw = inv_broadcast * gw;
    zkrel_prove_hadamard(first_raw, inv_broadcast, gw,
                           metrics.nonlinear_stats, tag + "/first");
    FrTensor first = q3(first_raw); q3.prove(first_raw, first);
    FrTensor inv2_raw = inv * inv;
    zkrel_prove_hadamard(inv2_raw, inv, inv, metrics.nonlinear_stats,
                           tag + "/inv-square");
    FrTensor inv2 = q4(inv2_raw); q4.prove(inv2_raw, inv2);
    FrTensor inv3_raw = inv2 * inv;
    zkrel_prove_hadamard(inv3_raw, inv2, inv, metrics.nonlinear_stats,
                           tag + "/inv-cube");
    FrTensor inv3 = q5(inv3_raw); q5.prove(inv3_raw, inv3);
    FrTensor inv3_broadcast(rows * D);
    broadcast_rows_kernel<<<(dx.size + 255) / 256, 256>>>(
        inv3.gpu_data, inv3_broadcast.gpu_data, rows, D, true);
    cudaDeviceSynchronize();
    FrTensor xinv_raw = x * inv3_broadcast;
    zkrel_prove_hadamard(xinv_raw, x, inv3_broadcast,
                           metrics.nonlinear_stats, tag + "/x-inv3");
    FrTensor xinv = q6(xinv_raw); q6.prove(xinv_raw, xinv);
    FrTensor second_raw = xinv * dot_broadcast;
    zkrel_prove_hadamard(second_raw, xinv, dot_broadcast,
                           metrics.nonlinear_stats, tag + "/second");
    FrTensor second = q7(second_raw); q7.prove(second_raw, second);
    zkrel_prove_linear_equal(dx, first - second,
                               metrics.nonlinear_stats, tag + "/output");
}

KERNEL void score_scale_kernel(const Fr_t* input, Fr_t* raw, uint n,
                               uint multiplier) {
    const uint tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= n) return;
    raw[tid] = blstrs__scalar__Scalar_mont(blstrs__scalar__Scalar_mul(
        input[tid], Fr_t{multiplier, 0, 0, 0, 0, 0, 0, 0}));
}

KERNEL void shift_mask_kernel(const Fr_t* score, Fr_t* shifted,
                              Fr_t* mask, uint seq) {
    const uint row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= seq) return;
    long maximum = scalar_to_long(score[row * seq]);
    for (uint col = 1; col <= row; ++col)
        maximum = max(maximum, scalar_to_long(score[row * seq + col]));
    for (uint col = 0; col < seq; ++col) {
        const bool active = col <= row;
        mask[row * seq + col] = Fr_t{static_cast<uint>(active), 0, 0, 0, 0, 0, 0, 0};
        shifted[row * seq + col] = active
            ? long_to_scalar(scalar_to_long(score[row * seq + col]) - maximum)
            : Fr_t{0, 0, 0, 0, 0, 0, 0, 0};
    }
}

KERNEL void apply_mask_kernel(const Fr_t* values, const Fr_t* mask,
                              Fr_t* output, uint n) {
    const uint tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid < n) output[tid] = blstrs__scalar__Scalar_mont(
        blstrs__scalar__Scalar_mul(values[tid], mask[tid]));
}

KERNEL void normalize_exp_kernel(const Fr_t* exp_values, Fr_t* probabilities,
                                 uint seq) {
    const uint row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= seq) return;
    long denominator = 0;
    for (uint col = 0; col < seq; ++col)
        denominator += scalar_to_long(exp_values[row * seq + col]);
    if (denominator <= 0) return;
    for (uint col = 0; col < seq; ++col) {
        const long numerator = static_cast<long>(Q) *
                               scalar_to_long(exp_values[row * seq + col]);
        probabilities[row * seq + col] =
            long_to_scalar((numerator + denominator / 2) / denominator);
    }
}

KERNEL void softmax_backward_kernel(const Fr_t* p, const Fr_t* gp,
                                    Fr_t* gs, uint seq) {
    const uint row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= seq) return;
    long dot_raw = 0;
    for (uint col = 0; col < seq; ++col)
        dot_raw += scalar_to_long(p[row * seq + col]) *
                   scalar_to_long(gp[row * seq + col]);
    const long dot = (dot_raw + Q / 2) / Q;
    for (uint col = 0; col < seq; ++col) {
        const long raw = scalar_to_long(p[row * seq + col]) *
                         (scalar_to_long(gp[row * seq + col]) - dot);
        gs[row * seq + col] = long_to_scalar((raw + Q / 2) / Q);
    }
}

struct SoftmaxResult {
    FrTensor shifted;
    FrTensor mask;
    FrTensor mapped;
    FrTensor exp_values;
    FrTensor p;
    SoftmaxResult(uint n)
        : shifted(n), mask(n), mapped(n), exp_values(n), p(n) {}
};

SoftmaxResult causal_softmax(const FrTensor& score, uint seq,
                             tLookupRangeMapping& exp_lookup,
                             tLookupRange& u16_range,
                             tLookupRange& shift_range,
                             Metrics& metrics) {
    SoftmaxResult out(seq * seq);
    auto start = Clock::now();
    shift_mask_kernel<<<(seq + 127) / 128, 128>>>(
        score.gpu_data, out.shifted.gpu_data, out.mask.gpu_data, seq);
    cudaDeviceSynchronize();
    auto mapped_pair = lookup_with_context(
        exp_lookup, out.shifted, "softmax/exp-lookup");
    out.mapped = mapped_pair.first;
    apply_mask_kernel<<<(out.p.size + 255) / 256, 256>>>(
        out.mapped.gpu_data, out.mask.gpu_data, out.exp_values.gpu_data,
        out.p.size);
    normalize_exp_kernel<<<(seq + 127) / 128, 128>>>(
        out.exp_values.gpu_data, out.p.gpu_data, seq);
    if (nonlinear_tamper_is("softmax-normalize")) tamper_first_host(out.p);
    metrics.fw_witness += elapsed(start);

    start = Clock::now();
    std::vector<int> public_mask(seq * seq), selector(seq * seq);
    for (uint row = 0; row < seq; ++row) {
        for (uint col = 0; col < seq; ++col)
            public_mask[row * seq + col] = col <= row ? 1 : 0;
    }
    const auto score_host = nonlinear_to_longs(score);
    std::vector<int> max_values(seq);
    for (uint row = 0; row < seq; ++row) {
        long maximum = score_host[row * seq];
        uint argmax = 0;
        for (uint col = 1; col <= row; ++col) {
            if (score_host[row * seq + col] > maximum) {
                maximum = score_host[row * seq + col];
                argmax = col;
            }
        }
        max_values[row] = static_cast<int>(maximum);
        selector[row * seq + argmax] = 1;
    }
    FrTensor public_mask_tensor(public_mask.size(), public_mask.data());
    FrTensor selector_tensor(selector.size(), selector.data());
    zkrel_prove_linear_equal(out.mask, public_mask_tensor,
        metrics.nonlinear_stats, "softmax/causal-mask-public");
    zkrel_prove_binary(selector_tensor, metrics.nonlinear_stats,
                         "softmax/max-selector-binary");
    FrTensor selected_active = selector_tensor * out.mask;
    zkrel_prove_hadamard(selected_active, selector_tensor, out.mask,
        metrics.nonlinear_stats, "softmax/max-selector-active-product");
    zkrel_prove_linear_equal(selected_active, selector_tensor,
        metrics.nonlinear_stats, "softmax/max-selector-active");
    FrTensor max_tensor(max_values.size(), max_values.data());
    FrTensor max_broadcast(score.size);
    broadcast_rows_kernel<<<(score.size + 255) / 256, 256>>>(
        max_tensor.gpu_data, max_broadcast.gpu_data, seq, seq, true);
    cudaDeviceSynchronize();
    FrTensor shifted_relation = out.mask * (score - max_broadcast);
    zkrel_prove_hadamard(shifted_relation, out.mask,
        score - max_broadcast, metrics.nonlinear_stats,
        "softmax/shift-relation");
    zkrel_prove_linear_equal(out.shifted, shifted_relation,
        metrics.nonlinear_stats, "softmax/shift-output");
    FrTensor nonnegative_shift = constant_tensor(out.shifted.size, 0) -
                                 out.shifted;
    zkrel_prove_lookup_range(nonnegative_shift, shift_range,
        metrics.nonlinear_stats, "softmax/shift-range");
    FrTensor selected_slack = selector_tensor * nonnegative_shift;
    zkrel_prove_hadamard(selected_slack, selector_tensor,
        nonnegative_shift, metrics.nonlinear_stats,
        "softmax/max-selected");
    zkrel_prove_linear_equal(selected_slack,
        constant_tensor(selected_slack.size, 0), metrics.nonlinear_stats,
        "softmax/max-selected-zero");
    FrTensor selector_rows = FrTensor::matmul(
        selector_tensor, constant_tensor(seq, 1), seq, seq, 1);
    prove_matmul(selector_tensor, constant_tensor(seq, 1), selector_rows,
                 seq, seq, 1, metrics, "softmax/max-one-per-row");
    zkrel_prove_linear_equal(selector_rows, constant_tensor(seq, 1),
        metrics.nonlinear_stats, "softmax/max-one-per-row-value");
    proof_transcript_absorb_tensor("softmax.lookup-query", out.shifted);
    proof_transcript_absorb_tensor("softmax.lookup-output", out.mapped);
    proof_transcript_absorb_tensor("softmax.lookup-multiplicity",
                                   mapped_pair.second);
    const auto challenges = random_vec(3);
    std::vector<Polynomial> lookup_proof;
    exp_lookup.prove(out.shifted, out.mapped, mapped_pair.second,
                     challenges[0], challenges[1], challenges[2],
                     random_vec(ceilLog2(out.shifted.size)),
                     std::vector<Fr_t>(ceilLog2(out.shifted.size)), lookup_proof);
    zkrel_prove_hadamard(out.exp_values, out.mapped, out.mask,
        metrics.nonlinear_stats, "softmax/exp-mask");

    FrTensor den = FrTensor::matmul(out.exp_values,
        constant_tensor(seq, 1), seq, seq, 1);
    prove_matmul(out.exp_values, constant_tensor(seq, 1), den,
                 seq, seq, 1, metrics, "softmax/denominator");
    FrTensor den_broadcast(out.p.size);
    broadcast_rows_kernel<<<(out.p.size + 255) / 256, 256>>>(
        den.gpu_data, den_broadcast.gpu_data, seq, seq, true);
    cudaDeviceSynchronize();
    FrTensor quotient_product = out.p * den_broadcast;
    zkrel_prove_hadamard(quotient_product, out.p, den_broadcast,
        metrics.nonlinear_stats, "softmax/normalization-product");
    const auto den_host = nonlinear_to_longs(den);
    const auto p_host = nonlinear_to_longs(out.p);
    const auto exp_host = nonlinear_to_longs(out.exp_values);
    std::vector<uint128> remainder(out.p.size), remainder_slack(out.p.size);
    std::vector<int> half_values(seq), parity_values(seq);
    for (uint row = 0; row < seq; ++row) {
        if (den_host[row] <= 0)
            throw std::runtime_error("softmax/non-positive denominator");
        half_values[row] = static_cast<int>(den_host[row] / 2);
        parity_values[row] = static_cast<int>(den_host[row] & 1L);
        for (uint col = 0; col < seq; ++col) {
            const uint i = row * seq + col;
            const long rem = static_cast<long>(Q) * exp_host[i] +
                half_values[row] - p_host[i] * den_host[row];
            if (rem < 0 || rem >= den_host[row])
                throw std::runtime_error("softmax/normalization remainder");
            remainder[i] = static_cast<uint128>(rem);
            remainder_slack[i] = static_cast<uint128>(den_host[row] - 1 - rem);
        }
    }
    FrTensor half(half_values.size(), half_values.data());
    FrTensor parity(parity_values.size(), parity_values.data());
    zkrel_prove_binary(parity, metrics.nonlinear_stats,
                         "softmax/denominator-parity");
    zkrel_prove_linear_equal(den, half * Fr_t{2,0,0,0,0,0,0,0} + parity,
        metrics.nonlinear_stats, "softmax/denominator-half");
    FrTensor half_broadcast(out.p.size);
    broadcast_rows_kernel<<<(out.p.size + 255) / 256, 256>>>(
        half.gpu_data, half_broadcast.gpu_data, seq, seq, true);
    FrTensor remainder_tensor = tensor_from_u128(remainder);
    zkrel_prove_linear_equal(
        out.exp_values * Fr_t{Q,0,0,0,0,0,0,0} + half_broadcast,
        quotient_product + remainder_tensor, metrics.nonlinear_stats,
        "softmax/normalization-division");
    zkrel_prove_radix16(remainder_tensor, limbs_for(remainder), 2,
        u16_range, metrics.nonlinear_stats, "softmax/remainder-range");
    FrTensor remainder_slack_tensor = tensor_from_u128(remainder_slack);
    zkrel_prove_radix16(remainder_slack_tensor, limbs_for(remainder_slack),
        2, u16_range, metrics.nonlinear_stats,
        "softmax/remainder-upper-range");
    zkrel_prove_linear_equal(
        remainder_tensor + remainder_slack_tensor +
            Fr_t{1,0,0,0,0,0,0,0},
        den_broadcast, metrics.nonlinear_stats,
        "softmax/remainder-upper-bound");
    const double protocol = elapsed(start);
    metrics.fw_proof += protocol;
    metrics.nonlinear_proof_verify += protocol;
    return out;
}

FrTensor softmax_backward(const FrTensor& p, const FrTensor& gp, uint seq) {
    FrTensor gs(p.size);
    softmax_backward_kernel<<<(seq + 127) / 128, 128>>>(
        p.gpu_data, gp.gpu_data, gs.gpu_data, seq);
    cudaDeviceSynchronize();
    return gs;
}

void prove_softmax_backward(const FrTensor& p, const FrTensor& gp,
                            const FrTensor& gs, uint seq, Metrics& metrics) {
    FrTensor products = p * gp;
    zkrel_prove_hadamard(products, p, gp, metrics.nonlinear_stats,
                           "softmax-backward/dot-products");
    FrTensor dot_raw = FrTensor::matmul(products, constant_tensor(seq, 1),
                                        seq, seq, 1);
    prove_matmul(products, constant_tensor(seq, 1), dot_raw,
                 seq, seq, 1, metrics, "softmax-backward/dot-sum");
    Rescaling dot_rs(Q), out_rs(Q);
    FrTensor dot = dot_rs(dot_raw); dot_rs.prove(dot_raw, dot);
    FrTensor dot_broadcast(gs.size);
    broadcast_rows_kernel<<<(gs.size + 255) / 256, 256>>>(
        dot.gpu_data, dot_broadcast.gpu_data, seq, seq, true);
    cudaDeviceSynchronize();
    FrTensor raw = p * (gp - dot_broadcast);
    zkrel_prove_hadamard(raw, p, gp - dot_broadcast,
                           metrics.nonlinear_stats,
                           "softmax-backward/jacobian");
    FrTensor proved_gs = out_rs(raw); out_rs.prove(raw, proved_gs);
    zkrel_prove_linear_equal(gs, proved_gs, metrics.nonlinear_stats,
                               "softmax-backward/output");
}

KERNEL void tamper_kernel(Fr_t* values) {
    if (blockIdx.x == 0 && threadIdx.x == 0)
        values[0] = blstrs__scalar__Scalar_add(
            values[0], Fr_t{1, 0, 0, 0, 0, 0, 0, 0});
}

std::vector<int> make_exp_table() {
    std::vector<int> values(EXP_TABLE);
    for (uint i = 0; i < EXP_TABLE; ++i) {
        const int x = EXP_LOW + static_cast<int>(i);
        values[i] = static_cast<int>(llround(Q * std::exp(static_cast<double>(x) / Q)));
    }
    return values;
}

std::vector<int> make_silu_table(bool derivative) {
    std::vector<int> values(SILU_TABLE);
    for (uint i = 0; i < values.size(); ++i) {
        const int xq = SILU_LOW + static_cast<int>(i);
        const double x = static_cast<double>(xq) / Q;
        const double sigmoid = 1.0 / (1.0 + std::exp(-x));
        const double y = derivative ? sigmoid * (1.0 + x * (1.0 - sigmoid))
                                    : x * sigmoid;
        values[i] = static_cast<int>(llround(y * Q));
    }
    return values;
}

FrTensor lookup_map(tLookupRangeMapping& lookup, const FrTensor& input,
                    double& witness, double& proof, const std::string& tag) {
    auto start = Clock::now();
    auto result = lookup_with_context(lookup, input, tag + "/lookup");
    witness += elapsed(start);
    start = Clock::now();
    proof_transcript_absorb_tensor(tag + "/lookup-query", input);
    proof_transcript_absorb_tensor(tag + "/lookup-output", result.first);
    proof_transcript_absorb_tensor(tag + "/lookup-multiplicity",
                                   result.second);
    const auto challenges = random_vec(3);
    std::vector<Polynomial> polys;
    lookup.prove(input, result.first, result.second,
                 challenges[0], challenges[1], challenges[2],
                 random_vec(ceilLog2(input.size)),
                 std::vector<Fr_t>(ceilLog2(input.size)), polys);
    proof += elapsed(start);
    (void)tag;
    return result.first;
}

FrTensor matmul_rescaled(const FrTensor& a, const FrTensor& b,
                         uint m, uint k, uint n, Rescaling& rs,
                         Metrics& metrics, bool forward,
                         const std::string& tag,
                         const std::function<void(const FrTensor&)>&
                             before_proof = {}) {
    double& witness = forward ? metrics.fw_witness : metrics.bw_witness;
    double& proof = forward ? metrics.fw_proof : metrics.bw_proof;
    auto start = Clock::now();
    FrTensor raw = FrTensor::matmul(a, b, m, k, n);
    witness += elapsed(start);
    start = Clock::now();
    FrTensor out = rs(raw);
    witness += elapsed(start);
    if (before_proof) before_proof(out);
    start = Clock::now();
    rs.prove(raw, out);
    proof += elapsed(start);
    start = Clock::now();
    prove_matmul(a, b, raw, m, k, n, metrics, tag);
    proof += elapsed(start);
    return out;
}

FrTensor hadamard_rescaled(const FrTensor& a, const FrTensor& b,
                           Rescaling& rs, double& witness, double& proof,
                           RelationProofStats& stats,
                           const std::string& tag) {
    auto start = Clock::now();
    FrTensor raw = a * b;
    witness += elapsed(start);
    FrTensor out = rescale(rs, raw, witness, proof);
    if (nonlinear_tamper_is(tag.c_str())) tamper_first_host(raw);
    start = Clock::now();
    zkrel_prove_hadamard(raw, a, b, stats, tag);
    proof += elapsed(start);
    return out;
}

int run(uint batch, uint seq, const std::string& trace_path) {
    if ((batch != 1 && batch != 2) || seq != 64)
        throw std::runtime_error("supported configurations are B=1/2, S=64");
    const uint tokens = batch * seq;
    const char* q16_weight_dir_env =
        std::getenv("VERILORA_WEIGHT_DIR");
    const bool real_weights =
        q16_weight_dir_env && *q16_weight_dir_env;
    const std::string q16_weight_dir =
        real_weights ? std::string(q16_weight_dir_env) : std::string();
    Metrics metrics;
    ProofTranscript transcript;
    if (!trace_path.empty()) transcript.start_trace(trace_path);
    transcript.absorb("program", "verilora-zk-training");
    transcript.absorb_uint("batch", batch);
    transcript.absorb_uint("seq", seq);
    transcript.absorb_uint("hidden", D);
    transcript.absorb_uint("ffn", FF);
    transcript.absorb_uint("rank", RANK);
    transcript.absorb_uint("rms-epsilon-den-q32", RMS_EPS_DEN_RAW);
    transcript.absorb_uint("silu-table", SILU_TABLE);
    transcript.absorb("model-source", real_weights
        ? "q16-llama2-7b-layer0" : "synthetic-llama7b-shape");
    const char* model_digest = std::getenv("VERILORA_MODEL_DIGEST");
    if (real_weights && !is_hex_string(model_digest, 64))
        throw std::runtime_error(
            "real-weight mode requires 64-hex VERILORA_MODEL_DIGEST");
    const char* model_revision = std::getenv("VERILORA_MODEL_REVISION");
    if (real_weights && !is_hex_string(model_revision, 40))
        throw std::runtime_error(
            "real-weight mode requires 40-hex VERILORA_MODEL_REVISION");
    transcript.absorb("model-digest",
        model_digest && *model_digest ? model_digest : "unspecified");
    transcript.absorb("model-revision",
        model_revision && *model_revision ? model_revision : "unspecified");
    proof_transcript_activate(transcript);
    reset_immediate_verify_stats();
    ImmediateVerifyStats verify_cursor = immediate_verify_stats();
    const auto total_start = Clock::now();

    auto start = Clock::now();
    FrTensor x = constant_tensor(tokens * D, Q);
    FrTensor gamma1 = real_weights
        ? load_q16_weight(q16_weight_dir,
              "layer-0-input_layernorm.weight-int.bin", 1, D, false)
        : constant_tensor(D, Q);
    FrTensor gamma2 = real_weights
        ? load_q16_weight(q16_weight_dir,
              "layer-0-post_attention_layernorm.weight-int.bin", 1, D,
              false)
        : constant_tensor(D, Q);
    // Hugging Face/Q16 linear weights are stored [out,in], while this
    // benchmark's matmul path consumes [in,out].
    FrTensor wq = real_weights
        ? load_q16_weight(q16_weight_dir,
              "layer-0-self_attn.q_proj.weight-int.bin", D, D, true)
        : constant_tensor(D * D, 1);
    FrTensor wk = real_weights
        ? load_q16_weight(q16_weight_dir,
              "layer-0-self_attn.k_proj.weight-int.bin", D, D, true)
        : constant_tensor(D * D, 1);
    FrTensor wv = real_weights
        ? load_q16_weight(q16_weight_dir,
              "layer-0-self_attn.v_proj.weight-int.bin", D, D, true)
        : constant_tensor(D * D, 1);
    FrTensor wo = real_weights
        ? load_q16_weight(q16_weight_dir,
              "layer-0-self_attn.o_proj.weight-int.bin", D, D, true)
        : constant_tensor(D * D, 1);
    FrTensor wa = constant_tensor(RANK * D, 1);
    FrTensor wb = constant_tensor(D * RANK, 1);
    FrTensor wup = real_weights
        ? load_q16_weight(q16_weight_dir,
              "layer-0-mlp.up_proj.weight-int.bin", FF, D, true)
        : constant_tensor(D * FF, 1);
    FrTensor wgate = real_weights
        ? load_q16_weight(q16_weight_dir,
              "layer-0-mlp.gate_proj.weight-int.bin", FF, D, true)
        : constant_tensor(D * FF, 1);
    FrTensor wdown = real_weights
        ? load_q16_weight(q16_weight_dir,
              "layer-0-mlp.down_proj.weight-int.bin", D, FF, true)
        : constant_tensor(FF * D, 1);
    FrTensor upstream = constant_tensor(tokens * D, Q);
    Rescaling rs(Q);

    auto exp_host = make_exp_table();
    FrTensor exp_values(exp_host.size(), exp_host.data());
    tLookupRangeMapping exp_lookup(EXP_LOW, EXP_TABLE, exp_values);
    auto silu_host = make_silu_table(false);
    auto silu_grad_host = make_silu_table(true);
    FrTensor silu_values(silu_host.size(), silu_host.data());
    FrTensor silu_grad_values(silu_grad_host.size(), silu_grad_host.data());
    tLookupRangeMapping silu_lookup(SILU_LOW, SILU_TABLE, silu_values);
    tLookupRangeMapping silu_grad_lookup(SILU_LOW, SILU_TABLE,
                                         silu_grad_values);
    tLookupRange u16_range(0, 1U << 16);
    tLookupRange softmax_shift_range(0, 1U << 13);
    metrics.setup += elapsed(start);
    sample_gpu(metrics);

    start = Clock::now();
    Commitment gen_grad = Commitment::random(RANK * D);
    Commitment gen_activation = Commitment::random(seq * D);
    Commitment gen_low_rank = Commitment::random(seq * RANK);
    G1TensorJacobian com_a = gen_grad.commit_rows(wa, 1, RANK * D);
    G1TensorJacobian com_b = gen_grad.commit_rows(wb, 1, RANK * D);
    if (commitment_tamper_is("weight-a")) tamper_commitment(com_a);
    if (commitment_tamper_is("weight-b")) tamper_commitment(com_b);
    absorb_commitment("A", com_a);
    absorb_commitment("B", com_b);
    metrics.commitment += elapsed(start);

    // Forward: RMSNorm -> Q/K/V(+LoRA) -> RoPE -> causal Softmax -> O proj.
    FrTensor inv1(tokens);
    start = Clock::now();
    FrTensor n1 = rms_forward(x, gamma1, tokens, inv1);
    if (nonlinear_tamper_is("rms-forward")) tamper_first_host(n1);
    metrics.fw_witness += elapsed(start);
    start = Clock::now();
    G1TensorJacobian com_x = gen_activation.commit_rows(
        n1, batch, seq * D);
    if (commitment_tamper_is("activation-x")) tamper_commitment(com_x);
    absorb_commitment("normalized-input", com_x);
    metrics.commitment += elapsed(start);
    start = Clock::now();
    prove_rms_forward(x, gamma1, inv1, n1, tokens, u16_range,
                      metrics, "rms1");
    { const double t = elapsed(start); metrics.fw_proof += t;
      metrics.nonlinear_proof_verify += t; }

    FrTensor q = matmul_rescaled(n1, wq, tokens, D, D, rs, metrics, true, "Q");
    FrTensor k = matmul_rescaled(n1, wk, tokens, D, D, rs, metrics, true, "K");
    FrTensor vbase = matmul_rescaled(n1, wv, tokens, D, D, rs, metrics, true, "Vbase");
    FrTensor at = wa.transpose(RANK, D);
    std::unique_ptr<G1TensorJacobian> com_z;
    FrTensor l = matmul_rescaled(n1, at, tokens, D, RANK, rs, metrics,
        true, "LoRA-L", [&](const FrTensor& output) {
            const auto commitment_start = Clock::now();
            com_z.reset(new G1TensorJacobian(gen_low_rank.commit_rows(
                output, batch, seq * RANK)));
            if (commitment_tamper_is("low-rank-z"))
                tamper_commitment(*com_z);
            absorb_commitment("low-rank-activation", *com_z);
            metrics.commitment += elapsed(commitment_start);
        });
    FrTensor bt = wb.transpose(D, RANK);
    FrTensor delta = matmul_rescaled(l, bt, tokens, RANK, D, rs, metrics, true, "LoRA-delta");
    start = Clock::now();
    FrTensor v = vbase + delta;
    metrics.fw_witness += elapsed(start);
    start = Clock::now();
    prove_add(v, vbase, delta, "V-add");
    prove_transpose(wa, at, RANK, D, "A-transpose");
    prove_transpose(wb, bt, D, RANK, "B-transpose");
    metrics.fw_proof += elapsed(start);

    start = Clock::now();
    FrTensor qr = rope(q, tokens);
    FrTensor kr = rope(k, tokens);
    if (nonlinear_tamper_is("rope")) tamper_first_host(qr);
    metrics.fw_witness += elapsed(start);
    start = Clock::now();
    prove_rope(q, qr, tokens, false, u16_range, metrics, "RoPE-Q");
    prove_rope(k, kr, tokens, false, u16_range, metrics, "RoPE-K");
    { const double t = elapsed(start); metrics.fw_proof += t;
      metrics.nonlinear_proof_verify += t; }

    FrTensor context(tokens * D);
    cudaMemset(context.gpu_data, 0, sizeof(Fr_t) * context.size);
    FrTensor p_all(batch * HEADS * seq * seq);
    cudaMemset(p_all.gpu_data, 0, sizeof(Fr_t) * p_all.size);
    const uint inv_sqrt_hd = static_cast<uint>(llround(Q / std::sqrt(static_cast<double>(HD))));
    for (uint b = 0; b < batch; ++b) {
        for (uint h = 0; h < HEADS; ++h) {
            FrTensor qh = extract_sample_head(qr, b, h, seq);
            FrTensor kh = extract_sample_head(kr, b, h, seq);
            FrTensor vh = extract_sample_head(v, b, h, seq);
            FrTensor kht = kh.transpose(seq, HD);
            FrTensor score = matmul_rescaled(qh, kht, seq, HD, seq, rs,
                                             metrics, true, "QK");
            start = Clock::now();
            FrTensor score_scaled_raw(score.size);
            score_scale_kernel<<<(score.size + 255) / 256, 256>>>(
                score.gpu_data, score_scaled_raw.gpu_data, score.size,
                inv_sqrt_hd);
            metrics.fw_witness += elapsed(start);
            FrTensor score_scaled = rescale(rs, score_scaled_raw,
                                            metrics.fw_witness,
                                            metrics.fw_proof);
            start = Clock::now();
            prove_scalar_mul(score_scaled_raw, score, inv_sqrt_hd,
                             "attention-scale");
            metrics.fw_proof += elapsed(start);
            SoftmaxResult sm = causal_softmax(score_scaled, seq, exp_lookup,
                                              u16_range,
                                              softmax_shift_range, metrics);
            cudaMemcpy(p_all.gpu_data + (b * HEADS + h) * seq * seq,
                       sm.p.gpu_data, sizeof(Fr_t) * seq * seq,
                       cudaMemcpyDeviceToDevice);
            FrTensor ch = matmul_rescaled(sm.p, vh, seq, seq, HD, rs,
                                          metrics, true, "PV");
            scatter_sample_head(ch, context, b, h, seq);
        }
    }
    FrTensor attn_out = matmul_rescaled(context, wo, tokens, D, D, rs,
                                        metrics, true, "O-proj");
    start = Clock::now();
    FrTensor r1 = x + attn_out;
    metrics.fw_witness += elapsed(start);
    start = Clock::now();
    prove_add(r1, x, attn_out, "residual1");
    metrics.fw_proof += elapsed(start);

    // Forward MLP: RMSNorm -> SwiGLU -> down projection -> residual.
    FrTensor inv2(tokens);
    start = Clock::now();
    FrTensor n2 = rms_forward(r1, gamma2, tokens, inv2);
    metrics.fw_witness += elapsed(start);
    start = Clock::now();
    prove_rms_forward(r1, gamma2, inv2, n2, tokens, u16_range,
                      metrics, "rms2");
    { const double t = elapsed(start); metrics.fw_proof += t;
      metrics.nonlinear_proof_verify += t; }
    FrTensor up = matmul_rescaled(n2, wup, tokens, D, FF, rs, metrics, true, "up-proj");
    FrTensor gate = matmul_rescaled(n2, wgate, tokens, D, FF, rs, metrics, true, "gate-proj");
    FrTensor act = lookup_map(silu_lookup, gate, metrics.fw_witness,
                              metrics.fw_proof, "silu");
    FrTensor hidden = hadamard_rescaled(act, up, rs, metrics.fw_witness,
                                        metrics.fw_proof,
                                        metrics.nonlinear_stats,
                                        "silu-hadamard");
    FrTensor mlp = matmul_rescaled(hidden, wdown, tokens, FF, D, rs,
                                   metrics, true, "down-proj");
    start = Clock::now();
    FrTensor y = r1 + mlp;
    metrics.fw_witness += elapsed(start);
    start = Clock::now();
    prove_add(y, r1, mlp, "residual2");
    metrics.fw_proof += elapsed(start);
    if (std::getenv("VERILORA_FULL_TAMPER")) {
        tamper_kernel<<<1, 1>>>(y.gpu_data);
        cudaDeviceSynchronize();
        prove_add(y, r1, mlp, "tampered-output");
    }
    sample_gpu(metrics);
    capture_immediate_verify(verify_cursor, metrics.fw_verify,
                             metrics.fw_verify_checks);

    // Backward through MLP and second RMSNorm.
    FrTensor wdown_t = wdown.transpose(FF, D);
    FrTensor ghidden = matmul_rescaled(upstream, wdown_t, tokens, D, FF,
                                       rs, metrics, false, "d-hidden");
    FrTensor gact = hadamard_rescaled(ghidden, up, rs, metrics.bw_witness,
                                      metrics.bw_proof,
                                      metrics.nonlinear_stats, "d-act");
    FrTensor gup = hadamard_rescaled(ghidden, act, rs, metrics.bw_witness,
                                     metrics.bw_proof,
                                     metrics.nonlinear_stats, "d-up");
    FrTensor silu_deriv = lookup_map(silu_grad_lookup, gate,
                                     metrics.bw_witness, metrics.bw_proof,
                                     "silu-derivative");
    FrTensor ggate = hadamard_rescaled(gact, silu_deriv, rs,
                                       metrics.bw_witness, metrics.bw_proof,
                                       metrics.nonlinear_stats, "d-gate");
    FrTensor wup_t = wup.transpose(D, FF);
    FrTensor wgate_t = wgate.transpose(D, FF);
    FrTensor gn2_up = matmul_rescaled(gup, wup_t, tokens, FF, D, rs,
                                      metrics, false, "d-up-input");
    FrTensor gn2_gate = matmul_rescaled(ggate, wgate_t, tokens, FF, D, rs,
                                        metrics, false, "d-gate-input");
    start = Clock::now();
    FrTensor gn2 = gn2_up + gn2_gate;
    metrics.bw_witness += elapsed(start);
    start = Clock::now();
    prove_add(gn2, gn2_up, gn2_gate, "d-mlp-input-add");
    metrics.bw_proof += elapsed(start);
    start = Clock::now();
    FrTensor gr1_norm = rms_backward(r1, gamma2, gn2, inv2, tokens);
    FrTensor gr1 = upstream + gr1_norm;
    metrics.bw_witness += elapsed(start);
    start = Clock::now();
    prove_rms_backward(r1, gamma2, gn2, inv2, gr1_norm, tokens, metrics,
                       "rms2-backward");
    prove_add(gr1, upstream, gr1_norm, "residual2-backward");
    { const double t = elapsed(start); metrics.bw_proof += t;
      metrics.nonlinear_proof_verify += t; }

    // Backward through output projection and complete attention.
    FrTensor wo_t = wo.transpose(D, D);
    FrTensor gcontext = matmul_rescaled(gr1, wo_t, tokens, D, D, rs,
                                        metrics, false, "d-context");
    FrTensor gqr(tokens * D), gkr(tokens * D), gv(tokens * D);
    cudaMemset(gqr.gpu_data, 0, sizeof(Fr_t) * gqr.size);
    cudaMemset(gkr.gpu_data, 0, sizeof(Fr_t) * gkr.size);
    cudaMemset(gv.gpu_data, 0, sizeof(Fr_t) * gv.size);
    for (uint b = 0; b < batch; ++b) {
        for (uint h = 0; h < HEADS; ++h) {
            FrTensor qh = extract_sample_head(qr, b, h, seq);
            FrTensor kh = extract_sample_head(kr, b, h, seq);
            FrTensor vh = extract_sample_head(v, b, h, seq);
            FrTensor gch = extract_sample_head(gcontext, b, h, seq);
            FrTensor ph(seq * seq);
            cudaMemcpy(ph.gpu_data,
                       p_all.gpu_data + (b * HEADS + h) * seq * seq,
                       sizeof(Fr_t) * seq * seq, cudaMemcpyDeviceToDevice);
            FrTensor pt = ph.transpose(seq, seq);
            FrTensor gvh = matmul_rescaled(pt, gch, seq, seq, HD, rs,
                                           metrics, false, "d-V-head");
            scatter_sample_head(gvh, gv, b, h, seq);
            FrTensor vht = vh.transpose(seq, HD);
            FrTensor gp = matmul_rescaled(gch, vht, seq, HD, seq, rs,
                                          metrics, false, "d-P");
            start = Clock::now();
            FrTensor gs = softmax_backward(ph, gp, seq);
            if (nonlinear_tamper_is("softmax-backward"))
                tamper_first_host(gs);
            metrics.bw_witness += elapsed(start);
            start = Clock::now();
            prove_softmax_backward(ph, gp, gs, seq, metrics);
            { const double t = elapsed(start); metrics.bw_proof += t;
              metrics.nonlinear_proof_verify += t; }
            FrTensor gs_scaled_raw(gs.size);
            score_scale_kernel<<<(gs.size + 255) / 256, 256>>>(
                gs.gpu_data, gs_scaled_raw.gpu_data, gs.size, inv_sqrt_hd);
            FrTensor gs_pre = rescale(rs, gs_scaled_raw,
                                      metrics.bw_witness,
                                      metrics.bw_proof);
            start = Clock::now();
            prove_scalar_mul(gs_scaled_raw, gs, inv_sqrt_hd,
                             "attention-scale-backward");
            metrics.bw_proof += elapsed(start);
            FrTensor gqh = matmul_rescaled(gs_pre, kh, seq, seq, HD, rs,
                                           metrics, false, "d-Q-head");
            FrTensor gst = gs_pre.transpose(seq, seq);
            FrTensor gkh = matmul_rescaled(gst, qh, seq, seq, HD, rs,
                                           metrics, false, "d-K-head");
            scatter_sample_head(gqh, gqr, b, h, seq);
            scatter_sample_head(gkh, gkr, b, h, seq);
        }
    }
    start = Clock::now();
    G1TensorJacobian com_g = gen_activation.commit_rows(
        gv, batch, seq * D);
    if (commitment_tamper_is("activation-g")) tamper_commitment(com_g);
    absorb_commitment("V-gradient", com_g);
    metrics.commitment += elapsed(start);
    start = Clock::now();
    FrTensor gq = rope(gqr, tokens, true);
    FrTensor gk = rope(gkr, tokens, true);
    metrics.bw_witness += elapsed(start);
    start = Clock::now();
    prove_rope(gqr, gq, tokens, true, u16_range, metrics,
               "RoPE-Q-backward");
    prove_rope(gkr, gk, tokens, true, u16_range, metrics,
               "RoPE-K-backward");
    { const double t = elapsed(start); metrics.bw_proof += t;
      metrics.nonlinear_proof_verify += t; }

    // V-LoRA gradients and all projection contributions to the layer input.
    FrTensor gvt = gv.transpose(tokens, D);
    std::unique_ptr<G1TensorJacobian> com_db;
    FrTensor db = matmul_rescaled(gvt, l, D, tokens, RANK, rs,
        metrics, false, "dB", [&](const FrTensor& output) {
            const auto commitment_start = Clock::now();
            com_db.reset(new G1TensorJacobian(gen_grad.commit_rows(
                output, 1, RANK * D)));
            if (commitment_tamper_is("gradient-b"))
                tamper_commitment(*com_db);
            absorb_commitment("dB", *com_db);
            metrics.commitment += elapsed(commitment_start);
        });
    std::unique_ptr<G1TensorJacobian> com_h;
    FrTensor dl = matmul_rescaled(gv, wb, tokens, D, RANK, rs,
        metrics, false, "dL", [&](const FrTensor& output) {
            const auto commitment_start = Clock::now();
            com_h.reset(new G1TensorJacobian(gen_low_rank.commit_rows(
                output, batch, seq * RANK)));
            if (commitment_tamper_is("low-rank-h"))
                tamper_commitment(*com_h);
            absorb_commitment("low-rank-gradient", *com_h);
            metrics.commitment += elapsed(commitment_start);
        });
    FrTensor dlt = dl.transpose(tokens, RANK);
    std::unique_ptr<G1TensorJacobian> com_da;
    FrTensor da = matmul_rescaled(dlt, n1, RANK, tokens, D, rs,
        metrics, false, "dA", [&](const FrTensor& output) {
            const auto commitment_start = Clock::now();
            com_da.reset(new G1TensorJacobian(gen_grad.commit_rows(
                output, 1, RANK * D)));
            if (commitment_tamper_is("gradient-a"))
                tamper_commitment(*com_da);
            absorb_commitment("dA", *com_da);
            metrics.commitment += elapsed(commitment_start);
        });
    FrTensor wq_t = wq.transpose(D, D);
    FrTensor wk_t = wk.transpose(D, D);
    FrTensor wv_t = wv.transpose(D, D);
    FrTensor gn1_q = matmul_rescaled(gq, wq_t, tokens, D, D, rs,
                                     metrics, false, "dX-Q");
    FrTensor gn1_k = matmul_rescaled(gk, wk_t, tokens, D, D, rs,
                                     metrics, false, "dX-K");
    FrTensor gn1_v = matmul_rescaled(gv, wv_t, tokens, D, D, rs,
                                     metrics, false, "dX-Vbase");
    FrTensor gn1_lora = matmul_rescaled(dl, wa, tokens, RANK, D, rs,
                                        metrics, false, "dX-LoRA");
    start = Clock::now();
    FrTensor gn1_qk = gn1_q + gn1_k;
    FrTensor gn1_vl = gn1_v + gn1_lora;
    FrTensor gn1 = gn1_qk + gn1_vl;
    metrics.bw_witness += elapsed(start);
    start = Clock::now();
    prove_add(gn1_qk, gn1_q, gn1_k, "dX-QK-add");
    prove_add(gn1_vl, gn1_v, gn1_lora, "dX-VL-add");
    prove_add(gn1, gn1_qk, gn1_vl, "dX-attn-add");
    metrics.bw_proof += elapsed(start);
    start = Clock::now();
    FrTensor gx_norm = rms_backward(x, gamma1, gn1, inv1, tokens);
    FrTensor gx = gr1 + gx_norm;
    metrics.bw_witness += elapsed(start);
    start = Clock::now();
    prove_rms_backward(x, gamma1, gn1, inv1, gx_norm, tokens, metrics,
                       "rms1-backward");
    prove_add(gx, gr1, gx_norm, "residual1-backward");
    { const double t = elapsed(start); metrics.bw_proof += t;
      metrics.nonlinear_proof_verify += t; }
    sample_gpu(metrics);
    capture_immediate_verify(verify_cursor, metrics.bw_verify,
                             metrics.bw_verify_checks);

    // Standard LoRA SGD update: the proved batch gradients feed the update
    // directly.
    const auto update_start = Clock::now();
    FrTensor lr_a_raw = da * Fr_t{LR_Q, 0, 0, 0, 0, 0, 0, 0};
    start = Clock::now();
    G1TensorJacobian com_lr_a_raw = gen_grad.commit_rows(
        lr_a_raw, 1, RANK * D);
    absorb_commitment("lr-A-raw", com_lr_a_raw);
    metrics.commitment += elapsed(start);
    start = Clock::now();
    prove_scalar_mul(lr_a_raw, da, LR_Q, "A-learning-rate");
    metrics.update_proof += elapsed(start);
    FrTensor step_a = rs(lr_a_raw);
    FrTensor rem_a(*rs.rem_tensor_ptr);
    start = Clock::now();
    G1TensorJacobian com_step_a = gen_grad.commit_rows(
        step_a, 1, RANK * D);
    G1TensorJacobian com_rem_a = gen_grad.commit_rows(
        rem_a, 1, RANK * D);
    if (commitment_tamper_is("step-a")) tamper_commitment(com_step_a);
    absorb_commitment("step-A", com_step_a);
    absorb_commitment("remainder-A", com_rem_a);
    metrics.commitment += elapsed(start);
    start = Clock::now();
    rs.prove(lr_a_raw, step_a);
    metrics.update_proof += elapsed(start);

    FrTensor lr_b_raw = db * Fr_t{LR_Q, 0, 0, 0, 0, 0, 0, 0};
    start = Clock::now();
    G1TensorJacobian com_lr_b_raw = gen_grad.commit_rows(
        lr_b_raw, 1, RANK * D);
    absorb_commitment("lr-B-raw", com_lr_b_raw);
    metrics.commitment += elapsed(start);
    start = Clock::now();
    prove_scalar_mul(lr_b_raw, db, LR_Q, "B-learning-rate");
    metrics.update_proof += elapsed(start);
    FrTensor step_b = rs(lr_b_raw);
    FrTensor rem_b(*rs.rem_tensor_ptr);
    start = Clock::now();
    G1TensorJacobian com_step_b = gen_grad.commit_rows(
        step_b, 1, RANK * D);
    G1TensorJacobian com_rem_b = gen_grad.commit_rows(
        rem_b, 1, RANK * D);
    if (commitment_tamper_is("step-b")) tamper_commitment(com_step_b);
    absorb_commitment("step-B", com_step_b);
    absorb_commitment("remainder-B", com_rem_b);
    metrics.commitment += elapsed(start);
    start = Clock::now();
    rs.prove(lr_b_raw, step_b);
    metrics.update_proof += elapsed(start);

    FrTensor wa_next = wa - step_a;
    FrTensor wb_next = wb - step_b;
    if (std::getenv("VERILORA_UPDATE_TAMPER")) tamper_first_host(wa_next);
    start = Clock::now();
    G1TensorJacobian com_a_next = gen_grad.commit_rows(
        wa_next, 1, RANK * D);
    G1TensorJacobian com_b_next = gen_grad.commit_rows(
        wb_next, 1, RANK * D);
    if (commitment_tamper_is("weight-a-next"))
        tamper_commitment(com_a_next);
    if (commitment_tamper_is("weight-b-next"))
        tamper_commitment(com_b_next);
    absorb_commitment("A-next", com_a_next);
    absorb_commitment("B-next", com_b_next);
    metrics.commitment += elapsed(start);
    proof_transcript_absorb("relation", "sgd-update");
    proof_transcript_absorb_uint("update.width", wa.size);
    proof_transcript_absorb_uint("update.learning-rate-q16", LR_Q);
    proof_transcript_absorb_uint("update.rescale-factor", Q);
    const auto ua = random_vec(ceilLog2(wa.size));
    const auto ub = random_vec(ceilLog2(wb.size));
    start = Clock::now();
    const Fr_t next_a_claim = wa_next(ua);
    const Fr_t old_a_claim = wa(ua);
    const Fr_t step_a_claim = step_a(ua);
    const Fr_t raw_a_claim = lr_a_raw(ua);
    const Fr_t gradient_a_claim = da(ua);
    const Fr_t remainder_a_claim = rem_a(ua);
    const Fr_t next_b_claim = wb_next(ub);
    const Fr_t old_b_claim = wb(ub);
    const Fr_t step_b_claim = step_b(ub);
    const Fr_t raw_b_claim = lr_b_raw(ub);
    const Fr_t gradient_b_claim = db(ub);
    const Fr_t remainder_b_claim = rem_b(ub);
    proof_transcript_absorb_fr("update.A-next-claim", next_a_claim);
    proof_transcript_absorb_fr("update.A-old-claim", old_a_claim);
    proof_transcript_absorb_fr("update.A-step-claim", step_a_claim);
    proof_transcript_absorb_fr("update.A-raw-claim", raw_a_claim);
    proof_transcript_absorb_fr("update.A-gradient-claim", gradient_a_claim);
    proof_transcript_absorb_fr("update.A-remainder-claim", remainder_a_claim);
    proof_transcript_absorb_fr("update.B-next-claim", next_b_claim);
    proof_transcript_absorb_fr("update.B-old-claim", old_b_claim);
    proof_transcript_absorb_fr("update.B-step-claim", step_b_claim);
    proof_transcript_absorb_fr("update.B-raw-claim", raw_b_claim);
    proof_transcript_absorb_fr("update.B-gradient-claim", gradient_b_claim);
    proof_transcript_absorb_fr("update.B-remainder-claim", remainder_b_claim);
    ImmediateVerifyTimer update_timer;
    require_equal(next_a_claim, old_a_claim - step_a_claim, "A-update");
    require_equal(next_b_claim, old_b_claim - step_b_claim, "B-update");
    const Fr_t lr_field{LR_Q, 0, 0, 0, 0, 0, 0, 0};
    require_equal(raw_a_claim, lr_field * gradient_a_claim,
                  "A-learning-rate");
    require_equal(raw_b_claim, lr_field * gradient_b_claim,
                  "B-learning-rate");
    const Fr_t scale_field{Q, 0, 0, 0, 0, 0, 0, 0};
    require_equal(raw_a_claim, scale_field * step_a_claim +
                  remainder_a_claim, "A-rescale");
    require_equal(raw_b_claim, scale_field * step_b_claim +
                  remainder_b_claim, "B-rescale");
    update_timer.stop(6);
    metrics.update_proof += elapsed(start);
    metrics.update = elapsed(update_start);
    capture_immediate_verify(verify_cursor, metrics.update_verify,
                             metrics.update_verify_checks);

    start = Clock::now();
    prove_commitment_opening(gen_grad, wa, com_a, 1, RANK * D,
                             "A-opening");
    prove_commitment_opening(gen_grad, wb, com_b, 1, RANK * D,
                             "B-opening");
    prove_commitment_opening(gen_grad, da, *com_da, 1, RANK * D,
                             "dA-opening");
    prove_commitment_opening(gen_grad, db, *com_db, 1, RANK * D,
                             "dB-opening");
    prove_commitment_opening(gen_grad, step_a, com_step_a, 1, RANK * D,
                             "step-A-opening");
    prove_commitment_opening(gen_grad, step_b, com_step_b, 1, RANK * D,
                             "step-B-opening");
    prove_commitment_opening(gen_grad, wa_next, com_a_next, 1, RANK * D,
                             "A-next-opening");
    prove_commitment_opening(gen_grad, wb_next, com_b_next, 1, RANK * D,
                             "B-next-opening");
    prove_commitment_opening(gen_activation, n1, com_x, batch, seq * D,
                             "normalized-input-opening");
    prove_commitment_opening(gen_activation, gv, com_g, batch, seq * D,
                             "V-gradient-opening");
    prove_commitment_opening(gen_low_rank, l, *com_z, batch, seq * RANK,
                             "low-rank-activation-opening");
    prove_commitment_opening(gen_low_rank, dl, *com_h, batch, seq * RANK,
                             "low-rank-gradient-opening");
    proof_transcript_absorb("relation", "sgd-update-openings");
    prove_update_claim_opening(gen_grad, wa_next, com_a_next, ua,
                               next_a_claim, "A-next");
    prove_update_claim_opening(gen_grad, wa, com_a, ua,
                               old_a_claim, "A-old");
    prove_update_claim_opening(gen_grad, step_a, com_step_a, ua,
                               step_a_claim, "A-step");
    prove_update_claim_opening(gen_grad, lr_a_raw, com_lr_a_raw, ua,
                               raw_a_claim, "A-raw");
    prove_update_claim_opening(gen_grad, da, *com_da, ua,
                               gradient_a_claim, "A-gradient");
    prove_update_claim_opening(gen_grad, rem_a, com_rem_a, ua,
                               remainder_a_claim, "A-remainder");
    prove_update_claim_opening(gen_grad, wb_next, com_b_next, ub,
                               next_b_claim, "B-next");
    prove_update_claim_opening(gen_grad, wb, com_b, ub,
                               old_b_claim, "B-old");
    prove_update_claim_opening(gen_grad, step_b, com_step_b, ub,
                               step_b_claim, "B-step");
    prove_update_claim_opening(gen_grad, lr_b_raw, com_lr_b_raw, ub,
                               raw_b_claim, "B-raw");
    prove_update_claim_opening(gen_grad, db, *com_db, ub,
                               gradient_b_claim, "B-gradient");
    prove_update_claim_opening(gen_grad, rem_b, com_rem_b, ub,
                               remainder_b_claim, "B-remainder");
    metrics.opening = elapsed(start);
    capture_immediate_verify(verify_cursor, metrics.opening_verify,
                             metrics.opening_verify_checks);

    transcript.absorb_uint("summary.matmul-relations",
                           metrics.matmul_relations);
    transcript.absorb_uint("summary.sumcheck-polynomials",
                           metrics.sumcheck_polynomials);
    transcript.absorb_uint("summary.verify-checks",
                           immediate_verify_stats().checks);
    const std::string transcript_digest = transcript.digest_hex();
    transcript.finish_trace();
    const double total = elapsed(total_start);
    std::cout << std::fixed << std::setprecision(6)
              << "VERILORA_ZK_TRAINING_ACCEPT"
              << " batch=" << batch << " seq=" << seq
              << " d=" << D << " ff=" << FF << " heads=" << HEADS
              << " rank=" << RANK
              << " setup_s=" << metrics.setup
              << " forward_witness_s=" << metrics.fw_witness
              << " forward_proof_s=" << metrics.fw_proof
              << " forward_verify_s=" << metrics.fw_verify
              << " backward_witness_s=" << metrics.bw_witness
              << " backward_proof_s=" << metrics.bw_proof
              << " backward_verify_s=" << metrics.bw_verify
              << " update_s=" << metrics.update
              << " update_proof_s=" << metrics.update_proof
              << " update_verify_s=" << metrics.update_verify
              << " commitment_s=" << metrics.commitment
              << " opening_s=" << metrics.opening
              << " opening_verify_s=" << metrics.opening_verify
              << " total_s=" << total
              << " matmul_relations=" << metrics.matmul_relations
              << " sumcheck_polynomials=" << metrics.sumcheck_polynomials
              << " nonlinear_hadamard_rounds="
              << metrics.nonlinear_stats.hadamard_rounds
              << " nonlinear_lookup_polynomials="
              << metrics.nonlinear_stats.lookup_polynomials
              << " nonlinear_linear_claims="
              << metrics.nonlinear_stats.linear_claims
              << " immediate_verify_checks="
              << immediate_verify_stats().checks
              << " model_source="
              << (real_weights ? "q16-llama2-7b-layer0"
                               : "synthetic-llama7b-shape")
              << " model_revision="
              << (model_revision && *model_revision
                      ? model_revision : "unspecified")
              << " model_digest="
              << (model_digest && *model_digest
                      ? model_digest : "unspecified")
              << " optimizer=sgd"
              << " learning_rate_q16=" << LR_Q
              << " commitment_openings_verified=24"
              << " challenge_source=sha256-fiat-shamir"
              << " verification_mode=immediate-verify"
              << " independent_verifier=false"
              << " proof_serialized=false"
              << " transcript_trace_serialized="
              << (trace_path.empty() ? "false" : "true")
              << " transcript_digest=" << transcript_digest
              << " peak_gpu_mib=" << (metrics.peak_gpu / 1048576.0)
              << std::endl;
    proof_transcript_deactivate();
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    try {
        if (argc != 3 &&
            !(argc == 5 && std::string(argv[3]) == "--trace"))
            throw std::runtime_error(
                "usage: verilora-zk-training BATCH SEQ [--trace PATH]");
        return run(static_cast<uint>(std::stoul(argv[1])),
                   static_cast<uint>(std::stoul(argv[2])),
                   argc == 5 ? std::string(argv[4]) : std::string());
    } catch (const std::exception& error) {
        std::cerr << "VERILORA_ZK_TRAINING_REJECT " << error.what()
                  << std::endl;
        return 2;
    }
}
