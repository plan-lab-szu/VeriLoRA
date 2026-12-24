#include "unit-prover-registry.cuh"

#include "safe-generators.cuh"
#include "unit-ipa-gpu.cuh"

#include <algorithm>
#include <stdexcept>
#include <utility>

namespace verilora_gpu {
namespace {

using verilora_unit::UnitByteWriter;
using verilora_unit::UnitLayoutKind;
using verilora_unit::UnitProofError;
using verilora_unit::UnitRecordFrameHeader;
using verilora_unit::UnitScheduledRecord;
using verilora_unit::UnitStatement;
using verilora_unit::UnitTensorDecl;
using verilora_unit::UnitTensorMeta;
using verilora_unit::UnitTensorView;
using verilora_unit::UnitTranscript;

void check_reg_cuda(cudaError_t status, const char* context) {
    if (status != cudaSuccess) {
        throw std::runtime_error(std::string("unit_prover_registry: ") + context +
                                 ": " + cudaGetErrorString(status));
    }
}

uint reg_grid(std::uint64_t n) {
    return static_cast<uint>((n + 255ULL) / 256ULL);
}

struct CudaDevPtrGuard {
    void* ptr = nullptr;
    ~CudaDevPtrGuard() noexcept {
        if (ptr) cudaFree(ptr);
    }
};

__global__ void unit_pad_2d_zero_kernel(const Fr_t* src,
                                        Fr_t* dst,
                                        uint logical_rows,
                                        uint logical_cols,
                                        uint phys_rows,
                                        uint phys_cols) {
    const std::size_t gid =
        static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::size_t total =
        static_cast<std::size_t>(phys_rows) * static_cast<std::size_t>(phys_cols);
    if (gid >= total) return;
    const uint r = static_cast<uint>(gid / phys_cols);
    const uint c = static_cast<uint>(gid % phys_cols);
    if (r < logical_rows && c < logical_cols) {
        dst[gid] = src[static_cast<std::size_t>(r) * logical_cols + c];
    } else {
        dst[gid] = Fr_t{0, 0, 0, 0, 0, 0, 0, 0};
    }
}

__global__ void unit_check_2d_zero_pad_kernel(const Fr_t* phys,
                                              uint logical_rows,
                                              uint logical_cols,
                                              uint phys_rows,
                                              uint phys_cols,
                                              int* bad_flag) {
    const std::size_t gid =
        static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::size_t total =
        static_cast<std::size_t>(phys_rows) * static_cast<std::size_t>(phys_cols);
    if (gid >= total) return;
    const uint r = static_cast<uint>(gid / phys_cols);
    const uint c = static_cast<uint>(gid % phys_cols);
    if (r >= logical_rows || c >= logical_cols) {
        const Fr_t v = phys[gid];
        for (int i = 0; i < 8; ++i) {
            if (v.val[i] != 0U) {
                atomicExch(bad_flag, 1);
                return;
            }
        }
    }
}

}  // namespace

namespace {

FrTensor upload_i32_public_table(const std::vector<std::int32_t>& host) {
    return FrTensor(static_cast<uint>(host.size()), host.data());
}

G1TensorJacobian derive_affine_col_generators_gpu(uint max_cols) {
    G1TensorJacobian dev = derive_safe_generators_gpu(
        verilora_unit::kGeneratorSuiteSha256TaiCofactorV1,
        "hyrax-col",
        0ULL,
        max_cols);
    if (max_cols == 0U) return dev;
    std::vector<G1Jacobian_t> host_jac(max_cols);
    check_reg_cuda(
        cudaMemcpy(host_jac.data(), dev.gpu_data,
                   static_cast<std::size_t>(max_cols) * sizeof(G1Jacobian_t),
                   cudaMemcpyDeviceToHost),
        "UnitProverContext G_col readback");
    std::vector<verilora_unit::UnitMontJacobian> packed(max_cols);
    for (uint i = 0; i < max_cols; ++i) {
        for (std::size_t limb = 0; limb < 12; ++limb) {
            packed[i].x[limb] = host_jac[i].x.val[limb];
            packed[i].y[limb] = host_jac[i].y.val[limb];
            packed[i].z[limb] = host_jac[i].z.val[limb];
        }
    }
    const std::vector<verilora_unit::UnitG1Affine> aff =
        verilora_unit::g1_batch_from_mont_jacobian_checked(packed);
    for (uint i = 0; i < max_cols; ++i) {
        host_jac[i] = unit_affine_to_g1_jacobian(aff[i]);
    }
    check_reg_cuda(
        cudaMemcpy(dev.gpu_data, host_jac.data(),
                   static_cast<std::size_t>(max_cols) * sizeof(G1Jacobian_t),
                   cudaMemcpyHostToDevice),
        "UnitProverContext G_col affine upload");
    return dev;
}

}  // namespace

UnitProverContext::UnitProverContext(uint max_cols)
    : G_col(derive_affine_col_generators_gpu(max_cols)),
      G_col_mask_cpu(verilora_unit::derive_safe_generators(
          verilora_unit::kGeneratorSuiteSha256TaiCofactorV1,
          "hyrax-col",
          std::min<uint>(max_cols, 128U))),
      U_ipa(verilora_unit::derive_safe_generator(
          verilora_unit::kGeneratorSuiteSha256TaiCofactorV1,
          "hyrax-ipa-u",
          0ULL)),
      H_blind(verilora_unit::derive_safe_generator(
          verilora_unit::kGeneratorSuiteSha256TaiCofactorV1,
          "hyrax-blind",
          0ULL)),
      pub_exp_vals(upload_i32_public_table(
          verilora_unit::UnitPublicTables::get().exp_table)),
      pub_silu_vals(upload_i32_public_table(
          verilora_unit::UnitPublicTables::get().silu_table)),
      pub_silu_grad_vals(upload_i32_public_table(
          verilora_unit::UnitPublicTables::get().silu_grad_table)),
      pub_rope_cos(upload_i32_public_table(
          verilora_unit::UnitPublicTables::get().rope_cos_64x64)),
      pub_rope_sin(upload_i32_public_table(
          verilora_unit::UnitPublicTables::get().rope_sin_64x64)),
      pub_exp_lo_4096(upload_i32_public_table(
          verilora_unit::UnitPublicTables::get().exp_lo_4096)),
      pub_exp_hi_4096(upload_i32_public_table(
          verilora_unit::UnitPublicTables::get().exp_hi_4096)),
      pub_exp_hi_16384(upload_i32_public_table(
          verilora_unit::UnitPublicTables::get().exp_hi_16384)),
      pub_silu_mid_128(upload_i32_public_table(
          verilora_unit::UnitPublicTables::get().silu_mid_128)),
      pub_silu_grad_mid_128(upload_i32_public_table(
          verilora_unit::UnitPublicTables::get().silu_grad_mid_128)),
      pub_silu_hess_mid_128(upload_i32_public_table(
          verilora_unit::UnitPublicTables::get().silu_hess_mid_128)),
      pub_log_exp_16(upload_i32_public_table(
          verilora_unit::UnitPublicTables::get().log_exp_16)),
      pub_log_mant_mid_32768(upload_i32_public_table(
          verilora_unit::UnitPublicTables::get().log_mant_mid_32768)),
      pub_pow2_16(upload_i32_public_table(
          verilora_unit::UnitPublicTables::get().pow2_16)) {}

const FrTensor& UnitProverContext::pub_table_gpu(std::uint16_t table_id) const {
    switch (table_id) {
        case verilora_unit::kTableExp: return pub_exp_vals;
        case verilora_unit::kTableSilu: return pub_silu_vals;
        case verilora_unit::kTableSiluGrad: return pub_silu_grad_vals;
        case verilora_unit::kTableExpLo4096: return pub_exp_lo_4096;
        case verilora_unit::kTableExpHi4096: return pub_exp_hi_4096;
        case verilora_unit::kTableExpHi16384: return pub_exp_hi_16384;
        case verilora_unit::kTableSiluMid128: return pub_silu_mid_128;
        case verilora_unit::kTableSiluGradMid128: return pub_silu_grad_mid_128;
        case verilora_unit::kTableSiluHessMid128: return pub_silu_hess_mid_128;
        case verilora_unit::kTableLogExp16: return pub_log_exp_16;
        case verilora_unit::kTableLogMantMid32768: return pub_log_mant_mid_32768;
        case verilora_unit::kTablePow2_16: return pub_pow2_16;
        default:
            throw verilora_unit::UnitProofError(
                "ERR_LOOKUP_TABLE_EVAL",
                "unknown table_id in UnitProverContext::pub_table_gpu: " +
                    std::to_string(table_id));
    }
}

std::unique_ptr<FrTensor> unit_clone_fr_tensor_checked(const FrTensor& src) {
    std::unique_ptr<FrTensor> copy(new FrTensor(src.size));
    if (src.size > 0U) {
        if (!src.gpu_data || !copy->gpu_data) {
            throw std::runtime_error("unit_clone_fr_tensor_checked: null device pointer");
        }
        check_reg_cuda(
            cudaMemcpy(copy->gpu_data, src.gpu_data,
                       static_cast<std::size_t>(src.size) * sizeof(Fr_t),
                       cudaMemcpyDeviceToDevice),
            "clone_fr_tensor cudaMemcpy");
    }
    return copy;
}

FrTensor unit_pad_2d_zero_gpu(const FrTensor& logical,
                              uint logical_rows,
                              uint logical_cols,
                              uint phys_rows,
                              uint phys_cols) {
    if (logical_rows == 0U || logical_cols == 0U ||
        logical_rows > phys_rows || logical_cols > phys_cols) {
        throw UnitProofError("ERR_BOUNDS", "unit_pad_2d_zero_gpu invalid dimensions");
    }
    const std::uint64_t logical_total =
        static_cast<std::uint64_t>(logical_rows) * logical_cols;
    const std::uint64_t phys_total =
        static_cast<std::uint64_t>(phys_rows) * phys_cols;
    if (phys_total > verilora_unit::kUnitMaxPhysElems ||
        logical_total != static_cast<std::uint64_t>(logical.size)) {
        throw UnitProofError("ERR_BOUNDS", "unit_pad_2d_zero_gpu size mismatch");
    }
    FrTensor out(static_cast<uint>(phys_total));
    if (!out.gpu_data || (logical.size > 0U && !logical.gpu_data)) {
        throw std::runtime_error("unit_pad_2d_zero_gpu: null device pointer");
    }
    if (logical_rows == phys_rows && logical_cols == phys_cols) {
        check_reg_cuda(
            cudaMemcpy(out.gpu_data, logical.gpu_data,
                       static_cast<std::size_t>(phys_total) * sizeof(Fr_t),
                       cudaMemcpyDeviceToDevice),
            "pad_2d_zero identity copy");
        return out;
    }
    unit_pad_2d_zero_kernel<<<reg_grid(phys_total), 256>>>(
        logical.gpu_data, out.gpu_data, logical_rows, logical_cols,
        phys_rows, phys_cols);
    check_reg_cuda(cudaGetLastError(), "pad_2d_zero launch");
    check_reg_cuda(cudaDeviceSynchronize(), "pad_2d_zero sync");
    return out;
}

bool unit_check_2d_zero_padded_gpu(const FrTensor& phys,
                                   uint logical_rows,
                                   uint logical_cols,
                                   uint phys_rows,
                                   uint phys_cols) {
    const std::uint64_t phys_total =
        static_cast<std::uint64_t>(phys_rows) * phys_cols;
    if (phys_total != static_cast<std::uint64_t>(phys.size) ||
        logical_rows > phys_rows || logical_cols > phys_cols) {
        return false;
    }
    if (logical_rows == phys_rows && logical_cols == phys_cols) {
        return true;
    }
    CudaDevPtrGuard guard;
    check_reg_cuda(cudaMalloc(&guard.ptr, sizeof(int)), "check_2d_zero malloc");
    int* d_bad = static_cast<int*>(guard.ptr);
    check_reg_cuda(cudaMemset(d_bad, 0, sizeof(int)), "check_2d_zero memset");
    unit_check_2d_zero_pad_kernel<<<reg_grid(phys_total), 256>>>(
        phys.gpu_data, logical_rows, logical_cols, phys_rows, phys_cols, d_bad);
    check_reg_cuda(cudaGetLastError(), "check_2d_zero launch");
    check_reg_cuda(cudaDeviceSynchronize(), "check_2d_zero sync");
    int bad = 0;
    check_reg_cuda(cudaMemcpy(&bad, d_bad, sizeof(int), cudaMemcpyDeviceToHost),
                   "check_2d_zero copy");
    return bad == 0;
}

UnitTensorRegistry::UnitTensorRegistry(const UnitProverContext& ctx,
                                       std::uint32_t batch_size,
                                       std::uint32_t layer_start)
    : ctx_(ctx),
      batch_size_(batch_size),
      layer_start_(layer_start),
      schedule_(verilora_unit::build_s1_schedule(batch_size, layer_start)),
      entries_(verilora_unit::kUnitS1BoundaryCount) {}

void UnitTensorRegistry::register_boundary_phys(
    std::uint32_t tid,
    std::unique_ptr<FrTensor> phys_tensor) {
    if (statement_finalized_) {
        throw UnitProofError("ERR_STATEMENT_SCHEMA",
                             "cannot register boundary after statement finalization");
    }
    if (tid >= verilora_unit::kUnitS1BoundaryCount) {
        throw UnitProofError("ERR_STATEMENT_SCHEMA",
                             "boundary tid out of range 0..16");
    }
    if (!phys_tensor) {
        throw UnitProofError("ERR_BOUNDS", "null boundary witness tensor");
    }
    if (entries_[tid].registered) {
        throw UnitProofError("ERR_STATEMENT_SCHEMA",
                             "duplicate boundary registration for tid=" +
                                 std::to_string(tid));
    }
    const UnitTensorMeta& meta = schedule_.tensors[tid];
    const std::uint64_t expected_elems =
        static_cast<std::uint64_t>(meta.phys_rows) *
        static_cast<std::uint64_t>(meta.phys_cols);
    if (static_cast<std::uint64_t>(phys_tensor->size) != expected_elems) {
        throw UnitProofError("ERR_BOUNDS",
                             "boundary tensor physical size mismatch for tid=" +
                                 std::to_string(tid));
    }
    if (meta.layout_kind == static_cast<std::uint8_t>(UnitLayoutKind::Padded2D) &&
        (meta.logical_rows < meta.phys_rows || meta.logical_cols < meta.phys_cols)) {
        if (!unit_check_2d_zero_padded_gpu(*phys_tensor, meta.logical_rows,
                                           meta.logical_cols, meta.phys_rows,
                                           meta.phys_cols)) {
            throw UnitProofError("ERR_STATEMENT_SCHEMA",
                                 "Premise P1 violation: non-zero padding in boundary tid=" +
                                     std::to_string(tid));
        }
    }

    UnitTensorDecl decl{};
    decl.meta = meta;
    decl.row_commitments = unit_commit_rows_gpu(
        ctx_.G_col, *phys_tensor, meta.phys_rows, meta.phys_cols);
    decl.validate(layer_start_);

    entries_[tid].decl = std::move(decl);
    entries_[tid].gpu_witness = std::move(phys_tensor);
    entries_[tid].registered = true;
}

void UnitTensorRegistry::register_boundary_logical(
    std::uint32_t tid,
    const FrTensor& logical_tensor) {
    if (tid >= verilora_unit::kUnitS1BoundaryCount) {
        throw UnitProofError("ERR_STATEMENT_SCHEMA",
                             "boundary tid out of range 0..16");
    }
    const UnitTensorMeta& meta = schedule_.tensors[tid];
    const std::uint64_t logical_elems =
        static_cast<std::uint64_t>(meta.logical_rows) *
        static_cast<std::uint64_t>(meta.logical_cols);
    if (static_cast<std::uint64_t>(logical_tensor.size) != logical_elems) {
        throw UnitProofError("ERR_BOUNDS",
                             "boundary tensor logical size mismatch for tid=" +
                                 std::to_string(tid));
    }
    std::unique_ptr<FrTensor> phys;
    if (meta.layout_kind == static_cast<std::uint8_t>(UnitLayoutKind::Padded2D) &&
        (meta.logical_rows < meta.phys_rows || meta.logical_cols < meta.phys_cols)) {
        phys.reset(new FrTensor(unit_pad_2d_zero_gpu(
            logical_tensor, meta.logical_rows, meta.logical_cols,
            meta.phys_rows, meta.phys_cols)));
    } else {
        phys = unit_clone_fr_tensor_checked(logical_tensor);
    }
    register_boundary_phys(tid, std::move(phys));
}

const UnitTranscript& UnitTensorRegistry::transcript() const {
    if (!statement_finalized_) {
        throw UnitProofError("ERR_STATEMENT_SCHEMA",
                             "session transcript unavailable before statement finalization");
    }
    return transcript_;
}

void UnitTensorRegistry::transcript_absorb(const std::string& tag,
                                           const std::uint8_t* data,
                                           std::size_t len) {
    if (!statement_finalized_) {
        throw UnitProofError("ERR_STATEMENT_SCHEMA",
                             "session transcript unavailable before statement finalization");
    }
    transcript_.absorb(tag, data, len);
}

void UnitTensorRegistry::transcript_absorb_fr(const std::string& tag,
                                              const verilora_unit::UnitFr& value) {
    if (!statement_finalized_) {
        throw UnitProofError("ERR_STATEMENT_SCHEMA",
                             "session transcript unavailable before statement finalization");
    }
    transcript_.absorb_fr(tag, value);
}

void UnitTensorRegistry::transcript_absorb_fr_vec(
    const std::string& tag,
    const std::vector<verilora_unit::UnitFr>& values) {
    if (!statement_finalized_) {
        throw UnitProofError("ERR_STATEMENT_SCHEMA",
                             "session transcript unavailable before statement finalization");
    }
    transcript_.absorb_fr_vec(tag, values);
}

void UnitTensorRegistry::transcript_absorb_g1_aff96(
    const std::string& tag,
    const verilora_unit::UnitG1Affine& pt) {
    if (!statement_finalized_) {
        throw UnitProofError("ERR_STATEMENT_SCHEMA",
                             "session transcript unavailable before statement finalization");
    }
    transcript_.absorb_g1_aff96(tag, pt);
}

void UnitTensorRegistry::transcript_absorb_g1_pair_aff96(
    const std::string& tag,
    const verilora_unit::UnitG1Affine& a,
    const verilora_unit::UnitG1Affine& b) {
    if (!statement_finalized_) {
        throw UnitProofError("ERR_STATEMENT_SCHEMA",
                             "session transcript unavailable before statement finalization");
    }
    transcript_.absorb_g1_pair_aff96(tag, a, b);
}

std::vector<verilora_unit::UnitFr> UnitTensorRegistry::transcript_challenge(
    const std::string& tag,
    std::size_t count) {
    if (!statement_finalized_) {
        throw UnitProofError("ERR_STATEMENT_SCHEMA",
                             "session transcript unavailable before statement finalization");
    }
    return transcript_.challenge(tag, count);
}

verilora_unit::UnitFr UnitTensorRegistry::transcript_challenge_one(
    const std::string& tag) {
    if (!statement_finalized_) {
        throw UnitProofError("ERR_STATEMENT_SCHEMA",
                             "session transcript unavailable before statement finalization");
    }
    return transcript_.challenge_one(tag);
}

verilora_unit::UnitIpaProof UnitTensorRegistry::prove_ipa_opening_registered(
    const std::string& prefix,
    const verilora_unit::UnitTensorView& view,
    const std::vector<verilora_unit::UnitFr>& p_col,
    const std::vector<verilora_unit::UnitFr>& p_row) {
    if (!statement_finalized_) {
        throw UnitProofError("ERR_STATEMENT_SCHEMA",
                             "session transcript unavailable before statement finalization");
    }
    view.validate_syntax();
    if (view.is_public_sentinel()) {
        throw UnitProofError("ERR_VIEW_MISMATCH",
                             "public sentinel view does not use IPA opening");
    }
    const UnitCommittedTensor& entry = require_committed(view.tensor_id);
    const FrTensor& witness = require_witness(view.tensor_id);
    const std::array<std::uint8_t, 48> v48 = view.encode48();
    UnitTranscript fs_next = transcript_;
    verilora_unit::UnitIpaProof proof = unit_ipa_prove_gpu(
        fs_next, prefix, v48.data(), v48.size(), witness,
        entry.decl.meta.phys_rows, entry.decl.meta.phys_cols,
        p_col, p_row, ctx_.G_col, ctx_.U_ipa);
    transcript_ = fs_next;
    return proof;
}

verilora_unit::UnitIpaProof UnitTensorRegistry::prove_ipa_opening_inline(
    const std::string& prefix,
    const std::uint8_t* target_bytes,
    std::size_t target_len,
    const FrTensor& phys_tensor,
    uint phys_rows,
    uint phys_cols,
    const std::vector<verilora_unit::UnitFr>& p_col,
    const std::vector<verilora_unit::UnitFr>& p_row) {
    if (!statement_finalized_) {
        throw UnitProofError("ERR_STATEMENT_SCHEMA",
                             "session transcript unavailable before statement finalization");
    }
    UnitTranscript fs_next = transcript_;
    verilora_unit::UnitIpaProof proof = unit_ipa_prove_gpu(
        fs_next, prefix, target_bytes, target_len, phys_tensor,
        phys_rows, phys_cols, p_col, p_row, ctx_.G_col, ctx_.U_ipa);
    transcript_ = fs_next;
    return proof;
}

std::vector<std::uint8_t> UnitTensorRegistry::finalize_statement(
    std::uint32_t scope_flags,
    const std::array<std::uint8_t, 32>& model_digest,
    const std::string& model_revision,
    std::array<std::uint8_t, 32>& statement_sha256_out) {
    if (statement_finalized_) {
        throw UnitProofError("ERR_STATEMENT_SCHEMA", "statement already finalized");
    }
    UnitStatement st{};
    st.scope_flags = scope_flags;
    st.layer_start = layer_start_;
    st.batch_size = batch_size_;
    st.model_digest = model_digest;
    st.model_revision = model_revision;
    st.boundaries.reserve(verilora_unit::kUnitS1BoundaryCount);
    for (std::uint32_t tid = 0; tid < verilora_unit::kUnitS1BoundaryCount; ++tid) {
        if (!entries_[tid].registered) {
            throw UnitProofError("ERR_UNKNOWN_TENSOR_ID",
                                 "missing boundary commitment for tid=" +
                                     std::to_string(tid));
        }
        st.boundaries.push_back(entries_[tid].decl);
    }
    std::vector<std::uint8_t> bytes = st.serialize();
    const std::array<std::uint8_t, 32> staged_hash =
        verilora_unit::unit_sha256_bytes(bytes.data(), bytes.size());

    // Stage transcript absorption on a fresh session transcript for strong atomicity.
    UnitTranscript fs_next;
    fs_next.absorb("statement.sha256", staged_hash.data(), staged_hash.size());

    // Commit phase (noexcept).
    transcript_ = fs_next;
    statement_sha256_out = staged_hash;
    statement_finalized_ = true;
    return bytes;
}

std::uint32_t UnitTensorRegistry::commit_intermediate_phys(
    std::uint32_t seq_idx,
    const UnitTensorMeta& expected_meta,
    std::unique_ptr<FrTensor> phys_tensor,
    std::vector<std::uint8_t>& record_stream_out,
    bool verify_zero_padding) {
    if (!statement_finalized_) {
        throw UnitProofError("ERR_STATEMENT_SCHEMA",
                             "must finalize statement before committing intermediates");
    }
    if (!phys_tensor) {
        throw UnitProofError("ERR_BOUNDS", "null intermediate witness tensor");
    }
    if (seq_idx != next_seq_ || seq_idx >= schedule_.records.size()) {
        throw UnitProofError("ERR_UNEXPECTED_RECORD",
                             "commit seq_idx out of schedule sequence: got " +
                                 std::to_string(seq_idx) + " expected " +
                                 std::to_string(next_seq_));
    }
    const UnitScheduledRecord& srec = schedule_.records[seq_idx];
    if (srec.record_type != verilora_unit::kRecCommitTensor) {
        throw UnitProofError("ERR_UNEXPECTED_RECORD",
                             "schedule slot seq=" + std::to_string(seq_idx) +
                                 " does not expect REC_COMMIT_TENSOR");
    }
    const std::uint32_t tid = static_cast<std::uint32_t>(entries_.size());
    if (expected_meta != srec.commit_meta || expected_meta.tensor_id != tid) {
        throw UnitProofError("ERR_UNEXPECTED_RECORD",
                             "intermediate metadata does not match frozen schedule slot seq=" +
                                 std::to_string(seq_idx));
    }
    const std::uint64_t expected_elems =
        static_cast<std::uint64_t>(expected_meta.phys_rows) *
        static_cast<std::uint64_t>(expected_meta.phys_cols);
    if (static_cast<std::uint64_t>(phys_tensor->size) != expected_elems) {
        throw UnitProofError("ERR_BOUNDS",
                             "intermediate tensor physical size mismatch for tid=" +
                                 std::to_string(tid));
    }
    if (verify_zero_padding &&
        expected_meta.layout_kind ==
            static_cast<std::uint8_t>(UnitLayoutKind::Padded2D) &&
        (expected_meta.logical_rows < expected_meta.phys_rows ||
         expected_meta.logical_cols < expected_meta.phys_cols)) {
        if (!unit_check_2d_zero_padded_gpu(
                *phys_tensor, expected_meta.logical_rows,
                expected_meta.logical_cols, expected_meta.phys_rows,
                expected_meta.phys_cols)) {
            throw UnitProofError("ERR_SUMCHECK_TERMINAL",
                                 "non-zero padding in intermediate tensor tid=" +
                                     std::to_string(tid));
        }
    }

    UnitTensorDecl decl{};
    decl.meta = expected_meta;
    decl.row_commitments = unit_commit_rows_gpu(
        ctx_.G_col, *phys_tensor, expected_meta.phys_rows, expected_meta.phys_cols);
    decl.validate(layer_start_);

    // Stage frame bytes and transcript updates completely BEFORE mutating outputs.
    UnitByteWriter payload_w;
    decl.serialize(payload_w);

    UnitByteWriter frame_w;
    UnitRecordFrameHeader hdr{};
    hdr.record_type = verilora_unit::kRecCommitTensor;
    hdr.record_flags = 0U;
    hdr.seq_idx = seq_idx;
    hdr.payload_len = static_cast<std::uint32_t>(payload_w.buf.size());
    hdr.serialize(frame_w);
    frame_w.write_bytes(payload_w.buf.data(), payload_w.buf.size());

    UnitTranscript fs_next = transcript_;
    UnitByteWriter rec_hdr_w;
    rec_hdr_w.write_u16(verilora_unit::kRecCommitTensor);
    rec_hdr_w.write_u32(seq_idx);
    fs_next.absorb("rec.hdr", rec_hdr_w.buf.data(), rec_hdr_w.buf.size());

    UnitByteWriter meta_w;
    meta_w.write_u32(decl.meta.tensor_id);
    meta_w.write_u16(decl.meta.role_id);
    meta_w.write_u16(decl.meta.layer_idx);
    meta_w.write_u8(decl.meta.layout_kind);
    meta_w.write_u32(decl.meta.logical_rows);
    meta_w.write_u32(decl.meta.logical_cols);
    meta_w.write_u32(decl.meta.phys_rows);
    meta_w.write_u32(decl.meta.phys_cols);
    fs_next.absorb("commit.meta", meta_w.buf.data(), meta_w.buf.size());

    for (std::size_t r = 0; r < decl.row_commitments.size(); ++r) {
        fs_next.absorb_g1_aff96("commit.row." + std::to_string(r),
                                decl.row_commitments[r]);
    }

    // Reserve output capacities BEFORE committing any state change so commit is noexcept.
    record_stream_out.reserve(record_stream_out.size() + frame_w.buf.size());
    entries_.reserve(entries_.size() + 1U);

    UnitCommittedTensor entry{};
    entry.decl = std::move(decl);
    entry.gpu_witness = std::move(phys_tensor);
    entry.registered = true;

    // Commit phase (noexcept).
    record_stream_out.insert(record_stream_out.end(),
                             frame_w.buf.begin(), frame_w.buf.end());
    transcript_ = fs_next;
    entries_.push_back(std::move(entry));
    ++next_seq_;
    return tid;
}

void UnitTensorRegistry::check_record_operands_committed(
    const UnitScheduledRecord& srec) const {
    const std::vector<UnitTensorView> expected_views =
        verilora_unit::unit_scheduled_relation_operands(srec);
    for (const UnitTensorView& v : expected_views) {
        require_view_committed(v);
    }
}

const UnitScheduledRecord& UnitTensorRegistry::consume_scheduled_relation(
    std::uint32_t seq_idx,
    std::uint16_t record_type,
    const std::vector<UnitTensorView>& operand_views) {
    if (!statement_finalized_) {
        throw UnitProofError("ERR_STATEMENT_SCHEMA",
                             "statement must be finalized before relation records");
    }
    if (record_type == verilora_unit::kRecCommitTensor) {
        throw UnitProofError("ERR_UNEXPECTED_RECORD",
                             "use commit_intermediate_phys for REC_COMMIT_TENSOR");
    }
    if (seq_idx != next_seq_ || seq_idx >= schedule_.records.size()) {
        throw UnitProofError("ERR_UNEXPECTED_RECORD",
                             "relation seq_idx out of schedule sequence: got " +
                                 std::to_string(seq_idx) + " expected " +
                                 std::to_string(next_seq_));
    }
    const UnitScheduledRecord& srec = schedule_.records[seq_idx];
    if (srec.record_type != record_type) {
        throw UnitProofError("ERR_UNEXPECTED_RECORD",
                             "relation record_type mismatch at seq=" +
                                 std::to_string(seq_idx));
    }
    // Bind relation operands strictly to the frozen schedule: caller cannot pass
    // an empty, partial, or substituted operand list.
    const std::vector<UnitTensorView> expected_views =
        verilora_unit::unit_scheduled_relation_operands(srec);
    if (operand_views != expected_views) {
        throw UnitProofError("ERR_VIEW_MISMATCH",
                             "relation operand views do not match frozen schedule at seq=" +
                                 std::to_string(seq_idx));
    }
    // Enforce commitment-before-challenge for EVERY scheduled operand view.
    for (const UnitTensorView& v : expected_views) {
        require_view_committed(v);
    }
    ++next_seq_;
    return srec;
}

const UnitCommittedTensor& UnitTensorRegistry::require_committed(
    std::uint32_t tid) const {
    if (tid >= entries_.size() || !entries_[tid].registered) {
        throw UnitProofError("ERR_UNKNOWN_TENSOR_ID",
                             "reference to uncommitted tensor_id=" +
                                 std::to_string(tid));
    }
    return entries_[tid];
}

void UnitTensorRegistry::require_view_committed(const UnitTensorView& view) const {
    view.validate_syntax();
    if (view.is_public_sentinel()) return;
    (void)require_committed(view.tensor_id);
}

const FrTensor& UnitTensorRegistry::require_witness(std::uint32_t tid) const {
    const UnitCommittedTensor& entry = require_committed(tid);
    if (!entry.gpu_witness) {
        throw UnitProofError("ERR_BOUNDS",
                             "GPU witness already released for tid=" +
                                 std::to_string(tid));
    }
    return *entry.gpu_witness;
}

void UnitTensorRegistry::release_witness(std::uint32_t tid) {
    if (tid >= entries_.size() || !entries_[tid].registered) {
        throw UnitProofError("ERR_UNKNOWN_TENSOR_ID",
                             "cannot release witness for uncommitted tid=" +
                                 std::to_string(tid));
    }
    entries_[tid].gpu_witness.reset();
}

}  // namespace verilora_gpu
