#ifndef VERILORA_UNIT_ZK_PRIMITIVES_HPP
#define VERILORA_UNIT_ZK_PRIMITIVES_HPP

#include "unit-bls12-381.hpp"
#include "unit-prf.hpp"
#include "unit-transcript.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace verilora_unit {

// Pure-CPU Stage S4 (VLUNIT v1.3) zero-knowledge primitives:
//   - Pedersen scalar commitments C_v = [v]U + [gamma]H
//   - Batch 2-base PoK (BatchPoK2Base): proves knowledge of (v_i, gamma_i)
//   - Zero-value Schnorr-H proof (SchnorrH): proves D = [delta]H
//   - Pedersen product proof (PedersenMulProof): proves C_c commits to a * b
//   - Libra masking polynomial (UnitZkMaskPoly): plain & eq-weighted deg 2/3
//   - Randomized batch verifier (UnitScalarEqBatchVerifier) for G1 equations

struct UnitScalarOpening {
    UnitFr value{};
    UnitFr blinder{};
    UnitG1Affine commit{};
};

// Compute C = [v]U + [gamma]H on pure CPU.
UnitG1Affine unit_scalar_commit(const UnitFr& value,
                                const UnitFr& blinder,
                                const UnitG1Affine& U,
                                const UnitG1Affine& H);

// Compute C = [v]U + [gamma]H with deterministic PRF-derived blinder.
UnitScalarOpening unit_scalar_commit_prf(const std::string& sk,
                                         const std::string& tag,
                                         const std::string& ctx,
                                         const UnitFr& value,
                                         const UnitG1Affine& U,
                                         const UnitG1Affine& H);

// Deterministic prover nonce into Fr bound to (sk, tag, transcript_state).
UnitFr unit_zk_nonce_fr(const std::string& sk,
                        const std::string& tag,
                        const UnitTranscript& fs,
                        std::uint32_t counter = 0U);

// Linear group equation: u_coeff * U + h_coeff * H + sum_i term_scalars[i] * term_pts[i] == O.
struct UnitLinearG1Equation {
    UnitFr u_coeff{};
    UnitFr h_coeff{};
    std::vector<UnitG1Affine> pts;
    std::vector<UnitFr> scalars;
};

// Batch verifier for G1 linear equations (pure CPU, zero GPU kernels).
class UnitScalarEqBatchVerifier {
   public:
    void add_equation(UnitLinearG1Equation eq);
    std::size_t size() const noexcept { return eqs_.size(); }
    void clear() noexcept { eqs_.clear(); }

    // Verify all queued equations via a single randomized Pippenger MSM.
    void verify_all_with_seed(const std::array<std::uint8_t, 32>& seed,
                              const UnitG1Affine& U,
                              const UnitG1Affine& H) const;

    void verify_all_stage(const std::array<std::uint8_t, 32>& statement_sha256,
                          std::uint32_t stage_idx,
                          const std::array<std::uint8_t, 32>& stage_transcript_digest,
                          const UnitG1Affine& U,
                          const UnitG1Affine& H) const;

   private:
    std::vector<UnitLinearG1Equation> eqs_;
};

// Direct check of a single G1 linear equation (used when batching is disabled).
void unit_verify_linear_g1_equation(const UnitLinearG1Equation& eq,
                                    const UnitG1Affine& U,
                                    const UnitG1Affine& H,
                                    const char* err_code,
                                    const char* err_msg);

// ---- 1. Batch 2-Base Representation PoK (160 B) ----

struct UnitBatchPoK2BaseProof {
    UnitG1Affine R{};
    UnitFr z_v{};
    UnitFr z_g{};

    static constexpr std::size_t kWireBytes = 160U;
    std::array<std::uint8_t, kWireBytes> serialize() const;
    static UnitBatchPoK2BaseProof deserialize(const std::uint8_t* data, std::size_t len);
};

UnitBatchPoK2BaseProof unit_zk_prove_batch_pok2(
    UnitTranscript& fs,
    const std::string& sk,
    const std::string& prefix,
    const std::vector<UnitScalarOpening>& openings,
    const UnitG1Affine& U,
    const UnitG1Affine& H);

void unit_zk_verify_batch_pok2(
    UnitTranscript& fs,
    const std::string& prefix,
    const std::vector<UnitG1Affine>& commits,
    const UnitBatchPoK2BaseProof& proof,
    const UnitG1Affine& U,
    const UnitG1Affine& H,
    UnitScalarEqBatchVerifier* batch_opt = nullptr);

// ---- 2. Zero-Value Schnorr-H Proof (128 B) ----

struct UnitSchnorrHProof {
    UnitG1Affine R{};
    UnitFr z{};

    static constexpr std::size_t kWireBytes = 128U;
    std::array<std::uint8_t, kWireBytes> serialize() const;
    static UnitSchnorrHProof deserialize(const std::uint8_t* data, std::size_t len);
};

// Proves D = [delta]H (absorbs D, R -> derives e -> absorbs z).
UnitSchnorrHProof unit_zk_prove_schnorr_h(
    UnitTranscript& fs,
    const std::string& sk,
    const std::string& prefix,
    const UnitG1Affine& D,
    const UnitFr& delta,
    const UnitG1Affine& H);

void unit_zk_verify_schnorr_h(
    UnitTranscript& fs,
    const std::string& prefix,
    const UnitG1Affine& D,
    const UnitSchnorrHProof& proof,
    const UnitG1Affine& U,
    const UnitG1Affine& H,
    UnitScalarEqBatchVerifier* batch_opt = nullptr);

// ---- 3. Pedersen Product Proof (448 B) ----

struct UnitPedersenMulProof {
    UnitG1Affine R_a{};
    UnitG1Affine R_b{};
    UnitG1Affine R_c{};
    UnitFr z_a{};
    UnitFr z_ga{};
    UnitFr z_b{};
    UnitFr z_gb{};
    UnitFr z_d{};

    static constexpr std::size_t kWireBytes = 448U;
    std::array<std::uint8_t, kWireBytes> serialize() const;
    static UnitPedersenMulProof deserialize(const std::uint8_t* data, std::size_t len);
};

// Proves knowledge of (a, ga), (b, gb), and (c = a*b, gc) for (C_a, C_b, C_c).
UnitPedersenMulProof unit_zk_prove_pedersen_mul(
    UnitTranscript& fs,
    const std::string& sk,
    const std::string& prefix,
    const UnitScalarOpening& a,
    const UnitScalarOpening& b,
    const UnitScalarOpening& c,
    const UnitG1Affine& U,
    const UnitG1Affine& H);

void unit_zk_verify_pedersen_mul(
    UnitTranscript& fs,
    const std::string& prefix,
    const UnitG1Affine& C_a,
    const UnitG1Affine& C_b,
    const UnitG1Affine& C_c,
    const UnitPedersenMulProof& proof,
    const UnitG1Affine& U,
    const UnitG1Affine& H,
    UnitScalarEqBatchVerifier* batch_opt = nullptr);

// ---- 4. Libra Masking Polynomial (VLUNIT v1.3 §3.5) ----

enum class UnitMaskKind : std::uint8_t {
    Plain = 0,       // sum_{x in {0,1}^l} g(x), round check q(0) + q(1) == cur
    EqWeighted = 1,  // sum_{x in {0,1}^l} eq(u, x) g(x), round check (1-u)q(0) + u*q(1) == cur
};

struct UnitZkMaskPoly {
    UnitMaskKind kind = UnitMaskKind::Plain;
    std::uint32_t num_vars = 0;  // l in [1, 26]
    std::uint32_t degree = 0;    // d in {2, 3}
    // coeffs[0] = a_0; coeffs[1 + k*degree + (p-1)] = a_{k, p} for k in [0, l), p in [1, d].
    std::vector<UnitFr> coeffs;
    std::vector<UnitFr> eq_u;    // length l when kind == EqWeighted
    UnitFr blinder{};
    UnitG1Affine commit{};       // C_g = <coeffs, G_col[0..M-1]> + blinder * H

    // Running state as rounds i = 0..l-1 eliminate idx = l - 1 - i.
    UnitFr fixed_sum{};          // a_0 + sum_{k > idx} sum_{p=1}^d a_{k,p} r_k^p
    std::uint32_t bound_rounds = 0;

    static std::size_t coeff_count(std::uint32_t num_vars, std::uint32_t degree);
    static std::size_t padded_size(std::uint32_t num_vars, std::uint32_t degree);
    static std::size_t padded_log2(std::uint32_t num_vars, std::uint32_t degree);

    // Deterministic PRF-sampled mask polynomial committed with G_col[0..M-1] and H.
    static UnitZkMaskPoly sample_and_commit(
        const std::string& sk,
        const std::string& tag,
        const UnitTranscript& fs,
        UnitMaskKind kind,
        std::uint32_t num_vars,
        std::uint32_t degree,
        const std::vector<UnitFr>& eq_u,
        const std::vector<UnitG1Affine>& G_col,
        const UnitG1Affine& H);

    // Build from explicit coefficients (useful for deterministic unit tests).
    static UnitZkMaskPoly from_coeffs(
        UnitMaskKind kind,
        std::uint32_t num_vars,
        std::uint32_t degree,
        const std::vector<UnitFr>& coeffs,
        const std::vector<UnitFr>& eq_u,
        const UnitFr& blinder,
        const std::vector<UnitG1Affine>& G_col,
        const UnitG1Affine& H);

    // Compute h = <coeffs, w_h> (initial hypercube / eq-weighted sum).
    UnitFr hypercube_sum() const;

    // Evaluate g(r) = <coeffs, w_r> where r[k] corresponds to variable X_k.
    UnitFr eval_at(const std::vector<UnitFr>& r) const;

    // Compute univariate round polynomial g_i(X) of length (degree + 1) for round i
    // eliminating variable idx = num_vars - 1 - i.
    std::vector<UnitFr> round_poly(std::uint32_t round_i) const;

    // Bind round i challenge ch = r_{num_vars - 1 - i}.
    void bind_round(std::uint32_t round_i, const UnitFr& ch);

    // Zero-padded coefficient vector of length padded_size(num_vars, degree) (power of 2).
    std::vector<UnitFr> padded_coeffs() const;

    // Public linear weight vectors (length padded_size(num_vars, degree)):
    static std::vector<UnitFr> weights_h(UnitMaskKind kind,
                                         std::uint32_t num_vars,
                                         std::uint32_t degree,
                                         const std::vector<UnitFr>& eq_u);
    static std::vector<UnitFr> weights_r(std::uint32_t num_vars,
                                         std::uint32_t degree,
                                         const std::vector<UnitFr>& r);
    static std::vector<UnitFr> combine_weights(const UnitFr& eta1,
                                               const std::vector<UnitFr>& w1,
                                               const UnitFr& eta2,
                                               const std::vector<UnitFr>& w2);
};

}  // namespace verilora_unit

#endif
