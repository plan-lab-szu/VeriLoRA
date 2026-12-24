#include "unit-zk-primitives.hpp"

#include "sha256.hpp"

#include <algorithm>
#include <cstring>
#include <stdexcept>

namespace verilora_unit {
namespace {

void append_u32_le(std::string& dst, std::uint32_t v) {
    dst.push_back(static_cast<char>(v & 0xFFU));
    dst.push_back(static_cast<char>((v >> 8) & 0xFFU));
    dst.push_back(static_cast<char>((v >> 16) & 0xFFU));
    dst.push_back(static_cast<char>((v >> 24) & 0xFFU));
}

UnitFr fr_pow2(std::uint32_t exp) {
    if (exp < 64U) {
        return fr_from_u64(1ULL << exp);
    }
    UnitFr res = fr_one();
    UnitFr base = fr_from_u64(2ULL);
    std::uint32_t e = exp;
    while (e > 0U) {
        if ((e & 1U) != 0U) res = fr_mul(res, base);
        base = fr_sqr(base);
        e >>= 1;
    }
    return res;
}

UnitG1Affine g1_linear2(const UnitG1Affine& A,
                        const UnitFr& a,
                        const UnitG1Affine& B,
                        const UnitFr& b) {
    std::vector<UnitG1Affine> pts;
    std::vector<UnitFr> scs;
    pts.reserve(2);
    scs.reserve(2);
    if (!fr_is_zero(a) && !A.infinity) {
        pts.push_back(A);
        scs.push_back(a);
    }
    if (!fr_is_zero(b) && !B.infinity) {
        pts.push_back(B);
        scs.push_back(b);
    }
    if (pts.empty()) return g1_infinity();
    return g1_msm(pts, scs);
}

UnitFr derive_batch_weight(const std::array<std::uint8_t, 32>& seed, std::size_t idx) {
    std::uint8_t msg[37];
    std::memcpy(msg, seed.data(), 32);
    const std::uint32_t i32 = static_cast<std::uint32_t>(idx);
    msg[32] = static_cast<std::uint8_t>(i32 & 0xFFU);
    msg[33] = static_cast<std::uint8_t>((i32 >> 8) & 0xFFU);
    msg[34] = static_cast<std::uint8_t>((i32 >> 16) & 0xFFU);
    msg[35] = static_cast<std::uint8_t>((i32 >> 24) & 0xFFU);
    msg[36] = 0x00U;
    const auto h0 = verilora_sha256::hash(
        std::string(reinterpret_cast<const char*>(msg), sizeof(msg)));
    msg[36] = 0x01U;
    const auto h1 = verilora_sha256::hash(
        std::string(reinterpret_cast<const char*>(msg), sizeof(msg)));
    std::uint8_t wide[64];
    std::memcpy(wide, h0.data(), 32);
    std::memcpy(wide + 32, h1.data(), 32);
    const UnitFr w = fr_from_wide_be64(wide);
    if (fr_is_zero(w)) {
        throw UnitProofError("ERR_DEGENERATE_CHALLENGE", "ZK batch randomizer is zero");
    }
    return w;
}

std::size_t next_pow2_min2(std::size_t n) {
    std::size_t p = 2U;
    while (p < n) p <<= 1;
    return p;
}

}  // namespace

UnitG1Affine unit_scalar_commit(const UnitFr& value,
                                const UnitFr& blinder,
                                const UnitG1Affine& U,
                                const UnitG1Affine& H) {
    return g1_linear2(U, value, H, blinder);
}

UnitScalarOpening unit_scalar_commit_prf(const std::string& sk,
                                         const std::string& tag,
                                         const std::string& ctx,
                                         const UnitFr& value,
                                         const UnitG1Affine& U,
                                         const UnitG1Affine& H) {
    UnitScalarOpening out{};
    out.value = value;
    out.blinder = unit_prf_fr(sk, tag, ctx);
    out.commit = unit_scalar_commit(out.value, out.blinder, U, H);
    return out;
}

UnitFr unit_zk_nonce_fr(const std::string& sk,
                        const std::string& tag,
                        const UnitTranscript& fs,
                        std::uint32_t counter) {
    std::string ctx;
    ctx.reserve(tag.size() + 37U);
    ctx.append(tag);
    ctx.push_back('\x1f');
    const auto st = fs.state();
    ctx.append(reinterpret_cast<const char*>(st.data()), st.size());
    append_u32_le(ctx, counter);
    return unit_prf_fr(sk, "zk-v13-nonce", ctx);
}

void unit_verify_linear_g1_equation(const UnitLinearG1Equation& eq,
                                    const UnitG1Affine& U,
                                    const UnitG1Affine& H,
                                    const char* err_code,
                                    const char* err_msg) {
    if (eq.pts.size() != eq.scalars.size()) {
        throw UnitProofError("ERR_BOUNDS", "G1 linear equation pts/scalars size mismatch");
    }
    std::vector<UnitG1Affine> pts;
    std::vector<UnitFr> scs;
    pts.reserve(eq.pts.size() + 2U);
    scs.reserve(eq.scalars.size() + 2U);
    if (!fr_is_zero(eq.u_coeff) && !U.infinity) {
        pts.push_back(U);
        scs.push_back(eq.u_coeff);
    }
    if (!fr_is_zero(eq.h_coeff) && !H.infinity) {
        pts.push_back(H);
        scs.push_back(eq.h_coeff);
    }
    for (std::size_t i = 0; i < eq.pts.size(); ++i) {
        if (!fr_is_zero(eq.scalars[i]) && !eq.pts[i].infinity) {
            pts.push_back(eq.pts[i]);
            scs.push_back(eq.scalars[i]);
        }
    }
    if (pts.empty()) return;
    const UnitG1Affine res = g1_msm(pts, scs);
    if (!res.infinity) {
        throw UnitProofError(err_code, err_msg);
    }
}

void UnitScalarEqBatchVerifier::add_equation(UnitLinearG1Equation eq) {
    if (eq.pts.size() != eq.scalars.size()) {
        throw UnitProofError("ERR_BOUNDS", "batch G1 equation pts/scalars size mismatch");
    }
    eqs_.push_back(std::move(eq));
}

void UnitScalarEqBatchVerifier::verify_all_with_seed(
    const std::array<std::uint8_t, 32>& seed,
    const UnitG1Affine& U,
    const UnitG1Affine& H) const {
    if (eqs_.empty()) return;
    std::size_t total_terms = 2U;
    for (const auto& eq : eqs_) total_terms += eq.pts.size();

    UnitFr u_acc = fr_zero();
    UnitFr h_acc = fr_zero();
    std::vector<UnitG1Affine> pts;
    std::vector<UnitFr> scs;
    pts.reserve(total_terms);
    scs.reserve(total_terms);

    for (std::size_t q = 0; q < eqs_.size(); ++q) {
        const UnitFr lam = derive_batch_weight(seed, q);
        const auto& eq = eqs_[q];
        u_acc = fr_add(u_acc, fr_mul(lam, eq.u_coeff));
        h_acc = fr_add(h_acc, fr_mul(lam, eq.h_coeff));
        for (std::size_t i = 0; i < eq.pts.size(); ++i) {
            const UnitFr c = fr_mul(lam, eq.scalars[i]);
            if (!fr_is_zero(c) && !eq.pts[i].infinity) {
                pts.push_back(eq.pts[i]);
                scs.push_back(c);
            }
        }
    }
    if (!fr_is_zero(u_acc) && !U.infinity) {
        pts.push_back(U);
        scs.push_back(u_acc);
    }
    if (!fr_is_zero(h_acc) && !H.infinity) {
        pts.push_back(H);
        scs.push_back(h_acc);
    }
    if (pts.empty()) return;
    const UnitG1Affine res = g1_msm(pts, scs);
    if (!res.infinity) {
        throw UnitProofError("ERR_ZK_SCALAR_CHECK",
                             "batched ZK scalar/linear/product G1 verification failed");
    }
}

void UnitScalarEqBatchVerifier::verify_all_stage(
    const std::array<std::uint8_t, 32>& statement_sha256,
    std::uint32_t stage_idx,
    const std::array<std::uint8_t, 32>& stage_transcript_digest,
    const UnitG1Affine& U,
    const UnitG1Affine& H) const {
    if (eqs_.empty()) return;
    static const char kDomain[] = "VeriLoRA-UnitVerify-StageBatchZKEq-v1.3|";
    std::string seed_in;
    seed_in.reserve((sizeof(kDomain) - 1U) + 68U);
    seed_in.append(kDomain, sizeof(kDomain) - 1U);
    seed_in.append(reinterpret_cast<const char*>(statement_sha256.data()), 32U);
    append_u32_le(seed_in, stage_idx);
    seed_in.append(reinterpret_cast<const char*>(stage_transcript_digest.data()), 32U);
    const auto seed = verilora_sha256::hash(seed_in);
    verify_all_with_seed(seed, U, H);
}

// ---- 1. Batch 2-Base Representation PoK ----

std::array<std::uint8_t, UnitBatchPoK2BaseProof::kWireBytes>
UnitBatchPoK2BaseProof::serialize() const {
    g1_validate_or_throw(R);
    if (!fr_is_canonical(z_v) || !fr_is_canonical(z_g)) {
        throw UnitProofError("ERR_NONCANONICAL_FR", "non-canonical BatchPoK2Base scalar");
    }
    std::array<std::uint8_t, kWireBytes> out{};
    g1_to_bytes_aff96(R, out.data());
    fr_to_bytes_le32(z_v, out.data() + 96U);
    fr_to_bytes_le32(z_g, out.data() + 128U);
    return out;
}

UnitBatchPoK2BaseProof UnitBatchPoK2BaseProof::deserialize(
    const std::uint8_t* data,
    std::size_t len) {
    if (len != kWireBytes) {
        throw UnitProofError("ERR_RECORD_FRAMING", "BatchPoK2BaseProof byte length mismatch");
    }
    UnitBatchPoK2BaseProof p{};
    p.R = g1_from_bytes_aff96(data);
    p.z_v = fr_from_bytes_le32(data + 96U);
    p.z_g = fr_from_bytes_le32(data + 128U);
    return p;
}

UnitBatchPoK2BaseProof unit_zk_prove_batch_pok2(
    UnitTranscript& fs,
    const std::string& sk,
    const std::string& prefix,
    const std::vector<UnitScalarOpening>& openings,
    const UnitG1Affine& U,
    const UnitG1Affine& H) {
    if (openings.empty()) {
        throw UnitProofError("ERR_BOUNDS", "BatchPoK2Base requires at least one commitment");
    }
    for (std::size_t i = 0; i < openings.size(); ++i) {
        fs.absorb_g1_aff96(prefix + ".c." + std::to_string(i), openings[i].commit);
    }
    const UnitFr k_v = unit_zk_nonce_fr(sk, "zk-pok2-kv|" + prefix, fs, 0U);
    const UnitFr k_g = unit_zk_nonce_fr(sk, "zk-pok2-kg|" + prefix, fs, 1U);
    UnitBatchPoK2BaseProof p{};
    p.R = unit_scalar_commit(k_v, k_g, U, H);
    fs.absorb_g1_aff96(prefix + ".R", p.R);

    const std::vector<UnitFr> es = fs.challenge(prefix + ".e", openings.size());
    UnitFr zv = k_v;
    UnitFr zg = k_g;
    for (std::size_t i = 0; i < openings.size(); ++i) {
        zv = fr_add(zv, fr_mul(es[i], openings[i].value));
        zg = fr_add(zg, fr_mul(es[i], openings[i].blinder));
    }
    p.z_v = zv;
    p.z_g = zg;
    const std::vector<UnitFr> zvec = {p.z_v, p.z_g};
    fs.absorb_fr_vec(prefix + ".z", zvec);
    return p;
}

void unit_zk_verify_batch_pok2(
    UnitTranscript& fs,
    const std::string& prefix,
    const std::vector<UnitG1Affine>& commits,
    const UnitBatchPoK2BaseProof& proof,
    const UnitG1Affine& U,
    const UnitG1Affine& H,
    UnitScalarEqBatchVerifier* batch_opt) {
    if (commits.empty()) {
        throw UnitProofError("ERR_BOUNDS", "BatchPoK2Base verification requires commitments");
    }
    for (std::size_t i = 0; i < commits.size(); ++i) {
        fs.absorb_g1_aff96(prefix + ".c." + std::to_string(i), commits[i]);
    }
    fs.absorb_g1_aff96(prefix + ".R", proof.R);
    const std::vector<UnitFr> es = fs.challenge(prefix + ".e", commits.size());
    const std::vector<UnitFr> zvec = {proof.z_v, proof.z_g};
    fs.absorb_fr_vec(prefix + ".z", zvec);

    UnitLinearG1Equation eq{};
    eq.u_coeff = proof.z_v;
    eq.h_coeff = proof.z_g;
    eq.pts.reserve(commits.size() + 1U);
    eq.scalars.reserve(commits.size() + 1U);
    eq.pts.push_back(proof.R);
    eq.scalars.push_back(fr_neg(fr_one()));
    for (std::size_t i = 0; i < commits.size(); ++i) {
        eq.pts.push_back(commits[i]);
        eq.scalars.push_back(fr_neg(es[i]));
    }
    if (batch_opt != nullptr) {
        batch_opt->add_equation(std::move(eq));
    } else {
        unit_verify_linear_g1_equation(eq, U, H, "ERR_ZK_POK2_REJECTED",
                                       "BatchPoK2Base verification failed");
    }
}

// ---- 2. Zero-Value Schnorr-H Proof ----

std::array<std::uint8_t, UnitSchnorrHProof::kWireBytes>
UnitSchnorrHProof::serialize() const {
    g1_validate_or_throw(R);
    if (!fr_is_canonical(z)) {
        throw UnitProofError("ERR_NONCANONICAL_FR", "non-canonical SchnorrH scalar");
    }
    std::array<std::uint8_t, kWireBytes> out{};
    g1_to_bytes_aff96(R, out.data());
    fr_to_bytes_le32(z, out.data() + 96U);
    return out;
}

UnitSchnorrHProof UnitSchnorrHProof::deserialize(const std::uint8_t* data, std::size_t len) {
    if (len != kWireBytes) {
        throw UnitProofError("ERR_RECORD_FRAMING", "SchnorrHProof byte length mismatch");
    }
    UnitSchnorrHProof p{};
    p.R = g1_from_bytes_aff96(data);
    p.z = fr_from_bytes_le32(data + 96U);
    return p;
}

UnitSchnorrHProof unit_zk_prove_schnorr_h(
    UnitTranscript& fs,
    const std::string& sk,
    const std::string& prefix,
    const UnitG1Affine& D,
    const UnitFr& delta,
    const UnitG1Affine& H) {
    fs.absorb_g1_aff96(prefix + ".D", D);
    const UnitFr k = unit_zk_nonce_fr(sk, "zk-schnorr-h|" + prefix, fs, 0U);
    UnitSchnorrHProof p{};
    p.R = g1_mul(H, k);
    fs.absorb_g1_aff96(prefix + ".R", p.R);
    const UnitFr e = fs.challenge_one(prefix + ".e");
    p.z = fr_add(k, fr_mul(e, delta));
    fs.absorb_fr(prefix + ".z", p.z);
    return p;
}

void unit_zk_verify_schnorr_h(
    UnitTranscript& fs,
    const std::string& prefix,
    const UnitG1Affine& D,
    const UnitSchnorrHProof& proof,
    const UnitG1Affine& U,
    const UnitG1Affine& H,
    UnitScalarEqBatchVerifier* batch_opt) {
    fs.absorb_g1_aff96(prefix + ".D", D);
    fs.absorb_g1_aff96(prefix + ".R", proof.R);
    const UnitFr e = fs.challenge_one(prefix + ".e");
    fs.absorb_fr(prefix + ".z", proof.z);

    UnitLinearG1Equation eq{};
    eq.u_coeff = fr_zero();
    eq.h_coeff = proof.z;
    eq.pts = {proof.R, D};
    eq.scalars = {fr_neg(fr_one()), fr_neg(e)};
    if (batch_opt != nullptr) {
        batch_opt->add_equation(std::move(eq));
    } else {
        unit_verify_linear_g1_equation(eq, U, H, "ERR_ZK_LINEAR_REJECTED",
                                       "SchnorrH linear zero-value verification failed");
    }
}

// ---- 3. Pedersen Product Proof ----

std::array<std::uint8_t, UnitPedersenMulProof::kWireBytes>
UnitPedersenMulProof::serialize() const {
    g1_validate_or_throw(R_a);
    g1_validate_or_throw(R_b);
    g1_validate_or_throw(R_c);
    if (!fr_is_canonical(z_a) || !fr_is_canonical(z_ga) ||
        !fr_is_canonical(z_b) || !fr_is_canonical(z_gb) || !fr_is_canonical(z_d)) {
        throw UnitProofError("ERR_NONCANONICAL_FR", "non-canonical PedersenMul scalar");
    }
    std::array<std::uint8_t, kWireBytes> out{};
    g1_to_bytes_aff96(R_a, out.data() + 0U);
    g1_to_bytes_aff96(R_b, out.data() + 96U);
    g1_to_bytes_aff96(R_c, out.data() + 192U);
    fr_to_bytes_le32(z_a, out.data() + 288U);
    fr_to_bytes_le32(z_ga, out.data() + 320U);
    fr_to_bytes_le32(z_b, out.data() + 352U);
    fr_to_bytes_le32(z_gb, out.data() + 384U);
    fr_to_bytes_le32(z_d, out.data() + 416U);
    return out;
}

UnitPedersenMulProof UnitPedersenMulProof::deserialize(
    const std::uint8_t* data,
    std::size_t len) {
    if (len != kWireBytes) {
        throw UnitProofError("ERR_RECORD_FRAMING", "PedersenMulProof byte length mismatch");
    }
    const auto pts = g1_batch_from_bytes_aff96(data, 3U);
    UnitPedersenMulProof p{};
    p.R_a = pts[0];
    p.R_b = pts[1];
    p.R_c = pts[2];
    p.z_a = fr_from_bytes_le32(data + 288U);
    p.z_ga = fr_from_bytes_le32(data + 320U);
    p.z_b = fr_from_bytes_le32(data + 352U);
    p.z_gb = fr_from_bytes_le32(data + 384U);
    p.z_d = fr_from_bytes_le32(data + 416U);
    return p;
}

UnitPedersenMulProof unit_zk_prove_pedersen_mul(
    UnitTranscript& fs,
    const std::string& sk,
    const std::string& prefix,
    const UnitScalarOpening& a,
    const UnitScalarOpening& b,
    const UnitScalarOpening& c,
    const UnitG1Affine& U,
    const UnitG1Affine& H) {
    if (c.value != fr_mul(a.value, b.value)) {
        throw UnitProofError("ERR_ZK_MUL_REJECTED",
                             "prover self-check failed: c.value != a.value * b.value");
    }
    fs.absorb_g1_aff96(prefix + ".ca", a.commit);
    fs.absorb_g1_aff96(prefix + ".cb", b.commit);
    fs.absorb_g1_aff96(prefix + ".cc", c.commit);

    const UnitFr ka = unit_zk_nonce_fr(sk, "zk-mul-ka|" + prefix, fs, 0U);
    const UnitFr kga = unit_zk_nonce_fr(sk, "zk-mul-kga|" + prefix, fs, 1U);
    const UnitFr kb = unit_zk_nonce_fr(sk, "zk-mul-kb|" + prefix, fs, 2U);
    const UnitFr kgb = unit_zk_nonce_fr(sk, "zk-mul-kgb|" + prefix, fs, 3U);
    const UnitFr kd = unit_zk_nonce_fr(sk, "zk-mul-kd|" + prefix, fs, 4U);

    UnitPedersenMulProof p{};
    p.R_a = unit_scalar_commit(ka, kga, U, H);
    p.R_b = unit_scalar_commit(kb, kgb, U, H);
    p.R_c = g1_linear2(a.commit, kb, H, kd);

    fs.absorb_g1_aff96(prefix + ".ra", p.R_a);
    fs.absorb_g1_aff96(prefix + ".rb", p.R_b);
    fs.absorb_g1_aff96(prefix + ".rc", p.R_c);

    const UnitFr e = fs.challenge_one(prefix + ".e");
    const UnitFr delta = fr_sub(c.blinder, fr_mul(b.value, a.blinder));
    p.z_a = fr_add(ka, fr_mul(e, a.value));
    p.z_ga = fr_add(kga, fr_mul(e, a.blinder));
    p.z_b = fr_add(kb, fr_mul(e, b.value));
    p.z_gb = fr_add(kgb, fr_mul(e, b.blinder));
    p.z_d = fr_add(kd, fr_mul(e, delta));

    const std::vector<UnitFr> zvec = {p.z_a, p.z_ga, p.z_b, p.z_gb, p.z_d};
    fs.absorb_fr_vec(prefix + ".z", zvec);
    return p;
}

void unit_zk_verify_pedersen_mul(
    UnitTranscript& fs,
    const std::string& prefix,
    const UnitG1Affine& C_a,
    const UnitG1Affine& C_b,
    const UnitG1Affine& C_c,
    const UnitPedersenMulProof& proof,
    const UnitG1Affine& U,
    const UnitG1Affine& H,
    UnitScalarEqBatchVerifier* batch_opt) {
    fs.absorb_g1_aff96(prefix + ".ca", C_a);
    fs.absorb_g1_aff96(prefix + ".cb", C_b);
    fs.absorb_g1_aff96(prefix + ".cc", C_c);
    fs.absorb_g1_aff96(prefix + ".ra", proof.R_a);
    fs.absorb_g1_aff96(prefix + ".rb", proof.R_b);
    fs.absorb_g1_aff96(prefix + ".rc", proof.R_c);

    const UnitFr e = fs.challenge_one(prefix + ".e");
    const std::vector<UnitFr> zvec = {proof.z_a, proof.z_ga, proof.z_b, proof.z_gb, proof.z_d};
    fs.absorb_fr_vec(prefix + ".z", zvec);

    const UnitFr neg_one = fr_neg(fr_one());
    const UnitFr neg_e = fr_neg(e);

    // Eq 1: z_a U + z_ga H - R_a - e C_a == O
    UnitLinearG1Equation eq1{};
    eq1.u_coeff = proof.z_a;
    eq1.h_coeff = proof.z_ga;
    eq1.pts = {proof.R_a, C_a};
    eq1.scalars = {neg_one, neg_e};

    // Eq 2: z_b U + z_gb H - R_b - e C_b == O
    UnitLinearG1Equation eq2{};
    eq2.u_coeff = proof.z_b;
    eq2.h_coeff = proof.z_gb;
    eq2.pts = {proof.R_b, C_b};
    eq2.scalars = {neg_one, neg_e};

    // Eq 3: z_b C_a + z_d H - R_c - e C_c == O
    UnitLinearG1Equation eq3{};
    eq3.u_coeff = fr_zero();
    eq3.h_coeff = proof.z_d;
    eq3.pts = {C_a, proof.R_c, C_c};
    eq3.scalars = {proof.z_b, neg_one, neg_e};

    if (batch_opt != nullptr) {
        batch_opt->add_equation(std::move(eq1));
        batch_opt->add_equation(std::move(eq2));
        batch_opt->add_equation(std::move(eq3));
    } else {
        unit_verify_linear_g1_equation(eq1, U, H, "ERR_ZK_MUL_REJECTED",
                                       "PedersenMul eq1 failed");
        unit_verify_linear_g1_equation(eq2, U, H, "ERR_ZK_MUL_REJECTED",
                                       "PedersenMul eq2 failed");
        unit_verify_linear_g1_equation(eq3, U, H, "ERR_ZK_MUL_REJECTED",
                                       "PedersenMul eq3 failed");
    }
}

// ---- 4. Libra Masking Polynomial ----

std::size_t UnitZkMaskPoly::coeff_count(std::uint32_t num_vars, std::uint32_t degree) {
    if (num_vars == 0U || num_vars > 26U || (degree != 2U && degree != 3U)) {
        throw UnitProofError("ERR_BOUNDS", "invalid UnitZkMaskPoly (num_vars, degree)");
    }
    return 1U + static_cast<std::size_t>(num_vars) * static_cast<std::size_t>(degree);
}

std::size_t UnitZkMaskPoly::padded_size(std::uint32_t num_vars, std::uint32_t degree) {
    return next_pow2_min2(coeff_count(num_vars, degree));
}

std::size_t UnitZkMaskPoly::padded_log2(std::uint32_t num_vars, std::uint32_t degree) {
    std::size_t p = padded_size(num_vars, degree);
    std::size_t lg = 0;
    while (p > 1U) {
        p >>= 1;
        ++lg;
    }
    return lg;
}

UnitZkMaskPoly UnitZkMaskPoly::from_coeffs(
    UnitMaskKind kind,
    std::uint32_t num_vars,
    std::uint32_t degree,
    const std::vector<UnitFr>& coeffs,
    const std::vector<UnitFr>& eq_u,
    const UnitFr& blinder,
    const std::vector<UnitG1Affine>& G_col,
    const UnitG1Affine& H) {
    const std::size_t M = coeff_count(num_vars, degree);
    if (coeffs.size() != M) {
        throw UnitProofError("ERR_BOUNDS", "UnitZkMaskPoly coeff vector length mismatch");
    }
    if (kind == UnitMaskKind::EqWeighted && eq_u.size() != num_vars) {
        throw UnitProofError("ERR_BOUNDS", "EqWeighted UnitZkMaskPoly eq_u length mismatch");
    }
    const std::size_t M_pad = padded_size(num_vars, degree);
    if (G_col.size() < M_pad) {
        throw UnitProofError("ERR_BOUNDS", "G_col shorter than UnitZkMaskPoly padded_size");
    }

    UnitZkMaskPoly poly{};
    poly.kind = kind;
    poly.num_vars = num_vars;
    poly.degree = degree;
    poly.coeffs = coeffs;
    poly.eq_u = (kind == UnitMaskKind::EqWeighted) ? eq_u : std::vector<UnitFr>{};
    poly.blinder = blinder;
    poly.fixed_sum = coeffs[0];
    poly.bound_rounds = 0U;

    std::vector<UnitG1Affine> pts;
    std::vector<UnitFr> scs;
    pts.reserve(M + 1U);
    scs.reserve(M + 1U);
    for (std::size_t j = 0; j < M; ++j) {
        if (!fr_is_zero(coeffs[j])) {
            pts.push_back(G_col[j]);
            scs.push_back(coeffs[j]);
        }
    }
    if (!fr_is_zero(blinder)) {
        pts.push_back(H);
        scs.push_back(blinder);
    }
    poly.commit = pts.empty() ? g1_infinity() : g1_msm(pts, scs);
    return poly;
}

UnitZkMaskPoly UnitZkMaskPoly::sample_and_commit(
    const std::string& sk,
    const std::string& tag,
    const UnitTranscript& fs,
    UnitMaskKind kind,
    std::uint32_t num_vars,
    std::uint32_t degree,
    const std::vector<UnitFr>& eq_u,
    const std::vector<UnitG1Affine>& G_col,
    const UnitG1Affine& H) {
    const std::size_t M = coeff_count(num_vars, degree);
    std::vector<UnitFr> coeffs(M);
    for (std::size_t j = 0; j < M; ++j) {
        coeffs[j] = unit_zk_nonce_fr(sk, "zk-mask-c|" + tag, fs, static_cast<std::uint32_t>(j));
    }
    const UnitFr blinder =
        unit_zk_nonce_fr(sk, "zk-mask-b|" + tag, fs, static_cast<std::uint32_t>(M));
    return from_coeffs(kind, num_vars, degree, coeffs, eq_u, blinder, G_col, H);
}

UnitFr UnitZkMaskPoly::hypercube_sum() const {
    const std::vector<UnitFr> wh = weights_h(kind, num_vars, degree, eq_u);
    UnitFr acc = fr_zero();
    for (std::size_t j = 0; j < coeffs.size(); ++j) {
        acc = fr_add(acc, fr_mul(coeffs[j], wh[j]));
    }
    return acc;
}

UnitFr UnitZkMaskPoly::eval_at(const std::vector<UnitFr>& r) const {
    const std::vector<UnitFr> wr = weights_r(num_vars, degree, r);
    UnitFr acc = fr_zero();
    for (std::size_t j = 0; j < coeffs.size(); ++j) {
        acc = fr_add(acc, fr_mul(coeffs[j], wr[j]));
    }
    return acc;
}

std::vector<UnitFr> UnitZkMaskPoly::round_poly(std::uint32_t round_i) const {
    if (round_i != bound_rounds || round_i >= num_vars) {
        throw UnitProofError("ERR_BOUNDS", "UnitZkMaskPoly round_poly out-of-order round_i");
    }
    const std::uint32_t idx = num_vars - 1U - round_i;
    std::vector<UnitFr> out(degree + 1U, fr_zero());

    if (kind == UnitMaskKind::Plain) {
        const UnitFr scale_cur = fr_pow2(idx);
        UnitFr c0 = fr_mul(scale_cur, fixed_sum);
        if (idx > 0U) {
            const UnitFr scale_rem = fr_pow2(idx - 1U);
            UnitFr rem_sum = fr_zero();
            for (std::uint32_t k = 0; k < idx; ++k) {
                const std::size_t base = 1U + static_cast<std::size_t>(k) * degree;
                for (std::uint32_t p = 0; p < degree; ++p) {
                    rem_sum = fr_add(rem_sum, coeffs[base + p]);
                }
            }
            c0 = fr_add(c0, fr_mul(scale_rem, rem_sum));
        }
        out[0] = c0;
        const std::size_t base_cur = 1U + static_cast<std::size_t>(idx) * degree;
        for (std::uint32_t p = 0; p < degree; ++p) {
            out[1U + p] = fr_mul(scale_cur, coeffs[base_cur + p]);
        }
        return out;
    }

    // EqWeighted: remaining variables k < idx contribute eq_u[k] * sum_p a_{k,p}.
    UnitFr c0 = fixed_sum;
    for (std::uint32_t k = 0; k < idx; ++k) {
        const std::size_t base = 1U + static_cast<std::size_t>(k) * degree;
        UnitFr s = fr_zero();
        for (std::uint32_t p = 0; p < degree; ++p) {
            s = fr_add(s, coeffs[base + p]);
        }
        c0 = fr_add(c0, fr_mul(eq_u[k], s));
    }
    out[0] = c0;
    const std::size_t base_cur = 1U + static_cast<std::size_t>(idx) * degree;
    for (std::uint32_t p = 0; p < degree; ++p) {
        out[1U + p] = coeffs[base_cur + p];
    }
    return out;
}

void UnitZkMaskPoly::bind_round(std::uint32_t round_i, const UnitFr& ch) {
    if (round_i != bound_rounds || round_i >= num_vars) {
        throw UnitProofError("ERR_BOUNDS", "UnitZkMaskPoly bind_round out-of-order round_i");
    }
    const std::uint32_t idx = num_vars - 1U - round_i;
    const std::size_t base_cur = 1U + static_cast<std::size_t>(idx) * degree;
    UnitFr ch_pow = ch;
    for (std::uint32_t p = 0; p < degree; ++p) {
        fixed_sum = fr_add(fixed_sum, fr_mul(coeffs[base_cur + p], ch_pow));
        ch_pow = fr_mul(ch_pow, ch);
    }
    ++bound_rounds;
}

std::vector<UnitFr> UnitZkMaskPoly::padded_coeffs() const {
    const std::size_t M_pad = padded_size(num_vars, degree);
    std::vector<UnitFr> out(M_pad, fr_zero());
    std::copy(coeffs.begin(), coeffs.end(), out.begin());
    return out;
}

std::vector<UnitFr> UnitZkMaskPoly::weights_h(UnitMaskKind kind,
                                              std::uint32_t num_vars,
                                              std::uint32_t degree,
                                              const std::vector<UnitFr>& eq_u) {
    const std::size_t M = coeff_count(num_vars, degree);
    const std::size_t M_pad = padded_size(num_vars, degree);
    std::vector<UnitFr> w(M_pad, fr_zero());
    if (kind == UnitMaskKind::Plain) {
        w[0] = fr_pow2(num_vars);
        const UnitFr half_pow = fr_pow2(num_vars - 1U);
        for (std::size_t j = 1U; j < M; ++j) w[j] = half_pow;
        return w;
    }
    if (eq_u.size() != num_vars) {
        throw UnitProofError("ERR_BOUNDS", "EqWeighted weights_h eq_u length mismatch");
    }
    w[0] = fr_one();
    for (std::uint32_t k = 0; k < num_vars; ++k) {
        const std::size_t base = 1U + static_cast<std::size_t>(k) * degree;
        for (std::uint32_t p = 0; p < degree; ++p) {
            w[base + p] = eq_u[k];
        }
    }
    return w;
}

std::vector<UnitFr> UnitZkMaskPoly::weights_r(std::uint32_t num_vars,
                                              std::uint32_t degree,
                                              const std::vector<UnitFr>& r) {
    if (r.size() != num_vars) {
        throw UnitProofError("ERR_BOUNDS", "weights_r point length mismatch");
    }
    const std::size_t M_pad = padded_size(num_vars, degree);
    std::vector<UnitFr> w(M_pad, fr_zero());
    w[0] = fr_one();
    for (std::uint32_t k = 0; k < num_vars; ++k) {
        const std::size_t base = 1U + static_cast<std::size_t>(k) * degree;
        UnitFr r_pow = r[k];
        for (std::uint32_t p = 0; p < degree; ++p) {
            w[base + p] = r_pow;
            r_pow = fr_mul(r_pow, r[k]);
        }
    }
    return w;
}

std::vector<UnitFr> UnitZkMaskPoly::combine_weights(const UnitFr& eta1,
                                                    const std::vector<UnitFr>& w1,
                                                    const UnitFr& eta2,
                                                    const std::vector<UnitFr>& w2) {
    if (w1.size() != w2.size()) {
        throw UnitProofError("ERR_BOUNDS", "combine_weights vector length mismatch");
    }
    std::vector<UnitFr> out(w1.size());
    for (std::size_t i = 0; i < w1.size(); ++i) {
        out[i] = fr_add(fr_mul(eta1, w1[i]), fr_mul(eta2, w2[i]));
    }
    return out;
}

}  // namespace verilora_unit
