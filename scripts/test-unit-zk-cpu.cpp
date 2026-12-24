#include "unit-bls12-381.hpp"
#include "unit-ext-commit.hpp"
#include "unit-format.hpp"
#include "unit-ipa.hpp"
#include "unit-prf.hpp"
#include "unit-schedule.hpp"
#include "unit-transcript.hpp"
#include "unit-verifier-core.hpp"
#include "unit-zk-primitives.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {

using namespace verilora_unit;

void require(bool cond, const std::string& msg) {
    if (!cond) throw std::runtime_error("TEST_FAIL: " + msg);
}

template <typename Fn>
void expect_reject(Fn fn, const std::string& label) {
    bool threw = false;
    try {
        fn();
    } catch (const UnitProofError&) {
        threw = true;
    }
    require(threw, "expected UnitProofError rejection for: " + label);
}

UnitFr eval_poly(const std::vector<UnitFr>& poly, const UnitFr& x) {
    UnitFr acc = fr_zero();
    for (std::size_t i = poly.size(); i > 0U; --i) {
        acc = fr_add(fr_mul(acc, x), poly[i - 1U]);
    }
    return acc;
}

void test_pok2_schnorr_mul_and_batch(const UnitG1Affine& U, const UnitG1Affine& H) {
    const std::string sk = "s4-test-zk-primitives-key-01";
    const UnitScalarOpening a = unit_scalar_commit_prf(sk, "t-a", "0", fr_from_u64(17ULL), U, H);
    const UnitScalarOpening b = unit_scalar_commit_prf(sk, "t-b", "0", fr_from_u64(29ULL), U, H);
    const UnitScalarOpening c = unit_scalar_commit_prf(
        sk, "t-c", "0", fr_mul(a.value, b.value), U, H);
    const UnitFr c_lin = fr_add(fr_mul(fr_from_u64(3ULL), a.value),
                                fr_mul(fr_from_u64(5ULL), b.value));
    const UnitScalarOpening s = unit_scalar_commit_prf(sk, "t-s", "0", c_lin, U, H);

    // 1. BatchPoK2Base
    UnitTranscript fs_p, fs_v, fs_b;
    fs_p.absorb("init", reinterpret_cast<const std::uint8_t*>("v13"), 3U);
    fs_v = fs_p;
    fs_b = fs_p;

    const std::vector<UnitScalarOpening> ops = {a, b, s};
    const std::vector<UnitG1Affine> comms = {a.commit, b.commit, s.commit};
    const auto pok = unit_zk_prove_batch_pok2(fs_p, sk, "p.pok", ops, U, H);
    const auto pok_wire = pok.serialize();
    const auto pok_dec = UnitBatchPoK2BaseProof::deserialize(pok_wire.data(), pok_wire.size());
    unit_zk_verify_batch_pok2(fs_v, "p.pok", comms, pok_dec, U, H, nullptr);
    require(fs_p.state() == fs_v.state(), "BatchPoK2Base transcript mismatch");

    // Determinism check
    UnitTranscript fs_p2;
    fs_p2.absorb("init", reinterpret_cast<const std::uint8_t*>("v13"), 3U);
    const auto pok2 = unit_zk_prove_batch_pok2(fs_p2, sk, "p.pok", ops, U, H);
    require(pok2.serialize() == pok_wire, "BatchPoK2Base not deterministic");

    // Tamper BatchPoK2Base
    {
        auto bad = pok_dec;
        bad.z_v = fr_add(bad.z_v, fr_one());
        UnitTranscript fs_t;
        fs_t.absorb("init", reinterpret_cast<const std::uint8_t*>("v13"), 3U);
        expect_reject([&]() {
            unit_zk_verify_batch_pok2(fs_t, "p.pok", comms, bad, U, H, nullptr);
        }, "BatchPoK2Base tampered z_v");
    }

    // 2. SchnorrH for 3*C_a + 5*C_b - C_s == delta * H
    const UnitFr delta = fr_sub(
        fr_add(fr_mul(fr_from_u64(3ULL), a.blinder), fr_mul(fr_from_u64(5ULL), b.blinder)),
        s.blinder);
    const UnitG1Affine D = g1_msm(
        {a.commit, b.commit, s.commit},
        {fr_from_u64(3ULL), fr_from_u64(5ULL), fr_neg(fr_one())});
    const auto sch = unit_zk_prove_schnorr_h(fs_p, sk, "p.lin", D, delta, H);
    const auto sch_wire = sch.serialize();
    const auto sch_dec = UnitSchnorrHProof::deserialize(sch_wire.data(), sch_wire.size());
    unit_zk_verify_schnorr_h(fs_v, "p.lin", D, sch_dec, U, H, nullptr);
    require(fs_p.state() == fs_v.state(), "SchnorrH transcript mismatch");

    // Tamper SchnorrH (wrong D = D + U)
    {
        UnitTranscript fs_t = fs_v;
        const UnitG1Affine bad_D = g1_add(D, U);
        expect_reject([&]() {
            unit_zk_verify_schnorr_h(fs_t, "p.lin", bad_D, sch_dec, U, H, nullptr);
        }, "SchnorrH wrong linear relation");
    }

    // 3. PedersenMulProof
    const auto mulp = unit_zk_prove_pedersen_mul(fs_p, sk, "p.mul", a, b, c, U, H);
    const auto mul_wire = mulp.serialize();
    const auto mul_dec = UnitPedersenMulProof::deserialize(mul_wire.data(), mul_wire.size());
    unit_zk_verify_pedersen_mul(fs_v, "p.mul", a.commit, b.commit, c.commit, mul_dec, U, H, nullptr);
    require(fs_p.state() == fs_v.state(), "PedersenMul transcript mismatch");

    // Tamper PedersenMulProof (wrong C_c)
    {
        UnitTranscript fs_t = fs_v;
        const UnitG1Affine bad_Cc = g1_add(c.commit, U);
        expect_reject([&]() {
            unit_zk_verify_pedersen_mul(fs_t, "p.mul", a.commit, b.commit, bad_Cc, mul_dec, U, H, nullptr);
        }, "PedersenMul wrong product C_c");
    }
    {
        auto bad = mul_dec;
        bad.z_d = fr_add(bad.z_d, fr_one());
        UnitTranscript fs_t = fs_v;
        expect_reject([&]() {
            unit_zk_verify_pedersen_mul(fs_t, "p.mul", a.commit, b.commit, c.commit, bad, U, H, nullptr);
        }, "PedersenMul tampered z_d");
    }

    // 4. Batched verification (UnitScalarEqBatchVerifier)
    UnitScalarEqBatchVerifier batch;
    unit_zk_verify_batch_pok2(fs_b, "p.pok", comms, pok_dec, U, H, &batch);
    unit_zk_verify_schnorr_h(fs_b, "p.lin", D, sch_dec, U, H, &batch);
    unit_zk_verify_pedersen_mul(fs_b, "p.mul", a.commit, b.commit, c.commit, mul_dec, U, H, &batch);
    require(batch.size() == 5U, "expected 5 batched scalar equations");
    const std::array<std::uint8_t, 32> fake_stmt{};
    batch.verify_all_stage(fake_stmt, 0U, fs_b.state(), U, H);

    // Tamper inside batch
    {
        UnitScalarEqBatchVerifier bad_batch;
        UnitTranscript fs_tb;
        fs_tb.absorb("init", reinterpret_cast<const std::uint8_t*>("v13"), 3U);
        auto bad_pok = pok_dec;
        bad_pok.z_g = fr_add(bad_pok.z_g, fr_one());
        unit_zk_verify_batch_pok2(fs_tb, "p.pok", comms, bad_pok, U, H, &bad_batch);
        unit_zk_verify_schnorr_h(fs_tb, "p.lin", D, sch_dec, U, H, &bad_batch);
        unit_zk_verify_pedersen_mul(fs_tb, "p.mul", a.commit, b.commit, c.commit, mul_dec, U, H, &bad_batch);
        expect_reject([&]() {
            bad_batch.verify_all_stage(fake_stmt, 0U, fs_tb.state(), U, H);
        }, "Batched ZK scalar eq tamper");
    }

    // 5. SHVZK simulator check: verify simulated PedersenMulProof with ZERO witness knowledge!
    {
        // Pick arbitrary commitments (unknown openings) and simulate transcript in ROM.
        const UnitG1Affine C1 = g1_mul(U, fr_from_u64(111ULL));
        const UnitG1Affine C2 = g1_mul(U, fr_from_u64(222ULL));
        const UnitG1Affine C3 = g1_mul(U, fr_from_u64(99999ULL));  // NOT 111*222!
        const UnitFr sim_e = fr_from_u64(1234567ULL);
        const UnitFr sim_za = fr_from_u64(11ULL);
        const UnitFr sim_zga = fr_from_u64(22ULL);
        const UnitFr sim_zb = fr_from_u64(33ULL);
        const UnitFr sim_zgb = fr_from_u64(44ULL);
        const UnitFr sim_zd = fr_from_u64(55ULL);
        const UnitG1Affine Ra = g1_msm({U, H, C1}, {sim_za, sim_zga, fr_neg(sim_e)});
        const UnitG1Affine Rb = g1_msm({U, H, C2}, {sim_zb, sim_zgb, fr_neg(sim_e)});
        const UnitG1Affine Rc = g1_msm({C1, H, C3}, {sim_zb, sim_zd, fr_neg(sim_e)});
        // Check all 3 verifier equations hold identically for the simulated transcript!
        UnitLinearG1Equation e1{sim_za, sim_zga, {Ra, C1}, {fr_neg(fr_one()), fr_neg(sim_e)}};
        UnitLinearG1Equation e2{sim_zb, sim_zgb, {Rb, C2}, {fr_neg(fr_one()), fr_neg(sim_e)}};
        UnitLinearG1Equation e3{fr_zero(), sim_zd, {C1, Rc, C3}, {sim_zb, fr_neg(fr_one()), fr_neg(sim_e)}};
        unit_verify_linear_g1_equation(e1, U, H, "ERR_SIM", "sim eq1");
        unit_verify_linear_g1_equation(e2, U, H, "ERR_SIM", "sim eq2");
        unit_verify_linear_g1_equation(e3, U, H, "ERR_SIM", "sim eq3");
    }

    std::cout << "CPU_ZK_POK2_SCHNORR_MUL_ACCEPT\n";
}

void test_blind_claim_ipa_and_mask_poly(const std::vector<UnitG1Affine>& G_col,
                                        const UnitG1Affine& U,
                                        const UnitG1Affine& H) {
    const std::string sk = "s4-test-zk-mask-key-02";

    // 1. Blind-Claim IPA on 4x16 matrix (MLE point), both direct and batched.
    {
        const std::size_t rows = 4U, cols = 16U;
        std::vector<UnitFr> mat(rows * cols);
        for (std::size_t i = 0; i < mat.size(); ++i) {
            mat[i] = fr_from_u64(100ULL + i * 7ULL);
        }
        std::vector<UnitFr> rbl(rows);
        for (std::size_t r = 0; r < rows; ++r) {
            rbl[r] = unit_prf_fr(sk, "mat-r", std::to_string(r));
        }
        const auto C_rows = unit_commit_rows_blinded_cpu(G_col, H, mat, rbl, rows, cols);
        const std::vector<UnitFr> p_col = {
            fr_from_u64(3ULL), fr_from_u64(5ULL), fr_from_u64(7ULL), fr_from_u64(11ULL)};
        const std::vector<UnitFr> p_row = {fr_from_u64(13ULL), fr_from_u64(17ULL)};
        const auto wc = unit_mle_weights(p_col);
        const auto wr = unit_mle_weights(p_row);
        UnitFr val = fr_zero();
        for (std::size_t r = 0; r < rows; ++r) {
            for (std::size_t c = 0; c < cols; ++c) {
                val = fr_add(val, fr_mul(fr_mul(wr[r], wc[c]), mat[r * cols + c]));
            }
        }
        const auto claim_op = unit_scalar_commit_prf(sk, "cl", "0", val, U, H);

        UnitTranscript fs_p, fs_v, fs_b;
        const std::uint8_t tgt[4] = {'t', 'g', 't', '0'};
        const UnitIpaProof proof = unit_ipa_prove_blind_claim_cpu(
            fs_p, sk, "bc.mle", tgt, 4U, mat, rbl, rows, cols, p_col, p_row,
            claim_op.commit, claim_op.blinder, G_col, U, H);
        const auto wire = unit_ipa_serialize(proof);
        require(wire.size() == 160U + 192U * 4U, "BlindClaimIpa wire size mismatch (must omit claim)");
        const UnitIpaProof dec = unit_ipa_deserialize(wire.data(), wire.size(), 4U, true, true);

        unit_ipa_verify_blind_claim(fs_v, "bc.mle", tgt, 4U, C_rows, p_col, p_row,
                                    claim_op.commit, dec, G_col, U, H);
        require(fs_p.state() == fs_v.state(), "BlindClaimIpa transcript mismatch");

        // Batched verification
        UnitIpaBatchVerifier ipa_batch;
        std::vector<std::vector<UnitG1Affine>> reg_rows = {C_rows};
        std::vector<std::vector<UnitG1Affine>> inl_rows;
        ipa_batch.enqueue_blind_claim(fs_b, "bc.mle", tgt, 4U, false, 0U,
                                      C_rows, p_col, p_row, claim_op.commit, dec, false);
        const std::array<std::uint8_t, 32> fake_s{}, fake_p{};
        ipa_batch.verify_all(fake_s, fake_p, fs_b.state(), reg_rows, inl_rows, G_col, U, &H);

        // Tamper C_claim -> MUST reject
        {
            UnitTranscript fs_t;
            const UnitG1Affine bad_C = g1_add(claim_op.commit, U);
            expect_reject([&]() {
                unit_ipa_verify_blind_claim(fs_t, "bc.mle", tgt, 4U, C_rows, p_col, p_row,
                                            bad_C, dec, G_col, U, H);
            }, "BlindClaimIpa wrong C_claim");
        }
    }

    // 2. Libra Masking Polynomials: Plain deg-2, EqWeighted deg-2 (including u_k in {0,1}), Plain deg-3
    const struct {
        UnitMaskKind kind;
        std::uint32_t l;
        std::uint32_t d;
        bool edge_u;
    } configs[] = {
        {UnitMaskKind::Plain, 1U, 2U, false},
        {UnitMaskKind::Plain, 4U, 2U, false},
        {UnitMaskKind::EqWeighted, 1U, 2U, true},
        {UnitMaskKind::EqWeighted, 5U, 2U, false},
        {UnitMaskKind::EqWeighted, 4U, 2U, true},
        {UnitMaskKind::Plain, 1U, 3U, false},
        {UnitMaskKind::Plain, 6U, 3U, false},
    };

    UnitIpaBatchVerifier mask_batch;
    std::vector<std::vector<UnitG1Affine>> reg_empty;
    std::vector<std::vector<UnitG1Affine>> inl_masks;
    UnitTranscript fs_batch;

    for (std::size_t ci = 0; ci < sizeof(configs) / sizeof(configs[0]); ++ci) {
        const auto& cfg = configs[ci];
        UnitTranscript fs;
        fs.absorb("cfg", reinterpret_cast<const std::uint8_t*>(&ci), sizeof(ci));

        std::vector<UnitFr> eq_u;
        if (cfg.kind == UnitMaskKind::EqWeighted) {
            eq_u.resize(cfg.l);
            for (std::uint32_t k = 0; k < cfg.l; ++k) {
                eq_u[k] = cfg.edge_u ? ((k % 2U == 0U) ? fr_zero() : fr_one())
                                     : fr_from_u64(19ULL + k * 23ULL);
            }
        }

        UnitZkMaskPoly mask = UnitZkMaskPoly::sample_and_commit(
            sk, "m" + std::to_string(ci), fs, cfg.kind, cfg.l, cfg.d, eq_u, G_col, H);
        const UnitFr h_val = mask.hypercube_sum();

        // Check hypercube sum directly by brute-force enumeration over {0,1}^l!
        UnitFr brute_h = fr_zero();
        const std::uint64_t N_cube = 1ULL << cfg.l;
        const std::vector<UnitFr> w_eq =
            (cfg.kind == UnitMaskKind::EqWeighted) ? unit_mle_weights(eq_u) : std::vector<UnitFr>{};
        for (std::uint64_t x = 0; x < N_cube; ++x) {
            std::vector<UnitFr> pt(cfg.l);
            for (std::uint32_t k = 0; k < cfg.l; ++k) {
                pt[k] = ((x >> k) & 1ULL) ? fr_one() : fr_zero();
            }
            const UnitFr gx = mask.eval_at(pt);
            if (cfg.kind == UnitMaskKind::EqWeighted) {
                brute_h = fr_add(brute_h, fr_mul(w_eq[x], gx));
            } else {
                brute_h = fr_add(brute_h, gx);
            }
        }
        require(h_val == brute_h, "mask hypercube_sum != brute-force sum over {0,1}^l");

        // Run all l rounds and verify exact round recurrence and terminal g(r).
        UnitFr cur = h_val;
        std::vector<UnitFr> r(cfg.l);
        const UnitFr one = fr_one();
        for (std::uint32_t i = 0; i < cfg.l; ++i) {
            const std::uint32_t idx = cfg.l - 1U - i;
            const std::vector<UnitFr> rp = mask.round_poly(i);
            require(rp.size() == cfg.d + 1U, "mask round_poly degree mismatch");
            const UnitFr q0 = rp[0];
            const UnitFr q1 = eval_poly(rp, one);
            if (cfg.kind == UnitMaskKind::Plain) {
                require(cur == fr_add(q0, q1), "Plain mask round sumcheck recurrence failed");
            } else {
                const UnitFr lhs = fr_add(fr_mul(fr_sub(one, eq_u[idx]), q0), fr_mul(eq_u[idx], q1));
                require(cur == lhs, "EqWeighted mask round sumcheck recurrence failed");
            }
            const UnitFr ch = fr_from_u64(31ULL + i * 17ULL + ci * 5ULL);
            r[idx] = ch;
            cur = eval_poly(rp, ch);
            mask.bind_round(i, ch);
        }
        const UnitFr gr_val = mask.eval_at(r);
        require(cur == gr_val, "mask final cur != g(r)");

        // Prove & verify combined opening of (h, g(r)) against C_g via BlindClaimIpaVec!
        const auto op_h = unit_scalar_commit_prf(sk, "mh", std::to_string(ci), h_val, U, H);
        const auto op_gr = unit_scalar_commit_prf(sk, "mgr", std::to_string(ci), gr_val, U, H);
        const UnitFr eta1 = fr_from_u64(41ULL + ci);
        const UnitFr eta2 = fr_from_u64(53ULL + ci);
        const auto wh = UnitZkMaskPoly::weights_h(cfg.kind, cfg.l, cfg.d, eq_u);
        const auto wr = UnitZkMaskPoly::weights_r(cfg.l, cfg.d, r);
        const auto wcomb = UnitZkMaskPoly::combine_weights(eta1, wh, eta2, wr);
        const UnitG1Affine C_comb = g1_msm({op_h.commit, op_gr.commit}, {eta1, eta2});
        const UnitFr bl_comb = fr_add(fr_mul(eta1, op_h.blinder), fr_mul(eta2, op_gr.blinder));

        UnitTranscript fs_mp, fs_mv;
        const std::uint8_t mtgt[4] = {'m', 's', 'k', static_cast<std::uint8_t>(ci)};
        const UnitIpaProof mproof = unit_ipa_prove_blind_claim_vec_cpu(
            fs_mp, sk, "mask.open", mtgt, 4U, mask.padded_coeffs(), mask.blinder,
            wcomb, C_comb, bl_comb, G_col, U, H);
        unit_ipa_verify_blind_claim_vec(
            fs_mv, "mask.open", mtgt, 4U, mask.commit, wcomb, C_comb, mproof, G_col, U, H);
        require(fs_mp.state() == fs_mv.state(), "mask BlindClaimIpaVec transcript mismatch");

        // Enqueue into batched verifier
        const std::uint32_t inl_id = static_cast<std::uint32_t>(inl_masks.size());
        inl_masks.push_back({mask.commit});
        UnitTranscript fs_mb;
        mask_batch.enqueue_blind_claim_vec(
            fs_mb, "mask.open", mtgt, 4U, inl_id, mask.commit, wcomb, C_comb, mproof, false);

        // Tamper C_comb -> MUST reject
        {
            UnitTranscript fs_mt;
            const UnitG1Affine bad_comb = g1_add(C_comb, U);
            expect_reject([&]() {
                unit_ipa_verify_blind_claim_vec(
                    fs_mt, "mask.open", mtgt, 4U, mask.commit, wcomb, bad_comb, mproof, G_col, U, H);
            }, "mask BlindClaimIpaVec tampered C_comb");
        }
    }

    const std::array<std::uint8_t, 32> s0{}, p0{};
    mask_batch.verify_all(s0, p0, fs_batch.state(), reg_empty, inl_masks, G_col, U, &H);
    std::cout << "CPU_ZK_BLIND_CLAIM_AND_MASK_POLY_ACCEPT configs=7\n";
}

// Exercise the actual opening geometry without allocating model-sized tensors.
// Count nested lookup bodies too, so the public message counts in ZK_ARGUMENT
// can be reproduced from the production schedule.
struct V13ScheduleCensus {
    using U32 = std::uint32_t;
    std::uint64_t sumchecks = 0, rounds = 0, coefficients = 0, lookups = 0, table_entries = 0;
    std::uint64_t layer_row_bytes = 0;
    std::array<unsigned, 6> shard_views{};  // embed, head forward, head backward

    void count(U32 domain, U32 degree) {
        const auto bits = unit_log2_pow2(domain);
        ++sumchecks;
        rounds += bits;
        coefficients += (degree + 1) * bits;
    }
    void lookup(U32 domain, U32 n) {
        ++lookups;
        table_entries += n;
        count(domain, 3);
    }

    void visit(const UnitS2Config& cfg, const std::vector<UnitTensorMeta>& boundaries,
               const UnitS2StageSchedule& stage) {
        const auto ctx = UnitEvalContext::for_v11(cfg, nullptr, nullptr);
        auto meta = [&](U32 tid) -> const UnitTensorMeta& {
            return tid < boundaries.size() ? boundaries.at(tid)
                                           : stage.new_tensors.at(tid - stage.start_tid);
        };
        for (const auto& r : stage.records) {
            switch (r.record_type) {
                case kRecCommitTensor:
                    if (stage.stage_idx > 0 && stage.stage_idx <= cfg.num_layers)
                        layer_row_bytes += 96ULL * r.commit_meta.phys_rows;
                    break;
                case kRecHadamard: case kRecMaskZero:
                    count(unit_next_pow2_u32(r.rows) * std::max(2U, unit_next_pow2_u32(r.cols)), 2);
                    break;
                case kRecMatmul: {
                    const auto kp = std::max(2U, unit_next_pow2_u32(r.mm_k));
                    count(kp, 2);
                    const bool logits = r.mm_c.view_mode == kViewColSelect;
                    const auto& slice = logits ? r.mm_c : r.mm_a;
                    if (slice.view_mode != kViewColSelect) break;
                    const U32 shard = slice.param0;
                    const bool embed = stage.stage_idx == 0;
                    const auto weight = embed ? cfg.tid_w_embed() : cfg.tid_w_lm_head();
                    require(shard < 2 && slice.param1 == 16384 && r.mm_b.tensor_id == weight + shard &&
                            r.mm_b.is_transposed() == logits, "7B shard / weight mismatch");
                    const std::vector<UnitFr> batch(unit_log2_pow2(unit_next_pow2_u32(r.mm_m)), fr_one());
                    const std::vector<UnitFr> k(unit_log2_pow2(kp), fr_from_u64(2));
                    const std::vector<UnitFr> n(unit_log2_pow2(unit_next_pow2_u32(r.mm_n)), fr_from_u64(3));
                    const auto col = unit_resolve_view_opening_ctx(slice, meta(slice.tensor_id),
                        r.mm_m, logits ? r.mm_n : r.mm_k, logits ? n : k, batch, ctx);
                    const auto w = unit_resolve_view_opening_ctx(r.mm_b, meta(r.mm_b.tensor_id),
                        r.mm_k, r.mm_n, n, k, ctx);
                    auto expected = w.p_row;
                    expected.push_back(fr_from_u64(shard));
                    require(w.p_row.size() == 14 && col.p_col == expected && col.p_row == batch,
                            "7B shard opening must append the block bit above the weight row bits");
                    ++shard_views[(embed ? 0 : (logits ? 2 : 4)) + shard];
                    break;
                }
                case kRecLookupRange: case kRecLookupMapping:
                    lookup(r.lu_query_D, r.lu_table_N);
                    break;
                case kRecRescale:
                    if (r.rs_scale_s == kUnitS2ProbScaleP) {
                        lookup(r.rs_r_lo_query_D, 65536);
                        lookup(r.rs_r_hi_query_D, 16);
                    } else {
                        lookup(r.rs_rem_query_D, r.rs_scale_s);
                    }
                    lookup(r.rs_ql_query_D, 65536);
                    break;
            }
        }
    }
};

void test_v13_format_sharding_and_7b_schedule(const std::vector<UnitG1Affine>& G_col,
                                              const UnitG1Affine& H) {
    // 1. kPubColIndexV exact MLE check on V=6 (padded Vp=8).
    {
        UnitS2Config cfg{};
        cfg.num_layers = 2U;
        cfg.batch_size = 1U;
        cfg.seq_len = 4U;
        cfg.hidden_dim = 16U;
        cfg.ffn_dim = 20U;
        cfg.num_heads = 2U;
        cfg.head_dim = 8U;
        cfg.lora_rank = 4U;
        cfg.vocab_size = 6U;
        cfg.is_v13 = true;
        cfg.rms_eps_den_raw = UnitS2Config::default_rms_eps_den_raw(cfg.hidden_dim);
        cfg.attn_scale_q = UnitS2Config::expected_attn_scale_q(cfg.head_dim);
        const auto rope = UnitRopeTables::build(cfg.seq_len, cfg.head_dim, cfg.rope_theta_num);
        const auto ectx = UnitEvalContext::for_v11(cfg, &rope, nullptr);
        const auto& tables = UnitPublicTables::get();

        // v1.3 must reject kPubOneHotTargets!
        const std::vector<UnitFr> u_r = {fr_from_u64(3ULL), fr_from_u64(5ULL)};
        const std::vector<UnitFr> u_c = {fr_from_u64(7ULL), fr_from_u64(11ULL), fr_from_u64(13ULL)};
        expect_reject([&]() {
            (void)unit_eval_public_sentinel_ctx(tables, ectx, kPubOneHotTargets, 4U, 6U, u_c, u_r);
        }, "v1.3 must disallow kPubOneHotTargets");

        // Evaluate kPubColIndexV at u_c vs brute-force MLE of [0,1,2,3,4,5,0,0].
        const UnitFr got = unit_eval_public_sentinel_ctx(tables, ectx, kPubColIndexV, 6U, 1U, {}, u_c);
        const auto w = unit_mle_weights(u_c);
        UnitFr exp = fr_zero();
        for (std::uint32_t i = 0; i < 6U; ++i) exp = fr_add(exp, fr_mul(w[i], fr_from_u64(i)));
        require(got == exp, "kPubColIndexV MLE mismatch");

        // 2. kViewColSelect on (4, 6) padded to (4, 8), block_cols = 4:
        // shard 0 = cols [0..3], shard 1 = cols [4..5] (padded [6..7]=0).
        UnitTensorMeta m{};
        m.tensor_id = 10U;
        m.layout_kind = static_cast<std::uint8_t>(UnitLayoutKind::Padded2D);
        m.logical_rows = 4U;
        m.logical_cols = 6U;
        m.phys_rows = 4U;
        m.phys_cols = 8U;
        const std::vector<UnitFr> q_c = {fr_from_u64(19ULL), fr_from_u64(23ULL)};
        const auto res0 = unit_resolve_view_opening_ctx(
            view_col_select(10U, 0U, 4U), m, 4U, 4U, q_c, u_r, ectx);
        const auto res1 = unit_resolve_view_opening_ctx(
            view_col_select(10U, 1U, 4U), m, 4U, 2U, q_c, u_r, ectx);
        require(res0.p_col.size() == 3U && res0.p_col[2] == fr_zero(), "col_select shard 0 bit mismatch");
        require(res1.p_col.size() == 3U && res1.p_col[2] == fr_one(), "col_select shard 1 bit mismatch");
        require(res0.p_row == u_r && res1.p_row == u_r, "col_select p_row mismatch");

        // 3. VLUSTM v1.3 codec (omits plaintext token_ids/targets/loss) + VLUDATA v2 check.
        UnitStatementV11 st{};
        st.is_v13 = true;
        st.flags = kUnitFlagBlindedCommitments | kUnitFlagExternalBindings | kUnitFlagZkMasked;
        st.scope_kind = kUnitScopeMultiLayer;
        st.generator_suite_id = kGeneratorSuiteSha256TaiCofactorV1;
        st.scope_flags = kUnitScopeFlagSynthWeights;
        st.cfg = cfg;
        st.model_revision = "v13-synth-test";
        st.has_external_ext = true;
        st.external_ext.step_id = 1ULL;
        st.external_ext.unit_id = 0U;
        st.external_ext.kappa = 1ULL;
        st.external_ext.sample_indices = {0U};
        const auto bmetas = unit_expected_v11_boundaries(cfg);
        require(bmetas.size() == 15U * 2U + 8U, "v1.3 unsharded boundary count != 15L+8");
        st.boundaries.resize(bmetas.size());
        for (std::size_t i = 0; i < bmetas.size(); ++i) {
            st.boundaries[i].meta = bmetas[i];
            st.boundaries[i].row_commitments.assign(bmetas[i].phys_rows, G_col[0]);
        }
        const auto bytes = st.serialize();
        const UnitStatementV11 dec = UnitStatementV11::deserialize(bytes.data(), bytes.size());
        require(dec.is_v13 && !dec.is_v12 && dec.token_ids.empty() && dec.targets.empty() &&
                    dec.loss_mean_q == 0,
                "VLUSTM v1.3 decode mismatch");

        // VLUDATA v2 roundtrip & keyed ID differs from unsalted v1 digest.
        const std::vector<std::uint32_t> toks = {0, 1, 2, 3, 4, 5, 1, 2};
        const std::vector<std::uint32_t> tgts = {1, 2, 3, 4, 5, 0, 2, 3};
        const UnitDatasetCommit ds_v1 =
            unit_commit_dataset_cpu(2U, 4U, 6U, toks, tgts, "k1", G_col, H);
        const UnitDatasetCommit ds_v2 =
            unit_commit_dataset_v2_cpu(2U, 4U, 6U, toks, tgts, "k-data-owner", G_col, H);
        require(ds_v2.is_v2 && ds_v2.dataset_digest != ds_v1.dataset_digest,
                "VLUDATA v2 keyed id must differ from unsalted v1 digest");
        const auto ds_bytes = ds_v2.serialize();
        const UnitDatasetCommit ds_dec =
            UnitDatasetCommit::deserialize(ds_bytes.data(), ds_bytes.size());
        require(ds_dec.is_v2 && ds_dec.dataset_digest == ds_v2.dataset_digest,
                "VLUDATA v2 roundtrip mismatch");

        // Schedule check on tiny v1.3 unsharded.
        std::uint32_t tid = cfg.boundary_count(), seq = 0U;
        const auto s_emb = build_s2_embed_schedule(cfg, tid, seq, true);
        require(!s_emb.records.empty(), "v1.3 embed schedule empty");
        const auto s_head = build_s2_head_ce_schedule(cfg, 0LL, tid, seq);
        require(!s_head.records.empty(), "v1.3 head_ce schedule empty");
    }

    // 4. LLaMA-2-7B full 32-layer 2-shard vocab schedule across S in {64, 128, 256, 512}!
    for (std::uint32_t S : {64U, 128U, 256U, 512U}) {
        UnitS2Config cfg{};
        cfg.num_layers = 32U;
        cfg.batch_size = 1U;
        cfg.seq_len = S;
        cfg.hidden_dim = 4096U;
        cfg.ffn_dim = 11008U;
        cfg.num_heads = 32U;
        cfg.head_dim = 128U;
        cfg.lora_rank = 8U;
        cfg.vocab_size = 32000U;
        cfg.is_v13 = true;
        cfg.rms_eps_den_raw = UnitS2Config::default_rms_eps_den_raw(cfg.hidden_dim);
        cfg.attn_scale_q = UnitS2Config::expected_attn_scale_q(cfg.head_dim);
        cfg.validate_bounds();
        require(cfg.vocab_sharded2(), "7B must trigger 2-shard vocab");
        require(cfg.vocab_shard0_rows() == 16384U && cfg.vocab_shard1_rows() == 15616U,
                "7B shard row split mismatch");
        require(cfg.boundary_count() == 15U * 32U + 10U, "7B boundary count != 490");

        const auto bmetas = unit_expected_v11_boundaries(cfg);
        require(bmetas.size() == 490U, "7B boundary metas count mismatch");
        const auto base_metas = unit_expected_base_archive_metas(cfg);
        require(base_metas.size() == 9U * 32U + 5U, "7B base archive meta count != 293");

        std::uint32_t tid = cfg.boundary_count(), seq = 0U;
        const auto s_emb = build_s2_embed_schedule(cfg, tid, seq, true);
        V13ScheduleCensus census;
        census.visit(cfg, bmetas, s_emb);
        std::size_t layer0_records = 0;
        for (std::uint32_t layer = 0; layer < cfg.num_layers; ++layer) {
            const auto stage = build_s2_layer_schedule(cfg, layer, tid, seq);
            if (!layer) layer0_records = stage.records.size();
            census.visit(cfg, bmetas, stage);
        }
        const auto s_head = build_s2_head_ce_schedule(cfg, 0LL, tid, seq);
        census.visit(cfg, bmetas, s_head);
        for (auto n : census.shard_views) require(n == 1, "missing or repeated 7B shard view");
        const std::uint32_t total_recs = count_s2_unit_records(cfg, true);
        require(seq == total_recs && total_recs > 160000U && s_emb.records.size() > 10U &&
                    layer0_records > 5000U && s_head.records.size() > 100U,
                "7B schedule counts unexpected");
        std::cout << "CPU_V13_7B_SCHEDULE_ACCEPT S=" << S
                  << " boundaries=" << cfg.boundary_count()
                  << " base_tensors=" << base_metas.size()
                  << " embed_recs=" << s_emb.records.size()
                  << " layer0_recs=" << layer0_records
                  << " head_recs=" << s_head.records.size()
                  << " total_recs=" << total_recs
                  << " shard_views=" << census.shard_views.size()
                  << " sumchecks=" << census.sumchecks << " rounds=" << census.rounds
                  << " coefficients=" << census.coefficients << " lookups=" << census.lookups
                  << " table_entries=" << census.table_entries
                  << " layer_row_bytes=" << census.layer_row_bytes << '\n';
    }
    std::cout << "CPU_V13_FORMAT_SHARDING_AND_7B_SCHEDULE_ACCEPT\n";
}

// A CPU-only record producer. It retains the witnesses here and gives each
// verifier only the decoded public files, the schedule and serialized frames.
// The embedding slice uses the production schedule. The other slices are
// record-level fixtures, not an assertion that a complete training step ran.
namespace v13 {
using Vec = std::vector<UnitFr>;
using Bytes = std::vector<std::uint8_t>;
using Digest = std::array<std::uint8_t, 32>;
using Scalar = UnitScalarOpening;
using View = UnitTensorView;
using Record = UnitScheduledRecord;
using U32 = std::uint32_t;

Digest sha(const Bytes& bytes) {
    return unit_sha256_bytes(bytes.data(), bytes.size());
}

Vec join(Vec lo, const Vec& hi) {
    lo.insert(lo.end(), hi.begin(), hi.end());
    return lo;
}

Vec low(const Vec& v, std::size_t n) { return Vec(v.begin(), v.begin() + n); }
Vec high(const Vec& v, std::size_t n) { return Vec(v.begin() + n, v.end()); }

struct Tensor {
    UnitTensorDecl decl;
    Vec data, blind;
};

struct Frame {
    Record expected;
    Bytes wire;
    Digest after;
    std::size_t first_round = 0;
    std::size_t product_response = 0;
    std::size_t mask_response = 0;
};

struct Producer {
    const std::vector<UnitG1Affine>& G;
    const UnitG1Affine &U, &H;
    const std::string key = "cpu-test-v13-unit-key", data_key = "cpu-test-v13-data-key";
    const std::vector<U32> tokens{0, 4, 1, 3, 5, 2}, targets{2, 5, 4, 0, 1, 3};
    UnitStatementV11 stmt;
    UnitExternalVerifyInputs ext;
    UnitEvalContext ctx;
    Digest statement_sha;
    std::vector<Tensor> tensors;
    std::vector<Frame> frames;
    UnitTranscript fs;
    UnitByteWriter body;
    std::size_t embed_end = 0, relations_end = 0, ipa_count = 0;

    Producer(const std::vector<UnitG1Affine>& g, const UnitG1Affine& u, const UnitG1Affine& h,
             U32 batch_size = 2, bool bind_dataset = true)
        : G(g), U(u), H(h) {
        auto& c = stmt.cfg;
        stmt.is_v13 = c.is_v13 = true;
        stmt.flags = kUnitFlagBlindedCommitments | kUnitFlagZkMasked;
        if (bind_dataset) stmt.flags |= kUnitFlagExternalBindings;
        c.num_layers = 2; c.batch_size = batch_size; c.seq_len = 2;
        c.hidden_dim = 4; c.ffn_dim = 6; c.num_heads = 1; c.head_dim = 4;
        c.lora_rank = 2; c.vocab_size = 6;
        c.rms_eps_den_raw = UnitS2Config::default_rms_eps_den_raw(c.hidden_dim);
        c.attn_scale_q = UnitS2Config::expected_attn_scale_q(c.head_dim);
        stmt.model_revision = "cpu-v13";
        stmt.model_digest.fill(0x71);
        stmt.has_external_ext = bind_dataset;
        auto& e = stmt.external_ext;
        e.step_id = 1; e.unit_id = 1; e.kappa = 3;
        e.sigma_id.fill(0x23); e.seal_chain_root.fill(0x42);
        e.sample_indices = {2, 0};  // reorder distinct rows, skip the padded fourth row
        e.sample_indices.resize(batch_size);
        for (const auto& m : unit_expected_v11_boundaries(c)) {
            Vec data(m.phys_rows * m.phys_cols);
            const U32 stride = m.layout_kind == static_cast<std::uint8_t>(UnitLayoutKind::FlatFolded)
                                   ? m.logical_cols : m.phys_cols;
            for (U32 i = 0; i < m.logical_rows; ++i) {
                for (U32 j = 0; j < m.logical_cols; ++j) {
                    U32 x = 1 + i * m.logical_cols + j + m.tensor_id;
                    if (m.tensor_id == c.tid_onehot_tokens()) x = (j == sample(tokens, i));
                    if (m.tensor_id == c.tid_onehot_targets()) x = (j == sample(targets, i));
                    if (m.tensor_id == c.tid_h(0)) x = 1 + sample(tokens, i) * c.hidden_dim + j;
                    if (m.tensor_id == c.tid_loss_mean()) x = j ? 0 : 7;
                    data[i * stride + j] = fr_from_u64(x);
                }
            }
            add_tensor(m, std::move(data));
            stmt.boundaries.push_back(tensors.back().decl);
        }
        if (bind_dataset) external_files();
        const Bytes wire = stmt.serialize();
        statement_sha = sha(wire);
        stmt = UnitStatementV11::deserialize(wire.data(), wire.size());
        ctx = UnitEvalContext::for_v11(stmt.cfg, nullptr, nullptr);
        fs.absorb("VeriLoRA-Unit-v1.3|statement", statement_sha.data(), statement_sha.size());
    }

    U32 sample(const std::vector<U32>& ids, U32 i) const {
        const U32 s = stmt.cfg.seq_len;
        return ids.at(stmt.external_ext.sample_indices.at(i / s) * s + i % s);
    }

    void add_tensor(const UnitTensorMeta& m, Vec data) {
        require(m.tensor_id == tensors.size() && data.size() == m.phys_rows * m.phys_cols,
                "v1.3 fixture tensor shape");
        const auto tag = unit_witness_tag(key, "cpu-fixture", m.phys_rows, m.phys_cols,
            [&](std::size_t first, std::size_t count, std::uint8_t* dst) {
                for (std::size_t i = 0; i < count; ++i) fr_to_bytes_le32(data[first + i], dst + 32 * i);
            });
        const auto& e = stmt.external_ext;
        auto blind = unit_derive_inter_blinders(unit_witness_row_key(key, tag), e.step_id,
                                                  e.unit_id, m.tensor_id, m.phys_rows);
        auto rows = unit_commit_rows_blinded_cpu(G, H, data, blind, m.phys_rows, m.phys_cols);
        tensors.push_back({{m, std::move(rows)}, std::move(data), std::move(blind)});
    }

    void external_files() {
        const auto& c = stmt.cfg;
        auto& e = stmt.external_ext;
        UnitBaseCommitArchive base;
        base.witness_bound_blinders = true;
        base.num_layers = c.num_layers; base.hidden_dim = c.hidden_dim; base.ffn_dim = c.ffn_dim;
        base.num_heads = c.num_heads; base.head_dim = c.head_dim; base.vocab_size = c.vocab_size;
        base.model_digest = stmt.model_digest; base.model_revision = stmt.model_revision;
        for (const auto& m : unit_expected_base_archive_metas(c))
            base.tensors.push_back(stmt.boundaries.at(m.tensor_id));
        const Bytes bw = base.serialize();
        ext.base_archive = UnitBaseCommitArchive::deserialize(bw.data(), bw.size());
        e.base_archive_sha256 = ext.base_archive_sha256 = sha(bw);
        const Bytes dw = unit_commit_dataset_v2_cpu(3, c.seq_len, c.vocab_size, tokens, targets,
                                                    data_key, G, H).serialize();
        ext.dataset_commit = UnitDatasetCommit::deserialize(dw.data(), dw.size());
        e.dataset_commit_sha256 = ext.dataset_commit_sha256 = sha(dw);
        UnitAuditBundle a;
        a.num_layers = c.num_layers; a.lora_rows_per_mat = 1;
        a.step_id = e.step_id; a.unit_id = e.unit_id; a.kappa = e.kappa;
        a.sigma_id = e.sigma_id; a.seal_chain_root = e.seal_chain_root;
        a.sample_indices = e.sample_indices;
        for (U32 l = 0; l < c.num_layers; ++l) {
            auto row = [&](U32 k) { return stmt.boundaries.at(c.layer_base_tid(l) + k).row_commitments.at(0); };
            a.state_A.push_back(row(9)); a.state_B.push_back(row(10));
            a.scaled_grad_A.push_back(g1_mul(row(11), fr_from_u64(a.kappa)));
            a.scaled_grad_B.push_back(g1_mul(row(12), fr_from_u64(a.kappa)));
        }
        const Bytes aw = a.serialize();
        ext.audit_bundle = UnitAuditBundle::deserialize(aw.data(), aw.size());
        ext.has_dataset = ext.has_bundle = ext.has_base = true;
    }

    template <class Wire>
    void put(const Wire& bytes) { body.write_bytes(bytes.data(), bytes.size()); }

    void absorb(const std::string& label, const UnitByteWriter& w) {
        fs.absorb(label, w.buf.data(), w.buf.size());
    }

    Record& start(std::uint16_t type) {
        const U32 seq = frames.size();
        frames.emplace_back();
        auto& r = frames.back().expected;
        r.record_type = type; r.seq_idx = seq;
        body.buf.clear();
        UnitByteWriter h;
        h.write_u16(type); h.write_u32(seq);
        absorb("rec.hdr", h);
        return r;
    }

    void finish() {
        Frame& f = frames.back();
        UnitByteWriter w;
        UnitRecordFrameHeader{f.expected.record_type, 0, f.expected.seq_idx,
                              static_cast<U32>(body.buf.size())}.serialize(w);
        w.write_bytes(body.buf.data(), body.buf.size());
        f.wire = std::move(w.buf);
        f.after = fs.state();
    }

    void commit(const UnitTensorMeta& m, Vec values) {
        add_tensor(m, std::move(values));
        const auto& t = tensors.back().decl;
        t.serialize(body);
        UnitByteWriter meta;
        meta.write_u32(m.tensor_id); meta.write_u16(m.role_id); meta.write_u16(m.layer_idx);
        meta.write_u8(m.layout_kind); meta.write_u32(m.logical_rows); meta.write_u32(m.logical_cols);
        meta.write_u32(m.phys_rows); meta.write_u32(m.phys_cols);
        absorb("commit.meta", meta);
        for (U32 i = 0; i < m.phys_rows; ++i)
            fs.absorb_g1_aff96("commit.row." + std::to_string(i), t.row_commitments[i]);
    }

    View reg(U32 rows, U32 cols, Vec data, std::uint16_t role = kRoleAct,
             UnitLayoutKind layout = UnitLayoutKind::Padded2D) {
        auto& m = start(kRecCommitTensor).commit_meta;
        m.tensor_id = tensors.size(); m.role_id = role; m.layer_idx = 0;
        m.logical_rows = rows; m.logical_cols = cols;
        if (cols > kUnitMaxPhysCols) layout = UnitLayoutKind::FlatFolded;
        m.layout_kind = static_cast<std::uint8_t>(layout);
        unit_compute_phys_shape(layout, rows, cols, m.phys_rows, m.phys_cols);
        commit(m, std::move(data));
        finish();
        return view_direct(m.tensor_id);
    }

    Scalar scalar(const std::string& tag, const UnitFr& x) const {
        return unit_scalar_commit_prf(key, "cpu-v13", fs.digest_hex() + "/" + tag, x, U, H);
    }

    Scalar known(const UnitFr& x) const { return {x, fr_zero(), g1_mul(U, x)}; }

    static Scalar sum(const std::vector<Scalar>& ops, const Vec& weights) {
        require(ops.size() == weights.size(), "linear combination size");
        Scalar out{};
        for (std::size_t i = 0; i < ops.size(); ++i) {
            out.value = fr_add(out.value, fr_mul(weights[i], ops[i].value));
            out.blinder = fr_add(out.blinder, fr_mul(weights[i], ops[i].blinder));
            out.commit = g1_add(out.commit, g1_mul(ops[i].commit, weights[i]));
        }
        return out;
    }

    void linear(const std::string& tag, const Scalar& diff) {
        require(fr_is_zero(diff.value), "untrue CPU relation " + tag);
        put(unit_zk_prove_schnorr_h(fs, key, tag, diff.commit, diff.blinder, H).serialize());
    }

    void pok(const std::string& tag, const std::vector<Scalar>& ops) {
        put(unit_zk_prove_batch_pok2(fs, key, tag, ops, U, H).serialize());
    }

    void product(const std::string& tag, const Scalar& a, const Scalar& b, const Scalar& ab) {
        put(unit_zk_prove_pedersen_mul(fs, key, tag, a, b, ab, U, H).serialize());
        frames.back().product_response = body.buf.size() - 32;
    }

    struct Query {
        View view;
        UnitResolvedViewOpening point;
        Scalar op;
    };

    Query resolve(const std::string& tag, View v, const UnitResolvedViewOpening& p) const {
        const auto& t = tensors.at(v.tensor_id);
        const auto raw = unit_eval_mle_table(t.data, join(p.p_col, p.p_row));
        return {v, p, scalar(tag, fr_add(fr_mul(raw, p.scale), p.addend))};
    }

    Query query(const std::string& tag, View v, U32 rows, U32 cols,
                const Vec& col, const Vec& row) const {
        if (v.is_public_sentinel()) {
            const auto x = unit_eval_public_sentinel_ctx(UnitPublicTables::get(), ctx,
                                                         v.tensor_id, rows, cols, col, row);
            return {v, {}, known(x)};
        }
        return resolve(tag, v, unit_resolve_view_opening_ctx(
            v, tensors.at(v.tensor_id).decl.meta, rows, cols, col, row, ctx));
    }

    Query flat(const std::string& tag, View v, const Vec& point) const {
        return resolve(tag, v, unit_resolve_flat_view_opening_ctx(
            v, tensors.at(v.tensor_id).decl.meta, point, ctx));
    }

    template <class Target>
    void ipa(const std::string& tag, const Target& target, const Vec& data, const Vec& blind,
             const Vec& col, const Vec& row, const Scalar& claim) {
        const auto proof = unit_ipa_prove_blind_claim_cpu(fs, key, tag,
            reinterpret_cast<const std::uint8_t*>(target.data()), target.size(),
            data, blind, blind.size(), U32(1) << col.size(), col, row,
            claim.commit, claim.blinder, G, U, H);
        put(unit_ipa_serialize(proof));
        ++ipa_count;
    }

    void open(const std::string& tag, const Query& q) {
        if (q.view.is_public_sentinel()) return;
        const auto& t = tensors.at(q.view.tensor_id);
        const auto& p = q.point;
        const Scalar adjusted = sum({q.op, known(p.addend)}, {fr_one(), fr_neg(fr_one())});
        if (fr_is_zero(p.scale)) return linear(tag + ".deg0", adjusted);
        const auto raw = p.scale == fr_one() ? adjusted : sum({adjusted}, {fr_inv(p.scale)});
        ipa(tag, q.view.encode48(), t.data, t.blind, p.p_col, p.p_row, raw);
    }

    void opening(View v, U32 dc, U32 dr) {
        start(kRecOpening);
        v.serialize(body); body.write_u32(0); body.write_u32(dc + dr);
        UnitByteWriter meta;
        v.serialize(meta); meta.write_u8(0); meta.write_u32(dc + dr);
        absorb("open.meta", meta);
        const auto u = fs.challenge("open.u", dc + dr);
        const Query q = v.view_mode == kViewConstPad
            ? flat("v", v, u)
            : query("v", v, 1U << dr, 1U << dc, low(u, dc), high(u, dc));
        body.write_g1(q.op.commit);
        pok("open.pok", {q.op});
        open("open", q);
        finish();
    }

    void affine(const std::string& prefix, U32 rows, U32 cols, const UnitFr& constant,
                const std::vector<UnitAffineTermSpec>& terms) {
        const std::string tag = prefix + "aff.";
        UnitByteWriter meta;
        meta.write_u32(rows); meta.write_u32(cols); meta.write_u16(terms.size());
        put(meta.buf); body.write_u16(0); body.write_fr(constant);
        meta.write_fr(constant);
        absorb(tag + "meta", meta);
        for (std::size_t i = 0; i < terms.size(); ++i) {
            UnitByteWriter term;
            term.write_fr(terms[i].coeff); terms[i].view.serialize(term);
            put(term.buf);
            absorb(tag + "term." + std::to_string(i), term);
        }
        const U32 dc = unit_log2_pow2(std::max(2U, unit_next_pow2_u32(cols)));
        const auto u = fs.challenge(tag + "u", dc + unit_log2_pow2(unit_next_pow2_u32(rows)));
        const Vec uc = low(u, dc), ur = high(u, dc);
        const UnitFr chi = fr_mul(unit_eval_prefix_indicator(rows, ur),
                                  unit_eval_prefix_indicator(cols, uc));
        std::vector<Query> qs;
        std::vector<Scalar> priv, all = {known(fr_mul(chi, constant))};
        Vec weights{fr_one()};
        for (std::size_t i = 0; i < terms.size(); ++i) {
            qs.push_back(query(tag + std::to_string(i), terms[i].view, rows, cols, uc, ur));
            const auto& q = qs.back();
            all.push_back(q.op);
            weights.push_back(terms[i].coeff);
            if (!q.view.is_public_sentinel()) {
                priv.push_back(q.op);
                body.write_g1(q.op.commit);
            }
        }
        pok(tag + "pok", priv);
        for (std::size_t i = 0; i < qs.size(); ++i) open(tag + "t." + std::to_string(i), qs[i]);
        linear(tag + "lin", sum(all, weights));
    }

    void permutation(bool rope, View a, View b) {
        auto& r = start(rope ? kRecRopePairPerm : kRecTranspose);
        r.perm_in = a; r.perm_paired = b;
        if (rope) { r.num_tokens_heads = 4; r.half_hd = 2; }
        else { r.rows = 4; r.cols = 4; }
        body.write_u32(4); body.write_u32(rope ? 2 : 4);
        a.serialize(body); b.serialize(body);
        const std::string tag = rope ? "rope." : "tr.";
        absorb(tag + "meta", body);
        Vec ca, ra, cb, rb;
        if (rope) {
            ca = cb = fs.challenge("rope.ulane", 1);
            const auto half = fs.challenge_one("rope.uhalf");
            ca.push_back(fr_sub(fr_one(), half)); cb.push_back(half);
            ra = rb = fs.challenge("rope.uth", 2);
        } else {
            ca = rb = fs.challenge("tr.uc", 2);
            ra = cb = fs.challenge("tr.ur", 2);
        }
        const auto x = query("a", a, 4, 4, ca, ra);
        const auto y = query("b", b, 4, 4, cb, rb);
        body.write_g1(x.op.commit); body.write_g1(y.op.commit);
        pok(tag + "pok", {x.op, y.op});
        open(rope ? "rope.in" : "tr.a", x);
        open(rope ? "rope.pair" : "tr.b", y);
        linear(tag + "eq", sum({x.op, y.op}, {fr_one(), fr_neg(fr_one())}));
        finish();
    }

    void dataset(const Record& r) {
        const auto& ds = ext.dataset_commit;
        const auto& e = stmt.external_ext;
        const U32 b = r.ds_batch_size, s = r.ds_seq_len;
        body.write_u32(ds.num_samples); body.write_u32(ds.phys_rows);
        body.write_u32(b); body.write_u32(s); put(e.dataset_commit_sha256);
        for (U32 row : e.sample_indices) body.write_u32(row);
        body.write_u32(r.ds_tok_idx_tid); body.write_u32(r.ds_tgt_idx_tid);
        absorb("dataset.v13.meta", body);
        const auto rb = b > 1 ? fs.challenge("dataset.r_b", unit_log2_pow2(b)) : Vec{};
        const auto rc = fs.challenge("dataset.r_c", unit_log2_pow2(s) + 1);
        const auto wb = unit_mle_weights(rb);
        const auto blind = unit_derive_data_blinders(data_key, ds.dataset_digest, ds.phys_rows);
        Vec agg(2 * s);
        UnitFr gamma{};
        for (U32 i = 0; i < b; ++i) {
            const auto row = e.sample_indices[i];
            gamma = fr_add(gamma, fr_mul(wb[i], blind[row]));
            for (U32 j = 0; j < s; ++j) {
                const auto k = row * s + j;
                agg[j] = fr_add(agg[j], fr_mul(wb[i], fr_from_u64(tokens[k])));
                agg[s + j] = fr_add(agg[s + j], fr_mul(wb[i], fr_from_u64(targets[k])));
            }
        }
        const auto d = scalar("data", unit_eval_mle_table(agg, rc));
        const auto p = join(low(rc, rc.size() - 1), rb);
        const auto x = flat("tok", view_direct(r.ds_tok_idx_tid), p);
        const auto y = flat("tgt", view_direct(r.ds_tgt_idx_tid), p);
        for (const auto& z : {d, x.op, y.op}) body.write_g1(z.commit);
        pok("dataset.pok", {d, x.op, y.op});
        std::string target = "dataset.v13.row";
        target.append(reinterpret_cast<const char*>(e.dataset_commit_sha256.data()), 32);
        ipa("dataset.open.d", target, agg, {gamma}, rc, {}, d);
        open("dataset.open.tok", x); open("dataset.open.tgt", y);
        linear("dataset.lin", sum({d, x.op, y.op},
               {fr_one(), fr_sub(rc.back(), fr_one()), fr_neg(rc.back())}));
    }

    struct Masked {
        UnitZkMaskPoly mask;
        Scalar h, gr;
        UnitFr rho, sf;
        Vec v;
    };

    // Interpolate the unmasked round from evaluations at 0,1,2[,3].
    // The fixture independently computes each polynomial from the witness,
    // then checks the recurrence against the previous challenge.
    static Vec coefficients(const Vec& y) {
        static const auto half = fr_inv(fr_from_u64(2)), sixth = fr_inv(fr_from_u64(6));
        Vec p(y.size());
        p[0] = y[0];
        const auto d1 = fr_sub(y[1], y[0]);
        const auto d2 = fr_sub(fr_sub(y[2], y[1]), d1);
        p[2] = fr_mul(half, d2);
        if (p.size() == 4) {
            const auto d3 = fr_sub(fr_sub(fr_sub(y[3], y[2]), fr_sub(y[2], y[1])), d2);
            p[3] = fr_mul(sixth, d3);
            p[2] = fr_sub(p[2], fr_mul(fr_from_u64(3), p[3]));
        }
        p[1] = fr_sub(d1, p[2]);
        if (p.size() == 4) p[1] = fr_sub(p[1], p[3]);
        return p;
    }

    template<class Relation>
    Masked rounds(const std::string& tag, const Scalar& y, bool public_y, const Vec& eq_u,
                  U32 degree, std::vector<Vec> factors, Relation relation) {
        const U32 d = unit_log2_pow2(factors.at(0).size());
        for (const auto& f : factors) require(f.size() == factors[0].size(), "factor shape");
        const bool weighted = !eq_u.empty();
        Masked s;
        s.mask = UnitZkMaskPoly::sample_and_commit(key, tag, fs,
            weighted ? UnitMaskKind::EqWeighted : UnitMaskKind::Plain, d, degree, eq_u, G, H);
        s.h = scalar(tag + ".h", s.mask.hypercube_sum());
        if (!public_y) body.write_g1(y.commit);
        body.write_g1(s.mask.commit); body.write_g1(s.h.commit);
        fs.absorb_g1_aff96(tag + ".mask.cg", s.mask.commit);
        if (public_y) pok(tag + ".init.pok", {s.h});
        else pok(tag + ".init.pok", {y, s.h});
        s.rho = fs.challenge_one(tag + ".rho");
        require(!fr_is_zero(s.rho), "zero rho");
        UnitFr cur = fr_add(y.value, fr_mul(s.rho, s.h.value));
        body.write_fr(cur); fs.absorb_fr(tag + ".s0", cur);
        linear(tag + ".init.lin", sum({y, s.h, known(cur)}, {fr_one(), s.rho, fr_neg(fr_one())}));

        s.v.resize(d);
        if (!frames.back().first_round) frames.back().first_round = body.buf.size();
        Vec values(factors.size());
        for (U32 i = 0; i < d; ++i) {
            const U32 idx = d - i - 1, half = 1U << idx;
            const auto weights = weighted ? unit_mle_weights(low(eq_u, idx)) : Vec{};
            Vec samples(degree + 1);
            for (U32 j = 0; j < half; ++j) {
                for (std::size_t k = 0; k < factors.size(); ++k) {
                    auto& f = factors[k];
                    values[k] = f[j];
                    f[j + half] = fr_sub(f[j + half], f[j]);
                }
                for (U32 x = 0; x <= degree; ++x) {
                    const auto term = relation(values);
                    samples[x] = fr_add(samples[x], weighted ? fr_mul(weights[j], term) : term);
                    for (std::size_t k = 0; k < factors.size(); ++k)
                        values[k] = fr_add(values[k], factors[k][j + half]);
                }
            }
            auto p = coefficients(samples);
            const auto mask_round = s.mask.round_poly(i);
            for (U32 j = 0; j <= degree; ++j) {
                p[j] = fr_add(p[j], fr_mul(s.rho, mask_round[j]));
                body.write_fr(p[j]);
            }
            const auto p1 = eval_poly(p, fr_one());
            const auto check = weighted ? fr_add(p[0], fr_mul(eq_u[idx], fr_sub(p1, p[0])))
                                        : fr_add(p[0], p1);
            require(check == cur, "CPU recurrence " + tag + " round " + std::to_string(i));
            fs.absorb_fr_vec(tag + ".round." + std::to_string(i), p);
            const auto x = fs.challenge_one(tag + (tag == "mm" ? ".uk." : ".v.") + std::to_string(i));
            s.v[idx] = x;
            cur = eval_poly(p, x);
            s.mask.bind_round(i, x);
            for (auto& f : factors) {
                for (U32 j = 0; j < half; ++j) f[j] = fr_add(f[j], fr_mul(x, f[j + half]));
                f.resize(half);
            }
        }
        s.sf = cur;
        body.write_fr(cur); fs.absorb_fr(tag + ".sf", cur);
        s.gr = scalar(tag + ".gr", s.mask.eval_at(s.v));
        body.write_g1(s.gr.commit);
        return s;
    }

    void open_mask(const std::string& tag, const Masked& s) {
        const auto eta = fs.challenge(tag + ".mask.eta", 2);
        const auto& m = s.mask;
        const auto w = UnitZkMaskPoly::combine_weights(
            eta[0], UnitZkMaskPoly::weights_h(m.kind, m.num_vars, m.degree, m.eq_u),
            eta[1], UnitZkMaskPoly::weights_r(m.num_vars, m.degree, s.v));
        const auto comb = sum({s.h, s.gr}, eta);
        const std::string label = "zk.mask.poly";
        const auto proof = unit_ipa_prove_blind_claim_vec_cpu(fs, key, tag + ".mask.open",
            reinterpret_cast<const std::uint8_t*>(label.data()), label.size(),
            m.padded_coeffs(), m.blinder, w, comb.commit, comb.blinder, G, U, H);
        put(unit_ipa_serialize(proof));
        frames.back().mask_response = body.buf.size() - 32;
        ++ipa_count;
    }

    void finish_product(const std::string& tag, const Masked& s, const Query& y,
                        const Query& a, const Query& b) {
        body.write_g1(a.op.commit);
        Scalar ab;
        if (b.view.is_public_sentinel()) {
            pok(tag + ".term.pok", {s.gr, a.op});
            ab = sum({a.op}, {b.op.value});
        } else {
            ab = scalar(tag + ".ab", fr_mul(a.op.value, b.op.value));
            body.write_g1(b.op.commit); body.write_g1(ab.commit);
            pok(tag + ".term.pok", {s.gr});
            product(tag + ".term.mul", a.op, b.op, ab);
        }
        open_mask(tag, s);
        open(tag == "mm" ? "mm.open.c" : tag + ".open.out", y);
        open(tag == "mm" ? "mm.open.a" : (tag == "mz" ? "mz.open.in" : "had.open.left"), a);
        open(tag == "mm" ? "mm.open.b" : "had.open.right", b);
        linear(tag + ".term.lin", sum({ab, s.gr, known(s.sf)}, {fr_one(), s.rho, fr_neg(fr_one())}));
    }

    // Pointwise records used by EMBED and the private LOSS_MEAN check.
    void pointwise(const Record& r) {
        const bool mz = r.record_type == kRecMaskZero;
        const std::string tag = mz ? "mz" : "had";
        const View a = mz ? r.had_out : r.had_left;
        const View b = mz ? view_public(kPubOnes) : r.had_right;
        const U32 m = r.rows, n = r.cols;
        const U32 mp = unit_next_pow2_u32(m), np = unit_next_pow2_u32(n);
        body.write_u32(m); body.write_u32(n); r.had_out.serialize(body);
        if (!mz) { a.serialize(body); b.serialize(body); }
        absorb(tag + ".meta", body);
        const auto u = fs.challenge(tag + ".u", unit_log2_pow2(mp * np));
        const U32 dc = unit_log2_pow2(np);
        auto at = [&](const std::string& name, View v, const Vec& x) {
            return query(name, v, m, n, low(x, dc), high(x, dc));
        };
        const auto y = at("out", r.had_out, u);
        Vec right(mp * np);
        if (mz) {
            for (U32 i = 0; i < m; ++i)
                for (U32 j = 0; j < n; ++j) right[i * np + j] = fr_one();
        } else if (b.tensor_id == kPubOneCol0) right[0] = fr_one();
        else right = tensors.at(b.tensor_id).data;
        const auto s = rounds(tag, y.op, false, u, 2, {tensors.at(a.tensor_id).data, right},
                              [](const Vec& z) { return fr_mul(z[0], z[1]); });
        const auto rhs = mz ? Query{b, {}, known(unit_eval_mle_table(right, s.v))} : at("b", b, s.v);
        finish_product(tag, s, y, at("a", a, s.v), rhs);
    }

    void matmul(const Record& r) {
        const auto m = r.mm_m, k = r.mm_k, n = r.mm_n;
        const auto kp = unit_next_pow2_u32(k);
        body.write_u32(m); body.write_u32(k); body.write_u32(n);
        r.mm_a.serialize(body); r.mm_b.serialize(body); r.mm_c.serialize(body);
        absorb("mm.meta", body);
        const auto ub = fs.challenge("mm.ubatch", unit_log2_pow2(m));
        const auto uo = n == 1 ? Vec{} : fs.challenge("mm.uout", unit_log2_pow2(n));
        const auto y = n == 1 ? query("c", r.mm_c, 1, m, ub, {})
                              : query("c", r.mm_c, m, n, uo, ub);
        Vec a(kp), b(kp);
        const auto wb = unit_mle_weights(ub), wo = unit_mle_weights(uo);
        const auto& lhs = tensors.at(r.mm_a.tensor_id).data;
        for (U32 j = 0; j < k; ++j) {
            for (U32 i = 0; i < m; ++i)
                a[j] = fr_add(a[j], fr_mul(wb[i], lhs[i * kp + j]));
            if (r.mm_b.tensor_id == kPubOnesV) b[j] = fr_one();
            else if (r.mm_b.tensor_id == kPubColIndexV) b[j] = fr_from_u64(j);
            else {
                const auto& rhs = tensors.at(r.mm_b.tensor_id).data;
                for (U32 l = 0; l < n; ++l)
                    b[j] = fr_add(b[j], fr_mul(wo[l], rhs[j * n + l]));
            }
        }
        const auto s = rounds("mm", y.op, r.mm_c.is_public_sentinel(), {}, 2, {a, b},
                              [](const Vec& z) { return fr_mul(z[0], z[1]); });
        finish_product("mm", s, y, query("a", r.mm_a, m, k, s.v, ub),
                       query("b", r.mm_b, k, n, uo, s.v));
    }

    void embed() {
        U32 tid = stmt.cfg.boundary_count(), seq = 0;
        const bool bound = stmt.has_external_bindings();
        const auto sched = build_s2_embed_schedule(stmt.cfg, tid, seq, bound);
        U32 indices = 0;
        for (const auto& r : sched.records) {
            require(r.seq_idx == frames.size(), "production EMBED sequence");
            start(r.record_type) = r;
            switch (r.record_type) {
                case kRecCommitTensor: {
                    Vec data;
                    const auto& ids = indices++ == 0 ? tokens : targets;
                    for (U32 i = 0; i < stmt.cfg.total_tokens(); ++i)
                        data.push_back(fr_from_u64(sample(ids, i)));
                    commit(r.commit_meta, std::move(data));
                    break;
                }
                case kRecHadamard: case kRecMaskZero: pointwise(r); break;
                case kRecMatmul: matmul(r); break;
                case kRecDatasetRowSelect: dataset(r); break;
                default: throw std::runtime_error("unexpected EMBED slot");
            }
            finish();
        }
        require(indices == (bound ? 2U : 0U) && tid == tensors.size() && seq == frames.size(),
                "EMBED coverage");
        embed_end = frames.size();
    }

    void relations() {
        const auto& c = stmt.cfg;
        const auto x = view_direct(c.tid_h(0));
        opening(view_col_select(c.tid_onehot_tokens(), 1, 4), 2, 2);
        opening(view_const_pad(x.tensor_id, 5, fr_from_u64(9)), 5, 0);
        // A single row has no row variable. Transposing moves that empty
        // coordinate vector to the column axis, without adding a padding bit.
        const U32 gamma = c.tid_w_gamma_final();
        opening(view_direct(gamma, true), 0, 2);
        for (View v : {view_row_select(x.tensor_id, 2, 1), view_col_select(gamma, 0, 4),
                       view_col_broadcast(gamma, 1, 4)}) {
            v.view_flags = kViewFlagTranspose;
            opening(v, 0, 2);
        }
        const auto folded = reg(4, 1, tensors[gamma].data, kRoleAct, UnitLayoutKind::FlatFolded);
        opening(folded, 0, 2);
        Vec transposed(16), paired(16);
        const auto& data = tensors[x.tensor_id].data;
        for (U32 i = 0; i < 16; ++i) {
            transposed[4 * (i % 4) + i / 4] = data[i];
            paired[i] = data[i ^ 2U];
        }
        const auto xt = reg(4, 4, std::move(transposed));
        const auto xp = reg(4, 4, std::move(paired), kRoleRopeAux);
        permutation(false, x, xt);
        permutation(true, x, xp);
        auto& a = start(kRecAffineEqual);
        a.rows = a.cols = 4; a.const_term = fr_zero();
        a.affine_terms = {{fr_one(), x}, {fr_neg(fr_one()), view_direct(xt.tensor_id, true)},
                          {fr_neg(fr_one()), view_public(kPubZero)}};
        affine("", a.rows, a.cols, a.const_term, a.affine_terms);
        finish();

        auto& h = start(kRecHadamard);
        h.rows = 1; h.cols = 2;
        h.had_out = h.had_left = view_direct(c.tid_loss_mean());
        h.had_right = view_public(kPubOneCol0);
        pointwise(h);
        finish();

        auto& l = start(kRecLayerBoundary);
        l.lb_left_layer = 0; l.lb_right_layer = 1;
        l.lb_fwd_tid = c.tid_h(1); l.lb_bwd_tid = c.tid_gh(1);
        for (auto v : {0U, 1U, l.lb_fwd_tid, l.lb_fwd_tid, l.lb_bwd_tid, l.lb_bwd_tid})
            body.write_u32(v);
        absorb("boundary.link", body);
        finish();
        relations_end = frames.size();
    }

    // Lookup inputs below are dense, with constant extension to the table domain.
    // Multiplicities include the padded positions and are committed before beta.
    Record lookup_spec(View input, U32 n, std::int32_t start_value,
                       std::uint16_t table = 0, View output = {}) {
        Record r;
        r.record_type = table ? kRecLookupMapping : kRecLookupRange;
        r.lu_table_id = table;
        r.lu_table_N = n;
        r.lu_table_low = start_value;
        const auto& meta = tensors.at(input.tensor_id).decl.meta;
        const auto first = fr_from_i64(start_value);
        r.lu_query_in = unit_make_lookup_query_view(
            meta, n, table ? first : fr_zero(), r.lu_query_D);
        if (table) {
            U32 d = 0;
            r.lu_query_out = unit_make_lookup_query_view(tensors.at(output.tensor_id).decl.meta,
                n, UnitPublicTables::get().table_output_fr(table)[0], d);
            require(d == r.lu_query_D, "mapping output size");
        }
        const auto& data = tensors.at(input.tensor_id).data;
        Vec mult(n);
        for (U32 i = 0; i < r.lu_query_D; ++i) {
            const auto val = i < data.size() ? data[i] : r.lu_query_in.pad_const;
            const auto offset = fr_sub(val, first);
            const U32 j = offset.limbs[0];
            require(j < n && fr_from_u64(j) == offset, "lookup witness out of range");
            mult[j] = fr_add(mult[j], fr_one());
        }
        r.lu_mult = reg(1, n, std::move(mult), kRoleMult);
        return r;
    }

    static Vec inverses(const Vec& v) {
        Vec out(v.size());
        UnitFr acc = fr_one();
        for (std::size_t i = 0; i < v.size(); ++i) {
            out[i] = acc;
            acc = fr_mul(acc, v[i]);
        }
        acc = fr_inv(acc);
        for (std::size_t i = v.size(); i-- > 0;) {
            out[i] = fr_mul(out[i], acc);
            acc = fr_mul(acc, v[i]);
        }
        return out;
    }

    void lookup(const std::string& prefix, const Record& r) {
        const U32 d = r.lu_query_D, n = r.lu_table_N;
        const U32 k = unit_log2_pow2(d), l = unit_log2_pow2(n);
        const bool mapping = r.record_type == kRecLookupMapping;
        const std::string tag = prefix + (mapping ? "lum" : "lu");
        UnitByteWriter meta;
        meta.write_u32(d); meta.write_u32(n);
        if (mapping) meta.write_u16(r.lu_table_id);
        else meta.write_i32(r.lu_table_low);
        put(meta.buf);
        if (mapping) body.write_u16(0);
        auto field = [&](View v) { v.serialize(meta); v.serialize(body); };
        field(r.lu_query_in);
        if (mapping) field(r.lu_query_out);
        field(r.lu_mult);
        absorb(tag + ".meta", meta);
        const auto rc = mapping ? fs.challenge_one(tag + ".rc") : fr_zero();
        const auto beta = fs.challenge_one(tag + ".beta");
        Vec table(n);
        const auto& tables = UnitPublicTables::get();
        const Vec* map = mapping ? &tables.table_output_fr(r.lu_table_id) : nullptr;
        for (U32 j = 0; j < n; ++j) {
            table[j] = fr_add(fr_from_i64(r.lu_table_low + std::int64_t(j)), beta);
            if (mapping) table[j] = fr_add(table[j], fr_mul(rc, map->at(j)));
        }
        auto expand = [&](View v) {
            Vec a = tensors.at(v.tensor_id).data;
            a.resize(d, v.pad_const);
            return a;
        };
        Vec q = expand(r.lu_query_in);
        if (mapping) {
            const Vec out = expand(r.lu_query_out);
            for (U32 j = 0; j < d; ++j) q[j] = fr_add(q[j], fr_mul(rc, out[j]));
        }
        for (auto& x : q) x = fr_add(x, beta);
        const Vec inv = inverses(q);
        const U32 width = std::min(d, kUnitMaxPhysCols), rows = d / width;
        Vec blind(rows);
        for (U32 i = 0; i < rows; ++i)
            blind[i] = unit_zk_nonce_fr(key, tag + ".inv", fs, i);
        const auto inv_rows = unit_commit_rows_blinded_cpu(G, H, inv, blind, rows, width);
        for (U32 i = 0; i < rows; ++i) {
            body.write_g1(inv_rows[i]);
            fs.absorb_g1_aff96(tag + ".inv." + std::to_string(i), inv_rows[i]);
        }
        const auto alpha = fs.challenge_one(tag + ".alpha");
        const auto u = fs.challenge(tag + ".u", k);
        const auto ratio = fr_inv(fr_from_u64(d / n));
        const auto alpha2 = fr_sqr(alpha);
        const auto u_low = low(u, l);
        const auto& mult = tensors.at(r.lu_mult.tensor_id).data;
        // Extend table factors in the low l bits, so values repeat d/n times.
        const auto repeat = [d](Vec v, UnitFr scale) {
            const U32 period = v.size();
            for (auto& x : v) x = fr_mul(x, scale);
            v.resize(d);
            for (U32 i = period; i < d; ++i) v[i] = v[i % period];
            return v;
        };
        const auto s = rounds(tag, known(fr_add(alpha, alpha2)), true, {}, 3,
            {inv, q, repeat(unit_mle_weights(u), alpha),
             repeat(inverses(table), fr_one()), repeat(table, fr_one()),
             repeat(unit_mle_weights(u_low), fr_mul(alpha2, ratio)), repeat(mult, ratio)},
            [](const Vec& f) {
                const auto query_part = fr_mul(f[0], fr_add(fr_mul(f[1], f[2]), fr_one()));
                const auto table_part = fr_mul(f[3], fr_sub(fr_mul(f[4], f[5]), f[6]));
                return fr_add(query_part, table_part);
            });
        const auto vl = low(s.v, l);
        const auto in = flat("in", r.lu_query_in, s.v);
        const auto out = mapping ? flat("out", r.lu_query_out, s.v) : Query{};
        const auto m = flat("mult", r.lu_mult, vl);
        const auto a = scalar("A", unit_eval_mle_table(inv, s.v));
        const auto compressed = mapping ? sum({in.op, out.op}, {fr_one(), rc}) : in.op;
        const auto as = scalar("AS", fr_mul(a.value, compressed.value));
        for (const auto& z : {a, m.op, as, in.op}) body.write_g1(z.commit);
        if (mapping) {
            body.write_g1(out.op.commit);
            pok(tag + ".term.pok", {s.gr, m.op, in.op, out.op});
        } else pok(tag + ".term.pok", {s.gr, m.op});
        product(tag + ".term.mul", a, compressed, as);
        open_mask(tag, s);
        open(tag + (mapping ? ".open.in" : ".open.q"), in);
        if (mapping) open(tag + ".open.out", out);
        const U32 dc = unit_log2_pow2(width);
        ipa(tag + ".open.inv", std::string("inline.inv"), inv, blind, low(s.v, dc), high(s.v, dc), a);
        open(tag + ".open.m", m);
        const auto a1 = fr_mul(alpha, unit_eval_eq(u, s.v));
        const auto a2 = fr_mul(alpha2, unit_eval_eq(u_low, vl));
        const auto rb = fr_mul(ratio, unit_eval_mle_table(inverses(table), vl));
        const auto pub = fr_mul(fr_mul(rb, a2), unit_eval_mle_table(table, vl));
        linear(tag + ".term.lin", sum({as, a, m.op, s.gr, known(fr_sub(pub, s.sf))},
               {a1, fr_add(fr_mul(a1, beta), fr_one()), fr_neg(rb), s.rho, fr_one()}));
    }

    void lookups() {
        // d > n tests the split into high query bits and low table bits.
        const auto x = reg(2, 2, {fr_zero(), fr_one(), fr_one(), fr_one()});
        const auto range = lookup_spec(x, 2, 0);
        start(range.record_type) = range;
        frames.back().expected.seq_idx = frames.size() - 1;
        lookup("", range);
        finish();
        const auto& table = UnitPublicTables::get().table_output_fr(kTablePow2_16);
        const auto y = reg(2, 2, {table[0], table[1], table[1], table[1]});
        const auto mapping = lookup_spec(x, 16, 0, kTablePow2_16, y);
        start(mapping.record_type) = mapping;
        frames.back().expected.seq_idx = frames.size() - 1;
        lookup("", mapping);
        finish();
    }

    void rescale(bool split) {
        const U32 scale = split ? kUnitS2ProbScaleP : stmt.cfg.total_tokens();
        const std::int64_t q[] = {split ? -3 : 7, split ? 5 : 0};
        const std::int64_t rem[] = {split ? -400001 : -1, split ? 177777 : 0};
        Vec values(2), lo(2), hi(2), limbs(8);
        for (U32 j = 0; j < 2; ++j) {
            values[j] = fr_from_i64(q[j] * scale + rem[j]);
            const auto biased = (1ULL << 63) + static_cast<std::uint64_t>(q[j]);
            for (U32 i = 0; i < 4; ++i)
                limbs[i * 2 + j] = fr_from_u64((biased >> (16 * i)) & 65535U);
            const U32 rem_unsigned = static_cast<U32>(rem[j] + scale / 2);
            lo[j] = fr_from_u64(rem_unsigned & 65535U);
            hi[j] = fr_from_u64(rem_unsigned >> 16);
        }
        const View x = reg(1, 2, values, kRoleRaw);
        const View quotient = split ? reg(1, 2, {fr_from_i64(q[0]), fr_from_i64(q[1])})
                                    : view_direct(stmt.cfg.tid_loss_mean());
        const View remainder = reg(1, 2, {fr_from_i64(rem[0]), fr_from_i64(rem[1])}, kRoleRem);
        const View ql = reg(4, 2, limbs, kRoleLimbs);
        View low_view, high_view;
        Record rem_range, hi_range;
        if (split) {
            low_view = reg(1, 2, lo, kRoleRem);
            high_view = reg(1, 2, hi, kRoleRem);
            rem_range = lookup_spec(low_view, 65536, 0);
            hi_range = lookup_spec(high_view, 16, 0);
        } else {
            rem_range = lookup_spec(remainder, scale, -static_cast<std::int32_t>(scale / 2));
        }
        const auto q_range = lookup_spec(ql, 65536, 0);
        auto& r = start(kRecRescale);
        r.rows = 1; r.cols = 2; r.rs_scale_s = scale; r.rs_quotient_limbs = 4;
        r.rs_input = x; r.rs_quotient = quotient; r.rs_remainder = remainder; r.rs_q_limbs = ql;
        r.rs_ql_mult_tid = q_range.lu_mult.tensor_id;
        // Both wire headers have a zero u16. Only the two-limb transcript
        // includes it (rescale.meta vs the older rs.meta framing).
        UnitByteWriter meta;
        meta.write_u32(1); meta.write_u32(2); meta.write_u32(scale); meta.write_u16(4);
        put(meta.buf); body.write_u16(0);
        if (split) meta.write_u16(0);
        auto field = [&](View v) { v.serialize(body); v.serialize(meta); };
        field(x); field(quotient); field(remainder);
        if (split) {
            r.rs_r_lo = low_view; r.rs_r_hi = high_view;
            r.rs_r_lo_mult_tid = rem_range.lu_mult.tensor_id;
            r.rs_r_hi_mult_tid = hi_range.lu_mult.tensor_id;
            field(low_view); field(high_view);
        } else r.rs_rem_mult_tid = rem_range.lu_mult.tensor_id;
        field(ql);
        const std::string prefix = split ? "rescale." : "rs.";
        absorb(prefix + "meta", meta);
        affine(prefix + "eq.", 1, 2, fr_zero(),
               {{fr_one(), x}, {fr_neg(fr_from_u64(scale)), quotient}, {fr_neg(fr_one()), remainder}});
        if (split) {
            affine("rescale.rem_decomp.", 1, 2, fr_from_u64(scale / 2),
                   {{fr_one(), remainder}, {fr_neg(fr_one()), low_view},
                    {fr_neg(fr_from_u64(65536)), high_view}});
            lookup("rescale.rem_lo.", rem_range);
            lookup("rescale.rem_hi.", hi_range);
        } else lookup("rs.rem.", rem_range);
        std::vector<UnitAffineTermSpec> terms = {{fr_one(), quotient}};
        for (U32 i = 0; i < 4; ++i)
            terms.push_back({fr_neg(fr_from_u64(1ULL << (16 * i))), view_row_select(ql.tensor_id, i, 1)});
        affine(split ? "rescale.ql_eq." : "rs.qrec.", 1, 2, fr_from_u64(1ULL << 63), terms);
        lookup(split ? "rescale.ql_range." : "rs.qlimb.", q_range);
        finish();
    }

    Digest finish_transcript() const {
        auto copy = fs;
        copy.absorb_u32_le("summary.record_count", frames.size());
        return copy.state();
    }

    Bytes proof_wire() const {
        UnitProofHeader h{stmt.flags, statement_sha, static_cast<U32>(frames.size()), 0};
        for (const auto& f : frames) h.body_byte_length += f.wire.size();
        UnitByteWriter w;
        h.serialize_v13(w);
        for (const auto& f : frames) w.write_bytes(f.wire.data(), f.wire.size());
        UnitProofFooter{finish_transcript()}.serialize_v13(w);
        return std::move(w.buf);
    }
};

template<class Fn>
void reject_with(const std::string& want, const std::string& label, Fn fn) {
    try {
        fn();
    } catch (const UnitProofError& e) {
        require(e.code() == want, label + " expected " + want + ", got " + e.what());
        return;
    }
    throw std::runtime_error("unexpected ACCEPT: " + label);
}

void verify(const Producer& p, bool batch) {
    const auto* ext = p.stmt.has_external_bindings() ? &p.ext : nullptr;
    UnitRecordVerifierSession session(p.statement_sha, p.stmt, p.G, p.U, batch, &p.H, ext);
    if (p.stmt.cfg.batch_size == 1) {
        for (const auto& f : p.frames) {
            UnitByteReader reader(f.wire.data(), f.wire.size());
            const auto h = UnitRecordFrameHeader::deserialize(reader);
            require(h.payload_len == reader.remaining(), "streaming payload length");
            session.verify_next_frame_from_parts(h, f.wire.data() + reader.pos(),
                                                 reader.remaining(), &f.expected);
            require(session.transcript().state() == f.after, "single-sample transcript");
        }
        session.flush_v11_stage_and_evict(0);
        session.finalize_and_check_v11(p.frames.size(), p.finish_transcript());
        require(session.ipa_opening_count() == p.ipa_count, "single-sample opening count");
        return;
    }
    // Isolate the version checks. The legacy file is genuinely blinded and its
    // SHA is also updated in the statement, so a hash mismatch cannot pass this test.
    auto legacy = p.ext;
    const auto& c = p.stmt.cfg;
    legacy.dataset_commit = unit_commit_dataset_cpu(3, c.seq_len, c.vocab_size,
        p.tokens, p.targets, p.data_key, p.G, p.H);
    auto st = p.stmt;
    st.external_ext.dataset_commit_sha256 = legacy.dataset_commit_sha256 =
        sha(legacy.dataset_commit.serialize());
    const auto legacy_sha = sha(st.serialize());
    reject_with("ERR_EXT_DATA_MISMATCH", "VLUDATA v1", [&] {
        UnitRecordVerifierSession invalid(legacy_sha, st, p.G, p.U, batch, &p.H, &legacy);
    });
    reject_with("ERR_UNEXPECTED_RECORD", "v1.3 legacy 0x0D", [&] {
        auto invalid = session;
        UnitByteWriter w;
        UnitRecordFrameHeader{kRecEmbedRowSelect, 0, 0, 0}.serialize(w);
        UnitByteReader reader(w.buf.data(), w.buf.size());
        invalid.verify_next_frame(reader);  // no schedule mismatch to mask a dispatch error
    });

    // Replay the complete wire envelope through a session with the fixture
    // schedule. The standalone entry point must *also* enforce the production
    // schedule, so a valid record corpus alone must never pass that entry.
    const Bytes wire = p.proof_wire(), statement = p.stmt.serialize();
    UnitByteReader stream(wire.data(), wire.size());
    const auto hdr = UnitProofHeader::deserialize_v13(stream);
    const auto body_start = stream.pos();
    require(hdr.flags == p.stmt.flags && hdr.statement_sha256 == sha(statement) &&
            hdr.record_count == p.frames.size() && hdr.body_byte_length + 40 == stream.remaining(),
            "session proof header");
    std::size_t rejected = 2;
    auto reject_file = [&](const Bytes& bytes, const std::string& code, const std::string& label) {
        reject_with(code, label, [&] {
            unit_verify_unit_proof_bytes_auto_suite(statement, bytes, batch, ext);
        });
        ++rejected;
    };
    reject_file(wire, "ERR_UNEXPECTED_RECORD", "session corpus is not the full schedule");
    Bytes bad = wire;
    bad.at(8) ^= kUnitFlagZkMasked;
    reject_file(bad, "ERR_UNSUPPORTED_FLAGS", "missing mask flag");
    bad = wire;
    bad.at(12) ^= 1;
    reject_file(bad, "ERR_STATEMENT_HASH_MISMATCH", "statement hash");
    // Match the full record count to isolate the framing checks before the
    // verifier derives generators or consumes the first scheduled record.
    UnitProofHeader full = hdr;
    full.record_count = count_s2_unit_records(c, true);
    UnitByteWriter prefix;
    full.serialize_v13(prefix);
    bad = wire;
    std::copy(prefix.buf.begin(), prefix.buf.end(), bad.begin());
    bad.push_back(0);
    reject_file(bad, "ERR_TRAILING_BYTES", "trailing proof byte");
    bad.pop_back();
    bad.at(body_start + hdr.body_byte_length) ^= 1;
    reject_file(bad, "ERR_MAGIC_OR_VERSION", "wrong footer magic");
    bad.pop_back();
    reject_file(bad, "ERR_RECORD_FRAMING", "truncated proof footer");

    std::array<unsigned, 15> seen{};
    U32 stage = 0;
    for (const auto& f : p.frames) {
        const auto& r = f.expected;
        const bool first = ++seen.at(r.record_type) == 1;
        const U32 header = 12;
        auto reject = [&](const Bytes& wire, const std::string& code, const std::string& label) {
            // Fork at the authentic prefix. Check the actual failing relation,
            // including queued equations, without comparing any footer digest.
            reject_with(code, label, [&] {
                auto invalid = session;
                UnitByteReader reader(wire.data(), wire.size());
                invalid.verify_next_frame(reader, &r);
                invalid.flush_v11_stage_and_evict(stage);
            });
            ++rejected;
        };
        auto flip = [&](std::size_t off, const std::string& code, const std::string& label) {
            Bytes wire = f.wire;
            wire.at(header + off) ^= 1;
            reject(wire, code, label);
        };
        auto change_fr = [&](std::size_t off, const std::string& code, const std::string& label) {
            Bytes wire = f.wire;
            require(header + off + 32 <= wire.size(), "scalar offset " + label);
            auto* pos = wire.data() + header + off;
            fr_to_bytes_le32(fr_add(fr_from_bytes_le32(pos), fr_one()), pos);
            reject(wire, code, label);
        };
        if (r.record_type == kRecOpening && f.wire.at(header + 5) == kViewFlagTranspose)
            flip(52, "ERR_VIEW_MISMATCH", "transposed point length");
        if (first || r.record_type == kRecRescale) {
            if (f.first_round)
                change_fr(f.first_round, "ERR_SUMCHECK_ROUND", "first masked round");
            switch (r.record_type) {
                case kRecCommitTensor:
                    flip(0, "ERR_UNEXPECTED_RECORD", "new tensor id");
                    break;
                case kRecOpening: {
                    Bytes wire = f.wire;
                    g1_to_bytes_aff96(p.G[0], wire.data() + header + 56);
                    reject(wire, batch ? "ERR_OPENING_REJECTED" : "ERR_ZK_POK2_REJECTED", "claim point");
                    change_fr(wire.size() - header - 32, "ERR_OPENING_REJECTED", "blind IPA response");
                    break;
                }
                case kRecAffineEqual:
                    change_fr(44, "ERR_VIEW_MISMATCH", "affine coefficient");
                    break;
                case kRecTranspose: case kRecRopePairPerm: case kRecLookupMapping:
                    change_fr(f.wire.size() - header - 32, batch ? "ERR_ZK_SCALAR_CHECK" : "ERR_ZK_LINEAR_REJECTED",
                              "SchnorrH terminal response");
                    break;
                case kRecHadamard:
                    change_fr(f.product_response, batch ? "ERR_OPENING_REJECTED" : "ERR_ZK_MUL_REJECTED",
                              "product response");
                    break;
                case kRecMatmul: case kRecLookupRange:
                    change_fr(f.mask_response, "ERR_OPENING_REJECTED", "combined mask opening");
                    break;
                case kRecMaskZero: {
                    const U32 d = unit_log2_pow2(unit_next_pow2_u32(r.rows)) +
                                  unit_log2_pow2(unit_next_pow2_u32(r.cols));
                    change_fr(f.first_round + 96 * d, "ERR_SUMCHECK_TERMINAL", "masked terminal");
                    break;
                }
                case kRecRescale:
                    flip(8, "ERR_VIEW_MISMATCH", "invalid scale");
                    break;
                case kRecLayerBoundary:
                    flip(12, "ERR_UNEXPECTED_RECORD", "different forward boundary");
                    break;
                case kRecDatasetRowSelect:
                    flip(16, "ERR_EXT_DATA_MISMATCH", "dataset SHA");
                    flip(48 + 4, "ERR_EXT_DATA_MISMATCH", "second sample index");
                    change_fr(f.wire.size() - header - 32, batch ? "ERR_ZK_SCALAR_CHECK" : "ERR_ZK_LINEAR_REJECTED",
                              "data row combination");
                    break;
            }
        }

        const auto before = stream.pos();
        session.verify_next_frame(stream, &r);
        require(stream.pos() - before == f.wire.size(), "frame length");
        require(session.transcript().state() == f.after, "transcript at frame " + std::to_string(r.seq_idx));
        if (session.next_seq() == p.embed_end || session.next_seq() == p.relations_end)
            session.flush_v11_stage_and_evict(stage++);
    }
    for (U32 type = kRecCommitTensor; type <= kRecDatasetRowSelect; ++type)
        require(type == kRecEmbedRowSelect ? !seen[type] : seen[type] != 0, "record coverage");
    require(seen[kRecRescale] == 2 && session.ipa_opening_count() == p.ipa_count, "rescale / IPA coverage");
    require(stream.pos() - body_start == hdr.body_byte_length, "proof body length");
    const auto digest = UnitProofFooter::deserialize_v13(stream).transcript_digest;
    stream.expect_eof();
    auto wrong = digest;
    wrong[0] ^= 1;
    reject_with("ERR_TRANSCRIPT_DIGEST", "footer", [&] {
        auto invalid = session;
        invalid.finalize_and_check_v11(p.frames.size(), wrong);
    });
    ++rejected;
    session.finalize_and_check_v11(hdr.record_count, digest);
    std::cout << "CPU_V13_SESSION_ACCEPT mode=" << (batch ? "batched" : "no-batch")
              << " records=" << session.next_seq() << " openings=" << session.ipa_opening_count()
              << " rejected=" << rejected << " transcript=" << session.transcript().digest_hex() << '\n';
}

void test_sessions(const std::vector<UnitG1Affine>& G, const UnitG1Affine& U, const UnitG1Affine& H) {
    for (bool bound : {false, true}) {
        Producer a(G, U, H, 1, bound), b(G, U, H, 1, bound);
        a.embed(); b.embed();
        require(a.statement_sha == b.statement_sha && a.finish_transcript() == b.finish_transcript()
                && a.frames.size() == b.frames.size(), "non-deterministic EMBED transcript");
        require(a.proof_wire() == b.proof_wire(), "non-deterministic EMBED proof bytes");
        verify(a, true);
        verify(a, false);
        std::cout << "CPU_V13_EMBED_REPLAY_ACCEPT B=1 external=" << bound
                  << " records=" << a.frames.size() << '\n';
    }
    Producer p(G, U, H);
    p.embed();
    p.relations();
    p.lookups();
    p.rescale(false);
    p.rescale(true);
    verify(p, true);
    verify(p, false);
    const auto hash = sha(p.proof_wire());
    std::cout << "CPU_V13_SESSION_WIRE_SHA256=" << unit_bytes_to_hex(hash.data(), hash.size()) << '\n';
}
}  // namespace v13

}  // namespace

int main() {
    try {
        const auto G_col = derive_safe_generators(kGeneratorSuiteSha256TaiCofactorV1, "hyrax-col", kUnitMaxPhysCols);
        const auto U = derive_safe_generator(kGeneratorSuiteSha256TaiCofactorV1, "hyrax-ipa-u", 0ULL);
        const auto H = derive_safe_generator(kGeneratorSuiteSha256TaiCofactorV1, "hyrax-blind", 0ULL);

        test_pok2_schnorr_mul_and_batch(U, H);
        test_blind_claim_ipa_and_mask_poly(G_col, U, H);
        test_v13_format_sharding_and_7b_schedule(G_col, H);
        v13::test_sessions(G_col, U, H);
        std::cout << "UNIT_ZK_CPU_ACCEPT\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "UNIT_ZK_CPU_FAIL: " << e.what() << '\n';
        return 1;
    }
}
