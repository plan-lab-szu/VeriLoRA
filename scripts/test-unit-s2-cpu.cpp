#include "unit-bls12-381.hpp"
#include "unit-format.hpp"
#include "unit-ipa.hpp"
#include "unit-schedule.hpp"
#include "unit-transcript.hpp"
#include "unit-verifier-core.hpp"

#include <array>
#include <cstdint>
#include <iostream>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using namespace verilora_unit;

void require_true(bool cond, const std::string& msg) {
    if (!cond) throw std::runtime_error("ASSERT FAILED: " + msg);
}

template <typename Fn>
void require_reject_code(Fn&& fn, const std::string& code, const std::string& label) {
    try {
        fn();
    } catch (const UnitProofError& err) {
        if (err.code() == code) return;
        throw std::runtime_error("WRONG CODE [" + label + "]: expected " + code +
                                 ", got " + err.what());
    }
    throw std::runtime_error("EXPECTED REJECT [" + label + "] (" + code + ") but succeeded");
}

UnitFr eval_2d_mle_bruteforce(const std::vector<UnitFr>& mat,
                              std::uint32_t phys_rows,
                              std::uint32_t phys_cols,
                              const std::vector<UnitFr>& u_col,
                              const std::vector<UnitFr>& u_row) {
    const std::vector<UnitFr> wc = unit_mle_weights(u_col);
    const std::vector<UnitFr> wr =
        u_row.empty() ? std::vector<UnitFr>{fr_one()} : unit_mle_weights(u_row);
    UnitFr acc = fr_zero();
    for (std::uint32_t r = 0; r < phys_rows; ++r) {
        for (std::uint32_t c = 0; c < phys_cols; ++c) {
            acc = fr_add(acc, fr_mul(fr_mul(wr[r], wc[c]), mat[r * phys_cols + c]));
        }
    }
    return acc;
}

UnitS2Config make_tiny_cfg(std::uint32_t L = 2U) {
    UnitS2Config cfg{};
    cfg.num_layers = L;
    cfg.layer_start = 0U;
    cfg.batch_size = 1U;
    cfg.seq_len = 4U;
    cfg.hidden_dim = 16U;
    cfg.ffn_dim = 20U;
    cfg.num_heads = 2U;
    cfg.head_dim = 8U;
    cfg.lora_rank = 2U;
    cfg.vocab_size = 6U;
    cfg.numeric_spec_version = kUnitS2NumericSpecVersion;
    cfg.fixed_point_q = kUnitS1FixedPointQ;
    cfg.prob_scale_p = kUnitS2ProbScaleP;
    cfg.rms_eps_den_raw = UnitS2Config::default_rms_eps_den_raw(cfg.hidden_dim);
    cfg.attn_scale_q = UnitS2Config::expected_attn_scale_q(cfg.head_dim);
    cfg.rope_theta_num = kUnitS2RopeThetaNum;
    return cfg;
}

void test_s2_tables_and_rope() {
    const UnitPublicTables& t = UnitPublicTables::get();
    require_true(t.exp_lo_4096.size() == 4096U, "exp_lo_4096 size");
    require_true(t.exp_hi_4096.size() == 4096U, "exp_hi_4096 size");
    require_true(t.exp_hi_16384.size() == 16384U, "exp_hi_16384 size");
    require_true(t.silu_mid_128.size() == 32768U, "silu_mid_128 size");
    require_true(t.silu_grad_mid_128.size() == 32768U, "silu_grad_mid_128 size");
    require_true(t.silu_hess_mid_128.size() == 32768U, "silu_hess_mid_128 size");
    require_true(t.log_exp_16.size() == 16U, "log_exp_16 size");
    require_true(t.log_mant_mid_32768.size() == 32768U, "log_mant_mid_32768 size");
    require_true(t.pow2_16.size() == 16U, "pow2_16 size");

    for (std::uint16_t id = kTableExpLo4096; id <= kTablePow2_16; ++id) {
        require_true(!t.is_valid_table_id(id, false), "v1.0 must disallow S2 table_id");
        require_true(t.is_valid_table_id(id, true), "v1.1 must allow S2 table_id");
        require_true(t.table_low(id) == 0, "S2 table_low must be 0");
    }

    // Parameterized RoPE(64, 128, 10000) must match frozen v1.0 64x64 tables verbatim.
    const UnitRopeTables r64 = UnitRopeTables::build(64U, 128U, 10000U);
    require_true(r64.cos_i32 == t.rope_cos_64x64, "RoPE(64,128) cos mismatch vs v1.0");
    require_true(r64.sin_i32 == t.rope_sin_64x64, "RoPE(64,128) sin mismatch vs v1.0");
    std::cout << "CPU_S2_TABLES_AND_ROPE_ACCEPT\n";
}

void test_v11_statement_and_bounds() {
    const UnitS2Config cfg = make_tiny_cfg(2U);
    const UnitG1Affine g0 = derive_safe_generator(
        kGeneratorSuiteSha256TaiCofactorV1, "hyrax-col", 0ULL);

    UnitStatementV11 st{};
    st.scope_flags = kUnitScopeFlagSynthWeights;
    st.cfg = cfg;
    st.model_revision = "tiny-s2-synth";
    st.token_ids = {5U, 2U, 5U, 0U};  // Repeated token_id=5!
    st.targets = {1U, 5U, 3U, 2U};
    st.loss_mean_q = 655360LL;
    const auto metas = unit_expected_v11_boundaries(cfg);
    require_true(metas.size() == 15U * 2U + 6U, "v1.1 boundary_count == 15L+6");
    st.boundaries.resize(metas.size());
    for (std::size_t i = 0; i < metas.size(); ++i) {
        st.boundaries[i].meta = metas[i];
        st.boundaries[i].row_commitments.assign(metas[i].phys_rows, g0);
    }

    const std::vector<std::uint8_t> bytes = st.serialize();
    const UnitStatementV11 dec = UnitStatementV11::deserialize(bytes.data(), bytes.size());
    require_true(dec.token_ids == st.token_ids, "token_ids round-trip");
    require_true(dec.targets == st.targets, "targets round-trip");
    require_true(dec.loss_mean_q == st.loss_mean_q, "loss_mean_q round-trip");
    require_true(dec.boundaries.size() == st.boundaries.size(), "boundaries count round-trip");

    // Bounds violations (Section 1.1) must fail-closed with ERR_BOUNDS.
    {
        UnitS2Config bad = cfg;
        bad.num_layers = 65U;
        require_reject_code([&]() { bad.validate_bounds(); }, "ERR_BOUNDS", "L=65");
    }
    {
        // Sheared-LLaMA-1.3B with T=1024 violates 4 * T * V_p <= 2^26 (4*1024*32768 = 2^27).
        UnitS2Config bad{};
        bad.num_layers = 24U;
        bad.batch_size = 2U;
        bad.seq_len = 512U;
        bad.hidden_dim = 2048U;
        bad.ffn_dim = 5504U;
        bad.num_heads = 16U;
        bad.head_dim = 128U;
        bad.lora_rank = 8U;
        bad.vocab_size = 32000U;
        require_reject_code([&]() { bad.validate_bounds(); }, "ERR_BOUNDS", "4*T*Vp > 2^26");
    }
    {
        // D*D > 2^26 (e.g. D=16384 -> W_Q/K/V/O = 2^28) must be rejected in header precheck.
        UnitS2Config bad{};
        bad.num_layers = 1U;
        bad.batch_size = 1U;
        bad.seq_len = 2U;
        bad.hidden_dim = 16384U;
        bad.ffn_dim = 2U;
        bad.num_heads = 64U;
        bad.head_dim = 256U;
        bad.lora_rank = 2U;
        bad.vocab_size = 2U;
        bad.rms_eps_den_raw = UnitS2Config::default_rms_eps_den_raw(bad.hidden_dim);
        bad.attn_scale_q = UnitS2Config::expected_attn_scale_q(bad.head_dim);
        require_reject_code([&]() { bad.validate_bounds(); }, "ERR_BOUNDS", "D*D > 2^26");
    }
    {
        // numeric_spec_version=1 pins eps=1e-5 => rms_eps_den_raw must match formula exactly.
        UnitS2Config bad = cfg;
        bad.rms_eps_den_raw += 1ULL;
        require_reject_code([&]() { bad.validate_bounds(); },
                            "ERR_STATEMENT_SCHEMA", "rms_eps_den_raw mismatch (+1)");
        bad.rms_eps_den_raw = 0ULL;
        require_reject_code([&]() { bad.validate_bounds(); },
                            "ERR_STATEMENT_SCHEMA", "rms_eps_den_raw == 0");
    }
    {
        UnitStatementV11 bad = st;
        bad.token_ids[0] = cfg.vocab_size;  // Out of vocab bounds!
        require_reject_code([&]() { bad.validate(false); },
                            "ERR_STATEMENT_SCHEMA", "token_id >= V");
    }
    {
        UnitStatementV11 bad = st;
        bad.targets[3] = cfg.vocab_size;
        require_reject_code([&]() { bad.validate(false); },
                            "ERR_STATEMENT_SCHEMA", "target >= V");
    }
    {
        // Trailing byte in serialized VLUSTM\x01\x01 must fail.
        std::vector<std::uint8_t> bad_bytes = bytes;
        bad_bytes.push_back(0x00U);
        require_reject_code(
            [&]() { (void)UnitStatementV11::deserialize(bad_bytes.data(), bad_bytes.size()); },
            "ERR_TRAILING_BYTES", "v1.1 statement trailing byte");
    }
    std::cout << "CPU_S2_STATEMENT_CODEC_ACCEPT boundaries=" << metas.size() << '\n';
}

void test_s2_sentinels_and_views() {
    const UnitPublicTables& tables = UnitPublicTables::get();
    UnitS2Config cfg = make_tiny_cfg(1U);
    cfg.batch_size = 2U;  // T = 8, S = 4, D = 16, H = 2, HD = 8, V = 6 (V_p = 8)
    const UnitRopeTables rope = UnitRopeTables::build(cfg.seq_len, cfg.head_dim, cfg.rope_theta_num);
    const std::vector<std::uint32_t> targets = {0U, 5U, 2U, 5U, 1U, 3U, 4U, 0U};
    const UnitEvalContext ctx = UnitEvalContext::for_v11(cfg, &rope, &targets);

    UnitTranscript fs;
    const std::vector<UnitFr> u_t = fs.challenge("u.t", 3U);   // T = 8
    const std::vector<UnitFr> u_v = fs.challenge("u.v", 3U);   // V_p = 8
    const std::vector<UnitFr> u_s1 = fs.challenge("u.s1", 2U); // S = 4
    const std::vector<UnitFr> u_s2 = fs.challenge("u.s2", 2U); // S = 4
    const std::vector<UnitFr> u_d = fs.challenge("u.d", 4U);   // D = 16
    const std::vector<UnitFr> u_1 = fs.challenge("u.1", 1U);   // 2 cols

    // 1. kPubOneHotTargets (8 x 6 padded to 8 x 8)
    {
        std::vector<UnitFr> mat(8U * 8U, fr_zero());
        for (std::uint32_t t = 0; t < 8U; ++t) mat[t * 8U + targets[t]] = fr_one();
        const UnitFr exp = eval_2d_mle_bruteforce(mat, 8U, 8U, u_v, u_t);
        const UnitFr got = unit_eval_public_sentinel_ctx(
            tables, ctx, kPubOneHotTargets, 8U, 6U, u_v, u_t);
        require_true(got == exp, "kPubOneHotTargets brute-force parity");
    }
    // 2. kPubOnesV (6 x 1 padded to 8)
    {
        std::vector<UnitFr> vec(8U, fr_zero());
        for (std::uint32_t v = 0; v < 6U; ++v) vec[v] = fr_one();
        const UnitFr exp = eval_2d_mle_bruteforce(vec, 1U, 8U, u_v, {});
        const UnitFr got = unit_eval_public_sentinel_ctx(
            tables, ctx, kPubOnesV, 6U, 1U, {}, u_v);
        require_true(got == exp, "kPubOnesV brute-force parity");
    }
    // 3. kPubOnesT, kPubVocabMask, kPubOneCol0, kPubOnesTCol0
    require_true(
        unit_eval_public_sentinel_ctx(tables, ctx, kPubOnesT, 1U, 8U, u_t, {}) == fr_one(),
        "kPubOnesT");
    {
        std::vector<UnitFr> mat(8U * 8U, fr_zero());
        for (std::uint32_t t = 0; t < 8U; ++t)
            for (std::uint32_t v = 0; v < 6U; ++v) mat[t * 8U + v] = fr_one();
        const UnitFr exp = eval_2d_mle_bruteforce(mat, 8U, 8U, u_v, u_t);
        const UnitFr got = unit_eval_public_sentinel_ctx(
            tables, ctx, kPubVocabMask, 8U, 6U, u_v, u_t);
        require_true(got == exp, "kPubVocabMask brute-force parity");
    }
    {
        std::vector<UnitFr> v2 = {fr_one(), fr_zero()};
        const UnitFr exp1 = eval_2d_mle_bruteforce(v2, 1U, 2U, u_1, {});
        require_true(unit_eval_public_sentinel_ctx(tables, ctx, kPubOneCol0, 1U, 2U, u_1, {}) == exp1,
                     "kPubOneCol0");
        std::vector<UnitFr> m82(8U * 2U, fr_zero());
        for (std::uint32_t t = 0; t < 8U; ++t) m82[t * 2U + 0U] = fr_one();
        const UnitFr exp2 = eval_2d_mle_bruteforce(m82, 8U, 2U, u_1, u_t);
        require_true(unit_eval_public_sentinel_ctx(tables, ctx, kPubOnesTCol0, 8U, 2U, u_1, u_t) == exp2,
                     "kPubOnesTCol0");
    }
    // 4. Parameterized kPubCausalMask (4x4), kPubRmsTarget (1x8, D=16), kPubRope* (8x16, HD=8)
    {
        std::vector<UnitFr> cm(16U, fr_zero());
        for (std::uint32_t r = 0; r < 4U; ++r)
            for (std::uint32_t c = 0; c <= r; ++c) cm[r * 4U + c] = fr_one();
        require_true(
            unit_eval_public_sentinel_ctx(tables, ctx, kPubCausalMask, 4U, 4U, u_s2, u_s1) ==
                eval_2d_mle_bruteforce(cm, 4U, 4U, u_s2, u_s1),
            "parameterized kPubCausalMask(4x4)");

        const UnitFr got_rms =
            unit_eval_public_sentinel_ctx(tables, ctx, kPubRmsTarget, 1U, 8U, u_t, {});
        const UnitFr exp_rms = unit_fr_from_u128(static_cast<unsigned __int128>(16U) << 66);
        require_true(got_rms == exp_rms, "parameterized kPubRmsTarget(D=16)");

        std::vector<UnitFr> cos_m(8U * 16U), sinf_m(8U * 16U), sini_m(8U * 16U);
        for (std::uint32_t r = 0; r < 8U; ++r) {
            const std::uint32_t pos = r % 4U;
            for (std::uint32_t c = 0; c < 16U; ++c) {
                const std::uint32_t lane = c % 4U;
                const bool second = ((c / 4U) & 1U) != 0U;
                const UnitFr cv = rope.cos_fr[pos * 4U + lane];
                const UnitFr sv = rope.sin_fr[pos * 4U + lane];
                cos_m[r * 16U + c] = cv;
                sinf_m[r * 16U + c] = second ? sv : fr_neg(sv);
                sini_m[r * 16U + c] = second ? fr_neg(sv) : sv;
            }
        }
        require_true(unit_eval_public_sentinel_ctx(tables, ctx, kPubRopeCos, 8U, 16U, u_d, u_t) ==
                         eval_2d_mle_bruteforce(cos_m, 8U, 16U, u_d, u_t),
                     "parameterized kPubRopeCos");
        require_true(unit_eval_public_sentinel_ctx(tables, ctx, kPubRopeSinFwd, 8U, 16U, u_d, u_t) ==
                         eval_2d_mle_bruteforce(sinf_m, 8U, 16U, u_d, u_t),
                     "parameterized kPubRopeSinFwd");
        require_true(unit_eval_public_sentinel_ctx(tables, ctx, kPubRopeSinInv, 8U, 16U, u_d, u_t) ==
                         eval_2d_mle_bruteforce(sini_m, 8U, 16U, u_d, u_t),
                     "parameterized kPubRopeSinInv");
    }

    // 5. v1.0 context MUST reject v1.1 sentinels.
    const UnitEvalContext ctx10 = UnitEvalContext::for_v10(1U);
    for (std::uint32_t sid = kPubOneHotTargets; sid <= kPubOnesTCol0; ++sid) {
        require_reject_code(
            [&]() { (void)unit_eval_public_sentinel_ctx(tables, ctx10, sid, 1U, 2U, u_1, {}); },
            "ERR_UNKNOWN_TENSOR_ID", "v1.0 rejects v1.1 sentinel");
    }

    // 6. Parameterized VIEW_HEAD_SLICE (B=2, S=4, H=2, HD=8) brute-force MLE parity.
    {
        UnitTensorMeta parent{};
        parent.tensor_id = 10U;
        parent.layout_kind = static_cast<std::uint8_t>(UnitLayoutKind::Padded2D);
        parent.logical_rows = 8U;
        parent.logical_cols = 16U;
        parent.phys_rows = 8U;
        parent.phys_cols = 16U;
        std::vector<UnitFr> P(8U * 16U);
        for (std::size_t i = 0; i < P.size(); ++i) P[i] = fr_from_u64(100ULL + i);
        const std::vector<UnitFr> uc = fs.challenge("hs.uc", 3U);  // HD=8
        const std::vector<UnitFr> ur = fs.challenge("hs.ur", 2U);  // S=4
        for (std::uint32_t b = 0; b < 2U; ++b) {
            for (std::uint32_t h = 0; h < 2U; ++h) {
                std::vector<UnitFr> sl(4U * 8U);
                for (std::uint32_t s = 0; s < 4U; ++s)
                    for (std::uint32_t d = 0; d < 8U; ++d)
                        sl[s * 8U + d] = P[(b * 4U + s) * 16U + (h * 8U + d)];
                const UnitResolvedViewOpening res = unit_resolve_view_opening_ctx(
                    view_head_slice(10U, b, h, false), parent, 4U, 8U, uc, ur, ctx);
                const UnitFr got = eval_2d_mle_bruteforce(P, 8U, 16U, res.p_col, res.p_row);
                const UnitFr exp = eval_2d_mle_bruteforce(sl, 4U, 8U, uc, ur);
                require_true(got == exp, "parameterized VIEW_HEAD_SLICE parity");
            }
        }
    }
    std::cout << "CPU_S2_SENTINELS_AND_VIEWS_ACCEPT\n";
}

void test_s2_schedules() {
    auto verify_cfg = [](const UnitS2Config& cfg, const char* name) {
        cfg.validate_bounds();
        const std::uint32_t expected_total = count_s2_unit_records(cfg);
        std::uint32_t next_tid = cfg.boundary_count();
        std::uint32_t next_seq = 0U;

        const UnitS2StageSchedule emb = build_s2_embed_schedule(cfg, next_tid, next_seq);
        require_true(emb.records.size() == 1U && emb.records[0].record_type == kRecEmbedRowSelect,
                     "embed stage must emit 1 REC_EMBED_ROW_SELECT");

        std::uint32_t boundary_links = 0U;
        for (std::uint32_t l = 0; l < cfg.num_layers; ++l) {
            const UnitS2StageSchedule stg = build_s2_layer_schedule(cfg, l, next_tid, next_seq);
            require_true(!stg.records.empty(), "layer stage non-empty");
            if (l + 1U < cfg.num_layers) {
                const auto& last = stg.records.back();
                require_true(last.record_type == kRecLayerBoundary &&
                                 last.lb_left_layer == l && last.lb_right_layer == l + 1U &&
                                 last.lb_fwd_tid == cfg.tid_h(l + 1U) &&
                                 last.lb_bwd_tid == cfg.tid_gh(l + 1U),
                             "layer stage ends with REC_LAYER_BOUNDARY");
                ++boundary_links;
            }
        }
        require_true(boundary_links == cfg.num_layers - 1U, "L-1 boundary links");

        const UnitS2StageSchedule head =
            build_s2_head_ce_schedule(cfg, 655360LL, next_tid, next_seq);
        require_true(!head.records.empty(), "head_ce stage non-empty");
        require_true(next_seq == expected_total, "count_s2_unit_records exact match");
        std::cout << "CPU_S2_SCHEDULE_" << name << "_ACCEPT layers=" << cfg.num_layers
                  << " boundaries=" << cfg.boundary_count()
                  << " total_tensors=" << next_tid
                  << " total_records=" << next_seq << '\n';
    };

    verify_cfg(make_tiny_cfg(2U), "TINY2");

    UnitS2Config mid{};
    mid.num_layers = 2U;
    mid.batch_size = 1U;
    mid.seq_len = 64U;
    mid.hidden_dim = 256U;
    mid.ffn_dim = 688U;
    mid.num_heads = 4U;
    mid.head_dim = 64U;
    mid.lora_rank = 8U;
    mid.vocab_size = 1024U;
    mid.rms_eps_den_raw = UnitS2Config::default_rms_eps_den_raw(mid.hidden_dim);
    mid.attn_scale_q = UnitS2Config::expected_attn_scale_q(mid.head_dim);
    verify_cfg(mid, "MID2");

    UnitS2Config sheared{};
    sheared.num_layers = 24U;
    sheared.batch_size = 1U;
    sheared.seq_len = 64U;
    sheared.hidden_dim = 2048U;
    sheared.ffn_dim = 5504U;
    sheared.num_heads = 16U;
    sheared.head_dim = 128U;
    sheared.lora_rank = 8U;
    sheared.vocab_size = 32000U;
    sheared.rms_eps_den_raw = UnitS2Config::default_rms_eps_den_raw(sheared.hidden_dim);
    sheared.attn_scale_q = UnitS2Config::expected_attn_scale_q(sheared.head_dim);
    verify_cfg(sheared, "SHEARED13B_24L");
}

void test_embed_boundary_and_eviction_cpu() {
    // Pure-CPU honest prove + verify + tamper test for REC_EMBED_ROW_SELECT (with
    // repeated token_ids!), REC_LAYER_BOUNDARY, stage flush, and eviction enforcement.
    const UnitS2Config cfg = make_tiny_cfg(2U);
    const std::uint32_t T = cfg.total_tokens();  // 4
    const std::uint32_t D = cfg.hidden_dim;      // 16
    const std::uint32_t V = cfg.vocab_size;      // 6
    const std::uint32_t Vp = unit_next_pow2_u32(V);  // 8

    const std::vector<UnitG1Affine> G_col =
        derive_safe_generators(kGeneratorSuiteSha256TaiCofactorV1, "hyrax-col", 64U);
    const UnitG1Affine U_ipa =
        derive_safe_generator(kGeneratorSuiteSha256TaiCofactorV1, "hyrax-ipa-u", 0ULL);

    // Build real W_EMBED (Vp x D, zero-padded rows [V..Vp-1]) and H[0] (T x D).
    const std::vector<std::uint32_t> token_ids = {5U, 2U, 5U, 0U};  // token 5 repeated!
    std::vector<UnitFr> w_emb(Vp * D, fr_zero());
    for (std::uint32_t v = 0; v < V; ++v) {
        for (std::uint32_t c = 0; c < D; ++c) {
            w_emb[v * D + c] = unit_fr_from_i64(static_cast<std::int64_t>((v + 1) * 100 + c - 50));
        }
    }
    std::vector<UnitFr> h0(T * D, fr_zero());
    for (std::uint32_t t = 0; t < T; ++t) {
        const std::uint32_t v = token_ids[t];
        for (std::uint32_t c = 0; c < D; ++c) h0[t * D + c] = w_emb[v * D + c];
    }

    auto commit_rows_cpu = [&](const std::vector<UnitFr>& mat,
                               std::uint32_t rows,
                               std::uint32_t cols) {
        std::vector<UnitG1Affine> out(rows);
        std::vector<UnitG1Affine> g_sub(G_col.begin(), G_col.begin() + cols);
        for (std::uint32_t r = 0; r < rows; ++r) {
            std::vector<UnitFr> sc(mat.begin() + r * cols, mat.begin() + (r + 1U) * cols);
            out[r] = g1_msm(g_sub, sc);
        }
        return out;
    };

    UnitStatementV11 st{};
    st.scope_flags = kUnitScopeFlagSynthWeights;
    st.cfg = cfg;
    st.model_revision = "tiny-embed-test";
    st.token_ids = token_ids;
    st.targets = {1U, 2U, 3U, 4U};
    st.loss_mean_q = 12345LL;
    const auto metas = unit_expected_v11_boundaries(cfg);
    st.boundaries.resize(metas.size());
    for (std::size_t i = 0; i < metas.size(); ++i) {
        st.boundaries[i].meta = metas[i];
        st.boundaries[i].row_commitments.assign(metas[i].phys_rows, G_col[0]);
    }
    st.boundaries[0].row_commitments = commit_rows_cpu(w_emb, Vp, D);
    st.boundaries[3].row_commitments = commit_rows_cpu(h0, T, D);

    const std::vector<std::uint8_t> st_bytes = st.serialize();
    const std::array<std::uint8_t, 32> st_sha = unit_sha256_bytes(st_bytes.data(), st_bytes.size());

    // Build honest REC_EMBED_ROW_SELECT (seq=0) + REC_COMMIT_TENSOR (seq=1) + REC_LAYER_BOUNDARY (seq=2).
    UnitTranscript pfs;
    pfs.absorb("statement.sha256", st_sha.data(), st_sha.size());

    auto make_frame = [](std::uint16_t type, std::uint32_t seq,
                         const std::vector<std::uint8_t>& payload) {
        UnitByteWriter w;
        UnitRecordFrameHeader h{};
        h.record_type = type;
        h.record_flags = 0U;
        h.seq_idx = seq;
        h.payload_len = static_cast<std::uint32_t>(payload.size());
        h.serialize(w);
        w.write_bytes(payload.data(), payload.size());
        return w.buf;
    };

    // Frame 0: REC_EMBED_ROW_SELECT
    std::vector<std::uint8_t> frame0;
    {
        UnitByteWriter rh;
        rh.write_u16(kRecEmbedRowSelect);
        rh.write_u32(0U);
        pfs.absorb("rec.hdr", rh.buf.data(), rh.buf.size());

        UnitByteWriter mw;
        mw.write_u32(0U);
        mw.write_u32(3U);
        mw.write_u32(T);
        mw.write_u32(D);
        mw.write_u32(V);
        pfs.absorb("embed.meta", mw.buf.data(), mw.buf.size());

        UnitByteWriter tw;
        for (std::uint32_t tok : token_ids) tw.write_u32(tok);
        const auto tok_sha = unit_sha256_bytes(tw.buf.data(), tw.buf.size());
        pfs.absorb("embed.tokens_sha256", tok_sha.data(), tok_sha.size());

        const std::vector<UnitFr> r_pos = pfs.challenge("embed.r_pos", unit_log2_pow2(T));
        const std::vector<UnitFr> r_col = pfs.challenge("embed.r_col", unit_log2_pow2(D));
        const std::vector<UnitFr> w_pos = unit_mle_weights(r_pos);

        // Compute aggregated witness row: sum_t w_pos[t] * W_EMBED[token_ids[t]]
        std::vector<UnitFr> agg_row(D, fr_zero());
        for (std::uint32_t t = 0; t < T; ++t) {
            const std::uint32_t v = token_ids[t];
            for (std::uint32_t c = 0; c < D; ++c) {
                agg_row[c] = fr_add(agg_row[c], fr_mul(w_pos[t], w_emb[v * D + c]));
            }
        }

        UnitByteWriter out_tgt;
        out_tgt.write_u32(3U);
        const UnitIpaProof open_out = unit_ipa_prove_cpu(
            pfs, "embed.open_out", out_tgt.buf.data(), out_tgt.buf.size(),
            h0, T, D, r_col, r_pos, G_col, U_ipa);

        UnitByteWriter emb_tgt;
        static const char kAggPrefix[] = "embed.agg";
        emb_tgt.write_bytes(kAggPrefix, sizeof(kAggPrefix) - 1U);
        emb_tgt.write_u32(0U);
        const UnitIpaProof open_emb = unit_ipa_prove_cpu(
            pfs, "embed.open_emb", emb_tgt.buf.data(), emb_tgt.buf.size(),
            agg_row, 1U, D, r_col, {}, G_col, U_ipa);

        require_true(open_out.claim == open_emb.claim, "honest embed claims match");

        UnitByteWriter pw;
        pw.write_bytes(mw.buf.data(), mw.buf.size());
        const auto wire_out = unit_ipa_serialize(open_out);
        const auto wire_emb = unit_ipa_serialize(open_emb);
        pw.write_bytes(wire_out.data(), wire_out.size());
        pw.write_bytes(wire_emb.data(), wire_emb.size());
        frame0 = make_frame(kRecEmbedRowSelect, 0U, pw.buf);
    }

    // Frame 1: REC_COMMIT_TENSOR (layer 0 local intermediate tid = boundary_count)
    std::vector<std::uint8_t> frame1;
    const std::uint32_t local_tid = cfg.boundary_count();
    {
        UnitTensorDecl d{};
        d.meta.tensor_id = local_tid;
        d.meta.role_id = kRoleAct;
        d.meta.layer_idx = 0U;
        d.meta.layout_kind = static_cast<std::uint8_t>(UnitLayoutKind::Padded2D);
        d.meta.logical_rows = 1U;
        d.meta.logical_cols = 2U;
        d.meta.phys_rows = 1U;
        d.meta.phys_cols = 2U;
        d.row_commitments = {G_col[0]};

        UnitByteWriter pw;
        d.serialize(pw);
        frame1 = make_frame(kRecCommitTensor, 1U, pw.buf);
    }

    // Frame 2: REC_LAYER_BOUNDARY (layer 0 -> layer 1)
    std::vector<std::uint8_t> frame2;
    {
        UnitByteWriter pw;
        pw.write_u32(0U);
        pw.write_u32(1U);
        pw.write_u32(cfg.tid_h(1U));
        pw.write_u32(cfg.tid_h(1U));
        pw.write_u32(cfg.tid_gh(1U));
        pw.write_u32(cfg.tid_gh(1U));
        frame2 = make_frame(kRecLayerBoundary, 2U, pw.buf);
    }

    // Verify honest frames in both batched and --no-batch-ipa modes + test stage eviction!
    for (bool batch_ipa : {true, false}) {
        UnitRecordVerifierSession sess(st_sha, st, G_col, U_ipa, batch_ipa);
        UnitByteReader r0(frame0.data(), frame0.size());
        sess.verify_next_frame(r0, nullptr);
        sess.flush_v11_stage_and_evict(0U);

        UnitByteReader r1(frame1.data(), frame1.size());
        sess.verify_next_frame(r1, nullptr);
        UnitByteReader r2(frame2.data(), frame2.size());
        sess.verify_next_frame(r2, nullptr);
        sess.flush_v11_stage_and_evict(1U);

        // After evicting stage 1, referencing local_tid MUST fail with ERR_UNKNOWN_TENSOR_ID!
        UnitByteWriter bad_aff_p;
        bad_aff_p.write_u32(1U);
        bad_aff_p.write_u32(2U);
        bad_aff_p.write_u16(1U);
        bad_aff_p.write_u16(0U);
        bad_aff_p.write_fr(fr_zero());
        bad_aff_p.write_fr(fr_one());
        view_direct(local_tid).serialize(bad_aff_p);
        const auto bad_frame3 = make_frame(kRecAffineEqual, 3U, bad_aff_p.buf);
        UnitByteReader r3(bad_frame3.data(), bad_frame3.size());
        require_reject_code(
            [&]() { sess.verify_next_frame(r3, nullptr); },
            "ERR_UNKNOWN_TENSOR_ID", "evicted layer-local tid rejected");
    }

    // Tamper 1: corrupt H[0] row commitment -> REC_EMBED_ROW_SELECT MUST reject!
    {
        UnitStatementV11 bad_st = st;
        bad_st.boundaries[3].row_commitments[2] = G_col[5];
        UnitRecordVerifierSession sess(st_sha, bad_st, G_col, U_ipa, true);
        UnitByteReader r0(frame0.data(), frame0.size());
        require_reject_code(
            [&]() {
                sess.verify_next_frame(r0, nullptr);
                sess.flush_v11_stage_and_evict(0U);
            },
            "ERR_OPENING_REJECTED", "tampered H[0] row commitment in REC_EMBED_ROW_SELECT");
    }

    // Tamper 2: mismatched fwd_left_tid != fwd_right_tid in REC_LAYER_BOUNDARY -> REJECT!
    {
        UnitByteWriter pw;
        pw.write_u32(0U);
        pw.write_u32(1U);
        pw.write_u32(cfg.tid_h(1U));
        pw.write_u32(cfg.tid_h(2U));  // mismatch!
        pw.write_u32(cfg.tid_gh(1U));
        pw.write_u32(cfg.tid_gh(1U));
        const auto bad_lb = make_frame(kRecLayerBoundary, 0U, pw.buf);
        UnitRecordVerifierSession sess(st_sha, st, G_col, U_ipa, true);
        UnitByteReader r(bad_lb.data(), bad_lb.size());
        require_reject_code(
            [&]() { sess.verify_next_frame(r, nullptr); },
            "ERR_UNEXPECTED_RECORD", "mismatched REC_LAYER_BOUNDARY fwd tids");
    }
    std::cout << "CPU_S2_EMBED_BOUNDARY_EVICTION_ACCEPT\n";
}

}  // namespace

int main() {
    try {
        test_s2_tables_and_rope();
        test_v11_statement_and_bounds();
        test_s2_sentinels_and_views();
        test_s2_schedules();
        test_embed_boundary_and_eviction_cpu();
        std::cout << "UNIT_S2_CPU_ACCEPT\n";
        return 0;
    } catch (const std::exception& err) {
        std::cerr << "UNIT_S2_CPU_REJECT " << err.what() << '\n';
        return 1;
    }
}
