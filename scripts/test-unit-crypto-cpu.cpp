#include "unit-bls12-381.hpp"
#include "unit-ipa.hpp"
#include "unit-prf.hpp"
#include "unit-transcript.hpp"

#include <array>
#include <atomic>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

using namespace verilora_unit;

namespace {

void require_true(bool cond, const std::string& msg) {
    if (!cond) throw std::runtime_error("ASSERT FAILED: " + msg);
}

template <typename Fn>
void require_reject_code(Fn&& fn, const std::string& expected_code,
                         const std::string& label) {
    try {
        fn();
    } catch (const UnitProofError& err) {
        if (err.code() != expected_code) {
            throw std::runtime_error(
                label + ": expected " + expected_code + ", got " + err.what());
        }
        return;
    }
    throw std::runtime_error(label + ": expected rejection " + expected_code +
                             ", but succeeded");
}

void write_u16_le(std::vector<std::uint8_t>& out, std::uint16_t v) {
    out.push_back(static_cast<std::uint8_t>(v & 0xffU));
    out.push_back(static_cast<std::uint8_t>((v >> 8) & 0xffU));
}

void write_u32_le(std::vector<std::uint8_t>& out, std::uint32_t v) {
    for (int i = 0; i < 4; ++i) {
        out.push_back(static_cast<std::uint8_t>((v >> (8 * i)) & 0xffU));
    }
}

void write_i32_le(std::vector<std::uint8_t>& out, std::int32_t v) {
    write_u32_le(out, static_cast<std::uint32_t>(v));
}

void write_fr_le(std::vector<std::uint8_t>& out, const UnitFr& v) {
    std::uint8_t b[32];
    fr_to_bytes_le32(v, b);
    out.insert(out.end(), b, b + 32);
}

std::vector<std::uint8_t> make_view48(std::uint32_t tid,
                                      std::uint8_t mode,
                                      std::uint8_t flags,
                                      std::uint32_t p0,
                                      std::uint32_t p1,
                                      const UnitFr& pad_const) {
    std::vector<std::uint8_t> v;
    v.reserve(48);
    write_u32_le(v, tid);
    v.push_back(mode);
    v.push_back(flags);
    write_u16_le(v, 0);
    write_u32_le(v, p0);
    write_u32_le(v, p1);
    write_fr_le(v, pad_const);
    require_true(v.size() == 48, "view48 size");
    return v;
}

UnitFr prefix_indicator(std::size_t L, const std::vector<UnitFr>& pt) {
    const std::size_t d = pt.size();
    const std::size_t full = static_cast<std::size_t>(1) << d;
    if (L == 0) return fr_zero();
    if (L == full) return fr_one();
    const std::size_t half = full >> 1;
    const UnitFr u = pt.back();
    std::vector<UnitFr> sub(pt.begin(), pt.end() - 1);
    const UnitFr one_minus_u = fr_sub(fr_one(), u);
    if (L <= half) {
        return fr_mul(one_minus_u, prefix_indicator(L, sub));
    }
    return fr_add(one_minus_u, fr_mul(u, prefix_indicator(L - half, sub)));
}

std::array<UnitFr, 4> interp_deg3(const std::array<UnitFr, 4>& ys) {
    const UnitFr c0 = ys[0];
    const UnitFr d1_0 = fr_sub(ys[1], ys[0]);
    const UnitFr d1_1 = fr_sub(ys[2], ys[1]);
    const UnitFr d1_2 = fr_sub(ys[3], ys[2]);
    const UnitFr d2_0 = fr_sub(d1_1, d1_0);
    const UnitFr d2_1 = fr_sub(d1_2, d1_1);
    const UnitFr d3 = fr_sub(d2_1, d2_0);
    const UnitFr inv2 = fr_inv(fr_from_u64(2));
    const UnitFr inv6 = fr_inv(fr_from_u64(6));
    const UnitFr c3 = fr_mul(d3, inv6);
    const UnitFr c2 = fr_sub(fr_mul(d2_0, inv2), fr_mul(fr_from_u64(3), c3));
    const UnitFr c1 = fr_add(fr_sub(d1_0, fr_mul(d2_0, inv2)),
                             fr_mul(fr_from_u64(2), c3));
    return {{c0, c1, c2, c3}};
}

UnitFr eval_deg3(const std::array<UnitFr, 4>& cs, const UnitFr& t) {
    UnitFr acc = fr_zero();
    for (int i = 3; i >= 0; --i) {
        acc = fr_add(fr_mul(acc, t), cs[static_cast<std::size_t>(i)]);
    }
    return acc;
}

void test_canonical_and_curve_subgroup() {
    // 1. Canonical Fr boundaries: r and 0xff..ff must fail; r-1 must pass.
    const std::array<std::uint32_t, 8> r_limbs = {{
        0x00000001U, 0xffffffffU, 0xfffe5bfeU, 0x53bda402U,
        0x09a1d805U, 0x3339d808U, 0x299d7d48U, 0x73eda753U}};
    std::uint8_t fr_buf[32];
    for (std::size_t i = 0; i < 8; ++i) {
        fr_buf[4 * i + 0] = static_cast<std::uint8_t>(r_limbs[i] & 0xffU);
        fr_buf[4 * i + 1] = static_cast<std::uint8_t>((r_limbs[i] >> 8) & 0xffU);
        fr_buf[4 * i + 2] = static_cast<std::uint8_t>((r_limbs[i] >> 16) & 0xffU);
        fr_buf[4 * i + 3] = static_cast<std::uint8_t>((r_limbs[i] >> 24) & 0xffU);
    }
    require_reject_code([&]() { (void)fr_from_bytes_le32(fr_buf); },
                        "ERR_NONCANONICAL_FR", "Fr == r");
    fr_buf[0] = 0x00U;  // r - 1
    const UnitFr r_minus_1 = fr_from_bytes_le32(fr_buf);
    require_true(fr_add(r_minus_1, fr_one()) == fr_zero(), "(r-1) + 1 == 0");
    std::memset(fr_buf, 0xff, 32);
    require_reject_code([&]() { (void)fr_from_bytes_le32(fr_buf); },
                        "ERR_NONCANONICAL_FR", "Fr == 0xff..ff");

    // 2. Canonical Fp boundaries: p and 0xff..ff must fail; p-1 must pass.
    const std::array<std::uint32_t, 12> p_limbs = {{
        0xffffaaabU, 0xb9feffffU, 0xb153ffffU, 0x1eabfffeU,
        0xf6b0f624U, 0x6730d2a0U, 0xf38512bfU, 0x64774b84U,
        0x434bacd7U, 0x4b1ba7b6U, 0x397fe69aU, 0x1a0111eaU}};
    std::uint8_t fp_buf[48];
    for (std::size_t i = 0; i < 12; ++i) {
        fp_buf[4 * i + 0] = static_cast<std::uint8_t>(p_limbs[i] & 0xffU);
        fp_buf[4 * i + 1] = static_cast<std::uint8_t>((p_limbs[i] >> 8) & 0xffU);
        fp_buf[4 * i + 2] = static_cast<std::uint8_t>((p_limbs[i] >> 16) & 0xffU);
        fp_buf[4 * i + 3] = static_cast<std::uint8_t>((p_limbs[i] >> 24) & 0xffU);
    }
    require_reject_code([&]() { (void)fp_from_bytes_le48(fp_buf); },
                        "ERR_NONCANONICAL_FP", "Fp == p");
    fp_buf[0] = 0xaaU;  // p - 1
    const UnitFp p_minus_1 = fp_from_bytes_le48(fp_buf);
    require_true(fp_add(p_minus_1, fp_one()) == fp_zero(), "(p-1) + 1 == 0");

    // 3. Infinity sentinel (0, 0) & standard generator G.
    std::uint8_t g1_buf[96];
    std::memset(g1_buf, 0, 96);
    const UnitG1Affine inf = g1_from_bytes_aff96(g1_buf);
    require_true(inf.infinity, "(0,0) decodes to infinity");

    const UnitG1Affine gen = g1_generator();
    require_true(g1_is_on_curve(gen), "G on curve");
    require_true(g1_is_in_subgroup(gen), "G in prime-order subgroup");
    g1_to_bytes_aff96(gen, g1_buf);
    require_true(g1_from_bytes_aff96(g1_buf) == gen, "G round-trip");

    // 4. Off-curve point (1, 1): 1^2 != 1^3 + 4.
    UnitG1Affine off_curve{fp_one(), fp_one(), false};
    require_true(!g1_is_on_curve(off_curve), "(1,1) off curve");
    g1_to_bytes_aff96(off_curve, g1_buf);
    require_reject_code([&]() { (void)g1_from_bytes_aff96(g1_buf); },
                        "ERR_POINT_NOT_ON_CURVE", "off-curve (1,1)");

    // 5. Order-3 non-subgroup point (0, 2): 2^2 == 0^3 + 4, NOT in G1_r.
    UnitFp two_fp{};
    two_fp.limbs[0] = 2U;
    UnitG1Affine order3{fp_zero(), two_fp, false};
    require_true(g1_is_on_curve(order3), "(0,2) is on curve");
    require_true(!g1_is_in_subgroup(order3), "(0,2) is NOT in subgroup");
    g1_to_bytes_aff96(order3, g1_buf);
    require_reject_code([&]() { (void)g1_from_bytes_aff96(g1_buf); },
                        "ERR_POINT_NOT_IN_SUBGROUP", "order-3 (0,2)");

    // Also verify Montgomery-Jacobian checker rejects (0, 2) and (1, 1).
    std::uint32_t jx[12], jy[12], jz[12];
    g1_to_mont_jacobian(order3, jx, jy, jz);
    require_reject_code([&]() { (void)g1_from_mont_jacobian_checked(jx, jy, jz); },
                        "ERR_POINT_NOT_IN_SUBGROUP", "Jacobian order-3 (0,2)");
    g1_to_mont_jacobian(off_curve, jx, jy, jz);
    require_reject_code([&]() { (void)g1_from_mont_jacobian_checked(jx, jy, jz); },
                        "ERR_POINT_NOT_ON_CURVE", "Jacobian off-curve (1,1)");
    g1_to_mont_jacobian(gen, jx, jy, jz);
    require_true(g1_from_mont_jacobian_checked(jx, jy, jz) == gen,
                 "Jacobian G round-trip");

    // 5b. Canonical Montgomery-Jacobian infinity encoding (0, Fp_ONE_mont, 0) only;
    //     reject malformed (X, Y, 0) tuples such as (7, 9, 0) and (0, 0, 0).
    g1_to_mont_jacobian(g1_infinity(), jx, jy, jz);
    require_true(g1_from_mont_jacobian_checked(jx, jy, jz).infinity,
                 "Jacobian canonical infinity round-trip");
    std::uint32_t zero_limbs[12] = {};
    require_reject_code(
        [&]() { (void)g1_from_mont_jacobian_checked(zero_limbs, zero_limbs, zero_limbs); },
        "ERR_POINT_NOT_ON_CURVE", "Jacobian (0, 0, 0) non-canonical infinity");
    std::uint32_t bad_x[12] = {7U};
    std::uint32_t bad_y[12] = {9U};
    require_reject_code(
        [&]() { (void)g1_from_mont_jacobian_checked(bad_x, bad_y, zero_limbs); },
        "ERR_POINT_NOT_ON_CURVE", "Jacobian (7, 9, 0) malformed infinity");
    require_reject_code(
        [&]() { (void)g1_from_mont_jacobian_checked(bad_x, jy, zero_limbs); },
        "ERR_POINT_NOT_ON_CURVE", "Jacobian (7, Fp_ONE_mont, 0) malformed infinity");

    // 6. Cofactor point (G + (0, 2)): has order 3r, on curve, NOT in subgroup.
    const UnitG1Affine cofactor_pt = g1_add(gen, order3);
    require_true(g1_is_on_curve(cofactor_pt), "G+(0,2) on curve");
    require_true(!g1_is_in_subgroup(cofactor_pt), "G+(0,2) NOT in subgroup");
    g1_to_bytes_aff96(cofactor_pt, g1_buf);
    require_reject_code([&]() { (void)g1_from_bytes_aff96(g1_buf); },
                        "ERR_POINT_NOT_IN_SUBGROUP", "order-3r G+(0,2)");

    // 7. Parallel batch Montgomery-Jacobian conversion (count = 256 >= 128):
    //    honest round-trip + worker-thread rejection for off-curve, non-subgroup,
    //    and malformed Z=0 infinity injected at index 200.
    {
        const std::size_t batch_n = 256;
        std::vector<UnitG1Affine> expected(batch_n);
        std::vector<UnitMontJacobian> packed(batch_n);
        UnitG1Affine cur = gen;
        for (std::size_t i = 0; i < batch_n; ++i) {
            expected[i] = (i % 17 == 0) ? g1_infinity() : cur;
            g1_to_mont_jacobian(expected[i], packed[i].x.data(),
                                packed[i].y.data(), packed[i].z.data());
            cur = g1_add(cur, gen);
        }
        const std::vector<UnitG1Affine> decoded =
            g1_batch_from_mont_jacobian_checked(packed);
        require_true(decoded == expected,
                     "parallel batch Mont-Jacobian round-trip (n=256)");

        std::vector<UnitMontJacobian> bad_off = packed;
        g1_to_mont_jacobian(off_curve, bad_off[200].x.data(),
                            bad_off[200].y.data(), bad_off[200].z.data());
        require_reject_code(
            [&]() { (void)g1_batch_from_mont_jacobian_checked(bad_off); },
            "ERR_POINT_NOT_ON_CURVE", "parallel batch off-curve at index 200");

        std::vector<UnitMontJacobian> bad_sub = packed;
        g1_to_mont_jacobian(order3, bad_sub[200].x.data(),
                            bad_sub[200].y.data(), bad_sub[200].z.data());
        require_reject_code(
            [&]() { (void)g1_batch_from_mont_jacobian_checked(bad_sub); },
            "ERR_POINT_NOT_IN_SUBGROUP", "parallel batch order-3 at index 200");

        std::vector<UnitMontJacobian> bad_inf = packed;
        bad_inf[200].x.fill(0U);
        bad_inf[200].y.fill(0U);
        bad_inf[200].z.fill(0U);
        bad_inf[200].x[0] = 7U;
        require_reject_code(
            [&]() { (void)g1_batch_from_mont_jacobian_checked(bad_inf); },
            "ERR_POINT_NOT_ON_CURVE", "parallel batch malformed Z=0 at index 200");

        // Parallel aff96 batch decoder (count = 256 >= 128): honest + malformed at index 200.
        std::vector<std::uint8_t> aff_bytes(batch_n * 96U);
        for (std::size_t i = 0; i < batch_n; ++i) {
            g1_to_bytes_aff96(expected[i], aff_bytes.data() + i * 96U);
        }
        require_true(g1_batch_from_bytes_aff96(aff_bytes.data(), batch_n) == expected,
                     "parallel batch aff96 round-trip (n=256)");
        std::vector<std::uint8_t> bad_aff = aff_bytes;
        g1_to_bytes_aff96(order3, bad_aff.data() + 200U * 96U);
        require_reject_code(
            [&]() { (void)g1_batch_from_bytes_aff96(bad_aff.data(), batch_n); },
            "ERR_POINT_NOT_IN_SUBGROUP", "parallel batch aff96 order-3 at index 200");
        std::vector<std::uint8_t> bad_aff_off = aff_bytes;
        bad_aff_off[200U * 96U] ^= 1U;
        require_reject_code(
            [&]() { (void)g1_batch_from_bytes_aff96(bad_aff_off.data(), batch_n); },
            "ERR_POINT_NOT_ON_CURVE", "parallel batch aff96 off-curve at index 200");
    }

    std::cout << "CPU_CURVE_SUBGROUP_ACCEPT\n";
}

void test_safe_generators_kat() {
    struct GenKat {
        const char* family;
        std::uint64_t index;
        std::uint32_t expected_c;
        const char* x_hex;
        const char* y_hex;
    };
    const GenKat kats[4] = {
        {"hyrax-col", 0, 0,
         "0x08bcd2034f0ef20662dc4f52e299a617aa0869255a491fca3d992984d55ddaec2dd94d9512ef280d2cce8dff291fad44",
         "0x03595273fc59e8dee13d2b7c033a93bbe77f3b51b93129974c67ee32df7b415b8ba9e71e20902f620dd6e86c79c19f79"},
        {"hyrax-col", 1, 0,
         "0x05cf4a241a0b93d1e384f547dec9e1e9573087c4dfc17ab449648a9a26c347eef7623e2dd959fd98f6d17c9e40174f91",
         "0x000f992c43b4ebe23dd86a346fe4427f8c7aee721c2c64c6fd5ef4a46d88af3d668baf83fb8416e77e9640290a64a7db"},
        {"hyrax-ipa-u", 0, 0,
         "0x1635b18ec3e365ecfc723c72e89ebd853c85a1fb48d8288c193b0e95fbb97ee3443092b8229a7d9354ab300e423b5305",
         "0x089432b534f3c0e48fc9045e7645e9e862fe08ca40f66dfec9ae726547d27397783dca48832011c371eaab47f4d52269"},
        {"hyrax-blind", 0, 2,
         "0x127e830598335a01b807150213d6eb72d62b6e905b77a38169da9165f304b9f00e3b4869e54d4192304c9d1ab116673d",
         "0x17d5f1e21c3ab3583e1f612168160423c0cc480ebe98d184e39fe4ec49d6e2b6c3f24f9391566ae88bdc8bd5a8ddf4db"},
    };
    for (const GenKat& k : kats) {
        std::uint32_t c = 999999U;
        const UnitG1Affine pt = derive_safe_generator(
            kGeneratorSuiteSha256TaiCofactorV1, k.family, k.index, &c);
        require_true(c == k.expected_c, std::string(k.family) + " hit counter");
        require_true(fp_to_hex(pt.x) == k.x_hex, std::string(k.family) + " x");
        require_true(fp_to_hex(pt.y) == k.y_hex, std::string(k.family) + " y");
        require_true(g1_is_in_subgroup(pt), std::string(k.family) + " subgroup");
    }
    require_reject_code(
        []() { (void)derive_safe_generator(0, "hyrax-col", 0); },
        "ERR_UNSUPPORTED_GENERATOR_SUITE", "suite 0");
    require_reject_code(
        []() { (void)derive_safe_generator(2, "hyrax-col", 0); },
        "ERR_UNSUPPORTED_GENERATOR_SUITE", "suite 2");
    require_reject_code(
        []() { (void)derive_safe_generators_range(1, "", 0, 0); },
        "ERR_BOUNDS", "empty tag with count=0");
    require_reject_code(
        []() { (void)derive_safe_generators_range(1, std::string(129, 'a'), 0, 0); },
        "ERR_BOUNDS", "oversized tag with count=0");

    std::cout << "CPU_SAFE_GENERATORS_KAT_ACCEPT\n";
}

void test_primitive_fs_kat() {
    UnitTranscript fs;
    require_true(fs.digest_hex() ==
                 "c404e9298ef75d1372ac5330e8e2c7ec491b075581b0cf8703326197c58ddc15",
                 "FS init state");
    const std::uint8_t zero32[32] = {};
    fs.absorb("statement.sha256", zero32, 32);
    const std::vector<UnitFr> ch = fs.challenge("kat.sample", 2);
    require_true(fr_to_hex(ch[0]) ==
                 "0x3d429971cfc6e25650311ad410880b7a812e51ab24fdc9fa5fd447a74c306b3a",
                 "FS KAT ch[0]");
    require_true(fr_to_hex(ch[1]) ==
                 "0x0b2d46742780d131329c14c98a62f72bfe4f0f745633590ea07581edb7d2f990",
                 "FS KAT ch[1]");
    require_true(fs.digest_hex() ==
                 "6d9d5c9271725c8fe4e0d292080c232cc5812a11c53ae36918cd849cc8d89164",
                 "FS KAT final state");
    std::cout << "CPU_FS_PRIMITIVE_KAT_ACCEPT\n";
}

void test_record_level_kat_a_and_b() {
    const std::vector<UnitG1Affine> G = derive_safe_generators(
        kGeneratorSuiteSha256TaiCofactorV1, "hyrax-col", 4);
    const UnitG1Affine U = derive_safe_generator(
        kGeneratorSuiteSha256TaiCofactorV1, "hyrax-ipa-u", 0);

    // ---- Record A (seq=0): REC_AFFINE_EQUAL with VIEW_CONST_PAD ----
    const std::vector<UnitFr> src_mat = {
        fr_from_u64(1), fr_from_u64(2), fr_from_u64(3), fr_from_u64(0),
        fr_from_u64(4), fr_from_u64(5), fr_from_u64(6), fr_from_u64(0)};
    const std::vector<UnitFr> dir_mat = {
        fr_from_u64(1), fr_from_u64(2), fr_from_u64(3), fr_from_u64(7),
        fr_from_u64(4), fr_from_u64(5), fr_from_u64(6), fr_from_u64(7),
        fr_from_u64(7), fr_from_u64(7), fr_from_u64(7), fr_from_u64(7),
        fr_from_u64(7), fr_from_u64(7), fr_from_u64(7), fr_from_u64(7)};
    const std::vector<UnitG1Affine> C_src = unit_commit_rows_cpu(G, src_mat, 2, 4);
    const std::vector<UnitG1Affine> C_dir = unit_commit_rows_cpu(G, dir_mat, 4, 4);

    UnitTranscript fs_p, fs_v;
    const std::uint8_t zero32[32] = {};
    const std::vector<std::uint8_t> v_dir = make_view48(18, 0, 0, 0, 0, fr_zero());
    const std::vector<std::uint8_t> v_pad = make_view48(17, 3, 0, 4, 0, fr_from_u64(7));
    std::vector<std::uint8_t> hdr0, aff_meta, term0, term1;
    write_u16_le(hdr0, 0x0003);
    write_u32_le(hdr0, 0);
    write_u32_le(aff_meta, 4);
    write_u32_le(aff_meta, 4);
    write_u16_le(aff_meta, 2);
    write_fr_le(aff_meta, fr_zero());
    write_fr_le(term0, fr_one());
    term0.insert(term0.end(), v_dir.begin(), v_dir.end());
    write_fr_le(term1, fr_neg(fr_one()));
    term1.insert(term1.end(), v_pad.begin(), v_pad.end());

    for (UnitTranscript* fs : {&fs_p, &fs_v}) {
        fs->absorb("statement.sha256", zero32, 32);
        fs->absorb("rec.hdr", hdr0.data(), hdr0.size());
        fs->absorb("aff.meta", aff_meta.data(), aff_meta.size());
        fs->absorb("aff.term.0", term0.data(), term0.size());
        fs->absorb("aff.term.1", term1.data(), term1.size());
    }
    const std::vector<UnitFr> u_aff = fs_p.challenge("aff.u", 4);
    require_true(fs_v.challenge("aff.u", 4) == u_aff, "KAT A aff.u match");
    require_true(fr_to_hex(u_aff[0]) ==
                 "0x1be2eccb143b753ad5bc94b0734c92df73a16a423800a99d077aa8de1806263c",
                 "KAT A aff.u[0]");

    const std::vector<UnitFr> u_col_0 = {u_aff[0], u_aff[1]};
    const std::vector<UnitFr> u_row_0 = {u_aff[2], u_aff[3]};
    const std::vector<UnitFr> u_col_1 = {u_aff[0], u_aff[1]};
    const std::vector<UnitFr> u_row_1 = {u_aff[2]};

    const UnitIpaProof open0 = unit_ipa_prove_cpu(
        fs_p, "aff.t.0", v_dir.data(), v_dir.size(), dir_mat, 4, 4,
        u_col_0, u_row_0, G, U);
    const std::vector<std::uint8_t> open0_wire = unit_ipa_serialize(open0);
    const UnitIpaProof open0_dec = unit_ipa_deserialize(open0_wire.data(), open0_wire.size(), 2);
    unit_ipa_verify(fs_v, "aff.t.0", v_dir.data(), v_dir.size(), C_dir,
                    u_col_0, u_row_0, open0_dec, G, U);

    const UnitIpaProof open1 = unit_ipa_prove_cpu(
        fs_p, "aff.t.1", v_pad.data(), v_pad.size(), src_mat, 2, 4,
        u_col_1, u_row_1, G, U);
    const std::vector<std::uint8_t> open1_wire = unit_ipa_serialize(open1);
    const UnitIpaProof open1_dec = unit_ipa_deserialize(open1_wire.data(), open1_wire.size(), 2);
    unit_ipa_verify(fs_v, "aff.t.1", v_pad.data(), v_pad.size(), C_src,
                    u_col_1, u_row_1, open1_dec, G, U);

    require_true(fr_to_hex(open0.claim) ==
                 "0x6be4896500e86e0c1eb0afaf292373ac5d8746bf93571620be85002dc2de6c8b",
                 "KAT A open0.claim");
    require_true(fr_to_hex(open1.claim) ==
                 "0x6aaad766d2b9c00c64a9a051d61c376ffbe40fb51c79313d1702956d2d9c50a9",
                 "KAT A open1.claim");
    require_true(fr_to_hex(open1.a_final) ==
                 "0x4e1464e209bd59deb48e452a33aa473f601257e2b0f45fedd990976c8f5a190c",
                 "KAT A open1.a_final");
    const UnitFr eq_ext0 = fr_sub(fr_one(), u_aff[3]);
    const UnitFr chi_live = fr_mul(
        fr_mul(prefix_indicator(3, u_col_1), prefix_indicator(2, u_row_1)),
        eq_ext0);
    const UnitFr v1_eval = fr_add(
        fr_mul(eq_ext0, open1.claim),
        fr_mul(fr_from_u64(7), fr_sub(fr_one(), chi_live)));
    require_true(fr_sub(open0.claim, v1_eval) == fr_zero(), "KAT A affine eq == 0");
    require_true(fs_p.digest_hex() ==
                 "a84475c4f63fca8f85dc9951f7ab0152264f52e6f2cb6c9b20d9bda8348e804d",
                 "KAT A state");
    require_true(fs_p.state() == fs_v.state(), "KAT A prover/verifier state");

    // ---- Record B (seq=1): REC_LOOKUP_RANGE with inline inv_rows ----
    const std::vector<UnitFr> q_vec = {
        fr_from_u64(1), fr_from_u64(0), fr_from_u64(1), fr_from_u64(0)};
    const std::vector<UnitFr> m_vec = {fr_from_u64(2), fr_from_u64(2)};
    const std::vector<UnitG1Affine> C_q = unit_commit_rows_cpu(G, q_vec, 1, 4);
    const std::vector<UnitG1Affine> C_m = unit_commit_rows_cpu(G, m_vec, 1, 2);
    const std::vector<std::uint8_t> v_q = make_view48(19, 0, 0, 0, 0, fr_zero());
    const std::vector<std::uint8_t> v_m = make_view48(20, 0, 0, 0, 0, fr_zero());

    std::vector<std::uint8_t> hdr1, lu_meta;
    write_u16_le(hdr1, 0x0008);
    write_u32_le(hdr1, 1);
    write_u32_le(lu_meta, 4);
    write_u32_le(lu_meta, 2);
    write_i32_le(lu_meta, 0);
    lu_meta.insert(lu_meta.end(), v_q.begin(), v_q.end());
    lu_meta.insert(lu_meta.end(), v_m.begin(), v_m.end());

    for (UnitTranscript* fs : {&fs_p, &fs_v}) {
        fs->absorb("rec.hdr", hdr1.data(), hdr1.size());
        fs->absorb("lu.meta", lu_meta.data(), lu_meta.size());
    }
    const UnitFr beta = fs_p.challenge_one("lu.beta");
    require_true(fs_v.challenge_one("lu.beta") == beta, "KAT B beta match");
    require_true(fr_to_hex(beta) ==
                 "0x5ee6a2bf21b60085cd1b52c8d534ac0283364b21e35acece39f519b40aa529bb",
                 "KAT B lu.beta");

    std::vector<UnitFr> A_vec(4), B_vec(2);
    for (std::size_t i = 0; i < 4; ++i) A_vec[i] = fr_inv(fr_add(q_vec[i], beta));
    B_vec[0] = fr_inv(beta);
    B_vec[1] = fr_inv(fr_add(fr_one(), beta));
    const std::vector<UnitG1Affine> C_inv = unit_commit_rows_cpu(G, A_vec, 1, 4);
    for (UnitTranscript* fs : {&fs_p, &fs_v}) {
        fs->absorb_g1_aff96("lu.inv.0", C_inv[0]);
    }
    const UnitFr alpha = fs_p.challenge_one("lu.alpha");
    require_true(fs_v.challenge_one("lu.alpha") == alpha, "KAT B alpha match");
    require_true(fr_to_hex(alpha) ==
                 "0x5151c15a3049d911cb6dbed6d05490d3f36513cef2c1617040bada4b53acae5b",
                 "KAT B lu.alpha");
    const std::vector<UnitFr> u_lu = fs_p.challenge("lu.u", 2);
    require_true(fs_v.challenge("lu.u", 2) == u_lu, "KAT B u match");
    const UnitFr alpha_sq = fr_sqr(alpha);
    const UnitFr init_claim = fr_add(alpha, alpha_sq);
    for (UnitTranscript* fs : {&fs_p, &fs_v}) {
        fs->absorb_fr("lu.init-claim", init_claim);
    }

    const UnitFr C_const = fr_sub(
        alpha_sq,
        fr_add(fr_mul(B_vec[0], m_vec[0]), fr_mul(B_vec[1], m_vec[1])));
    const UnitFr two_inv = fr_inv(fr_from_u64(2));
    auto eq1 = [](const UnitFr& a, const UnitFr& b) {
        return fr_add(fr_mul(fr_sub(fr_one(), a), fr_sub(fr_one(), b)),
                      fr_mul(a, b));
    };
    auto lerp = [](const UnitFr& v0, const UnitFr& v1, const UnitFr& t) {
        return fr_add(fr_mul(v0, fr_sub(fr_one(), t)), fr_mul(v1, t));
    };

    std::array<UnitFr, 4> y_p1{};
    for (std::uint64_t ti = 0; ti < 4; ++ti) {
        const UnitFr t = fr_from_u64(ti);
        UnitFr se = fr_zero(), sa = fr_zero();
        for (std::size_t x0 = 0; x0 < 2; ++x0) {
            const UnitFr eq0 = (x0 == 0) ? fr_sub(fr_one(), u_lu[0]) : u_lu[0];
            const UnitFr At = lerp(A_vec[x0], A_vec[x0 + 2], t);
            const UnitFr St = lerp(q_vec[x0], q_vec[x0 + 2], t);
            se = fr_add(se, fr_mul(fr_mul(alpha, eq0), fr_mul(At, fr_add(St, beta))));
            sa = fr_add(sa, At);
        }
        y_p1[ti] = fr_add(fr_add(fr_mul(eq1(u_lu[1], t), se), sa),
                          fr_mul(C_const, two_inv));
    }
    const std::array<UnitFr, 4> p1 = interp_deg3(y_p1);
    require_true(fr_add(eval_deg3(p1, fr_zero()), eval_deg3(p1, fr_one())) == init_claim,
                 "KAT B round 0 sum");
    const std::vector<UnitFr> p1_vec(p1.begin(), p1.end());
    for (UnitTranscript* fs : {&fs_p, &fs_v}) fs->absorb_fr_vec("lu.round.0", p1_vec);
    const UnitFr v1_0 = fs_p.challenge_one("lu.v.0");
    require_true(fs_v.challenge_one("lu.v.0") == v1_0, "KAT B v1_0");
    const UnitFr claim1 = eval_deg3(p1, v1_0);

    const std::array<UnitFr, 2> A1 = {{lerp(A_vec[0], A_vec[2], v1_0),
                                       lerp(A_vec[1], A_vec[3], v1_0)}};
    const std::array<UnitFr, 2> S1 = {{lerp(q_vec[0], q_vec[2], v1_0),
                                       lerp(q_vec[1], q_vec[3], v1_0)}};
    const UnitFr alpha_p2 = fr_mul(alpha, eq1(u_lu[1], v1_0));
    const UnitFr inv_ratio = fr_mul(fr_from_u64(2), fr_inv(fr_from_u64(4)));

    std::array<UnitFr, 4> y_p2{};
    for (std::uint64_t ti = 0; ti < 4; ++ti) {
        const UnitFr t = fr_from_u64(ti);
        const UnitFr At = lerp(A1[0], A1[1], t);
        const UnitFr St = lerp(S1[0], S1[1], t);
        const UnitFr Bt = lerp(B_vec[0], B_vec[1], t);
        const UnitFr Tt = t;
        const UnitFr mt = lerp(m_vec[0], m_vec[1], t);
        const UnitFr eval_part = fr_add(
            fr_mul(alpha_p2, fr_mul(At, fr_add(St, beta))),
            fr_mul(fr_mul(inv_ratio, alpha_sq), fr_mul(Bt, fr_add(Tt, beta))));
        y_p2[ti] = fr_sub(fr_add(fr_mul(eq1(u_lu[0], t), eval_part), At),
                          fr_mul(inv_ratio, fr_mul(mt, Bt)));
    }
    const std::array<UnitFr, 4> p2 = interp_deg3(y_p2);
    require_true(fr_add(eval_deg3(p2, fr_zero()), eval_deg3(p2, fr_one())) == claim1,
                 "KAT B round 1 sum");
    const std::vector<UnitFr> p2_vec(p2.begin(), p2.end());
    for (UnitTranscript* fs : {&fs_p, &fs_v}) fs->absorb_fr_vec("lu.round.1", p2_vec);
    const UnitFr v2_0 = fs_p.challenge_one("lu.v.1");
    require_true(fs_v.challenge_one("lu.v.1") == v2_0, "KAT B v2_0");
    const UnitFr final_claim = eval_deg3(p2, v2_0);

    const std::vector<UnitFr> v_full = {v2_0, v1_0};
    require_true(fr_to_hex(v2_0) ==
                 "0x5f99f8a88930903b1ff0d58f88604887e05ba4c33bf9b9670302337ce7bc2139",
                 "KAT B v2_0");
    require_true(fr_to_hex(v1_0) ==
                 "0x461b7d660966ad12e07038de85989bfdd701c6d5625163b9c68e26eecf6fe9fc",
                 "KAT B v1_0");
    require_true(fr_to_hex(final_claim) ==
                 "0x232c36d5835fd96a4d02952a46ed9dd8d528855d6b158f6e41f37af46803a622",
                 "KAT B final_claim");

    const UnitFr term_A = lerp(A1[0], A1[1], v2_0);
    const UnitFr term_S = lerp(S1[0], S1[1], v2_0);
    const UnitFr term_B = lerp(B_vec[0], B_vec[1], v2_0);
    const UnitFr term_T = v2_0;
    const UnitFr term_m = lerp(m_vec[0], m_vec[1], v2_0);
    const UnitFr alpha_final = fr_mul(alpha_p2, eq1(u_lu[0], v2_0));
    const UnitFr alpha_sq_final = fr_mul(alpha_sq, eq1(u_lu[0], v2_0));
    const UnitFr terminal_lhs = fr_sub(
        fr_add(fr_add(fr_mul(alpha_final, fr_mul(term_A, fr_add(term_S, beta))),
                      fr_mul(fr_mul(inv_ratio, alpha_sq_final),
                             fr_mul(term_B, fr_add(term_T, beta)))),
               term_A),
        fr_mul(inv_ratio, fr_mul(term_m, term_B)));
    require_true(terminal_lhs == final_claim, "KAT B lookup terminal equation");

    const std::vector<UnitFr> terminal_vec = {term_A, term_S, term_B, term_T, term_m};
    for (UnitTranscript* fs : {&fs_p, &fs_v}) {
        fs->absorb_fr_vec("lu.terminal", terminal_vec);
        fs->absorb_fr("lu.final-claim", final_claim);
    }

    const std::vector<UnitFr> empty_row;
    const UnitIpaProof open_q = unit_ipa_prove_cpu(
        fs_p, "lu.open.q", v_q.data(), v_q.size(), q_vec, 1, 4,
        v_full, empty_row, G, U);
    unit_ipa_verify(fs_v, "lu.open.q", v_q.data(), v_q.size(), C_q,
                    v_full, empty_row, open_q, G, U);

    const std::string inline_tag = "inline.inv";
    const UnitIpaProof open_inv = unit_ipa_prove_cpu(
        fs_p, "lu.open.inv",
        reinterpret_cast<const std::uint8_t*>(inline_tag.data()), inline_tag.size(),
        A_vec, 1, 4, v_full, empty_row, G, U);
    unit_ipa_verify(fs_v, "lu.open.inv",
                    reinterpret_cast<const std::uint8_t*>(inline_tag.data()),
                    inline_tag.size(), C_inv, v_full, empty_row, open_inv, G, U);

    const std::vector<UnitFr> v2_vec = {v2_0};
    const UnitIpaProof open_m = unit_ipa_prove_cpu(
        fs_p, "lu.open.m", v_m.data(), v_m.size(), m_vec, 1, 2,
        v2_vec, empty_row, G, U);
    unit_ipa_verify(fs_v, "lu.open.m", v_m.data(), v_m.size(), C_m,
                    v2_vec, empty_row, open_m, G, U);

    require_true(open_q.claim == term_S && open_inv.claim == term_A && open_m.claim == term_m,
                 "KAT B opening claims match terminal");
    require_true(fr_to_hex(open_inv.a_final) ==
                 "0x38402d098e01747b316b6a9d0e2aa7ee6126335f6d9e60c16968bdc0c02c60b6",
                 "KAT B open_inv.a_final");

    for (UnitTranscript* fs : {&fs_p, &fs_v}) fs->absorb_u32_le("summary.record_count", 2);
    require_true(fs_p.state() == fs_v.state(), "KAT B final state sync");
    require_true(fs_v.digest_hex() ==
                 "ba415680a129336ec42e9ced5f6ff43d2b19d1ef57ffd108a94738f832ae79ae",
                 "KAT B final footer digest");

    std::cout << "CPU_RECORD_KAT_AB_ACCEPT transcript_digest=0x"
              << fs_v.digest_hex() << '\n';
}

void test_msm_differential() {
    const std::vector<UnitG1Affine> G = derive_safe_generators(
        kGeneratorSuiteSha256TaiCofactorV1, "hyrax-col", 96);
    UnitTranscript fs;

    // Empty input must yield infinity, and mismatched lengths must reject.
    require_true(g1_msm({}, {}).infinity, "empty MSM == infinity");
    require_reject_code(
        [&]() { (void)g1_msm({G[0]}, {}); },
        "ERR_BOUNDS", "MSM length mismatch");

    for (std::size_t n : {1UL, 2UL, 3UL, 16UL, 17UL, 64UL, 96UL}) {
        std::vector<UnitG1Affine> pts(G.begin(), G.begin() + static_cast<std::ptrdiff_t>(n));
        std::vector<UnitFr> scalars = fs.challenge("msm.test", n);
        if (n >= 4) {
            scalars[0] = fr_zero();
            pts[1] = g1_infinity();
            scalars[2] = fr_one();
            scalars[3] = fr_neg(fr_one());
        }
        const UnitG1Affine fast = g1_msm(pts, scalars);
        UnitG1Affine naive = g1_infinity();
        for (std::size_t i = 0; i < n; ++i) {
            naive = g1_add(naive, g1_mul(pts[i], scalars[i]));
        }
        require_true(fast == naive, "Pippenger MSM == naive at n=" + std::to_string(n));
    }

    // Duplicate points (small & bucketed Pippenger paths, including doubling & cancellation).
    for (std::size_t n : {8UL, 64UL}) {
        std::vector<UnitG1Affine> dup_pts(n);
        std::vector<UnitFr> dup_scalars = fs.challenge("msm.dup." + std::to_string(n), n);
        for (std::size_t i = 0; i < n; ++i) {
            dup_pts[i] = G[i % 3];
        }
        // Force identical scalars on identical points (bucket doubling) and exact negation.
        dup_pts[0] = G[0];
        dup_pts[1] = G[0];
        dup_scalars[1] = dup_scalars[0];
        dup_pts[2] = G[1];
        dup_pts[3] = G[1];
        dup_scalars[3] = fr_neg(dup_scalars[2]);

        const UnitG1Affine fast = g1_msm(dup_pts, dup_scalars);
        UnitG1Affine naive = g1_infinity();
        for (std::size_t i = 0; i < n; ++i) {
            naive = g1_add(naive, g1_mul(dup_pts[i], dup_scalars[i]));
        }
        require_true(fast == naive, "Pippenger MSM duplicate points at n=" + std::to_string(n));
    }

    // Parallel MSM chunk path (n = 5000 >= 4096) with duplicates and cancellations.
    {
        const std::size_t n = 5000;
        std::vector<UnitG1Affine> pts(n);
        std::vector<UnitFr> scalars = fs.challenge("msm.par", n);
        std::vector<UnitFr> agg(8, fr_zero());
        for (std::size_t i = 0; i < n; ++i) {
            const std::size_t g_idx = i % 8;
            pts[i] = G[g_idx];
            agg[g_idx] = fr_add(agg[g_idx], scalars[i]);
        }
        const UnitG1Affine fast = g1_msm(pts, scalars);
        UnitG1Affine expected = g1_infinity();
        for (std::size_t j = 0; j < 8; ++j) {
            expected = g1_add(expected, g1_mul(G[j], agg[j]));
        }
        require_true(fast == expected, "parallel chunked MSM matches aggregated reference");
    }

    // Also exercise window-parallel signed Pippenger path (n >= 256 and n >= 1024).
    for (std::size_t n : {300UL, 1100UL}) {
        std::vector<UnitG1Affine> pts(n);
        for (std::size_t i = 0; i < n; ++i) pts[i] = G[i % G.size()];
        std::vector<UnitFr> scalars = fs.challenge("msm.signed." + std::to_string(n), n);
        scalars[0] = fr_zero();
        pts[1] = g1_infinity();
        const UnitG1Affine fast = g1_msm(pts, scalars);
        // Group scalars by unique G[k] (96 points) and verify exact sum via naive g1_mul.
        std::vector<UnitFr> grouped(G.size(), fr_zero());
        for (std::size_t i = 0; i < n; ++i) {
            if (!pts[i].infinity) {
                grouped[i % G.size()] = fr_add(grouped[i % G.size()], scalars[i]);
            }
        }
        UnitG1Affine expected = g1_infinity();
        for (std::size_t k = 0; k < G.size(); ++k) {
            expected = g1_add(expected, g1_mul(G[k], grouped[k]));
        }
        require_true(fast == expected,
                     "signed Pippenger MSM parity for n=" + std::to_string(n));
    }

    // Reject non-canonical scalar (>= r) in signed Pippenger g1_msm.
    {
        std::vector<UnitG1Affine> pts(300U, G[0]);
        std::vector<UnitFr> bad_sc(300U, fr_one());
        bad_sc[7].limbs.fill(0xffffffffU);
        require_reject_code(
            [&]() { (void)g1_msm(pts, bad_sc); },
            "ERR_NONCANONICAL_FR", "signed Pippenger non-canonical scalar");
    }

    std::cout << "CPU_MSM_DIFF_ACCEPT\n";
}

void test_ipa_layouts_and_exhaustive_tamper() {
    const std::vector<UnitG1Affine> G = derive_safe_generators(
        kGeneratorSuiteSha256TaiCofactorV1, "hyrax-col", 32);
    const UnitG1Affine U = derive_safe_generator(
        kGeneratorSuiteSha256TaiCofactorV1, "hyrax-ipa-u", 0);

    // Test LAYOUT_FLAT_FOLDED (8x4 -> phys 1x32) and LAYOUT_2D_PADDED (4x16).
    std::vector<UnitFr> mat(64);
    for (std::size_t i = 0; i < 64; ++i) {
        mat[i] = fr_from_i64(static_cast<std::int64_t>(i % 11) - 5);
    }
    const std::vector<UnitG1Affine> C_4x16 = unit_commit_rows_cpu(G, mat, 4, 16);

    UnitTranscript base_fs;
    const std::vector<UnitFr> u_col = base_fs.challenge("ipa.ucol", 4);
    const std::vector<UnitFr> u_row = base_fs.challenge("ipa.urow", 2);
    // Freeze dedicated snapshot for the 4x16 padded proof BEFORE advancing base_fs.
    const UnitTranscript padded_base_fs = base_fs;
    std::vector<UnitFr> p_col, p_row;
    unit_split_layout_point(UnitLayoutKind::Padded2D, 4, 16, u_col, u_row, p_col, p_row);
    const std::string tag = "test.4x16";

    UnitTranscript fs_p = padded_base_fs, fs_p2 = padded_base_fs, fs_v = padded_base_fs;
    const UnitIpaProof proof = unit_ipa_prove_cpu(
        fs_p, "ipa", reinterpret_cast<const std::uint8_t*>(tag.data()), tag.size(),
        mat, 4, 16, p_col, p_row, G, U);
    const UnitIpaProof proof2 = unit_ipa_prove_cpu(
        fs_p2, "ipa", reinterpret_cast<const std::uint8_t*>(tag.data()), tag.size(),
        mat, 4, 16, p_col, p_row, G, U);
    const std::vector<std::uint8_t> wire1 = unit_ipa_serialize(proof);
    const std::vector<std::uint8_t> wire2 = unit_ipa_serialize(proof2);
    require_true(wire1 == wire2 && fs_p.state() == fs_p2.state(),
                 "CPU IPA determinism");
    unit_ipa_verify(fs_v, "ipa",
                    reinterpret_cast<const std::uint8_t*>(tag.data()), tag.size(),
                    C_4x16, p_col, p_row,
                    unit_ipa_deserialize(wire1.data(), wire1.size(), 4), G, U);
    require_true(fs_p.state() == fs_v.state(), "CPU IPA 4x16 digest sync");

    // Also verify the self-deriving suite-1 wrapper matches identically.
    {
        UnitTranscript fs_suite = padded_base_fs;
        unit_ipa_verify_suite(
            kGeneratorSuiteSha256TaiCofactorV1, fs_suite, "ipa",
            reinterpret_cast<const std::uint8_t*>(tag.data()), tag.size(),
            C_4x16, p_col, p_row, proof);
        require_true(fs_suite.state() == fs_p.state(), "unit_ipa_verify_suite sync");
        UnitTranscript fs_bad_suite = padded_base_fs;
        require_reject_code(
            [&]() {
                unit_ipa_verify_suite(
                    2, fs_bad_suite, "ipa",
                    reinterpret_cast<const std::uint8_t*>(tag.data()), tag.size(),
                    C_4x16, p_col, p_row, proof);
            },
            "ERR_UNSUPPORTED_GENERATOR_SUITE", "unit_ipa_verify_suite invalid suite");
    }

    // Test LAYOUT_FLAT_FOLDED: logical (8, 4) -> phys (1, 32), plus (2, 32768) split.
    std::vector<UnitFr> mat32(mat.begin(), mat.begin() + 32);
    const std::vector<UnitG1Affine> C_1x32 = unit_commit_rows_cpu(G, mat32, 1, 32);
    const std::vector<UnitFr> u_c2 = base_fs.challenge("ff.uc", 2);
    const std::vector<UnitFr> u_r3 = base_fs.challenge("ff.ur", 3);
    const UnitTranscript flat_base_fs = base_fs;
    std::vector<UnitFr> fp_col, fp_row;
    unit_split_layout_point(UnitLayoutKind::FlatFolded, 1, 32, u_c2, u_r3, fp_col, fp_row);
    require_true(fp_col.size() == 5 && fp_row.empty(), "FlatFolded split 1x32");
    UnitTranscript ffp = flat_base_fs, ffv = flat_base_fs;
    const UnitIpaProof ff_proof = unit_ipa_prove_cpu(
        ffp, "ff", reinterpret_cast<const std::uint8_t*>(tag.data()), tag.size(),
        mat32, 1, 32, fp_col, fp_row, G, U);
    unit_ipa_verify(ffv, "ff",
                    reinterpret_cast<const std::uint8_t*>(tag.data()), tag.size(),
                    C_1x32, fp_col, fp_row, ff_proof, G, U);
    require_true(ffp.state() == ffv.state(), "FlatFolded IPA accept");

    // Multi-row FlatFolded (e.g., 1x65536 -> phys 2x32768) must be accepted.
    {
        std::vector<UnitFr> u16(16, fr_one()), u0;
        std::vector<UnitFr> pc_big, pr_big;
        unit_split_layout_point(UnitLayoutKind::FlatFolded, 2, 32768,
                                u16, u0, pc_big, pr_big);
        require_true(pc_big.size() == 15 && pr_big.size() == 1,
                     "FlatFolded 2x32768 split");
    }

    // Strict VLUNIT v1.0 Section 4.2 bounds & FlatFolded shape rejections.
    {
        std::vector<UnitFr> tmp_pc, tmp_pr;
        // FlatFolded logical 2x4 MUST be physical 1x8; physical 2x4 must reject.
        require_reject_code(
            [&]() {
                unit_split_layout_point(UnitLayoutKind::FlatFolded, 2, 4,
                                        {fr_one(), fr_one()}, {fr_one()},
                                        tmp_pc, tmp_pr);
            },
            "ERR_BOUNDS", "FlatFolded rejects phys 2x4 (must be 1x8)");
        // FlatFolded 4x16384 (E=65536) must be 2x32768, reject 4x16384.
        require_reject_code(
            [&]() {
                std::vector<UnitFr> u16(16, fr_one()), u0;
                unit_split_layout_point(UnitLayoutKind::FlatFolded, 4, 16384,
                                        u16, u0, tmp_pc, tmp_pr);
            },
            "ERR_BOUNDS", "FlatFolded rejects phys 4x16384 (must be 2x32768)");
        // phys_cols > 32768 (65536) rejected.
        require_reject_code(
            [&]() {
                std::vector<UnitFr> u16(16, fr_one()), u0;
                unit_split_layout_point(UnitLayoutKind::Padded2D, 1, 65536,
                                        u16, u0, tmp_pc, tmp_pr);
            },
            "ERR_BOUNDS", "Padded2D rejects phys_cols=65536");
        // phys_rows * phys_cols > 2^26 (4096 * 32768 = 2^27) rejected.
        require_reject_code(
            [&]() {
                std::vector<UnitFr> uc15(15, fr_one()), ur12(12, fr_one());
                unit_split_layout_point(UnitLayoutKind::Padded2D, 4096, 32768,
                                        uc15, ur12, tmp_pc, tmp_pr);
            },
            "ERR_BOUNDS", "Padded2D rejects rows*cols=2^27 > 2^26");
        // d = 16 > 15 rejected in deserialize, serialize, prove_cpu, and verify.
        std::vector<std::uint8_t> d16_buf(64 + 192 * 16, 0);
        require_reject_code(
            [&]() { (void)unit_ipa_deserialize(d16_buf.data(), d16_buf.size(), 16); },
            "ERR_BOUNDS", "deserialize rejects d=16 > 15");
        UnitIpaProof d16_pf{};
        d16_pf.L.assign(16, G[0]);
        d16_pf.R.assign(16, G[0]);
        require_reject_code(
            [&]() { (void)unit_ipa_serialize(d16_pf); },
            "ERR_RECORD_FRAMING", "serialize rejects d=16 > 15");
        require_reject_code(
            [&]() {
                UnitTranscript tv = padded_base_fs;
                std::vector<UnitFr> pc16(16, fr_one()), pr0;
                unit_ipa_verify(tv, "b", reinterpret_cast<const std::uint8_t*>(tag.data()),
                                tag.size(), C_1x32, pc16, pr0, d16_pf, G, U);
            },
            "ERR_BOUNDS", "verify rejects d=16 > 15");
        require_reject_code(
            [&]() {
                UnitTranscript tv = padded_base_fs;
                std::vector<UnitFr> pc15(15, fr_one()), pr12(12, fr_one());
                UnitIpaProof d15_pf{};
                d15_pf.L.assign(15, G[0]);
                d15_pf.R.assign(15, G[0]);
                unit_ipa_verify(tv, "b", reinterpret_cast<const std::uint8_t*>(tag.data()),
                                tag.size(), C_1x32, pc15, pr12, d15_pf, G, U);
            },
            "ERR_BOUNDS", "verify rejects d+r=27 > 26 before shift");
        require_reject_code(
            [&]() {
                UnitTranscript tp = padded_base_fs;
                std::vector<UnitFr> pc16(16, fr_one()), pr0;
                (void)unit_ipa_prove_cpu(tp, "b",
                                         reinterpret_cast<const std::uint8_t*>(tag.data()),
                                         tag.size(), mat, 1, 65536, pc16, pr0, G, U);
            },
            "ERR_BOUNDS", "prove_cpu rejects d=16 > 15");
        require_reject_code(
            [&]() { (void)unit_commit_rows_cpu(G, mat, 4096, 32768); },
            "ERR_BOUNDS", "commit_rows_cpu rejects rows*cols=2^27 > 2^26");
        // uint64 index wrap in derive_safe_generators_range rejected.
        require_reject_code(
            [&]() {
                (void)derive_safe_generators_range(
                    kGeneratorSuiteSha256TaiCofactorV1, "hyrax-col",
                    0xffffffffffffffffULL, 2);
            },
            "ERR_BOUNDS", "derive_safe_generators_range rejects uint64 wrap");
        // unit_ipa_serialize validates canonical Fr and valid G1 subgroup.
        {
            UnitIpaProof bad_ser = proof;
            bad_ser.claim.limbs.fill(0xffffffffU);
            require_reject_code(
                [&]() { (void)unit_ipa_serialize(bad_ser); },
                "ERR_NONCANONICAL_FR", "serialize rejects non-canonical claim");
            bad_ser = proof;
            UnitFp two{};
            two.limbs[0] = 2U;
            bad_ser.L[0] = UnitG1Affine{fp_zero(), two, false};
            require_reject_code(
                [&]() { (void)unit_ipa_serialize(bad_ser); },
                "ERR_POINT_NOT_IN_SUBGROUP", "serialize rejects order-3 L[0]");
        }
    }

    // Exhaustive tamper rejections on the 4x16 proof using its dedicated padded_base_fs.
    auto run_verify = [&](const std::vector<UnitG1Affine>& C_in,
                          const std::vector<UnitFr>& pc_in,
                          const std::vector<UnitFr>& pr_in,
                          const UnitIpaProof& pf_in) -> UnitTranscript {
        UnitTranscript tv = padded_base_fs;
        unit_ipa_verify(tv, "ipa",
                        reinterpret_cast<const std::uint8_t*>(tag.data()), tag.size(),
                        C_in, pc_in, pr_in, pf_in, G, U);
        return tv;
    };

    // Baseline control: the exact same helper MUST ACCEPT the unmutated honest proof!
    {
        const UnitTranscript control_tv = run_verify(C_4x16, p_col, p_row, proof);
        require_true(control_tv.state() == fs_p.state(),
                     "padded tamper helper honest baseline control");
    }

    // Tamper claim
    {
        UnitIpaProof bad = proof;
        bad.claim = fr_add(bad.claim, fr_one());
        require_reject_code([&]() { run_verify(C_4x16, p_col, p_row, bad); },
                            "ERR_OPENING_REJECTED", "tamper claim");
    }
    // Tamper every L[k] and R[k] with valid subgroup point
    for (std::size_t k = 0; k < 4; ++k) {
        UnitIpaProof badL = proof;
        badL.L[k] = g1_add(badL.L[k], G[0]);
        require_reject_code([&]() { run_verify(C_4x16, p_col, p_row, badL); },
                            "ERR_OPENING_REJECTED", "tamper L[" + std::to_string(k) + "]");
        UnitIpaProof badR = proof;
        badR.R[k] = g1_add(badR.R[k], G[0]);
        require_reject_code([&]() { run_verify(C_4x16, p_col, p_row, badR); },
                            "ERR_OPENING_REJECTED", "tamper R[" + std::to_string(k) + "]");
    }
    // Tamper a_final
    {
        UnitIpaProof bad = proof;
        bad.a_final = fr_add(bad.a_final, fr_one());
        require_reject_code([&]() { run_verify(C_4x16, p_col, p_row, bad); },
                            "ERR_OPENING_REJECTED", "tamper a_final");
    }
    // Tamper commitment row
    {
        std::vector<UnitG1Affine> badC = C_4x16;
        badC[2] = g1_add(badC[2], G[0]);
        require_reject_code([&]() { run_verify(badC, p_col, p_row, proof); },
                            "ERR_OPENING_REJECTED", "tamper C_rows[2]");
    }
    // Tamper evaluation point
    {
        std::vector<UnitFr> bad_pc = p_col;
        bad_pc[0] = fr_add(bad_pc[0], fr_one());
        require_reject_code([&]() { run_verify(C_4x16, bad_pc, p_row, proof); },
                            "ERR_OPENING_REJECTED", "tamper p_col[0]");
    }
    // Inject order-3 non-subgroup point (0, 2) into L[0] and C_rows[0]
    UnitFp two_fp{};
    two_fp.limbs[0] = 2U;
    const UnitG1Affine order3{fp_zero(), two_fp, false};
    {
        UnitIpaProof bad = proof;
        bad.L[0] = order3;
        require_reject_code([&]() { run_verify(C_4x16, p_col, p_row, bad); },
                            "ERR_POINT_NOT_IN_SUBGROUP", "order-3 in L[0]");
        std::vector<UnitG1Affine> badC = C_4x16;
        badC[0] = order3;
        require_reject_code([&]() { run_verify(badC, p_col, p_row, proof); },
                            "ERR_POINT_NOT_IN_SUBGROUP", "order-3 in C_rows[0]");

        // Public UnitIpaBatchVerifier::enqueue ALWAYS validates L/R points eagerly
        // and MUST reject order-3 points in L[0] and R[0].
        UnitIpaBatchVerifier bv;
        UnitTranscript tv_b = padded_base_fs;
        require_reject_code(
            [&]() {
                bv.enqueue(tv_b, "ipa",
                           reinterpret_cast<const std::uint8_t*>(tag.data()), tag.size(),
                           false, 0, C_4x16, p_col, p_row, bad);
            },
            "ERR_POINT_NOT_IN_SUBGROUP", "batch enqueue rejects order-3 L[0]");
        UnitIpaProof badR = proof;
        badR.R[0] = order3;
        UnitTranscript tv_r = padded_base_fs;
        require_reject_code(
            [&]() {
                bv.enqueue(tv_r, "ipa",
                           reinterpret_cast<const std::uint8_t*>(tag.data()), tag.size(),
                           false, 0, C_4x16, p_col, p_row, badR);
            },
            "ERR_POINT_NOT_IN_SUBGROUP", "batch enqueue rejects order-3 R[0]");

        // Public UnitIpaBatchVerifier::verify_all ALWAYS validates commitment rows
        // and MUST reject an order-3 commitment row before entering the MSM.
        UnitIpaBatchVerifier bv_ok;
        UnitTranscript tv_ok = padded_base_fs;
        bv_ok.enqueue(tv_ok, "ipa",
                      reinterpret_cast<const std::uint8_t*>(tag.data()), tag.size(),
                      false, 0, C_4x16, p_col, p_row, proof);
        const std::array<std::uint8_t, 32> zero32{};
        const std::vector<std::vector<UnitG1Affine>> bad_reg = {badC};
        const std::vector<std::vector<UnitG1Affine>> empty_inline;
        require_reject_code(
            [&]() {
                bv_ok.verify_all(zero32, zero32, tv_ok.state(),
                                 bad_reg, empty_inline, G, U);
            },
            "ERR_POINT_NOT_IN_SUBGROUP", "batch verify_all rejects order-3 C_rows[0]");
    }

    // Verify optimized unit_mle_weights matches naive product across d = 0, 1, 2, 5, 8.
    {
        UnitTranscript mle_fs;
        for (std::size_t d : {0UL, 1UL, 2UL, 5UL, 8UL}) {
            const std::vector<UnitFr> pt =
                (d == 0) ? std::vector<UnitFr>{} : mle_fs.challenge("mle.pt." + std::to_string(d), d);
            const std::vector<UnitFr> fast_w = unit_mle_weights(pt);
            const std::size_t n = static_cast<std::size_t>(1) << d;
            require_true(fast_w.size() == n, "unit_mle_weights size mismatch");
            const UnitFr one = fr_one();
            for (std::size_t idx = 0; idx < n; ++idx) {
                UnitFr naive = one;
                for (std::size_t b = 0; b < d; ++b) {
                    const UnitFr f = ((idx >> b) & 1U) ? pt[b] : fr_sub(one, pt[b]);
                    naive = fr_mul(naive, f);
                }
                require_true(fast_w[idx] == naive,
                             "unit_mle_weights mismatch at d=" + std::to_string(d));
            }
        }
    }
    // Wire truncation / trailing bytes / off-curve bit flip
    require_reject_code(
        [&]() { (void)unit_ipa_deserialize(wire1.data(), wire1.size() - 1, 4); },
        "ERR_RECORD_FRAMING", "truncated wire");
    {
        std::vector<std::uint8_t> bad_wire = wire1;
        bad_wire[32] ^= 1U;  // flip bit in L[0].x -> off curve
        require_reject_code(
            [&]() { (void)unit_ipa_deserialize(bad_wire.data(), bad_wire.size(), 4); },
            "ERR_POINT_NOT_ON_CURVE", "wire bit-flip in L[0]");
    }

    std::cout << "CPU_IPA_TAMPER_REJECT_ALL\n";
}

void test_mont_jacobian_window_combiner() {
    const std::vector<UnitG1Affine> G = derive_safe_generators(
        kGeneratorSuiteSha256TaiCofactorV1, "hyrax-col", 8);

    // Empty returns infinity; invalid window_bits or null pointer rejects.
    require_true(
        g1_combine_mont_jacobian_windows_checked(nullptr, 0, 3).infinity,
        "empty window combiner == infinity");
    require_reject_code(
        [&]() { (void)g1_combine_mont_jacobian_windows_checked(nullptr, 1, 3); },
        "ERR_BOUNDS", "null windows with count > 0");
    UnitMontJacobian inf_win{};
    g1_to_mont_jacobian(g1_infinity(), inf_win.x.data(), inf_win.y.data(), inf_win.z.data());
    require_reject_code(
        [&]() { (void)g1_combine_mont_jacobian_windows_checked(&inf_win, 1, 0); },
        "ERR_BOUNDS", "window_bits == 0");
    require_reject_code(
        [&]() { (void)g1_combine_mont_jacobian_windows_checked(&inf_win, 1, 17); },
        "ERR_BOUNDS", "window_bits > 16");

    // All-infinity windows return infinity.
    std::vector<UnitMontJacobian> all_inf(4, inf_win);
    require_true(
        g1_combine_mont_jacobian_windows_checked(all_inf.data(), all_inf.size(), 3).infinity,
        "all-infinity windows == infinity");

    // Multi-window Horner combination with interspersed infinities (window_bits = 3).
    std::vector<UnitG1Affine> pts = {G[0], g1_infinity(), G[1], G[2], g1_infinity(), G[3]};
    std::vector<UnitMontJacobian> wins(pts.size());
    for (std::size_t i = 0; i < pts.size(); ++i) {
        g1_to_mont_jacobian(pts[i], wins[i].x.data(), wins[i].y.data(), wins[i].z.data());
    }
    const UnitG1Affine got =
        g1_combine_mont_jacobian_windows_checked(wins.data(), wins.size(), 3);
    UnitG1Affine expected = g1_infinity();
    for (std::size_t i = 0; i < pts.size(); ++i) {
        expected = g1_add(expected, g1_mul(pts[i], fr_from_u64(1ULL << (3U * i))));
    }
    require_true(got == expected, "window combiner matches exact 2^(3i) linear combination");

    // An identical cache index never authenticates different coordinates.
    g1_validate_or_throw(G[0]);
    auto collision = G[0];
    collision.y.limbs[0] ^= 1U;
    require_reject_code([&]() { g1_validate_or_throw(collision); },
                        "ERR_POINT_NOT_ON_CURVE", "validation cache different y");
    collision = G[0];
    collision.infinity = true;
    require_reject_code([&]() { g1_validate_or_throw(collision); },
                        "ERR_POINT_NOT_ON_CURVE", "validation cache malformed infinity");

    UnitG1Affine left{}, right{};
    auto finish = [&](const UnitMontJacobian* partials, const UnitFr& r) {
        g1_finish_ipa_lr_checked(partials, 3, G[4], fr_one(), r, &G[5],
                                 fr_zero(), fr_neg(fr_one()), left, right);
    };
    finish(wins.data(), fr_from_u64(2));
    require_true(left == g1_add(g1_add(G[0], G[1]), G[4]) &&
                 right == g1_add(g1_add(G[2], G[3]), g1_add(g1_double(G[4]), g1_neg(G[5]))),
                 "reduced IPA partial sums with both fixed bases");
    auto finish_bits = [&](const UnitFr& r) {
        g1_finish_ipa_lr_checked(wins.data(), 3, G[4], fr_one(), r, nullptr,
                                 fr_zero(), fr_zero(), left, right, true);
    };
    finish_bits(fr_from_u64(2));
    require_true(left == g1_add(g1_add(G[0], g1_double(g1_double(G[1]))), G[4]) &&
                 right == g1_add(g1_add(G[2], g1_double(g1_double(G[3]))), g1_double(G[4])),
                 "binary IPA partial sums with interspersed infinities");
    UnitFr invalid_fr{};
    invalid_fr.limbs.fill(0xffffffffU);
    require_reject_code([&]() { finish(wins.data(), invalid_fr); },
                        "ERR_NONCANONICAL_FR", "reduced IPA invalid scalar");
    require_reject_code([&]() { finish_bits(invalid_fr); },
                        "ERR_NONCANONICAL_FR", "binary IPA invalid scalar");

    // Reject non-canonical Fp limb (>= p), malformed Z=0 infinity, off-curve, and non-subgroup.
    {
        std::vector<UnitMontJacobian> bad = wins;
        bad[0].x.fill(0xffffffffU);
        require_reject_code([&]() { finish(bad.data(), fr_zero()); },
                            "ERR_NONCANONICAL_FP", "reduced IPA invalid Fp");
        require_reject_code(
            [&]() { (void)g1_combine_mont_jacobian_windows_checked(bad.data(), bad.size(), 3); },
            "ERR_NONCANONICAL_FP", "non-canonical limb in window");
    }
    {
        std::vector<UnitMontJacobian> bad = wins;
        bad[1].x[0] = 1U;  // Z == 0 with X != 0
        require_reject_code([&]() { finish(bad.data(), fr_zero()); },
                            "ERR_POINT_NOT_ON_CURVE", "reduced IPA malformed infinity");
        require_reject_code(
            [&]() { (void)g1_combine_mont_jacobian_windows_checked(bad.data(), bad.size(), 3); },
            "ERR_POINT_NOT_ON_CURVE", "malformed Z=0 infinity window");
    }
    {
        std::vector<UnitMontJacobian> bad = wins;
        bad[0].y[0] ^= 1U;  // breaks Y^2 == X^3 + 4 Z^6
        require_reject_code(
            [&]() { (void)g1_combine_mont_jacobian_windows_checked(bad.data(), bad.size(), 3); },
            "ERR_POINT_NOT_ON_CURVE", "off-curve window");
    }
    {
        UnitFp two_fp{};
        two_fp.limbs[0] = 2U;
        const UnitG1Affine order3{fp_zero(), two_fp, false};
        UnitMontJacobian bad_sub{};
        g1_to_mont_jacobian(order3, bad_sub.x.data(), bad_sub.y.data(), bad_sub.z.data());
        auto bad = wins;
        bad[5] = bad_sub;
        require_reject_code([&]() { finish(bad.data(), fr_zero()); },
                            "ERR_POINT_NOT_IN_SUBGROUP", "reduced IPA invalid right subgroup");
        require_reject_code(
            [&]() { (void)g1_combine_mont_jacobian_windows_checked(&bad_sub, 1, 3); },
            "ERR_POINT_NOT_IN_SUBGROUP", "order-3 non-subgroup window");
    }

    // Verify fused Shamir L/R combiner (`g1_build_ipa_uprime_table` + `g1_combine_ipa_lr_checked`)
    // against reference `g1_combine_mont_jacobian_windows_checked + g1_mul(u_prime, c)` over 86 windows,
    // including infinity edge cases and tamper rejections on both L and R.
    {
        UnitTranscript fs;
        const UnitFr w_sc = fs.challenge_one("lr.w");
        const UnitFr c_l = fs.challenge_one("lr.cl");
        const UnitFr c_r = fs.challenge_one("lr.cr");
        const UnitG1Affine u_prime = g1_mul(G[4], w_sc);
        const UnitIpaUPrimeTable utbl = g1_build_ipa_uprime_table(u_prime);
        std::vector<UnitMontJacobian> wl(86U, inf_win);
        std::vector<UnitMontJacobian> wr(86U, inf_win);
        for (std::size_t i = 0; i < pts.size(); ++i) {
            wl[i] = wins[i];
            wr[80U + i] = wins[i];
        }
        UnitG1Affine L_got{}, R_got{};
        g1_combine_ipa_lr_checked(wl.data(), wr.data(), 86U, 3U, utbl, c_l, c_r, L_got, R_got);
        const UnitG1Affine L_exp = g1_add(
            g1_combine_mont_jacobian_windows_checked(wl.data(), 86U, 3U), g1_mul(u_prime, c_l));
        const UnitG1Affine R_exp = g1_add(
            g1_combine_mont_jacobian_windows_checked(wr.data(), 86U, 3U), g1_mul(u_prime, c_r));
        require_true(L_got == L_exp && R_got == R_exp,
                     "fused Shamir L/R combiner matches reference");

        // All-infinity with zero scalars yields (inf, inf).
        std::vector<UnitMontJacobian> inf86(86U, inf_win);
        UnitG1Affine Li{}, Ri{};
        g1_combine_ipa_lr_checked(inf86.data(), inf86.data(), 86U, 3U, utbl,
                                  fr_zero(), fr_zero(), Li, Ri);
        require_true(Li.infinity && Ri.infinity, "fused combiner all-inf == (inf, inf)");

        // Tamper on right-side window must propagate exception from worker thread.
        std::vector<UnitMontJacobian> bad_wr = wr;
        bad_wr[80U].y[0] ^= 1U;
        require_reject_code(
            [&]() {
                UnitG1Affine a{}, b{};
                g1_combine_ipa_lr_checked(wl.data(), bad_wr.data(), 86U, 3U, utbl, c_l, c_r, a, b);
            },
            "ERR_POINT_NOT_ON_CURVE", "fused combiner rejects off-curve R window");

        // Reject count < 85 (which would truncate high bits of 255-bit Fr),
        // non-canonical scalar == r, and malformed infinity in g1_build_ipa_uprime_table.
        require_reject_code(
            [&]() {
                UnitG1Affine a{}, b{};
                g1_combine_ipa_lr_checked(wl.data(), wr.data(), 84U, 3U, utbl, c_l, c_r, a, b);
            },
            "ERR_BOUNDS", "fused combiner rejects count < 85");

        UnitFr exact_r{};
        exact_r.limbs = {0x00000001U, 0xffffffffU, 0xfffe5bfeU, 0x53bda402U,
                         0x09a1d805U, 0x3339d808U, 0x299d7d48U, 0x73eda753U};
        require_reject_code(
            [&]() {
                UnitG1Affine a{}, b{};
                g1_combine_ipa_lr_checked(wl.data(), wr.data(), 85U, 3U, utbl, exact_r, c_r, a, b);
            },
            "ERR_NONCANONICAL_FR", "fused combiner rejects scalar == r");

        UnitG1Affine bad_inf = g1_infinity();
        bad_inf.x.limbs[0] = 1U;
        require_reject_code(
            [&]() { (void)g1_build_ipa_uprime_table(bad_inf); },
            "ERR_POINT_NOT_ON_CURVE", "g1_build_ipa_uprime_table rejects malformed infinity");

        // Reject scalar == r in g1_msm across small (n=8), c=8 (n=256), and c=10 (n=1024) paths.
        for (std::size_t n_bad : {8UL, 256UL, 1024UL}) {
            std::vector<UnitG1Affine> bpts(n_bad, G[0]);
            std::vector<UnitFr> bscs(n_bad, fr_one());
            bscs[n_bad / 2] = exact_r;
            require_reject_code(
                [&]() { (void)g1_msm(bpts, bscs); },
                "ERR_NONCANONICAL_FR", "g1_msm rejects exact modulus r at n=" + std::to_string(n_bad));
        }

        // Concurrent multi-thread stress test on DualCombineHelper (4 threads x 8 rounds):
        // every thread uses distinct scalars and verifies exact match with reference.
        {
            const std::size_t kThreads = 4U;
            std::vector<UnitFr> th_cl(kThreads), th_cr(kThreads);
            std::vector<UnitG1Affine> exp_l(kThreads), exp_r(kThreads);
            for (std::size_t t = 0; t < kThreads; ++t) {
                th_cl[t] = fs.challenge_one("mt.cl." + std::to_string(t));
                th_cr[t] = fs.challenge_one("mt.cr." + std::to_string(t));
                exp_l[t] = g1_add(
                    g1_combine_mont_jacobian_windows_checked(wl.data(), 85U, 3U),
                    g1_mul(u_prime, th_cl[t]));
                exp_r[t] = g1_add(
                    g1_combine_mont_jacobian_windows_checked(wr.data(), 85U, 3U),
                    g1_mul(u_prime, th_cr[t]));
            }
            std::atomic<int> failures(0);
            std::vector<std::thread> workers;
            for (std::size_t t = 0; t < kThreads; ++t) {
                workers.emplace_back([&, t]() {
                    try {
                        for (int iter = 0; iter < 8; ++iter) {
                            UnitG1Affine got_l{}, got_r{};
                            g1_combine_ipa_lr_checked(
                                wl.data(), wr.data(), 85U, 3U, utbl,
                                th_cl[t], th_cr[t], got_l, got_r);
                            if (!(got_l == exp_l[t]) || !(got_r == exp_r[t])) {
                                failures.fetch_add(1);
                            }
                        }
                    } catch (...) {
                        failures.fetch_add(1);
                    }
                });
            }
            for (std::thread& w : workers) w.join();
            require_true(failures.load() == 0,
                         "concurrent g1_combine_ipa_lr_checked matches reference across all threads");
        }

        // Verify signed 4-bit Booth window combiner (window_bits == 4, count == 64)
        // across multiple random scalars + edge scalars (0, 1, r-1) and reject count < 64.
        {
            std::vector<UnitMontJacobian> wl4(64U, inf_win);
            std::vector<UnitMontJacobian> wr4(64U, inf_win);
            for (std::size_t i = 0; i < pts.size(); ++i) {
                wl4[i] = wins[i];
                wr4[58U + i] = wins[i];
            }
            const UnitFr r_minus_1 = fr_neg(fr_one());
            const std::vector<std::pair<UnitFr, UnitFr>> scalar_pairs = {
                {c_l, c_r},
                {fr_zero(), r_minus_1},
                {r_minus_1, fr_one()},
                {fr_from_u64(0x8888888888888888ULL), fr_from_u64(0x7fffffff80000001ULL)},
            };
            for (const auto& sp : scalar_pairs) {
                UnitG1Affine L4{}, R4{};
                g1_combine_ipa_lr_checked(wl4.data(), wr4.data(), 64U, 4U, utbl,
                                          sp.first, sp.second, L4, R4);
                const UnitG1Affine L4_exp = g1_add(
                    g1_combine_mont_jacobian_windows_checked(wl4.data(), 64U, 4U),
                    g1_mul(u_prime, sp.first));
                const UnitG1Affine R4_exp = g1_add(
                    g1_combine_mont_jacobian_windows_checked(wr4.data(), 64U, 4U),
                    g1_mul(u_prime, sp.second));
                require_true(L4 == L4_exp && R4 == R4_exp,
                             "signed 4-bit Booth fused combiner matches reference");
            }
            require_reject_code(
                [&]() {
                    UnitG1Affine a{}, b{};
                    g1_combine_ipa_lr_checked(wl4.data(), wr4.data(), 63U, 4U, utbl, c_l, c_r, a, b);
                },
                "ERR_BOUNDS", "w=4 fused combiner rejects count < 64");
        }

        // Verify Montgomery batch Z-inversion path in g1_batch_from_mont_jacobian_checked
        // across small & large batches mixing finite points and canonical infinities,
        // plus rejection of malformed infinity, off-curve, and non-subgroup elements.
        for (std::size_t bn : {1UL, 4UL, 19UL, 130UL}) {
            std::vector<UnitMontJacobian> batch(bn, inf_win);
            std::vector<UnitG1Affine> expected_b(bn, g1_infinity());
            for (std::size_t i = 0; i < bn; ++i) {
                if (i % 3 != 1) {
                    const UnitG1Affine p = g1_mul(G[i % G.size()], fr_from_u64(i + 2ULL));
                    expected_b[i] = p;
                    // Test non-trivial Jacobian Z != 1: (X*s^2, Y*s^3, Z*s) in Montgomery form.
                    UnitFp s_fp{};
                    s_fp.limbs[0] = static_cast<std::uint32_t>(i + 3U);
                    const UnitFp s2 = fp_mul(s_fp, s_fp);
                    const UnitFp s3 = fp_mul(s2, s_fp);
                    const UnitFp xs = fp_mul(p.x, s2);
                    const UnitFp ys = fp_mul(p.y, s3);
                    fp_to_mont_limbs(xs, batch[i].x.data());
                    fp_to_mont_limbs(ys, batch[i].y.data());
                    fp_to_mont_limbs(s_fp, batch[i].z.data());
                }
            }
            const std::vector<UnitG1Affine> got_b = g1_batch_from_mont_jacobian_checked(batch);
            require_true(got_b == expected_b,
                         "g1_batch_from_mont_jacobian_checked parity at n=" + std::to_string(bn));
        }
        {
            std::vector<UnitMontJacobian> bad_b(16U, inf_win);
            g1_to_mont_jacobian(G[0], bad_b[5].x.data(), bad_b[5].y.data(), bad_b[5].z.data());
            bad_b[5].y[0] ^= 1U;
            require_reject_code(
                [&]() { (void)g1_batch_from_mont_jacobian_checked(bad_b); },
                "ERR_POINT_NOT_ON_CURVE", "batch mont jacobian rejects off-curve");
            UnitFp two_fp{};
            two_fp.limbs[0] = 2U;
            const UnitG1Affine order3{fp_zero(), two_fp, false};
            g1_to_mont_jacobian(order3, bad_b[5].x.data(), bad_b[5].y.data(), bad_b[5].z.data());
            require_reject_code(
                [&]() { (void)g1_batch_from_mont_jacobian_checked(bad_b); },
                "ERR_POINT_NOT_IN_SUBGROUP", "batch mont jacobian rejects non-subgroup");

            // Deterministic ascending-index first-error semantics regardless of
            // thread count or chunk boundaries (single-chunk n=2/n=3, n=4, and
            // multi-chunk n=48/n=65 where indices 0 and 1 share chunk 0 even at 24 threads):
            UnitMontJacobian off_pt{}, ord3_pt{}, noncanon_pt{};
            g1_to_mont_jacobian(G[0], off_pt.x.data(), off_pt.y.data(), off_pt.z.data());
            off_pt.y[0] ^= 1U;
            g1_to_mont_jacobian(order3, ord3_pt.x.data(), ord3_pt.y.data(), ord3_pt.z.data());
            noncanon_pt = inf_win;
            noncanon_pt.x.fill(0xffffffffU);

            // Single-chunk cases (n=2, n=3 < 4) and same-chunk parallel case (n=48, 2/chunk at 24 threads):
            for (std::size_t bn_ord : {2UL, 3UL, 4UL, 48UL}) {
                // (a) idx 0 off-curve + idx 1 order-3 => MUST report ERR_POINT_NOT_ON_CURVE.
                std::vector<UnitMontJacobian> case_a(bn_ord, inf_win);
                case_a[0] = off_pt;
                case_a[1] = ord3_pt;
                require_reject_code(
                    [&]() { (void)g1_batch_from_mont_jacobian_checked(case_a); },
                    "ERR_POINT_NOT_ON_CURVE",
                    "batch mont jacobian preserves idx 0 off-curve before idx 1 order-3 at n=" +
                        std::to_string(bn_ord));

                // (b) idx 0 order-3 + idx 1 non-canonical Fp => MUST report ERR_POINT_NOT_IN_SUBGROUP.
                std::vector<UnitMontJacobian> case_b(bn_ord, inf_win);
                case_b[0] = ord3_pt;
                case_b[1] = noncanon_pt;
                require_reject_code(
                    [&]() { (void)g1_batch_from_mont_jacobian_checked(case_b); },
                    "ERR_POINT_NOT_IN_SUBGROUP",
                    "batch mont jacobian preserves idx 0 order-3 before idx 1 non-canonical Fp at n=" +
                        std::to_string(bn_ord));
            }

            // (c) Large multi-chunk batch (n=65): idx 17 order-3 + idx 42 non-canonical Fp.
            std::vector<UnitMontJacobian> order_case_c(65U, inf_win);
            g1_to_mont_jacobian(G[0], order_case_c[0].x.data(), order_case_c[0].y.data(),
                                order_case_c[0].z.data());
            order_case_c[17] = ord3_pt;
            order_case_c[42] = noncanon_pt;
            require_reject_code(
                [&]() { (void)g1_batch_from_mont_jacobian_checked(order_case_c); },
                "ERR_POINT_NOT_IN_SUBGROUP",
                "batch mont jacobian preserves ascending first error across chunks");
            std::cout << "CPU_BATCH_ERROR_ORDER_ACCEPT sizes=2,3,4,48,65\n";
        }
    }

    std::cout << "CPU_WINDOW_COMBINER_ACCEPT\n";
}

void test_t31_prf_and_blinded_zk_ipa() {
    // 1. RFC 4231 Test Case 2 (HMAC-SHA256("Jefe", "what do ya want for nothing?"))
    {
        const std::string key = "Jefe";
        const std::string msg = "what do ya want for nothing?";
        const auto mac = unit_hmac_sha256(
            key, reinterpret_cast<const std::uint8_t*>(msg.data()), msg.size());
        static const char kHex[] = "0123456789abcdef";
        std::string hex;
        hex.reserve(64U);
        for (std::uint8_t b : mac) {
            hex.push_back(kHex[b >> 4]);
            hex.push_back(kHex[b & 0x0FU]);
        }
        require_true(
            hex == "5bdcc146bf60754e6a042426089575c75a003f089d2739839dec58b964ec3843",
            "RFC 4231 HMAC-SHA256 KAT #2 mismatch: " + hex);
    }

    // 2. Domain-separated PRF determinism, distinctness, and rejection of invalid inputs.
    const std::string sk1 = "verilora-s3-test-secret-key-alpha-001";
    const std::string sk2 = "verilora-s3-test-secret-key-beta--002";
    const UnitFr r_a1 = unit_prf_fr(sk1, "ext-state", unit_prf_ctx_ext_state(1ULL, 0U, 0x10U, 0U));
    const UnitFr r_a2 = unit_prf_fr(sk1, "ext-state", unit_prf_ctx_ext_state(1ULL, 0U, 0x10U, 0U));
    const UnitFr r_b1 = unit_prf_fr(sk2, "ext-state", unit_prf_ctx_ext_state(1ULL, 0U, 0x10U, 0U));
    const UnitFr r_diff_tag = unit_prf_fr(sk1, "ext-grad", unit_prf_ctx_ext_state(1ULL, 0U, 0x10U, 0U));
    require_true(r_a1 == r_a2 && r_a1 != r_b1 && r_a1 != r_diff_tag,
                 "PRF determinism and key/domain separation");
    require_reject_code([&]() { (void)unit_prf_fr("", "ext-state", "ctx"); },
                        "ERR_BOUNDS", "PRF rejects empty key");
    require_reject_code([&]() { (void)unit_prf_fr(sk1, "bad|tag", "ctx"); },
                        "ERR_BOUNDS", "PRF rejects pipe in tag");

    // 3. Blinded Hyrax commitments (hiding: same tensor + different keys => different C_rows)
    //    and Blinded ZK-IPA completeness, serialization, suite wrapper, and batch verifier.
    const std::vector<UnitG1Affine> G =
        derive_safe_generators(kGeneratorSuiteSha256TaiCofactorV1, "hyrax-col", 16U);
    const UnitG1Affine U =
        derive_safe_generator(kGeneratorSuiteSha256TaiCofactorV1, "hyrax-ipa-u", 0U);
    const UnitG1Affine H =
        derive_safe_generator(kGeneratorSuiteSha256TaiCofactorV1, "hyrax-blind", 0U);

    const std::size_t rows = 4U;
    const std::size_t cols = 16U;
    std::vector<UnitFr> mat(rows * cols);
    for (std::size_t i = 0; i < mat.size(); ++i) {
        mat[i] = fr_from_i64(static_cast<std::int64_t>((i * 41U) % 29U) - 14);
    }
    const std::vector<UnitFr> blind1 = unit_derive_inter_blinders(sk1, 1ULL, 0U, 7U, rows);
    const std::vector<UnitFr> blind2 = unit_derive_inter_blinders(sk2, 1ULL, 0U, 7U, rows);
    const std::vector<UnitG1Affine> C_unblind = unit_commit_rows_cpu(G, mat, rows, cols);
    const std::vector<UnitG1Affine> C_b1 =
        unit_commit_rows_blinded_cpu(G, H, mat, blind1, rows, cols);
    const std::vector<UnitG1Affine> C_b2 =
        unit_commit_rows_blinded_cpu(G, H, mat, blind2, rows, cols);
    for (std::size_t r = 0; r < rows; ++r) {
        require_true(C_b1[r] != C_unblind[r] && C_b1[r] != C_b2[r],
                     "Blinded commitment hiding check failed at row " + std::to_string(r));
    }

    UnitTranscript seed_fs;
    seed_fs.absorb("t31", "blinded-ipa-4x16");
    const std::vector<UnitFr> p_col = seed_fs.challenge("p_col", 4U);
    const std::vector<UnitFr> p_row = seed_fs.challenge("p_row", 2U);
    const std::string tag = "t31-target";

    UnitTranscript fs_p = seed_fs, fs_p_repeat = seed_fs;
    const UnitIpaProof pf = unit_ipa_prove_blinded_cpu(
        fs_p, sk1, "t31.open",
        reinterpret_cast<const std::uint8_t*>(tag.data()), tag.size(),
        mat, blind1, rows, cols, p_col, p_row, G, U, H);
    const UnitIpaProof pf_rep = unit_ipa_prove_blinded_cpu(
        fs_p_repeat, sk1, "t31.open",
        reinterpret_cast<const std::uint8_t*>(tag.data()), tag.size(),
        mat, blind1, rows, cols, p_col, p_row, G, U, H);
    const std::vector<std::uint8_t> wire = unit_ipa_serialize(pf);
    require_true(wire.size() == 192U + 192U * 4U, "Blinded IPA wire size mismatch");
    require_true(wire == unit_ipa_serialize(pf_rep) &&
                     fs_p.digest_hex() == fs_p_repeat.digest_hex(),
                 "Blinded IPA determinism check failed");

    const UnitIpaProof decoded = unit_ipa_deserialize(wire.data(), wire.size(), 4U, true);
    UnitTranscript fs_v = seed_fs;
    unit_ipa_verify(fs_v, "t31.open",
                    reinterpret_cast<const std::uint8_t*>(tag.data()), tag.size(),
                    C_b1, p_col, p_row, decoded, G, U, &H);
    require_true(fs_v.state() == fs_p.state(), "Blinded IPA immediate verify digest sync");

    UnitTranscript fs_vs = seed_fs;
    unit_ipa_verify_suite(kGeneratorSuiteSha256TaiCofactorV1, fs_vs, "t31.open",
                          reinterpret_cast<const std::uint8_t*>(tag.data()), tag.size(),
                          C_b1, p_col, p_row, decoded);
    require_true(fs_vs.state() == fs_p.state(), "Blinded IPA suite wrapper digest sync");

    // 4. Batched verification mixing unblinded + blinded openings in one combined MSM.
    {
        UnitTranscript fs_m_p = seed_fs, fs_m_v = seed_fs;
        const UnitIpaProof pf_unb = unit_ipa_prove_cpu(
            fs_m_p, "mix.unb", reinterpret_cast<const std::uint8_t*>(tag.data()), tag.size(),
            mat, rows, cols, p_col, p_row, G, U);
        const UnitIpaProof pf_bld = unit_ipa_prove_blinded_cpu(
            fs_m_p, sk1, "mix.bld", reinterpret_cast<const std::uint8_t*>(tag.data()), tag.size(),
            mat, blind1, rows, cols, p_col, p_row, G, U, H);
        UnitIpaBatchVerifier bv;
        bv.enqueue(fs_m_v, "mix.unb", reinterpret_cast<const std::uint8_t*>(tag.data()), tag.size(),
                   false, 0U, C_unblind, p_col, p_row, pf_unb);
        bv.enqueue(fs_m_v, "mix.bld", reinterpret_cast<const std::uint8_t*>(tag.data()), tag.size(),
                   false, 1U, C_b1, p_col, p_row, pf_bld);
        require_true(fs_m_v.state() == fs_m_p.state(), "Mixed batch transcript sync");
        const std::vector<std::vector<UnitG1Affine>> regs = {C_unblind, C_b1};
        const std::vector<std::vector<UnitG1Affine>> inls;
        bv.verify_all(fs_m_v.state(), fs_m_v.state(), fs_m_v.state(), regs, inls, G, U, &H);

        // Missing H_blind must reject blinded batch.
        require_reject_code(
            [&]() {
                bv.verify_all(fs_m_v.state(), fs_m_v.state(), fs_m_v.state(),
                              regs, inls, G, U, nullptr);
            },
            "ERR_UNSUPPORTED_FLAGS", "Batched blinded IPA rejects null H_blind");

        // Tampered z_r must reject in batched MSM.
        UnitIpaBatchVerifier bv_bad;
        UnitTranscript fs_bad = seed_fs;
        UnitIpaProof pf_bad = pf_bld;
        pf_bad.z_r = fr_add(pf_bad.z_r, fr_one());
        bv_bad.enqueue(fs_bad, "mix.unb", reinterpret_cast<const std::uint8_t*>(tag.data()), tag.size(),
                       false, 0U, C_unblind, p_col, p_row, pf_unb);
        bv_bad.enqueue(fs_bad, "mix.bld", reinterpret_cast<const std::uint8_t*>(tag.data()), tag.size(),
                       false, 1U, C_b1, p_col, p_row, pf_bad);
        require_reject_code(
            [&]() {
                bv_bad.verify_all(fs_bad.state(), fs_bad.state(), fs_bad.state(),
                                  regs, inls, G, U, &H);
            },
            "ERR_OPENING_REJECTED", "Batched blinded IPA rejects tampered z_r");
    }

    // 5. Exhaustive blinded IPA tamper rejections.
    auto check_verify = [&](const std::vector<UnitG1Affine>& C_in,
                            const UnitIpaProof& pf_in,
                            const UnitG1Affine* h_in) {
        UnitTranscript tv = seed_fs;
        unit_ipa_verify(tv, "t31.open",
                        reinterpret_cast<const std::uint8_t*>(tag.data()), tag.size(),
                        C_in, p_col, p_row, pf_in, G, U, h_in);
    };
    check_verify(C_b1, decoded, &H);
    require_reject_code([&]() { check_verify(C_b1, decoded, nullptr); },
                        "ERR_UNSUPPORTED_FLAGS", "blinded verify rejects null H_blind");
    require_reject_code([&]() { check_verify(C_b2, decoded, &H); },
                        "ERR_OPENING_REJECTED", "blinded verify rejects mismatched key C_rows");
    {
        UnitIpaProof bad = decoded;
        bad.claim = fr_add(bad.claim, fr_one());
        require_reject_code([&]() { check_verify(C_b1, bad, &H); },
                            "ERR_OPENING_REJECTED", "blinded verify rejects tampered claim");
    }
    {
        UnitIpaProof bad = decoded;
        bad.L[0] = g1_add(bad.L[0], G[0]);
        require_reject_code([&]() { check_verify(C_b1, bad, &H); },
                            "ERR_OPENING_REJECTED", "blinded verify rejects tampered L[0]");
    }
    {
        UnitIpaProof bad = decoded;
        bad.R[3] = g1_add(bad.R[3], G[1]);
        require_reject_code([&]() { check_verify(C_b1, bad, &H); },
                            "ERR_OPENING_REJECTED", "blinded verify rejects tampered R[3]");
    }
    {
        UnitIpaProof bad = decoded;
        bad.A_zk = g1_add(bad.A_zk, H);
        require_reject_code([&]() { check_verify(C_b1, bad, &H); },
                            "ERR_OPENING_REJECTED", "blinded verify rejects tampered A_zk");
    }
    {
        UnitIpaProof bad = decoded;
        bad.z_a = fr_add(bad.z_a, fr_one());
        require_reject_code([&]() { check_verify(C_b1, bad, &H); },
                            "ERR_OPENING_REJECTED", "blinded verify rejects tampered z_a");
    }
    {
        UnitIpaProof bad = decoded;
        bad.z_r = fr_add(bad.z_r, fr_one());
        require_reject_code([&]() { check_verify(C_b1, bad, &H); },
                            "ERR_OPENING_REJECTED", "blinded verify rejects tampered z_r");
    }
    {
        UnitIpaProof bad = decoded;
        bad.z_r.limbs.fill(0xffffffffU);
        require_reject_code([&]() { check_verify(C_b1, bad, &H); },
                            "ERR_NONCANONICAL_FR", "blinded verify rejects non-canonical z_r");
    }
    {
        UnitFp two{};
        two.limbs[0] = 2U;
        UnitIpaProof bad = decoded;
        bad.A_zk = UnitG1Affine{fp_zero(), two, false};
        require_reject_code([&]() { check_verify(C_b1, bad, &H); },
                            "ERR_POINT_NOT_IN_SUBGROUP", "blinded verify rejects order-3 A_zk");
    }
    require_reject_code(
        [&]() { (void)unit_ipa_deserialize(wire.data(), wire.size() - 1U, 4U, true); },
        "ERR_RECORD_FRAMING", "blinded deserialize rejects truncated bytes");
    require_reject_code(
        [&]() { (void)unit_ipa_deserialize(wire.data(), wire.size(), 4U, false); },
        "ERR_RECORD_FRAMING", "unblinded deserialize rejects blinded wire length");

    std::cout << "CPU_T31_PRF_BLINDED_IPA_ACCEPT\n";
}

}  // namespace

int main() {
    try {
        test_canonical_and_curve_subgroup();
        test_safe_generators_kat();
        test_primitive_fs_kat();
        test_record_level_kat_a_and_b();
        test_msm_differential();
        test_ipa_layouts_and_exhaustive_tamper();
        test_mont_jacobian_window_combiner();
        test_t31_prf_and_blinded_zk_ipa();
        std::cout << "UNIT_CRYPTO_CPU_ACCEPT\n";
        return 0;
    } catch (const std::exception& err) {
        std::cerr << "UNIT_CRYPTO_CPU_REJECT " << err.what() << '\n';
        return 2;
    }
}
