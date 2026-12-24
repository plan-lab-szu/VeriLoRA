// End-to-end GPU-prover -> pure-CPU-verifier test suite for T1.2:
//  1. GPU vs CPU bit-exact parity for sha256-tai-cofactor-v1 safe generators.
//  2. GPU vs CPU bit-exact parity for row commitments and Bulletproofs/Hyrax IPA.
//  3. Production-scale (1x32768 flat-folded and 4x4096 2D-padded) GPU IPA proofs
//     serialized to wire bytes and verified by the zero-GPU pure-CPU verifier.
//  4. Determinism across repeated GPU runs (byte-identical commitments, proof, digest).
//  5. Exhaustive tamper rejection (claim, a_final, every round L[k]/R[k], C_rows,
//     p_col, off-curve, non-subgroup order-3/order-3r, non-canonical Fr/Fp, framing).
//  6. Legacy G1 deserialization and multilinear-opening rejection of invalid points.

#include "commitment.cuh"
#include "fr-tensor.cuh"
#include "g1-tensor.cuh"
#include "multilinear-opening.cuh"
#include "proof-file-validation.cuh"
#include "proof-transcript.cuh"
#include "safe-generators.cuh"
#include "unit-bls12-381.hpp"
#include "unit-ipa-gpu.cuh"
#include "unit-ipa.hpp"
#include "unit-prf.hpp"
#include "unit-s2-driver.cuh"
#include "unit-transcript.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <sys/stat.h>
#include <vector>

namespace {

using namespace verilora_unit;
using namespace verilora_gpu;

void require(bool cond, const std::string& msg) {
    if (!cond) throw std::runtime_error(msg);
}

std::vector<Fr_t> unit_fr_vec_to_fr_vec(const std::vector<UnitFr>& xs) {
    std::vector<Fr_t> out(xs.size());
    for (std::size_t i = 0; i < xs.size(); ++i) out[i] = unit_fr_to_fr(xs[i]);
    return out;
}

std::array<std::uint8_t, 96> encode_g1_arr(const UnitG1Affine& pt) {
    std::array<std::uint8_t, 96> out{};
    g1_to_bytes_aff96(pt, out.data());
    return out;
}

template <typename Fn>
void require_unit_error(Fn&& fn, const std::string& expected_code,
                        const std::string& label) {
    try {
        fn();
    } catch (const UnitProofError& err) {
        if (err.code() != expected_code) {
            throw std::runtime_error(label + ": expected " + expected_code +
                                     ", got " + err.code() + " (" + err.what() + ")");
        }
        return;
    }
    throw std::runtime_error(label + ": expected UnitProofError " +
                             expected_code + " but succeeded");
}

template <typename Fn>
void require_any_throw(Fn&& fn, const std::string& label) {
    try {
        fn();
    } catch (const std::exception&) {
        return;
    }
    throw std::runtime_error(label + ": expected exception but succeeded");
}

UnitG1Affine make_order3_point() {
    // (0, 2) satisfies y^2 = x^3 + 4 (4 == 4), order 3, not in G1 prime subgroup.
    UnitG1Affine p{};
    p.x = fp_zero();
    p.y = fp_add(fp_one(), fp_one());
    p.infinity = false;
    return p;
}

UnitG1Affine make_off_curve_point() {
    // (1, 1): 1^2 != 1^3 + 4.
    UnitG1Affine p{};
    p.x = fp_one();
    p.y = fp_one();
    p.infinity = false;
    return p;
}

UnitG1Affine make_order_3r_point(const UnitG1Affine& sub_pt) {
    // Valid prime-order subgroup point + order-3 point (0, 2) gives an order-3r
    // on-curve point outside the prime-order subgroup.
    const UnitG1Affine p3 = make_order3_point();
    const UnitG1Affine sum = g1_add(sub_pt, p3);
    require(g1_is_on_curve(sum), "order-3r test point must lie on curve");
    require(!g1_is_in_subgroup(sum), "order-3r test point must not be in subgroup");
    return sum;
}

__global__ void double_mixed_warp(const G1Jacobian_t* input, G1Jacobian_t* output) {
    output[threadIdx.x] = blstrs__g1__G1Affine_double(input[threadIdx.x]);
}

void test_mixed_warp_doubling() {
    constexpr unsigned lanes = 32;
    const UnitG1Affine base = derive_safe_generator(kGeneratorSuiteSha256TaiCofactorV1, "hyrax-col", 0);
    const UnitG1Affine twice = g1_double(base);
    std::array<G1Jacobian_t, lanes> input{};
    for (unsigned i = 0; i < lanes; ++i) {
        if (i % 2 == 0) {
            input[i] = unit_affine_to_g1_jacobian(g1_infinity());
        } else if (i == lanes - 1) {
            input[i] = unit_affine_to_g1_jacobian(base);
        } else {
            // Each finite projective representative has a single nonzero Montgomery Z limb.
            input[i].z.val[(i / 2) % blstrs__fp__Fp_LIMBS] = 1;
            const UnitFp z = fp_from_mont_limbs(input[i].z.val);
            const UnitFp z2 = fp_sqr(z);
            fp_to_mont_limbs(fp_mul(base.x, z2), input[i].x.val);
            fp_to_mont_limbs(fp_mul(base.y, fp_mul(z2, z)), input[i].y.val);
        }
    }
    const G1TensorJacobian device_input(lanes, input.data());
    G1TensorJacobian device_output(lanes);
    double_mixed_warp<<<1, lanes>>>(device_input.gpu_data, device_output.gpu_data);
    require(cudaGetLastError() == cudaSuccess, "mixed-warp doubling launch failed");
    std::array<G1Jacobian_t, lanes> output{};
    require(cudaMemcpy(output.data(), device_output.gpu_data, sizeof(output), cudaMemcpyDeviceToHost) == cudaSuccess,
            "mixed-warp doubling readback failed");
    for (unsigned i = 0; i < lanes; ++i) {
        require(g1_jacobian_to_unit_affine_checked(output[i]) == (i % 2 == 0 ? g1_infinity() : twice),
                "mixed-warp doubling mismatch at lane " + std::to_string(i));
    }
    std::cout << "GPU_G1_MIXED_WARP_DOUBLE_ACCEPT lanes=32\n";
}

void test_safe_generators_gpu_cpu_parity() {
    const std::uint32_t kCount = 256;
    const G1TensorJacobian gpu_batch = derive_safe_generators_gpu(
        kGeneratorSuiteSha256TaiCofactorV1, "hyrax-col", 0, kCount);
    const std::vector<UnitG1Affine> cpu_batch = derive_safe_generators(
        kGeneratorSuiteSha256TaiCofactorV1, "hyrax-col", kCount);

    std::vector<G1Jacobian_t> host_batch(kCount);
    if (cudaMemcpy(host_batch.data(), gpu_batch.gpu_data,
                   kCount * sizeof(G1Jacobian_t),
                   cudaMemcpyDeviceToHost) != cudaSuccess) {
        throw std::runtime_error("cudaMemcpy failed for gpu_batch");
    }
    for (std::uint32_t i = 0; i < kCount; ++i) {
        const UnitG1Affine g_gpu = g1_jacobian_to_unit_affine_checked(host_batch[i]);
        require(!g_gpu.infinity, "GPU safe generator must not be infinity");
        require(g_gpu == cpu_batch[i],
                "GPU vs CPU safe generator mismatch at hyrax-col[" +
                    std::to_string(i) + "]");
    }

    const struct {
        const char* family;
        std::uint64_t index;
    } kSpotChecks[] = {
        {"hyrax-col", 32767ULL},
        {"hyrax-ipa-u", 0ULL},
        {"hyrax-blind", 0ULL},
    };
    for (const auto& sc : kSpotChecks) {
        const G1Jacobian_t g_jac = derive_safe_generator_gpu(
            kGeneratorSuiteSha256TaiCofactorV1, sc.family, sc.index);
        const UnitG1Affine g_gpu = g1_jacobian_to_unit_affine_checked(g_jac);
        const UnitG1Affine g_cpu = derive_safe_generator(
            kGeneratorSuiteSha256TaiCofactorV1, sc.family, sc.index);
        require(!g_gpu.infinity && g_gpu == g_cpu,
                std::string("GPU vs CPU spot-check mismatch for ") + sc.family +
                    "[" + std::to_string(sc.index) + "]");
    }

    // Unsupported suite must be rejected on GPU entry point.
    require_unit_error(
        []() {
            (void)derive_safe_generators_gpu(2, "hyrax-col", 0, 1);
        },
        "ERR_UNSUPPORTED_GENERATOR_SUITE",
        "GPU unsupported generator suite");

    std::cout << "GPU_SAFE_GEN_PARITY_ACCEPT checked=259\n";
}

G1Jacobian_t make_non_affine_jac(const UnitG1Affine& pt, std::uint32_t scale) {
    UnitFp s{};
    s.limbs[0] = scale;
    const UnitFp s2 = fp_mul(s, s);
    const UnitFp s3 = fp_mul(s2, s);
    const UnitFp xs = fp_mul(pt.x, s2);
    const UnitFp ys = fp_mul(pt.y, s3);
    G1Jacobian_t out{};
    fp_to_mont_limbs(xs, out.x.val);
    fp_to_mont_limbs(ys, out.y.val);
    fp_to_mont_limbs(s, out.z.val);
    return out;
}

void test_witness_tag_gpu_parity() {
    const std::string sk = "witness-tag-test-only";
    FrTensorScratchScope scratch;
    // Reacquire an exact-size temporary with different contents after a
    // release. Keep the odd-sized tail and the GPU hash threshold covered.
    unsigned trial = 0;
    for (unsigned n : {1U, 32769U, 2U*32768U, 32769U, 128U*32768U}) {
        ++trial;
        const unsigned rows = n % 32768U ? 1U : n / 32768U;
        const unsigned cols = n / rows;
        std::vector<Fr_t> host(std::size_t(rows)*cols);
        for (std::size_t i = 0; i < host.size(); ++i) {
            host[i].val[0] = static_cast<uint>(i*0x3020107U + trial);
            host[i].val[1] = static_cast<uint>(i >> 12);
            host[i].val[7] = static_cast<uint>(i ^ 0x12345678U);
        }
        FrTensor tensor(rows*cols, host.data());
        const auto expected = unit_witness_tag(sk, "test", rows, cols,
            [&](std::size_t first, std::size_t n, std::uint8_t* out) {
                std::memcpy(out, host.data() + first, n*sizeof(Fr_t));
            });
        require(unit_witness_tag_gpu(sk, "test", tensor, rows, cols) == expected,
                "GPU witness tag differs from the CPU byte stream");
    }
    std::cout << "GPU_WITNESS_TAG_PARITY_ACCEPT\n";
}

void test_gpu_vs_cpu_ipa_parity() {
    const std::uint32_t rows = 4;
    const std::uint32_t cols = 16;
    const std::uint32_t n = rows * cols;

    std::vector<UnitFr> cpu_tensor(n);
    for (std::uint32_t i = 0; i < n; ++i) {
        const std::int64_t val =
            (i % 5 == 0) ? 0
                         : ((i % 2 == 0)
                                ? static_cast<std::int64_t>(i * 131 + 17)
                                : -static_cast<std::int64_t>(i * 97 + 100003));
        cpu_tensor[i] = fr_from_i64(val);
    }
    const std::vector<Fr_t> gpu_tensor_host = unit_fr_vec_to_fr_vec(cpu_tensor);
    const FrTensor gpu_tensor(n, gpu_tensor_host.data());

    const G1TensorJacobian G_gpu = derive_safe_generators_gpu(
        kGeneratorSuiteSha256TaiCofactorV1, "hyrax-col", 0, cols);
    const std::vector<UnitG1Affine> G_cpu = derive_safe_generators(
        kGeneratorSuiteSha256TaiCofactorV1, "hyrax-col", cols);
    const UnitG1Affine U_ipa = derive_safe_generator(
        kGeneratorSuiteSha256TaiCofactorV1, "hyrax-ipa-u", 0);

    const std::vector<UnitG1Affine> C_gpu =
        unit_commit_rows_gpu(G_gpu, gpu_tensor, rows, cols);
    const std::vector<UnitG1Affine> C_cpu =
        unit_commit_rows_cpu(G_cpu, cpu_tensor, rows, cols);
    require(C_gpu.size() == rows && C_cpu.size() == rows, "row count mismatch");
    for (std::uint32_t r = 0; r < rows; ++r) {
        require(C_gpu[r] == C_cpu[r],
                "GPU vs CPU row commitment mismatch at row " + std::to_string(r));
    }

    // Reuse the exact same device allocation with changed coordinates.
    // Check signed carries at the byte/nibble crossover and the high bit of Fr.
    {
        UnitTranscript f;
        auto scalars = f.challenge("fixed.terms", n);
        const std::int64_t edges[] = {127, 128, -129, 255, 32768, -32768, 65535, 65536};
        for (std::size_t i = 0; i < 8; ++i) scalars[i] = fr_from_i64(edges[i]);
        scalars[8] = fr_neg(fr_one());
        scalars[9] = fr_zero();
        scalars[10] = fr_one();
        scalars[10].limbs[7] = 1U << 30;
        const auto host = unit_fr_vec_to_fr_vec(scalars);
        const FrTensor tensor(n, host.data());
        auto bases = G_cpu;
        auto replace = [&](UnitG1Affine p, unsigned scale = 1) {
            G1Jacobian_t value{};
            g1_to_mont_jacobian(p, value.x.val, value.y.val, value.z.val);
            if (scale > 1) value = make_non_affine_jac(p, scale);
            require(cudaMemcpy(G_gpu.gpu_data + 2, &value, sizeof(value),
                               cudaMemcpyHostToDevice) == cudaSuccess, "replace fixed basis");
            bases[2] = p;
            require(unit_commit_rows_gpu(G_gpu, tensor, rows, cols) ==
                    unit_commit_rows_cpu(bases, scalars, rows, cols), "changed fixed basis");
        };
        replace(g1_neg(G_cpu[2]));
        replace(G_cpu[2], 7U);
        replace(g1_infinity());
        replace(G_cpu[2]);
        std::cout << "GPU_FIXED_BASIS_PARITY_ACCEPT\n";
    }

    std::vector<UnitFr> u_col(4), u_row(2);
    for (std::size_t i = 0; i < 4; ++i) u_col[i] = fr_from_u64(101ULL + 37ULL * i);
    for (std::size_t i = 0; i < 2; ++i) u_row[i] = fr_from_u64(509ULL + 41ULL * i);
    std::vector<UnitFr> p_col, p_row;
    unit_split_layout_point(UnitLayoutKind::Padded2D, rows, cols,
                            u_col, u_row, p_col, p_row);

    const std::string target = "t12-parity-4x16";
    UnitTranscript fs_gpu, fs_cpu, fs_ver;

    const UnitIpaProof proof_gpu = unit_ipa_prove_gpu(
        fs_gpu, "parity.open",
        reinterpret_cast<const std::uint8_t*>(target.data()), target.size(),
        gpu_tensor, rows, cols, p_col, p_row, G_gpu, U_ipa);
    const UnitIpaProof proof_cpu = unit_ipa_prove_cpu(
        fs_cpu, "parity.open",
        reinterpret_cast<const std::uint8_t*>(target.data()), target.size(),
        cpu_tensor, rows, cols, p_col, p_row, G_cpu, U_ipa);

    const std::vector<std::uint8_t> wire_gpu = unit_ipa_serialize(proof_gpu);
    const std::vector<std::uint8_t> wire_cpu = unit_ipa_serialize(proof_cpu);
    require(wire_gpu == wire_cpu, "GPU vs CPU IPA wire bytes differ");
    require(fs_gpu.digest_hex() == fs_cpu.digest_hex(),
            "GPU vs CPU IPA transcript digests differ");

    const UnitIpaProof decoded =
        unit_ipa_deserialize(wire_gpu.data(), wire_gpu.size(), 4);
    unit_ipa_verify(
        fs_ver, "parity.open",
        reinterpret_cast<const std::uint8_t*>(target.data()), target.size(),
        C_gpu, p_col, p_row, decoded, G_cpu, U_ipa);
    require(fs_ver.digest_hex() == fs_gpu.digest_hex(),
            "Pure-CPU verifier digest differs from GPU prover");

    // Edge-case GPU-vs-CPU parity: d=1 (1x2), d=2 (1x4), multi-row (512x4) where
    // commit_rows uses col_blocks==1, and all-zero rows (infinity commitment).
    for (const std::pair<std::uint32_t, std::uint32_t>& shp :
         std::vector<std::pair<std::uint32_t, std::uint32_t>>{{1U, 2U}, {1U, 4U}, {512U, 4U}}) {
        const std::uint32_t er = shp.first;
        const std::uint32_t ec = shp.second;
        const std::uint32_t en = er * ec;
        std::vector<UnitFr> ecpu(en);
        for (std::uint32_t i = 0; i < en; ++i) {
            // Make row 1 (when er > 1) all-zero to exercise canonical infinity.
            const std::uint32_t row_i = i / ec;
            ecpu[i] = (er > 1U && row_i == 1U)
                          ? fr_zero()
                          : fr_from_i64(static_cast<std::int64_t>((i * 37U) % 13U) - 6);
        }
        const std::vector<Fr_t> ehost = unit_fr_vec_to_fr_vec(ecpu);
        const FrTensor egpu(en, ehost.data());
        const std::vector<UnitG1Affine> ec_gpu = unit_commit_rows_gpu(G_gpu, egpu, er, ec);
        const std::vector<UnitG1Affine> ec_cpu = unit_commit_rows_cpu(G_cpu, ecpu, er, ec);
        require(ec_gpu.size() == er && ec_cpu.size() == er, "edge commit size mismatch");
        for (std::uint32_t r = 0; r < er; ++r) {
            require(ec_gpu[r] == ec_cpu[r], "edge GPU vs CPU commit mismatch");
        }
        if (er > 1U) {
            require(ec_gpu[1].infinity, "all-zero row must commit to canonical infinity");
        }
        std::size_t ed = 0;
        while ((1U << ed) < ec) ++ed;
        std::size_t erb = 0;
        while ((1U << erb) < er) ++erb;
        std::vector<UnitFr> epc(ed), epr(erb);
        for (std::size_t i = 0; i < ed; ++i) epc[i] = fr_from_u64(19ULL + 11ULL * i);
        for (std::size_t i = 0; i < erb; ++i) epr[i] = fr_from_u64(71ULL + 13ULL * i);
        const std::string etag = "edge-" + std::to_string(er) + "x" + std::to_string(ec);
        UnitTranscript efs_g, efs_c, efs_v;
        const UnitIpaProof ep_g = unit_ipa_prove_gpu(
            efs_g, "edge.open",
            reinterpret_cast<const std::uint8_t*>(etag.data()), etag.size(),
            egpu, er, ec, epc, epr, G_gpu, U_ipa);
        const UnitIpaProof ep_c = unit_ipa_prove_cpu(
            efs_c, "edge.open",
            reinterpret_cast<const std::uint8_t*>(etag.data()), etag.size(),
            ecpu, er, ec, epc, epr, G_cpu, U_ipa);
        require(unit_ipa_serialize(ep_g) == unit_ipa_serialize(ep_c) &&
                    efs_g.digest_hex() == efs_c.digest_hex(),
                "edge GPU vs CPU IPA mismatch for " + etag);
        unit_ipa_verify(
            efs_v, "edge.open",
            reinterpret_cast<const std::uint8_t*>(etag.data()), etag.size(),
            ec_gpu, epc, epr, ep_g, G_cpu, U_ipa);
        require(efs_v.digest_hex() == efs_g.digest_hex(),
                "edge verifier digest mismatch for " + etag);
    }

    // Booth signed-4-bit edge cases with infinity and non-affine (Z != 1) base points:
    // (a) Exact minimal case: rows=1, cols=2 (num_groups==1), a=[15, 0], G_col=[G0, O].
    //     Window 0 of a[0]=15 has signed Booth digit -1 paired with G_col[1]=O.
    // (b) Multi-group case: rows=1, cols=256 (num_groups==2 > 1) mixing O, affine Z=1,
    //     and non-affine Jacobian Z!=1 base points with negative Booth digits (15, 8, r-1, 0x8888...).
    {
        // Case (a): 1x2 with G_col = [G0, O] and a = [15, 0].
        {
            const std::vector<UnitG1Affine> g_inf_cpu = {G_cpu[0], g1_infinity()};
            std::vector<G1Jacobian_t> g_inf_host(2);
            g1_to_mont_jacobian(G_cpu[0], g_inf_host[0].x.val, g_inf_host[0].y.val, g_inf_host[0].z.val);
            g1_to_mont_jacobian(g1_infinity(), g_inf_host[1].x.val, g_inf_host[1].y.val, g_inf_host[1].z.val);
            const G1TensorJacobian g_inf_gpu(2U, g_inf_host.data());

            const std::vector<UnitFr> a_cpu = {fr_from_u64(15ULL), fr_zero()};
            const std::vector<Fr_t> a_host = unit_fr_vec_to_fr_vec(a_cpu);
            const FrTensor a_gpu(2U, a_host.data());

            const std::vector<UnitG1Affine> c_g = unit_commit_rows_gpu(g_inf_gpu, a_gpu, 1U, 2U);
            const std::vector<UnitG1Affine> c_c = unit_commit_rows_cpu(g_inf_cpu, a_cpu, 1U, 2U);
            require(c_g == c_c, "1x2 infinity G_col commit mismatch");

            const std::vector<UnitFr> pc = {fr_from_u64(23ULL)};
            const std::vector<UnitFr> pr;
            const std::string itag = "booth-inf-1x2";
            UnitTranscript fg, fc, fv;
            const UnitIpaProof pg = unit_ipa_prove_gpu(
                fg, "booth.inf", reinterpret_cast<const std::uint8_t*>(itag.data()), itag.size(),
                a_gpu, 1U, 2U, pc, pr, g_inf_gpu, U_ipa);
            const UnitIpaProof pc_pf = unit_ipa_prove_cpu(
                fc, "booth.inf", reinterpret_cast<const std::uint8_t*>(itag.data()), itag.size(),
                a_cpu, 1U, 2U, pc, pr, g_inf_cpu, U_ipa);
            require(unit_ipa_serialize(pg) == unit_ipa_serialize(pc_pf) &&
                        fg.digest_hex() == fc.digest_hex(),
                    "1x2 infinity G_col negative Booth GPU vs CPU IPA mismatch");
            unit_ipa_verify(
                fv, "booth.inf", reinterpret_cast<const std::uint8_t*>(itag.data()), itag.size(),
                c_g, pc, pr, pg, g_inf_cpu, U_ipa);
            require(fv.digest_hex() == fg.digest_hex(), "1x2 infinity G_col verifier digest mismatch");
        }

        // Case (b): 1x256 (num_groups == 2) mixing O, affine Z=1, and non-affine Z!=1 G_col.
        {
            const std::uint32_t kColsMix = 256U;
            const std::vector<UnitG1Affine> base256 = derive_safe_generators(
                kGeneratorSuiteSha256TaiCofactorV1, "hyrax-col", kColsMix);
            std::vector<UnitG1Affine> g_mix_cpu(kColsMix);
            std::vector<G1Jacobian_t> g_mix_host(kColsMix);
            for (std::uint32_t j = 0; j < kColsMix; ++j) {
                if (j % 3U == 0U) {
                    g_mix_cpu[j] = g1_infinity();
                    g1_to_mont_jacobian(g1_infinity(), g_mix_host[j].x.val, g_mix_host[j].y.val, g_mix_host[j].z.val);
                } else if (j % 3U == 1U) {
                    g_mix_cpu[j] = base256[j];
                    g_mix_host[j] = make_non_affine_jac(base256[j], j + 5U);
                } else {
                    g_mix_cpu[j] = base256[j];
                    g1_to_mont_jacobian(base256[j], g_mix_host[j].x.val, g_mix_host[j].y.val, g_mix_host[j].z.val);
                }
            }
            const G1TensorJacobian g_mix_gpu(kColsMix, g_mix_host.data());
            const UnitFr r_minus_1 = fr_neg(fr_one());
            std::vector<UnitFr> a_mix_cpu(kColsMix);
            for (std::uint32_t j = 0; j < kColsMix; ++j) {
                switch (j % 5U) {
                    case 0U: a_mix_cpu[j] = fr_from_u64(15ULL); break;
                    case 1U: a_mix_cpu[j] = fr_from_u64(8ULL); break;
                    case 2U: a_mix_cpu[j] = r_minus_1; break;
                    case 3U: a_mix_cpu[j] = fr_from_u64(0x8888888888888888ULL); break;
                    default: a_mix_cpu[j] = fr_zero(); break;
                }
            }
            const std::vector<Fr_t> a_mix_host = unit_fr_vec_to_fr_vec(a_mix_cpu);
            const FrTensor a_mix_gpu(kColsMix, a_mix_host.data());

            const std::vector<UnitG1Affine> cm_g = unit_commit_rows_gpu(g_mix_gpu, a_mix_gpu, 1U, kColsMix);
            const std::vector<UnitG1Affine> cm_c = unit_commit_rows_cpu(g_mix_cpu, a_mix_cpu, 1U, kColsMix);
            require(cm_g == cm_c, "1x256 mixed O/non-affine G_col commit mismatch");

            std::vector<UnitFr> pc8(8U), pr0;
            for (std::size_t i = 0; i < 8U; ++i) pc8[i] = fr_from_u64(31ULL + 17ULL * i);
            const std::string mtag = "booth-mix-1x256";
            UnitTranscript fg, fc, fv;
            const UnitIpaProof pg = unit_ipa_prove_gpu(
                fg, "booth.mix", reinterpret_cast<const std::uint8_t*>(mtag.data()), mtag.size(),
                a_mix_gpu, 1U, kColsMix, pc8, pr0, g_mix_gpu, U_ipa);
            const UnitIpaProof pc_pf = unit_ipa_prove_cpu(
                fc, "booth.mix", reinterpret_cast<const std::uint8_t*>(mtag.data()), mtag.size(),
                a_mix_cpu, 1U, kColsMix, pc8, pr0, g_mix_cpu, U_ipa);
            require(unit_ipa_serialize(pg) == unit_ipa_serialize(pc_pf) &&
                        fg.digest_hex() == fc.digest_hex(),
                    "1x256 mixed O/non-affine G_col negative Booth GPU vs CPU IPA mismatch");
            unit_ipa_verify(
                fv, "booth.mix", reinterpret_cast<const std::uint8_t*>(mtag.data()), mtag.size(),
                cm_g, pc8, pr0, pg, g_mix_cpu, U_ipa);
            require(fv.digest_hex() == fg.digest_hex(), "1x256 mixed G_col verifier digest mismatch");
        }
        std::cout << "GPU_BOOTH_INF_NONAFFINE_ACCEPT cases=1x2,1x256\n";
    }

    std::cout << "GPU_CPU_IPA_PARITY_ACCEPT bytes=" << wire_gpu.size()
              << " digest=" << fs_ver.digest_hex() << '\n';
}

void test_large_gpu_prover_cpu_verifier_and_tamper() {
    // Case A: 1 x 32768 (UnitLayoutKind::FlatFolded, d = 15, rows = 1) — LoRA width.
    const std::uint32_t kColsFlat = 32768;
    const std::size_t kRoundsFlat = 15;
    std::vector<UnitFr> flat_cpu(kColsFlat);
    for (std::uint32_t i = 0; i < kColsFlat; ++i) {
        const std::int64_t v = static_cast<std::int64_t>((i * 17U) % 19U) - 9;
        flat_cpu[i] = fr_from_i64(v * 257);
    }
    const std::vector<Fr_t> flat_host = unit_fr_vec_to_fr_vec(flat_cpu);
    const FrTensor flat_gpu(kColsFlat, flat_host.data());

    const G1TensorJacobian G_gpu = derive_safe_generators_gpu(
        kGeneratorSuiteSha256TaiCofactorV1, "hyrax-col", 0, kColsFlat);
    const std::vector<UnitG1Affine> G_cpu = derive_safe_generators(
        kGeneratorSuiteSha256TaiCofactorV1, "hyrax-col", kColsFlat);
    const UnitG1Affine U_ipa = derive_safe_generator(
        kGeneratorSuiteSha256TaiCofactorV1, "hyrax-ipa-u", 0);

    const std::vector<UnitG1Affine> C_flat_1 =
        unit_commit_rows_gpu(G_gpu, flat_gpu, 1, kColsFlat);

    UnitTranscript seed_fs;
    seed_fs.absorb("case", "flat-1x32768");
    // Logical 8 x 4096 (u_col=12, u_row=3) folded into physical 1 x 32768.
    const std::vector<UnitFr> flat_u_col = seed_fs.challenge("flat.u_col", 12);
    const std::vector<UnitFr> flat_u_row = seed_fs.challenge("flat.u_row", 3);
    std::vector<UnitFr> p_col, p_row;
    unit_split_layout_point(UnitLayoutKind::FlatFolded, 1, kColsFlat,
                            flat_u_col, flat_u_row, p_col, p_row);
    require(p_col.size() == kRoundsFlat && p_row.empty(), "flat split mismatch");

    const std::string target_flat = "tensor:dA:layer0";
    UnitTranscript fs_prove1;
    const UnitIpaProof proof_flat_1 = unit_ipa_prove_gpu(
        fs_prove1, "open.dA",
        reinterpret_cast<const std::uint8_t*>(target_flat.data()), target_flat.size(),
        flat_gpu, 1, kColsFlat, p_col, p_row, G_gpu, U_ipa);
    const std::vector<std::uint8_t> wire_flat_1 = unit_ipa_serialize(proof_flat_1);
    require(wire_flat_1.size() == 64 + 192 * kRoundsFlat, "unexpected wire length");

    // Verify with pure-CPU verifier.
    const UnitIpaProof decoded_flat =
        unit_ipa_deserialize(wire_flat_1.data(), wire_flat_1.size(), kRoundsFlat);
    UnitTranscript fs_verify1;
    unit_ipa_verify(
        fs_verify1, "open.dA",
        reinterpret_cast<const std::uint8_t*>(target_flat.data()), target_flat.size(),
        C_flat_1, p_col, p_row, decoded_flat, G_cpu, U_ipa);
    require(fs_verify1.digest_hex() == fs_prove1.digest_hex(),
            "flat 1x32768 verifier digest mismatch");

    // Determinism check: repeat GPU commit + GPU prove on exact same inputs.
    const std::vector<UnitG1Affine> C_flat_2 =
        unit_commit_rows_gpu(G_gpu, flat_gpu, 1, kColsFlat);
    require(encode_g1_arr(C_flat_1[0]) == encode_g1_arr(C_flat_2[0]),
            "commitment non-determinism");
    UnitTranscript fs_prove2;
    const UnitIpaProof proof_flat_2 = unit_ipa_prove_gpu(
        fs_prove2, "open.dA",
        reinterpret_cast<const std::uint8_t*>(target_flat.data()), target_flat.size(),
        flat_gpu, 1, kColsFlat, p_col, p_row, G_gpu, U_ipa);
    const std::vector<std::uint8_t> wire_flat_2 = unit_ipa_serialize(proof_flat_2);
    require(wire_flat_1 == wire_flat_2 &&
                fs_prove1.digest_hex() == fs_prove2.digest_hex(),
            "GPU IPA non-determinism");

    std::cout << "GPU_IPA_DETERMINISM_ACCEPT bytes=" << wire_flat_1.size()
              << " digest=" << fs_verify1.digest_hex() << '\n';

    // In the first case, 4096 identical low digits force the large-width
    // bucket path to fall back. The second case reuses the same workspace.
    for (bool skewed : {true, false}) {
        constexpr uint width = 8192;
        UnitTranscript seed, cpu, gpu;
        const auto point = seed.challenge("bucket.point", 13);
        auto a = seed.challenge("bucket.values", width);
        if (skewed) std::fill(a.begin(), a.begin() + width/2, fr_one());
        const auto host = unit_fr_vec_to_fr_vec(a);
        const FrTensor tensor(width, host.data());
        const std::uint8_t tag[] = {1, 2};
        const auto ref = unit_ipa_prove_cpu(cpu, "bucket", tag, sizeof(tag), a, 1,
                                             width, point, {}, G_cpu, U_ipa);
        const auto actual = unit_ipa_prove_gpu(gpu, "bucket", tag, sizeof(tag), tensor, 1,
                                                width, point, {}, G_gpu, U_ipa);
        require(unit_ipa_serialize(actual) == unit_ipa_serialize(ref) &&
                cpu.digest_hex() == gpu.digest_hex(), "large-width IPA fallback parity");
    }
    std::cout << "GPU_IPA_BUCKET_PARITY_ACCEPT width=8192 cases=skewed,full\n";

    // Case B: 4 x 4096 (UnitLayoutKind::Padded2D, d = 12, rows = 4, r = 2).
    const std::uint32_t kRows2D = 4;
    const std::uint32_t kCols2D = 4096;
    const std::size_t kRounds2D = 12;
    const std::uint32_t kTotal2D = kRows2D * kCols2D;
    std::vector<UnitFr> mat_cpu(kTotal2D);
    for (std::uint32_t i = 0; i < kTotal2D; ++i) {
        const std::int64_t v = static_cast<std::int64_t>((i * 29U) % 23U) - 11;
        mat_cpu[i] = fr_from_i64(v * 65537);
    }
    const std::vector<Fr_t> mat_host = unit_fr_vec_to_fr_vec(mat_cpu);
    const FrTensor mat_gpu(kTotal2D, mat_host.data());
    const std::vector<UnitG1Affine> C_2d =
        unit_commit_rows_gpu(G_gpu, mat_gpu, kRows2D, kCols2D);
    const std::vector<UnitG1Affine> G_cpu_2d(G_cpu.begin(), G_cpu.begin() + kCols2D);

    const std::vector<UnitFr> u_col_2d = seed_fs.challenge("2d.u_col", 12);
    const std::vector<UnitFr> u_row_2d = seed_fs.challenge("2d.u_row", 2);
    std::vector<UnitFr> p_col_2d, p_row_2d;
    unit_split_layout_point(UnitLayoutKind::Padded2D, kRows2D, kCols2D,
                            u_col_2d, u_row_2d, p_col_2d, p_row_2d);
    require(p_col_2d.size() == kRounds2D && p_row_2d.size() == 2, "2D split mismatch");

    const std::string target_2d = "tensor:act:layer0";
    UnitTranscript fs_2d_p, fs_2d_v;
    const UnitIpaProof proof_2d = unit_ipa_prove_gpu(
        fs_2d_p, "open.act",
        reinterpret_cast<const std::uint8_t*>(target_2d.data()), target_2d.size(),
        mat_gpu, kRows2D, kCols2D, p_col_2d, p_row_2d, G_gpu, U_ipa);
    const std::vector<std::uint8_t> wire_2d = unit_ipa_serialize(proof_2d);
    const UnitIpaProof decoded_2d =
        unit_ipa_deserialize(wire_2d.data(), wire_2d.size(), kRounds2D);
    unit_ipa_verify(
        fs_2d_v, "open.act",
        reinterpret_cast<const std::uint8_t*>(target_2d.data()), target_2d.size(),
        C_2d, p_col_2d, p_row_2d, decoded_2d, G_cpu_2d, U_ipa);
    require(fs_2d_v.digest_hex() == fs_2d_p.digest_hex(),
            "2D 4x4096 verifier digest mismatch");

    std::cout << "GPU_IPA_LARGE_ACCEPT flat_1x32768=" << wire_flat_1.size()
              << " padded_4x4096=" << wire_2d.size() << '\n';

    // Exhaustive tamper suite on the 1 x 32768 GPU proof verified on pure CPU.
    const auto expect_verify_reject = [&](const std::vector<UnitG1Affine>& C,
                                          const std::vector<UnitFr>& pc,
                                          const UnitIpaProof& pf,
                                          const std::string& expected_code,
                                          const std::string& label) {
        require_unit_error(
            [&]() {
                UnitTranscript fs;
                unit_ipa_verify(
                    fs, "open.dA",
                    reinterpret_cast<const std::uint8_t*>(target_flat.data()),
                    target_flat.size(),
                    C, pc, p_row, pf, G_cpu, U_ipa);
            },
            expected_code, label);
    };

    // 1. Tamper claim.
    {
        UnitIpaProof bad = decoded_flat;
        bad.claim = fr_add(bad.claim, fr_one());
        expect_verify_reject(C_flat_1, p_col, bad, "ERR_OPENING_REJECTED", "tamper claim");
    }
    // 2. Tamper a_final.
    {
        UnitIpaProof bad = decoded_flat;
        bad.a_final = fr_add(bad.a_final, fr_one());
        expect_verify_reject(C_flat_1, p_col, bad, "ERR_OPENING_REJECTED", "tamper a_final");
    }
    // 3. Tamper every round L[k] and R[k] (k = 0..14) with valid subgroup shift.
    for (std::size_t k = 0; k < kRoundsFlat; ++k) {
        UnitIpaProof bad_l = decoded_flat;
        bad_l.L[k] = g1_add(bad_l.L[k], G_cpu[0]);
        expect_verify_reject(C_flat_1, p_col, bad_l, "ERR_OPENING_REJECTED",
                             "tamper L[" + std::to_string(k) + "]");

        UnitIpaProof bad_r = decoded_flat;
        bad_r.R[k] = g1_add(bad_r.R[k], G_cpu[0]);
        expect_verify_reject(C_flat_1, p_col, bad_r, "ERR_OPENING_REJECTED",
                             "tamper R[" + std::to_string(k) + "]");
    }
    // 4. Tamper commitment row (valid subgroup shift, off-curve, order-3, order-3r).
    {
        std::vector<UnitG1Affine> bad_c = C_flat_1;
        bad_c[0] = g1_add(bad_c[0], G_cpu[0]);
        expect_verify_reject(bad_c, p_col, decoded_flat, "ERR_OPENING_REJECTED",
                             "tamper C_rows[0] subgroup shift");

        bad_c[0] = make_off_curve_point();
        expect_verify_reject(bad_c, p_col, decoded_flat, "ERR_POINT_NOT_ON_CURVE",
                             "tamper C_rows[0] off-curve");

        bad_c[0] = make_order3_point();
        expect_verify_reject(bad_c, p_col, decoded_flat, "ERR_POINT_NOT_IN_SUBGROUP",
                             "tamper C_rows[0] order-3");

        bad_c[0] = make_order_3r_point(G_cpu[0]);
        expect_verify_reject(bad_c, p_col, decoded_flat, "ERR_POINT_NOT_IN_SUBGROUP",
                             "tamper C_rows[0] order-3r");
    }
    // 5. Tamper evaluation point p_col[0].
    {
        std::vector<UnitFr> bad_pc = p_col;
        bad_pc[0] = fr_add(bad_pc[0], fr_one());
        expect_verify_reject(C_flat_1, bad_pc, decoded_flat, "ERR_OPENING_REJECTED",
                             "tamper p_col[0]");
    }
    // 6. Wire-level tamper: off-curve, order-3, order-3r, non-canonical Fp,
    //    non-canonical Fr, truncation, trailing byte.
    {
        // Off-curve L[0] at byte offset 32.
        std::vector<std::uint8_t> bad_wire = wire_flat_1;
        const auto off_bytes = encode_g1_arr(make_off_curve_point());
        std::copy(off_bytes.begin(), off_bytes.end(), bad_wire.begin() + 32);
        require_unit_error(
            [&]() {
                (void)unit_ipa_deserialize(bad_wire.data(), bad_wire.size(), kRoundsFlat);
            },
            "ERR_POINT_NOT_ON_CURVE", "wire off-curve L[0]");

        // Order-3 non-subgroup L[0].
        bad_wire = wire_flat_1;
        const auto ord3_bytes = encode_g1_arr(make_order3_point());
        std::copy(ord3_bytes.begin(), ord3_bytes.end(), bad_wire.begin() + 32);
        require_unit_error(
            [&]() {
                (void)unit_ipa_deserialize(bad_wire.data(), bad_wire.size(), kRoundsFlat);
            },
            "ERR_POINT_NOT_IN_SUBGROUP", "wire order-3 L[0]");

        // Order-3r cofactor point L[0].
        bad_wire = wire_flat_1;
        const auto ord3r_bytes = encode_g1_arr(make_order_3r_point(G_cpu[0]));
        std::copy(ord3r_bytes.begin(), ord3r_bytes.end(), bad_wire.begin() + 32);
        require_unit_error(
            [&]() {
                (void)unit_ipa_deserialize(bad_wire.data(), bad_wire.size(), kRoundsFlat);
            },
            "ERR_POINT_NOT_IN_SUBGROUP", "wire order-3r L[0]");

        // Non-canonical Fp = 0xff..ff in L[0].x.
        bad_wire = wire_flat_1;
        for (std::size_t i = 0; i < 48; ++i) bad_wire[32 + i] = 0xffU;
        require_unit_error(
            [&]() {
                (void)unit_ipa_deserialize(bad_wire.data(), bad_wire.size(), kRoundsFlat);
            },
            "ERR_NONCANONICAL_FP", "wire non-canonical Fp");

        // Non-canonical Fr = 0xff..ff in claim.
        bad_wire = wire_flat_1;
        for (std::size_t i = 0; i < 32; ++i) bad_wire[i] = 0xffU;
        require_unit_error(
            [&]() {
                (void)unit_ipa_deserialize(bad_wire.data(), bad_wire.size(), kRoundsFlat);
            },
            "ERR_NONCANONICAL_FR", "wire non-canonical Fr");

        // Truncated wire proof.
        require_unit_error(
            [&]() {
                (void)unit_ipa_deserialize(wire_flat_1.data(),
                                           wire_flat_1.size() - 1, kRoundsFlat);
            },
            "ERR_RECORD_FRAMING", "wire truncated");

        // Trailing garbage byte.
        bad_wire = wire_flat_1;
        bad_wire.push_back(0x00U);
        require_unit_error(
            [&]() {
                (void)unit_ipa_deserialize(bad_wire.data(), bad_wire.size(), kRoundsFlat);
            },
            "ERR_RECORD_FRAMING", "wire trailing byte");
        // Non-canonical raw Fr scalar (== r) in 1-row and multi-row GPU witness
        // must be rejected by unit_ipa_prove_gpu with ERR_NONCANONICAL_FR.
        const Fr_t fr_modulus = {
            0x00000001U, 0xffffffffU, 0xfffe5bfeU, 0x53bda402U,
            0x09a1d805U, 0x3339d808U, 0x299d7d48U, 0x73eda753U};
        std::vector<Fr_t> noncanon_1x4(4U, Fr_t{1, 0, 0, 0, 0, 0, 0, 0});
        noncanon_1x4[2] = fr_modulus;
        FrTensor noncanon_1x4_gpu(4U, noncanon_1x4.data());
        std::vector<Fr_t> noncanon_2x4(8U, Fr_t{1, 0, 0, 0, 0, 0, 0, 0});
        noncanon_2x4[6] = fr_modulus;
        FrTensor noncanon_2x4_gpu(8U, noncanon_2x4.data());
        UnitTranscript nc_fs;
        const std::vector<UnitFr> nc_pcol = nc_fs.challenge("nc.pc", 2U);
        const std::vector<UnitFr> nc_prow = nc_fs.challenge("nc.pr", 1U);
        require_unit_error(
            [&]() {
                UnitTranscript tfs = nc_fs;
                (void)unit_ipa_prove_gpu(tfs, "nc1", nullptr, 0U, noncanon_1x4_gpu,
                                         1U, 4U, nc_pcol, {}, G_gpu, U_ipa);
            },
            "ERR_NONCANONICAL_FR", "1-row GPU witness == r");
        require_unit_error(
            [&]() {
                UnitTranscript tfs = nc_fs;
                (void)unit_ipa_prove_gpu(tfs, "nc2", nullptr, 0U, noncanon_2x4_gpu,
                                         2U, 4U, nc_pcol, nc_prow, G_gpu, U_ipa);
            },
            "ERR_NONCANONICAL_FR", "2-row GPU witness == r");
    }

    std::cout << "GPU_IPA_TAMPER_REJECT_ALL cases=46\n";
}

void test_legacy_entry_point_g1_validation() {
    const UnitG1Affine valid_pt = derive_safe_generator(
        kGeneratorSuiteSha256TaiCofactorV1, "hyrax-col", 0);
    const G1Jacobian_t valid_jac = unit_affine_to_g1_jacobian(valid_pt);
    const G1Jacobian_t inf_jac = unit_affine_to_g1_jacobian(g1_infinity());
    const G1Jacobian_t off_jac = unit_affine_to_g1_jacobian(make_off_curve_point());
    const G1Jacobian_t ord3_jac = unit_affine_to_g1_jacobian(make_order3_point());
    const G1Jacobian_t ord3r_jac =
        unit_affine_to_g1_jacobian(make_order_3r_point(valid_pt));
    G1Jacobian_t noncanon_jac = valid_jac;
    for (unsigned i = 0; i < 12; ++i) noncanon_jac.x.val[i] = 0xffffffffU;
    G1Jacobian_t malformed_inf_79{};
    malformed_inf_79.x.val[0] = 7U;
    malformed_inf_79.y.val[0] = 9U;
    G1Jacobian_t zero_inf_000{};

    // 1. proof_file_validation::require_valid_g1 accepts valid and canonical infinity,
    //    and rejects off-curve, order-3, order-3r, non-canonical Fp, and malformed Z=0.
    proof_file_validation::require_valid_g1(valid_jac);
    proof_file_validation::require_valid_g1(inf_jac);
    require_any_throw([&]() { proof_file_validation::require_valid_g1(off_jac); },
                      "require_valid_g1 off-curve");
    require_any_throw([&]() { proof_file_validation::require_valid_g1(ord3_jac); },
                      "require_valid_g1 order-3");
    require_any_throw([&]() { proof_file_validation::require_valid_g1(ord3r_jac); },
                      "require_valid_g1 order-3r");
    require_any_throw([&]() { proof_file_validation::require_valid_g1(noncanon_jac); },
                      "require_valid_g1 non-canonical Fp");
    require_any_throw([&]() { proof_file_validation::require_valid_g1(malformed_inf_79); },
                      "require_valid_g1 malformed (7, 9, 0)");
    require_any_throw([&]() { proof_file_validation::require_valid_g1(zero_inf_000); },
                      "require_valid_g1 non-canonical (0, 0, 0)");

    // 1b. GPU IPA prover and commit_rows enforce VLUNIT v1.0 bounds before shifting/allocating.
    {
        std::vector<Fr_t> dummy_fr(4, Fr_t{1, 0, 0, 0, 0, 0, 0, 0});
        FrTensor dummy_tensor(4, dummy_fr.data());
        G1TensorJacobian tiny_g = derive_safe_generators_gpu(
            kGeneratorSuiteSha256TaiCofactorV1, "hyrax-col", 0, 4);
        const UnitG1Affine U_ipa = derive_safe_generator(
            kGeneratorSuiteSha256TaiCofactorV1, "hyrax-ipa-u", 0);
        require_unit_error(
            [&]() { (void)unit_commit_rows_gpu(tiny_g, dummy_tensor, 4096, 32768); },
            "ERR_BOUNDS", "GPU commit_rows rejects rows*cols=2^27");
        require_unit_error(
            [&]() {
                UnitTranscript fs_b;
                std::vector<UnitFr> pc16(16, fr_one()), pr0;
                (void)unit_ipa_prove_gpu(fs_b, "b", nullptr, 0, dummy_tensor,
                                         1, 65536, pc16, pr0, tiny_g, U_ipa);
            },
            "ERR_BOUNDS", "GPU ipa_prove rejects d=16 > 15");
        require_unit_error(
            [&]() {
                UnitTranscript fs_b;
                std::vector<UnitFr> pc15(15, fr_one()), pr12(12, fr_one());
                (void)unit_ipa_prove_gpu(fs_b, "b", nullptr, 0, dummy_tensor,
                                         4096, 32768, pc15, pr12, tiny_g, U_ipa);
            },
            "ERR_BOUNDS", "GPU ipa_prove rejects d+r=27 > 26");
    }

    // 2. verify_multilinear_opening rejects off-curve, order-3, order-3r, non-canonical
    //    in both commitment and proof elements.
    ProofTranscript fs;
    fs.absorb("program", "test-legacy-g1-validation");
    proof_transcript_activate(fs);
    const uint kWidth = 4;
    Commitment gens = Commitment::random(kWidth);
    std::vector<Fr_t> vals(kWidth);
    for (uint i = 0; i < kWidth; ++i) vals[i] = Fr_t{i + 1, 0, 0, 0, 0, 0, 0, 0};
    FrTensor tensor(kWidth, vals.data());
    G1TensorJacobian com = gens.commit_rows(tensor, 1, kWidth);
    const std::vector<Fr_t> point = random_vec(2);
    std::vector<G1Jacobian_t> proof;
    const Fr_t claim = prove_multilinear_opening(gens, tensor, com, point, proof);
    require(verify_multilinear_opening(gens, com, point, claim, proof),
            "legacy control opening must accept");

    const G1Jacobian_t bad_points[6] = {
        off_jac, ord3_jac, ord3r_jac, noncanon_jac, malformed_inf_79, zero_inf_000};
    for (int idx = 0; idx < 6; ++idx) {
        G1TensorJacobian bad_com(1, bad_points[idx]);
        require(!verify_multilinear_opening(gens, bad_com, point, claim, proof),
                "legacy verifier accepted invalid commitment point");
        std::vector<G1Jacobian_t> bad_proof = proof;
        bad_proof[0] = bad_points[idx];
        require(!verify_multilinear_opening(gens, com, point, claim, bad_proof),
                "legacy verifier accepted invalid proof point");
    }
    proof_transcript_deactivate();

    // 3. Binary file deserializers G1TensorJacobian(filename) and G1TensorAffine(filename)
    //    must reject invalid points (including order-3 and malformed Z=0 infinity).
    (void)mkdir("results", 0755);
    const std::string jac_path = "results/test-unit-ipa-invalid-jac.bin";
    const std::string jac_inf_path = "results/test-unit-ipa-invalid-jac-inf.bin";
    const std::string aff_path = "results/test-unit-ipa-invalid-aff.bin";
    {
        std::ofstream out(jac_path, std::ios::binary | std::ios::trunc);
        require(static_cast<bool>(out), "failed to open temp jac bin");
        out.write(reinterpret_cast<const char*>(&ord3_jac), sizeof(G1Jacobian_t));
    }
    {
        std::ofstream out(jac_inf_path, std::ios::binary | std::ios::trunc);
        require(static_cast<bool>(out), "failed to open temp jac inf bin");
        out.write(reinterpret_cast<const char*>(&malformed_inf_79), sizeof(G1Jacobian_t));
    }
    {
        G1Affine_t ord3_aff{ord3_jac.x, ord3_jac.y};
        std::ofstream out(aff_path, std::ios::binary | std::ios::trunc);
        require(static_cast<bool>(out), "failed to open temp aff bin");
        out.write(reinterpret_cast<const char*>(&ord3_aff), sizeof(G1Affine_t));
    }
    try {
        require_any_throw([&]() { G1TensorJacobian loaded(jac_path); },
                          "G1TensorJacobian(file) order-3");
        require_any_throw([&]() { G1TensorJacobian loaded(jac_inf_path); },
                          "G1TensorJacobian(file) malformed (7, 9, 0)");
        require_any_throw([&]() { G1TensorAffine loaded(aff_path); },
                          "G1TensorAffine(file) order-3");
    } catch (...) {
        std::remove(jac_path.c_str());
        std::remove(jac_inf_path.c_str());
        std::remove(aff_path.c_str());
        throw;
    }
    std::remove(jac_path.c_str());
    std::remove(jac_inf_path.c_str());
    std::remove(aff_path.c_str());

    std::cout << "LEGACY_G1_VALIDATION_REJECT_ALL\n";
}

void test_t31_blinded_gpu_vs_cpu_and_large() {
    const std::string sk1 = "verilora-s3-gpu-secret-key-alpha-01";
    const std::string sk2 = "verilora-s3-gpu-secret-key-beta--02";
    const UnitG1Affine U_ipa =
        derive_safe_generator(kGeneratorSuiteSha256TaiCofactorV1, "hyrax-ipa-u", 0);
    const UnitG1Affine H_blind =
        derive_safe_generator(kGeneratorSuiteSha256TaiCofactorV1, "hyrax-blind", 0);

    // 1. Exact GPU-vs-CPU parity for d=1 (1x2), 4x16 (d=4), and 4x4096 (d=12) + 1x32768 (d=15).
    const std::uint32_t kMaxCols = 32768U;
    const G1TensorJacobian G_gpu = derive_safe_generators_gpu(
        kGeneratorSuiteSha256TaiCofactorV1, "hyrax-col", 0, kMaxCols);
    const std::vector<UnitG1Affine> G_cpu = derive_safe_generators(
        kGeneratorSuiteSha256TaiCofactorV1, "hyrax-col", kMaxCols);

    for (const std::pair<std::uint32_t, std::uint32_t>& shp :
         std::vector<std::pair<std::uint32_t, std::uint32_t>>{{1U, 2U}, {4U, 16U}}) {
        const std::uint32_t r = shp.first;
        const std::uint32_t c = shp.second;
        std::vector<UnitFr> mat_cpu(r * c);
        for (std::uint32_t i = 0; i < r * c; ++i) {
            mat_cpu[i] = fr_from_i64(static_cast<std::int64_t>((i * 73U) % 31U) - 15);
        }
        const std::vector<Fr_t> mat_host = unit_fr_vec_to_fr_vec(mat_cpu);
        const FrTensor mat_gpu(r * c, mat_host.data());
        const std::vector<UnitFr> blind1 = unit_derive_inter_blinders(sk1, 3ULL, 1U, 9U, r);
        const std::vector<UnitFr> blind2 = unit_derive_inter_blinders(sk2, 3ULL, 1U, 9U, r);

        const std::vector<UnitG1Affine> C_g1 =
            unit_commit_rows_blinded_gpu(G_gpu, H_blind, mat_gpu, blind1, r, c);
        const std::vector<UnitG1Affine> C_c1 =
            unit_commit_rows_blinded_cpu(G_cpu, H_blind, mat_cpu, blind1, r, c);
        const std::vector<UnitG1Affine> C_g2 =
            unit_commit_rows_blinded_gpu(G_gpu, H_blind, mat_gpu, blind2, r, c);
        require(C_g1 == C_c1, "Blinded GPU vs CPU commit mismatch");
        for (std::uint32_t row = 0; row < r; ++row) {
            require(C_g1[row] != C_g2[row], "Blinded GPU commit hiding failed");
        }

        std::size_t d = 0, rb = 0;
        while ((1U << d) < c) ++d;
        while ((1U << rb) < r) ++rb;
        std::vector<UnitFr> pc(d), pr(rb);
        for (std::size_t i = 0; i < d; ++i) pc[i] = fr_from_u64(43ULL + 19ULL * i);
        for (std::size_t i = 0; i < rb; ++i) pr[i] = fr_from_u64(97ULL + 23ULL * i);
        const std::string tag = "t31-gpu-" + std::to_string(r) + "x" + std::to_string(c);

        UnitTranscript fg, fc, fv;
        const UnitIpaProof pg = unit_ipa_prove_blinded_gpu(
            fg, sk1, "t31.gpu", reinterpret_cast<const std::uint8_t*>(tag.data()), tag.size(),
            mat_gpu, blind1, r, c, pc, pr, G_gpu, U_ipa, H_blind);
        const UnitIpaProof pcpu = unit_ipa_prove_blinded_cpu(
            fc, sk1, "t31.gpu", reinterpret_cast<const std::uint8_t*>(tag.data()), tag.size(),
            mat_cpu, blind1, r, c, pc, pr, G_cpu, U_ipa, H_blind);
        const std::vector<std::uint8_t> wg = unit_ipa_serialize(pg);
        const std::vector<std::uint8_t> wc = unit_ipa_serialize(pcpu);
        require(wg == wc && fg.digest_hex() == fc.digest_hex(),
                "Blinded GPU vs CPU IPA wire/digest mismatch for " + tag);
        const UnitIpaProof dec = unit_ipa_deserialize(wg.data(), wg.size(), d, true);
        unit_ipa_verify(fv, "t31.gpu",
                        reinterpret_cast<const std::uint8_t*>(tag.data()), tag.size(),
                        C_g1, pc, pr, dec, G_cpu, U_ipa, &H_blind);
        require(fv.digest_hex() == fg.digest_hex(), "Blinded verifier digest mismatch");
    }

    // 2. Production-scale 1x32768 (d=15, num_groups > 1): completeness, determinism, hiding, tamper.
    std::vector<UnitFr> big_cpu(kMaxCols);
    for (std::uint32_t i = 0; i < kMaxCols; ++i) {
        big_cpu[i] = fr_from_i64(static_cast<std::int64_t>((i * 29U) % 23U) - 11);
    }
    const std::vector<Fr_t> big_host = unit_fr_vec_to_fr_vec(big_cpu);
    const FrTensor big_gpu(kMaxCols, big_host.data());
    const std::vector<UnitFr> big_b1 = unit_derive_state_blinders(sk1, 2ULL, 0U, 0x10U, 1U);
    const std::vector<UnitFr> big_b2 = unit_derive_state_blinders(sk2, 2ULL, 0U, 0x10U, 1U);
    const std::vector<UnitG1Affine> C_big1 =
        unit_commit_rows_blinded_gpu(G_gpu, H_blind, big_gpu, big_b1, 1U, kMaxCols);
    const std::vector<UnitG1Affine> C_big2 =
        unit_commit_rows_blinded_gpu(G_gpu, H_blind, big_gpu, big_b2, 1U, kMaxCols);
    require(C_big1[0] != C_big2[0], "1x32768 blinded hiding failed");

    UnitTranscript seed_fs;
    seed_fs.absorb("t31", "big-1x32768");
    const std::vector<UnitFr> pc15 = seed_fs.challenge("pc15", 15U);
    const std::vector<UnitFr> pr0;
    const std::string btag = "t31-flat-1x32768";

    UnitTranscript fg1 = seed_fs, fg2 = seed_fs, fv1 = seed_fs;
    const UnitIpaProof pg1 = unit_ipa_prove_blinded_gpu(
        fg1, sk1, "t31.big", reinterpret_cast<const std::uint8_t*>(btag.data()), btag.size(),
        big_gpu, big_b1, 1U, kMaxCols, pc15, pr0, G_gpu, U_ipa, H_blind);
    const UnitIpaProof pg2 = unit_ipa_prove_blinded_gpu(
        fg2, sk1, "t31.big", reinterpret_cast<const std::uint8_t*>(btag.data()), btag.size(),
        big_gpu, big_b1, 1U, kMaxCols, pc15, pr0, G_gpu, U_ipa, H_blind);
    const std::vector<std::uint8_t> wb1 = unit_ipa_serialize(pg1);
    const std::vector<std::uint8_t> wb2 = unit_ipa_serialize(pg2);
    require(wb1.size() == 192U + 192U * 15U && wb1 == wb2 &&
                fg1.digest_hex() == fg2.digest_hex(),
            "1x32768 blinded GPU IPA determinism failed");

    const UnitIpaProof dec_big = unit_ipa_deserialize(wb1.data(), wb1.size(), 15U, true);
    unit_ipa_verify(fv1, "t31.big", reinterpret_cast<const std::uint8_t*>(btag.data()), btag.size(),
                    C_big1, pc15, pr0, dec_big, G_cpu, U_ipa, &H_blind);
    require(fv1.digest_hex() == fg1.digest_hex(), "1x32768 blinded verifier digest mismatch");

    // Tamper A_zk, z_a, z_r, C_big on 1x32768 proof.
    auto expect_bad = [&](const std::vector<UnitG1Affine>& c_in,
                          const UnitIpaProof& p_in, const std::string& lbl) {
        UnitTranscript tv = seed_fs;
        require_unit_error(
            [&]() {
                unit_ipa_verify(tv, "t31.big",
                                reinterpret_cast<const std::uint8_t*>(btag.data()), btag.size(),
                                c_in, pc15, pr0, p_in, G_cpu, U_ipa, &H_blind);
            },
            "ERR_OPENING_REJECTED", lbl);
    };
    {
        UnitIpaProof bad = dec_big;
        bad.A_zk = g1_add(bad.A_zk, H_blind);
        expect_bad(C_big1, bad, "1x32768 tamper A_zk");
    }
    {
        UnitIpaProof bad = dec_big;
        bad.z_a = fr_add(bad.z_a, fr_one());
        expect_bad(C_big1, bad, "1x32768 tamper z_a");
    }
    {
        UnitIpaProof bad = dec_big;
        bad.z_r = fr_add(bad.z_r, fr_one());
        expect_bad(C_big1, bad, "1x32768 tamper z_r");
    }
    expect_bad(C_big2, dec_big, "1x32768 mismatched commitment key");

    std::cout << "GPU_T31_BLINDED_IPA_ACCEPT bytes_1x32768=" << wb1.size() << '\n';

    // VLUNIT v1.3 Hidden-Claim Blinded ZK-IPA GPU vs CPU byte-for-byte parity & tamper.
    {
        const UnitFr v_mle = unit_eval_tensor_mle_gpu(big_gpu, 1U, kMaxCols, pc15, pr0);
        const UnitFr g_v = unit_prf_fr(sk1, "v13-claim-test", "1x32768");
        const UnitG1Affine C_claim = g1_msm({U_ipa, H_blind}, {v_mle, g_v});

        UnitTranscript fgp = seed_fs, fcp = seed_fs, fv = seed_fs;
        const UnitIpaProof pg_bc = unit_ipa_prove_blind_claim_gpu(
            fgp, sk1, "v13.big", reinterpret_cast<const std::uint8_t*>(btag.data()), btag.size(),
            big_gpu, big_b1, 1U, kMaxCols, pc15, pr0, C_claim, g_v, G_gpu, U_ipa, H_blind);
        const UnitIpaProof pc_bc = unit_ipa_prove_blind_claim_cpu(
            fcp, sk1, "v13.big", reinterpret_cast<const std::uint8_t*>(btag.data()), btag.size(),
            big_cpu, big_b1, 1U, kMaxCols, pc15, pr0, C_claim, g_v, G_cpu, U_ipa, H_blind);
        const std::vector<std::uint8_t> wg = unit_ipa_serialize(pg_bc);
        const std::vector<std::uint8_t> wc = unit_ipa_serialize(pc_bc);
        require(wg.size() == 160U + 192U * 15U && wg == wc &&
                    fgp.digest_hex() == fcp.digest_hex(),
                "1x32768 blind-claim GPU vs CPU parity mismatch");

        const UnitIpaProof dec_bc = unit_ipa_deserialize(wg.data(), wg.size(), 15U, true, true);
        unit_ipa_verify_blind_claim(
            fv, "v13.big", reinterpret_cast<const std::uint8_t*>(btag.data()), btag.size(),
            C_big1, pc15, pr0, C_claim, dec_bc, G_cpu, U_ipa, H_blind);
        require(fv.digest_hex() == fgp.digest_hex(), "1x32768 blind-claim verifier digest mismatch");

        const UnitG1Affine C_bad = g1_add(C_claim, U_ipa);
        UnitTranscript fbad = seed_fs;
        require_unit_error(
            [&]() {
                unit_ipa_verify_blind_claim(
                    fbad, "v13.big", reinterpret_cast<const std::uint8_t*>(btag.data()), btag.size(),
                    C_big1, pc15, pr0, C_bad, dec_bc, G_cpu, U_ipa, H_blind);
            },
            "ERR_OPENING_REJECTED", "1x32768 blind-claim tamper C_claim");
        std::cout << "GPU_V13_BLIND_CLAIM_IPA_ACCEPT bytes_1x32768=" << wg.size() << '\n';

        // Explicit-vector mask commitment + blind-claim vec IPA parity (length 64, 45 non-zero).
        const std::size_t m_raw = 45U;
        const std::size_t m_pad = 64U;
        std::vector<UnitFr> a_raw(m_raw), a_pad(m_pad, fr_zero()), b_vec(m_pad);
        for (std::size_t j = 0; j < m_raw; ++j) {
            a_raw[j] = fr_from_u64(1001ULL + 37ULL * j);
            a_pad[j] = a_raw[j];
        }
        UnitFr ip_val = fr_zero();
        for (std::size_t j = 0; j < m_pad; ++j) {
            b_vec[j] = fr_from_u64(503ULL + 19ULL * j);
            ip_val = fr_add(ip_val, fr_mul(a_pad[j], b_vec[j]));
        }
        const UnitFr m_blinder = unit_prf_fr(sk1, "v13-mask-test", "m64");
        const UnitFr c_blinder = unit_prf_fr(sk1, "v13-mask-claim", "m64");
        const UnitG1Affine C_m_gpu = unit_commit_vec_blinded_gpu(G_gpu, H_blind, a_raw, m_blinder);
        const UnitG1Affine C_m_cpu = unit_commit_rows_blinded_cpu(
            G_cpu, H_blind, a_pad, {m_blinder}, 1U, m_pad)[0];
        require(C_m_gpu == C_m_cpu, "unit_commit_vec_blinded_gpu vs CPU mismatch");

        const UnitG1Affine C_ip = g1_msm({U_ipa, H_blind}, {ip_val, c_blinder});
        const std::string mtag = "zk.mask.poly";
        UnitTranscript fmg = seed_fs, fmc = seed_fs, fmv = seed_fs;
        const UnitIpaProof pmg = unit_ipa_prove_blind_claim_vec_gpu(
            fmg, sk1, "v13.mask", reinterpret_cast<const std::uint8_t*>(mtag.data()), mtag.size(),
            a_pad, m_blinder, b_vec, C_ip, c_blinder, G_gpu, U_ipa, H_blind);
        const UnitIpaProof pmc = unit_ipa_prove_blind_claim_vec_cpu(
            fmc, sk1, "v13.mask", reinterpret_cast<const std::uint8_t*>(mtag.data()), mtag.size(),
            a_pad, m_blinder, b_vec, C_ip, c_blinder, G_cpu, U_ipa, H_blind);
        require(unit_ipa_serialize(pmg) == unit_ipa_serialize(pmc) &&
                    fmg.digest_hex() == fmc.digest_hex(),
                "unit_ipa_prove_blind_claim_vec_gpu vs CPU parity mismatch");
        unit_ipa_verify_blind_claim_vec(
            fmv, "v13.mask", reinterpret_cast<const std::uint8_t*>(mtag.data()), mtag.size(),
            C_m_gpu, b_vec, C_ip, pmg, G_cpu, U_ipa, H_blind);
        require(fmv.digest_hex() == fmg.digest_hex(), "mask vec verifier digest mismatch");
        std::cout << "GPU_V13_BLIND_CLAIM_VEC_IPA_ACCEPT bytes_64="
                  << unit_ipa_serialize(pmg).size() << '\n';
    }
}

}  // namespace

int main() {
    try {
        test_mixed_warp_doubling();
        test_safe_generators_gpu_cpu_parity();
        test_witness_tag_gpu_parity();
        test_gpu_vs_cpu_ipa_parity();
        test_large_gpu_prover_cpu_verifier_and_tamper();
        test_legacy_entry_point_g1_validation();
        test_t31_blinded_gpu_vs_cpu_and_large();
        std::cout << "UNIT_IPA_GPU_ACCEPT\n";
        return 0;
    } catch (const std::exception& err) {
        proof_transcript_deactivate();
        std::cerr << "UNIT_IPA_GPU_REJECT " << err.what() << '\n';
        return 1;
    }
}
