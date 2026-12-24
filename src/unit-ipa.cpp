#include "unit-ipa.hpp"
#include "sha256.hpp"
#include "unit-prf.hpp"

#include <algorithm>
#include <cstring>
#include <exception>
#include <system_error>
#include <thread>

namespace verilora_unit {
namespace {

bool is_power_of_two(std::uint64_t x) noexcept {
    return x != 0 && (x & (x - 1)) == 0;
}

std::size_t exact_log2(std::uint64_t x) {
    if (!is_power_of_two(x)) {
        throw UnitProofError("ERR_BOUNDS", "expected power-of-two dimension");
    }
    std::size_t d = 0;
    while ((static_cast<std::uint64_t>(1) << d) < x) ++d;
    return d;
}

void validate_phys_shape(std::uint64_t rows, std::uint64_t cols) {
    if (rows == 0 || rows > kUnitMaxPhysRows ||
        cols < 2 || cols > kUnitMaxPhysCols ||
        !is_power_of_two(rows) || !is_power_of_two(cols) ||
        rows > kUnitMaxPhysElems / cols) {
        throw UnitProofError("ERR_BOUNDS", "invalid physical tensor dimensions");
    }
}

void validate_ipa_bit_dims(std::size_t col_bits, std::size_t row_bits) {
    if (col_bits == 0 || col_bits > kUnitMaxIpaRounds ||
        row_bits > kUnitMaxRowBits ||
        col_bits + row_bits > kUnitMaxTotalBits) {
        throw UnitProofError("ERR_BOUNDS", "IPA dimension exceeds VLUNIT v1.0 bounds");
    }
}

struct IpaReplayResult {
    UnitFr w{};
    std::vector<UnitFr> xs;
    std::vector<UnitFr> xinvs;
    UnitFr c_zk{};
};

IpaReplayResult validate_and_replay_ipa_ex(UnitTranscript& fs,
                                           const std::string& prefix,
                                           const std::uint8_t* target_bytes,
                                           std::size_t target_len,
                                           const std::vector<UnitG1Affine>& C_rows,
                                           const std::vector<UnitFr>* p_col_opt,
                                           const std::vector<UnitFr>* b_vec_opt,
                                           const std::vector<UnitFr>& p_row,
                                           const UnitG1Affine* C_claim_opt,
                                           const UnitIpaProof& proof,
                                           bool check_row_points,
                                           bool check_proof_points) {
    const std::size_t d = (p_col_opt != nullptr) ? p_col_opt->size()
                                                 : exact_log2(b_vec_opt ? b_vec_opt->size() : 0U);
    validate_ipa_bit_dims(d, p_row.size());
    const std::size_t R = static_cast<std::size_t>(1) << p_row.size();
    if (C_rows.size() != R || proof.L.size() != d || proof.R.size() != d) {
        throw UnitProofError("ERR_RECORD_FRAMING", "IPA proof or commitment shape mismatch");
    }
    const bool is_hidden = (C_claim_opt != nullptr);
    if (is_hidden != proof.hidden_claim) {
        throw UnitProofError("ERR_RECORD_FRAMING", "IPA hidden_claim flag mismatch");
    }
    if (is_hidden && !proof.blinded) {
        throw UnitProofError("ERR_RECORD_FRAMING", "hidden-claim IPA requires blinded=true");
    }
    if (!is_hidden && !fr_is_canonical(proof.claim)) {
        throw UnitProofError("ERR_NONCANONICAL_FR", "non-canonical IPA claim scalar");
    }
    if (proof.blinded) {
        if (!fr_is_canonical(proof.z_a) || !fr_is_canonical(proof.z_r)) {
            throw UnitProofError("ERR_NONCANONICAL_FR",
                                 "non-canonical blinded IPA z_a/z_r scalar");
        }
    } else {
        if (!fr_is_canonical(proof.a_final)) {
            throw UnitProofError("ERR_NONCANONICAL_FR", "non-canonical IPA a_final scalar");
        }
    }
    if (p_col_opt != nullptr) {
        for (const UnitFr& c : *p_col_opt) {
            if (!fr_is_canonical(c)) {
                throw UnitProofError("ERR_NONCANONICAL_FR", "non-canonical p_col coordinate");
            }
        }
    } else {
        if (b_vec_opt == nullptr || b_vec_opt->size() != (static_cast<std::size_t>(1) << d)) {
            throw UnitProofError("ERR_BOUNDS", "invalid custom IPA weight vector b_vec");
        }
        for (const UnitFr& c : *b_vec_opt) {
            if (!fr_is_canonical(c)) {
                throw UnitProofError("ERR_NONCANONICAL_FR", "non-canonical b_vec weight");
            }
        }
    }
    for (const UnitFr& c : p_row) {
        if (!fr_is_canonical(c)) {
            throw UnitProofError("ERR_NONCANONICAL_FR", "non-canonical p_row coordinate");
        }
    }
    if (check_row_points) {
        for (const UnitG1Affine& row_c : C_rows) g1_validate_or_throw(row_c);
    }
    if (check_proof_points) {
        for (std::size_t k = 0; k < d; ++k) {
            g1_validate_or_throw(proof.L[k]);
            g1_validate_or_throw(proof.R[k]);
        }
        if (proof.blinded) {
            g1_validate_or_throw(proof.A_zk);
        }
        if (C_claim_opt != nullptr) {
            g1_validate_or_throw(*C_claim_opt);
        }
    }

    fs.absorb(prefix + ".target", target_bytes, target_len);
    if (p_col_opt != nullptr) {
        fs.absorb_fr_vec(prefix + ".u_col", *p_col_opt);
    } else {
        fs.absorb_fr_vec(prefix + ".b_vec", *b_vec_opt);
    }
    fs.absorb_fr_vec(prefix + ".u_row", p_row);
    if (C_claim_opt != nullptr) {
        fs.absorb_g1_aff96(prefix + ".claim_commit", *C_claim_opt);
    } else {
        fs.absorb_fr(prefix + ".claim", proof.claim);
    }
    const UnitFr w = fs.challenge_one(prefix + ".ipa.w");
    if (fr_is_zero(w)) {
        throw UnitProofError("ERR_DEGENERATE_CHALLENGE", "IPA challenge w is zero");
    }

    IpaReplayResult out{};
    out.w = w;
    out.xs.resize(d);
    out.xinvs.resize(d);
    UnitFr product = fr_one();
    for (std::size_t k = 0; k < d; ++k) {
        fs.absorb_g1_pair_aff96(prefix + ".ipa.LR." + std::to_string(k),
                                proof.L[k], proof.R[k]);
        out.xs[k] = fs.challenge_one(prefix + ".ipa.x." + std::to_string(k));
        if (fr_is_zero(out.xs[k])) {
            throw UnitProofError("ERR_DEGENERATE_CHALLENGE",
                                 "IPA challenge x[" + std::to_string(k) + "] is zero");
        }
        out.xinvs[k] = product;
        product = fr_mul(product, out.xs[k]);
    }
    // Inverses are only used in the verification equation, never for the
    // next challenge. Batch them after the immediate per-round zero check.
    UnitFr inv = fr_inv(product);
    for (std::size_t k = d; k-- > 0;) {
        out.xinvs[k] = fr_mul(out.xinvs[k], inv);
        inv = fr_mul(inv, out.xs[k]);
    }
    if (proof.blinded) {
        fs.absorb_g1_aff96(prefix + ".ipa.A", proof.A_zk);
        out.c_zk = fs.challenge_one(prefix + ".ipa.c");
        if (fr_is_zero(out.c_zk)) {
            throw UnitProofError("ERR_DEGENERATE_CHALLENGE",
                                 "blinded IPA challenge c is zero");
        }
        fs.absorb_fr_vec(prefix + ".ipa.z", {proof.z_a, proof.z_r});
    } else {
        fs.absorb_fr(prefix + ".ipa.a", proof.a_final);
    }
    return out;
}

IpaReplayResult validate_and_replay_ipa(UnitTranscript& fs,
                                        const std::string& prefix,
                                        const std::uint8_t* target_bytes,
                                        std::size_t target_len,
                                        const std::vector<UnitG1Affine>& C_rows,
                                        const std::vector<UnitFr>& p_col,
                                        const std::vector<UnitFr>& p_row,
                                        const UnitIpaProof& proof,
                                        bool check_row_points,
                                        bool check_proof_points) {
    return validate_and_replay_ipa_ex(fs, prefix, target_bytes, target_len, C_rows,
                                      &p_col, nullptr, p_row, nullptr, proof,
                                      check_row_points, check_proof_points);
}

UnitFr compute_ipa_b_final(const std::vector<UnitFr>& p_col,
                           const std::vector<UnitFr>& xs,
                           const std::vector<UnitFr>& xinvs) {
    const std::size_t d = p_col.size();
    const UnitFr one = fr_one();
    UnitFr b_final = one;
    for (std::size_t k = 0; k < d; ++k) {
        const UnitFr u_bit = p_col[d - 1 - k];
        const UnitFr term = fr_add(
            fr_mul(xinvs[k], fr_sub(one, u_bit)),
            fr_mul(xs[k], u_bit));
        b_final = fr_mul(b_final, term);
    }
    return b_final;
}

void expand_ipa_factors(UnitFr* dst, UnitFr scale, const std::vector<UnitFr>& xs,
                        const std::vector<UnitFr>& xinvs, std::size_t begin, std::size_t end) {
    dst[0] = scale;
    for (std::size_t k = begin; k < end; ++k) {
        for (std::size_t i = std::size_t{1} << (k - begin); i-- > 0;) {
            const UnitFr base = dst[i];
            dst[2*i] = fr_mul(base, xinvs[k]);
            dst[2*i+1] = fr_mul(base, xs[k]);
        }
    }
}

std::vector<UnitFr> compute_ipa_s_weights(const std::vector<UnitFr>& xs,
                                          const std::vector<UnitFr>& xinvs) {
    std::vector<UnitFr> s_weights(std::size_t{1} << xs.size());
    expand_ipa_factors(s_weights.data(), fr_one(), xs, xinvs, 0, xs.size());
    return s_weights;
}

// Round zero indexes the most significant bit. Split the tensor product
// into high and low bits, then fuse scaling and summation without
// allocating an O(W) vector per opening.
void accumulate_ipa_factors(std::vector<UnitFr>& dst, UnitFr scale,
                            const UnitDeferredIpaCheck& check) {
    const std::size_t d = check.xs.size();
    const std::size_t split = d / 2;
    constexpr std::size_t cap = std::size_t{1} << ((kUnitMaxIpaRounds + 1) / 2);
    UnitFr high[cap], low[cap];
    expand_ipa_factors(high, scale, check.xs, check.xinvs, 0, split);
    expand_ipa_factors(low, fr_one(), check.xs, check.xinvs, split, d);
    std::size_t pos = 0;
    for (std::size_t i = 0; i < (std::size_t{1} << split); ++i) {
        for (std::size_t j = 0; j < (std::size_t{1} << (d-split)); ++j, ++pos) {
            dst[pos] = fr_add(dst[pos], fr_mul(high[i], low[j]));
        }
    }
}

}  // namespace

std::vector<UnitFr> unit_mle_weights(const std::vector<UnitFr>& point) {
    const std::size_t d = point.size();
    if (d > 26) {
        throw UnitProofError("ERR_BOUNDS", "MLE point dimension exceeds limit");
    }
    std::vector<UnitFr> cur(std::size_t{1} << d);
    cur[0] = fr_one();
    for (std::size_t bit = 0; bit < d; ++bit) {
        const UnitFr u = point[bit];
        const std::size_t half = std::size_t{1} << bit;
        for (std::size_t i = 0; i < half; ++i) {
            const UnitFr hi = fr_mul(cur[i], u);
            cur[i] = fr_sub(cur[i], hi);
            cur[i + half] = hi;
        }
    }
    return cur;
}

void unit_split_layout_point(UnitLayoutKind layout,
                             std::uint32_t phys_rows,
                             std::uint32_t phys_cols,
                             const std::vector<UnitFr>& u_col,
                             const std::vector<UnitFr>& u_row,
                             std::vector<UnitFr>& p_col_out,
                             std::vector<UnitFr>& p_row_out) {
    validate_phys_shape(phys_rows, phys_cols);
    const std::size_t dc_phys = exact_log2(phys_cols);
    const std::size_t dr_phys = exact_log2(phys_rows);
    validate_ipa_bit_dims(dc_phys, dr_phys);
    if (layout == UnitLayoutKind::Padded2D) {
        if (u_col.size() != dc_phys || u_row.size() != dr_phys) {
            throw UnitProofError("ERR_VIEW_MISMATCH",
                                 "2D coordinate width does not match physical shape");
        }
        p_col_out = u_col;
        p_row_out = u_row;
        return;
    }
    if (layout == UnitLayoutKind::FlatFolded) {
        // VLUNIT v1.0 Section 4.2: phys_cols = min(E, 32768), phys_rows = E / phys_cols.
        const std::uint64_t elems =
            static_cast<std::uint64_t>(phys_rows) * static_cast<std::uint64_t>(phys_cols);
        const std::uint64_t expected_cols =
            elems < kUnitMaxPhysCols ? elems : static_cast<std::uint64_t>(kUnitMaxPhysCols);
        if (static_cast<std::uint64_t>(phys_cols) != expected_cols ||
            static_cast<std::uint64_t>(phys_rows) != elems / expected_cols) {
            throw UnitProofError("ERR_BOUNDS",
                                 "LAYOUT_FLAT_FOLDED requires phys_cols = min(E, 32768)");
        }
        if (u_col.size() > kUnitMaxTotalBits || u_row.size() > kUnitMaxTotalBits ||
            u_col.size() + u_row.size() != dc_phys + dr_phys) {
            throw UnitProofError("ERR_VIEW_MISMATCH",
                                 "flat-folded total coordinate width mismatch");
        }
        std::vector<UnitFr> flat;
        flat.reserve(dc_phys + dr_phys);
        flat.insert(flat.end(), u_col.begin(), u_col.end());
        flat.insert(flat.end(), u_row.begin(), u_row.end());
        p_col_out.assign(flat.begin(), flat.begin() + static_cast<std::ptrdiff_t>(dc_phys));
        p_row_out.assign(flat.begin() + static_cast<std::ptrdiff_t>(dc_phys), flat.end());
        return;
    }
    throw UnitProofError("ERR_STATEMENT_SCHEMA", "unknown layout_kind");
}

std::vector<std::uint8_t> unit_ipa_serialize(const UnitIpaProof& proof) {
    if (proof.L.size() != proof.R.size() || proof.L.empty() ||
        proof.L.size() > kUnitMaxIpaRounds) {
        throw UnitProofError("ERR_RECORD_FRAMING", "invalid IPA round count");
    }
    if (proof.hidden_claim && !proof.blinded) {
        throw UnitProofError("ERR_RECORD_FRAMING", "hidden_claim IPA requires blinded=true");
    }
    if (!proof.hidden_claim && !fr_is_canonical(proof.claim)) {
        throw UnitProofError("ERR_NONCANONICAL_FR", "non-canonical IPA claim scalar");
    }
    const std::size_t d = proof.L.size();
    for (std::size_t k = 0; k < d; ++k) {
        g1_validate_or_throw(proof.L[k]);
        g1_validate_or_throw(proof.R[k]);
    }
    if (!proof.blinded) {
        if (!fr_is_canonical(proof.a_final)) {
            throw UnitProofError("ERR_NONCANONICAL_FR", "non-canonical IPA a_final scalar");
        }
        std::vector<std::uint8_t> out(64 + 192 * d);
        std::size_t off = 0;
        fr_to_bytes_le32(proof.claim, out.data() + off);
        off += 32;
        for (std::size_t k = 0; k < d; ++k) {
            g1_to_bytes_aff96(proof.L[k], out.data() + off);
            off += 96;
        }
        for (std::size_t k = 0; k < d; ++k) {
            g1_to_bytes_aff96(proof.R[k], out.data() + off);
            off += 96;
        }
        fr_to_bytes_le32(proof.a_final, out.data() + off);
        return out;
    }

    if (!fr_is_canonical(proof.z_a) || !fr_is_canonical(proof.z_r)) {
        throw UnitProofError("ERR_NONCANONICAL_FR", "non-canonical blinded IPA scalar");
    }
    g1_validate_or_throw(proof.A_zk);
    const std::size_t claim_bytes = proof.hidden_claim ? 0U : 32U;
    std::vector<std::uint8_t> out(160U + claim_bytes + 192U * d);
    std::size_t off = 0;
    if (!proof.hidden_claim) {
        fr_to_bytes_le32(proof.claim, out.data() + off);
        off += 32;
    }
    for (std::size_t k = 0; k < d; ++k) {
        g1_to_bytes_aff96(proof.L[k], out.data() + off);
        off += 96;
    }
    for (std::size_t k = 0; k < d; ++k) {
        g1_to_bytes_aff96(proof.R[k], out.data() + off);
        off += 96;
    }
    g1_to_bytes_aff96(proof.A_zk, out.data() + off);
    off += 96;
    fr_to_bytes_le32(proof.z_a, out.data() + off);
    off += 32;
    fr_to_bytes_le32(proof.z_r, out.data() + off);
    return out;
}

UnitIpaProof unit_ipa_deserialize(const std::uint8_t* data,
                                  std::size_t len,
                                  std::size_t d,
                                  bool blinded,
                                  bool hidden_claim) {
    if (d == 0 || d > kUnitMaxIpaRounds) {
        throw UnitProofError("ERR_BOUNDS", "invalid IPA dimension d");
    }
    if (hidden_claim && !blinded) {
        throw UnitProofError("ERR_RECORD_FRAMING", "hidden_claim IPA requires blinded=true");
    }
    const std::size_t expected =
        (hidden_claim ? 160U : (blinded ? 192U : 64U)) + 192U * d;
    if (len != expected) {
        throw UnitProofError("ERR_RECORD_FRAMING",
                             "IPA payload size mismatch");
    }
    UnitIpaProof out{};
    out.blinded = blinded;
    out.hidden_claim = hidden_claim;
    std::size_t off = 0;
    if (!hidden_claim) {
        out.claim = fr_from_bytes_le32(data + off);
        off += 32;
    }
    if (!blinded) {
        const std::vector<UnitG1Affine> lr_pts =
            g1_batch_from_bytes_aff96(data + off, 2U * d);
        off += 192U * d;
        out.L.assign(lr_pts.begin(), lr_pts.begin() + static_cast<std::ptrdiff_t>(d));
        out.R.assign(lr_pts.begin() + static_cast<std::ptrdiff_t>(d), lr_pts.end());
        out.a_final = fr_from_bytes_le32(data + off);
        return out;
    }
    const std::vector<UnitG1Affine> pts =
        g1_batch_from_bytes_aff96(data + off, 2U * d + 1U);
    off += 96U * (2U * d + 1U);
    out.L.assign(pts.begin(), pts.begin() + static_cast<std::ptrdiff_t>(d));
    out.R.assign(pts.begin() + static_cast<std::ptrdiff_t>(d),
                 pts.begin() + static_cast<std::ptrdiff_t>(2U * d));
    out.A_zk = pts[2U * d];
    out.z_a = fr_from_bytes_le32(data + off);
    off += 32;
    out.z_r = fr_from_bytes_le32(data + off);
    return out;
}

std::vector<UnitG1Affine> unit_commit_rows_cpu(
    const std::vector<UnitG1Affine>& G_col,
    const std::vector<UnitFr>& matrix,
    std::size_t rows,
    std::size_t cols) {
    validate_phys_shape(rows, cols);
    if (cols > G_col.size() || matrix.size() != rows * cols) {
        throw UnitProofError("ERR_BOUNDS", "unit_commit_rows_cpu shape mismatch");
    }
    std::vector<UnitG1Affine> g_slice(G_col.begin(),
                                      G_col.begin() + static_cast<std::ptrdiff_t>(cols));
    std::vector<UnitG1Affine> commits(rows);
    std::vector<UnitFr> row_scalars(cols);
    for (std::size_t r = 0; r < rows; ++r) {
        std::copy(matrix.begin() + static_cast<std::ptrdiff_t>(r * cols),
                  matrix.begin() + static_cast<std::ptrdiff_t>((r + 1) * cols),
                  row_scalars.begin());
        commits[r] = g1_msm(g_slice, row_scalars);
    }
    return commits;
}

std::vector<UnitG1Affine> unit_commit_rows_blinded_cpu(
    const std::vector<UnitG1Affine>& G_col,
    const UnitG1Affine& H_blind,
    const std::vector<UnitFr>& matrix,
    const std::vector<UnitFr>& row_blinders,
    std::size_t rows,
    std::size_t cols) {
    validate_phys_shape(rows, cols);
    if (cols > G_col.size() || matrix.size() != rows * cols ||
        row_blinders.size() != rows) {
        throw UnitProofError("ERR_BOUNDS", "unit_commit_rows_blinded_cpu shape mismatch");
    }
    g1_validate_or_throw(H_blind);
    if (H_blind.infinity) {
        throw UnitProofError("ERR_POINT_NOT_IN_SUBGROUP", "H_blind cannot be infinity");
    }
    std::vector<UnitG1Affine> commits = unit_commit_rows_cpu(G_col, matrix, rows, cols);
    g1_add_scaled_base_batch(commits, H_blind, row_blinders);
    return commits;
}

UnitIpaProof unit_ipa_prove_cpu(UnitTranscript& fs,
                                const std::string& prefix,
                                const std::uint8_t* target_bytes,
                                std::size_t target_len,
                                const std::vector<UnitFr>& matrix,
                                std::size_t rows,
                                std::size_t cols,
                                const std::vector<UnitFr>& p_col,
                                const std::vector<UnitFr>& p_row,
                                const std::vector<UnitG1Affine>& G_col,
                                const UnitG1Affine& U_ipa) {
    const std::size_t d = p_col.size();
    validate_ipa_bit_dims(d, p_row.size());
    const std::uint64_t expected_cols = static_cast<std::uint64_t>(1) << d;
    const std::uint64_t expected_rows = static_cast<std::uint64_t>(1) << p_row.size();
    if (static_cast<std::uint64_t>(cols) != expected_cols ||
        static_cast<std::uint64_t>(rows) != expected_rows ||
        matrix.size() != static_cast<std::size_t>(expected_rows * expected_cols) ||
        G_col.size() < cols) {
        throw UnitProofError("ERR_BOUNDS", "unit_ipa_prove_cpu shape mismatch");
    }
    g1_validate_or_throw(U_ipa);
    if (U_ipa.infinity) {
        throw UnitProofError("ERR_POINT_NOT_IN_SUBGROUP", "U_ipa cannot be infinity");
    }

    // Step 1: Fold rows by eq(p_row, i) to obtain a^(0) of length W = cols.
    std::vector<UnitFr> a_cur(cols, fr_zero());
    if (rows == 1) {
        std::copy(matrix.begin(), matrix.end(), a_cur.begin());
    } else {
        const std::vector<UnitFr> w_row = unit_mle_weights(p_row);
        for (std::size_t ri = 0; ri < rows; ++ri) {
            const UnitFr wr = w_row[ri];
            for (std::size_t ci = 0; ci < cols; ++ci) {
                a_cur[ci] = fr_add(a_cur[ci], fr_mul(wr, matrix[ri * cols + ci]));
            }
        }
    }

    // Step 2: Column weights b^(0)_j = eq(p_col, j) and claim = <a^(0), b^(0)>.
    std::vector<UnitFr> b_cur = unit_mle_weights(p_col);
    UnitFr claim = fr_zero();
    for (std::size_t j = 0; j < cols; ++j) {
        claim = fr_add(claim, fr_mul(a_cur[j], b_cur[j]));
    }

    // Step 3: Transcript binding per VLUNIT v1.0 Section 7.3.
    fs.absorb(prefix + ".target", target_bytes, target_len);
    fs.absorb_fr_vec(prefix + ".u_col", p_col);
    fs.absorb_fr_vec(prefix + ".u_row", p_row);
    fs.absorb_fr(prefix + ".claim", claim);
    const UnitFr w = fs.challenge_one(prefix + ".ipa.w");
    if (fr_is_zero(w)) {
        throw UnitProofError("ERR_DEGENERATE_CHALLENGE", "IPA challenge w is zero");
    }
    const UnitG1Affine u_prime = g1_mul(U_ipa, w);

    // Step 4: d folding rounds (MSB-first half split).
    std::vector<UnitG1Affine> g_cur(G_col.begin(),
                                    G_col.begin() + static_cast<std::ptrdiff_t>(cols));
    UnitIpaProof proof{};
    proof.claim = claim;
    proof.L.resize(d);
    proof.R.resize(d);

    for (std::size_t k = 0; k < d; ++k) {
        const std::size_t nh = a_cur.size() / 2;
        std::vector<UnitFr> aL(a_cur.begin(), a_cur.begin() + static_cast<std::ptrdiff_t>(nh));
        std::vector<UnitFr> aR(a_cur.begin() + static_cast<std::ptrdiff_t>(nh), a_cur.end());
        std::vector<UnitG1Affine> gL(g_cur.begin(), g_cur.begin() + static_cast<std::ptrdiff_t>(nh));
        std::vector<UnitG1Affine> gR(g_cur.begin() + static_cast<std::ptrdiff_t>(nh), g_cur.end());

        UnitFr cL = fr_zero();
        UnitFr cR = fr_zero();
        for (std::size_t i = 0; i < nh; ++i) {
            cL = fr_add(cL, fr_mul(aL[i], b_cur[nh + i]));
            cR = fr_add(cR, fr_mul(aR[i], b_cur[i]));
        }
        proof.L[k] = g1_add(g1_msm(gR, aL), g1_mul(u_prime, cL));
        proof.R[k] = g1_add(g1_msm(gL, aR), g1_mul(u_prime, cR));

        fs.absorb_g1_pair_aff96(prefix + ".ipa.LR." + std::to_string(k),
                                proof.L[k], proof.R[k]);
        const UnitFr xk = fs.challenge_one(prefix + ".ipa.x." + std::to_string(k));
        if (fr_is_zero(xk)) {
            throw UnitProofError("ERR_DEGENERATE_CHALLENGE",
                                 "IPA challenge x[" + std::to_string(k) + "] is zero");
        }
        const UnitFr xinv = fr_inv(xk);

        std::vector<UnitFr> a_next(nh), b_next(nh);
        std::vector<UnitG1Affine> g_next(nh);
        for (std::size_t i = 0; i < nh; ++i) {
            a_next[i] = fr_add(fr_mul(aL[i], xk), fr_mul(aR[i], xinv));
            b_next[i] = fr_add(fr_mul(b_cur[i], xinv), fr_mul(b_cur[nh + i], xk));
            g_next[i] = g1_add(g1_mul(gL[i], xinv), g1_mul(gR[i], xk));
        }
        a_cur.swap(a_next);
        b_cur.swap(b_next);
        g_cur.swap(g_next);
    }

    proof.a_final = a_cur[0];
    fs.absorb_fr(prefix + ".ipa.a", proof.a_final);
    return proof;
}

UnitIpaProof unit_ipa_prove_blinded_cpu(UnitTranscript& fs,
                                        const std::string& sk,
                                        const std::string& prefix,
                                        const std::uint8_t* target_bytes,
                                        std::size_t target_len,
                                        const std::vector<UnitFr>& matrix,
                                        const std::vector<UnitFr>& row_blinders,
                                        std::size_t rows,
                                        std::size_t cols,
                                        const std::vector<UnitFr>& p_col,
                                        const std::vector<UnitFr>& p_row,
                                        const std::vector<UnitG1Affine>& G_col,
                                        const UnitG1Affine& U_ipa,
                                        const UnitG1Affine& H_blind) {
    const std::size_t d = p_col.size();
    validate_ipa_bit_dims(d, p_row.size());
    const std::uint64_t expected_cols = static_cast<std::uint64_t>(1) << d;
    const std::uint64_t expected_rows = static_cast<std::uint64_t>(1) << p_row.size();
    if (static_cast<std::uint64_t>(cols) != expected_cols ||
        static_cast<std::uint64_t>(rows) != expected_rows ||
        matrix.size() != static_cast<std::size_t>(expected_rows * expected_cols) ||
        row_blinders.size() != rows || G_col.size() < cols) {
        throw UnitProofError("ERR_BOUNDS", "unit_ipa_prove_blinded_cpu shape mismatch");
    }
    if (sk.empty()) {
        throw UnitProofError("ERR_BOUNDS", "unit_ipa_prove_blinded_cpu empty PRF key");
    }
    g1_validate_or_throw(U_ipa);
    g1_validate_or_throw(H_blind);
    if (U_ipa.infinity || H_blind.infinity) {
        throw UnitProofError("ERR_POINT_NOT_IN_SUBGROUP",
                             "U_ipa and H_blind cannot be infinity");
    }
    for (const UnitFr& r : row_blinders) {
        if (!fr_is_canonical(r)) {
            throw UnitProofError("ERR_NONCANONICAL_FR", "non-canonical row blinder");
        }
    }

    // Step 1: Fold rows and row blinders by eq(p_row, i).
    std::vector<UnitFr> a_cur(cols, fr_zero());
    UnitFr r_cur = fr_zero();
    if (rows == 1) {
        std::copy(matrix.begin(), matrix.end(), a_cur.begin());
        r_cur = row_blinders[0];
    } else {
        const std::vector<UnitFr> w_row = unit_mle_weights(p_row);
        for (std::size_t ri = 0; ri < rows; ++ri) {
            const UnitFr wr = w_row[ri];
            r_cur = fr_add(r_cur, fr_mul(wr, row_blinders[ri]));
            for (std::size_t ci = 0; ci < cols; ++ci) {
                a_cur[ci] = fr_add(a_cur[ci], fr_mul(wr, matrix[ri * cols + ci]));
            }
        }
    }

    // Step 2: Column weights b^(0)_j = eq(p_col, j) and claim = <a^(0), b^(0)>.
    std::vector<UnitFr> b_cur = unit_mle_weights(p_col);
    UnitFr claim = fr_zero();
    for (std::size_t j = 0; j < cols; ++j) {
        claim = fr_add(claim, fr_mul(a_cur[j], b_cur[j]));
    }

    // Step 3: Transcript binding per VLUNIT v1.2 Section 3.2.
    fs.absorb(prefix + ".target", target_bytes, target_len);
    fs.absorb_fr_vec(prefix + ".u_col", p_col);
    fs.absorb_fr_vec(prefix + ".u_row", p_row);
    fs.absorb_fr(prefix + ".claim", claim);
    const UnitFr w = fs.challenge_one(prefix + ".ipa.w");
    if (fr_is_zero(w)) {
        throw UnitProofError("ERR_DEGENERATE_CHALLENGE", "IPA challenge w is zero");
    }
    const UnitG1Affine u_prime = g1_mul(U_ipa, w);

    // Step 4: d blinded folding rounds.
    std::vector<UnitG1Affine> g_cur(G_col.begin(),
                                    G_col.begin() + static_cast<std::ptrdiff_t>(cols));
    UnitIpaProof proof{};
    proof.blinded = true;
    proof.claim = claim;
    proof.L.resize(d);
    proof.R.resize(d);

    for (std::size_t k = 0; k < d; ++k) {
        const std::size_t nh = a_cur.size() / 2;
        std::vector<UnitFr> aL(a_cur.begin(), a_cur.begin() + static_cast<std::ptrdiff_t>(nh));
        std::vector<UnitFr> aR(a_cur.begin() + static_cast<std::ptrdiff_t>(nh), a_cur.end());
        std::vector<UnitG1Affine> gL(g_cur.begin(), g_cur.begin() + static_cast<std::ptrdiff_t>(nh));
        std::vector<UnitG1Affine> gR(g_cur.begin() + static_cast<std::ptrdiff_t>(nh), g_cur.end());

        UnitFr cL = fr_zero();
        UnitFr cR = fr_zero();
        for (std::size_t i = 0; i < nh; ++i) {
            cL = fr_add(cL, fr_mul(aL[i], b_cur[nh + i]));
            cR = fr_add(cR, fr_mul(aR[i], b_cur[i]));
        }
        const UnitFr l_k = unit_prf_fr(
            sk, "ipa-eph", unit_prf_ctx_ipa_eph(fs.state(), "L", static_cast<std::uint32_t>(k)));
        const UnitFr r_k = unit_prf_fr(
            sk, "ipa-eph", unit_prf_ctx_ipa_eph(fs.state(), "R", static_cast<std::uint32_t>(k)));

        proof.L[k] = g1_add(g1_add(g1_msm(gR, aL), g1_mul(u_prime, cL)),
                            g1_mul(H_blind, l_k));
        proof.R[k] = g1_add(g1_add(g1_msm(gL, aR), g1_mul(u_prime, cR)),
                            g1_mul(H_blind, r_k));

        fs.absorb_g1_pair_aff96(prefix + ".ipa.LR." + std::to_string(k),
                                proof.L[k], proof.R[k]);
        const UnitFr xk = fs.challenge_one(prefix + ".ipa.x." + std::to_string(k));
        if (fr_is_zero(xk)) {
            throw UnitProofError("ERR_DEGENERATE_CHALLENGE",
                                 "IPA challenge x[" + std::to_string(k) + "] is zero");
        }
        const UnitFr xinv = fr_inv(xk);

        std::vector<UnitFr> a_next(nh), b_next(nh);
        std::vector<UnitG1Affine> g_next(nh);
        for (std::size_t i = 0; i < nh; ++i) {
            a_next[i] = fr_add(fr_mul(aL[i], xk), fr_mul(aR[i], xinv));
            b_next[i] = fr_add(fr_mul(b_cur[i], xinv), fr_mul(b_cur[nh + i], xk));
            g_next[i] = g1_add(g1_mul(gL[i], xinv), g1_mul(gR[i], xk));
        }
        r_cur = fr_add(fr_add(fr_mul(fr_sqr(xk), l_k), r_cur),
                       fr_mul(fr_sqr(xinv), r_k));
        a_cur.swap(a_next);
        b_cur.swap(b_next);
        g_cur.swap(g_next);
    }

    // Step 5: Final 1-move Okamoto ZK step.
    const UnitFr d_a = unit_prf_fr(sk, "ipa-eph", unit_prf_ctx_ipa_eph(fs.state(), "da", 0U));
    const UnitFr d_r = unit_prf_fr(sk, "ipa-eph", unit_prf_ctx_ipa_eph(fs.state(), "dr", 0U));
    const UnitFr a0 = a_cur[0];
    const UnitFr b0 = b_cur[0];
    proof.A_zk = g1_add(
        g1_add(g1_mul(g_cur[0], d_a), g1_mul(u_prime, fr_mul(d_a, b0))),
        g1_mul(H_blind, d_r));
    fs.absorb_g1_aff96(prefix + ".ipa.A", proof.A_zk);
    const UnitFr c = fs.challenge_one(prefix + ".ipa.c");
    if (fr_is_zero(c)) {
        throw UnitProofError("ERR_DEGENERATE_CHALLENGE", "blinded IPA challenge c is zero");
    }
    proof.z_a = fr_add(d_a, fr_mul(c, a0));
    proof.z_r = fr_add(d_r, fr_mul(c, r_cur));
    fs.absorb_fr_vec(prefix + ".ipa.z", {proof.z_a, proof.z_r});
    return proof;
}

namespace {

UnitIpaProof prove_blind_claim_core_cpu(UnitTranscript& fs,
                                        const std::string& sk,
                                        const std::string& prefix,
                                        const std::uint8_t* target_bytes,
                                        std::size_t target_len,
                                        std::vector<UnitFr> a_cur,
                                        UnitFr r_cur,
                                        std::vector<UnitFr> b_cur,
                                        const std::vector<UnitFr>* p_col_opt,
                                        const std::vector<UnitFr>& p_row,
                                        const UnitG1Affine& C_claim,
                                        const UnitFr& claim_blinder,
                                        const std::vector<UnitG1Affine>& G_col,
                                        const UnitG1Affine& U_ipa,
                                        const UnitG1Affine& H_blind) {
    const std::size_t cols = a_cur.size();
    const std::size_t d = exact_log2(cols);
    validate_ipa_bit_dims(d, p_row.size());
    if (b_cur.size() != cols || G_col.size() < cols) {
        throw UnitProofError("ERR_BOUNDS", "blind-claim IPA vector length mismatch");
    }
    if (sk.empty()) {
        throw UnitProofError("ERR_BOUNDS", "blind-claim IPA empty PRF key");
    }
    if (!fr_is_canonical(r_cur) || !fr_is_canonical(claim_blinder)) {
        throw UnitProofError("ERR_NONCANONICAL_FR", "non-canonical blind-claim IPA blinder");
    }
    g1_validate_or_throw(U_ipa);
    g1_validate_or_throw(H_blind);
    g1_validate_or_throw(C_claim);
    if (U_ipa.infinity || H_blind.infinity) {
        throw UnitProofError("ERR_POINT_NOT_IN_SUBGROUP", "U_ipa and H_blind cannot be infinity");
    }

    fs.absorb(prefix + ".target", target_bytes, target_len);
    if (p_col_opt != nullptr) {
        fs.absorb_fr_vec(prefix + ".u_col", *p_col_opt);
    } else {
        fs.absorb_fr_vec(prefix + ".b_vec", b_cur);
    }
    fs.absorb_fr_vec(prefix + ".u_row", p_row);
    fs.absorb_g1_aff96(prefix + ".claim_commit", C_claim);
    const UnitFr w = fs.challenge_one(prefix + ".ipa.w");
    if (fr_is_zero(w)) {
        throw UnitProofError("ERR_DEGENERATE_CHALLENGE", "IPA challenge w is zero");
    }
    const UnitG1Affine u_prime = g1_mul(U_ipa, w);
    // Combine row blinder with [w] * claim_blinder from P_0 = C_row + [w] C_claim.
    r_cur = fr_add(r_cur, fr_mul(w, claim_blinder));

    std::vector<UnitG1Affine> g_cur(G_col.begin(),
                                    G_col.begin() + static_cast<std::ptrdiff_t>(cols));
    UnitIpaProof proof{};
    proof.blinded = true;
    proof.hidden_claim = true;
    proof.L.resize(d);
    proof.R.resize(d);

    for (std::size_t k = 0; k < d; ++k) {
        const std::size_t nh = a_cur.size() / 2;
        std::vector<UnitFr> aL(a_cur.begin(), a_cur.begin() + static_cast<std::ptrdiff_t>(nh));
        std::vector<UnitFr> aR(a_cur.begin() + static_cast<std::ptrdiff_t>(nh), a_cur.end());
        std::vector<UnitG1Affine> gL(g_cur.begin(), g_cur.begin() + static_cast<std::ptrdiff_t>(nh));
        std::vector<UnitG1Affine> gR(g_cur.begin() + static_cast<std::ptrdiff_t>(nh), g_cur.end());

        UnitFr cL = fr_zero();
        UnitFr cR = fr_zero();
        for (std::size_t i = 0; i < nh; ++i) {
            cL = fr_add(cL, fr_mul(aL[i], b_cur[nh + i]));
            cR = fr_add(cR, fr_mul(aR[i], b_cur[i]));
        }
        const UnitFr l_k = unit_prf_fr(
            sk, "ipa-eph-v13", unit_prf_ctx_ipa_eph(fs.state(), "L", static_cast<std::uint32_t>(k)));
        const UnitFr r_k = unit_prf_fr(
            sk, "ipa-eph-v13", unit_prf_ctx_ipa_eph(fs.state(), "R", static_cast<std::uint32_t>(k)));

        proof.L[k] = g1_add(g1_add(g1_msm(gR, aL), g1_mul(u_prime, cL)),
                            g1_mul(H_blind, l_k));
        proof.R[k] = g1_add(g1_add(g1_msm(gL, aR), g1_mul(u_prime, cR)),
                            g1_mul(H_blind, r_k));

        fs.absorb_g1_pair_aff96(prefix + ".ipa.LR." + std::to_string(k),
                                proof.L[k], proof.R[k]);
        const UnitFr xk = fs.challenge_one(prefix + ".ipa.x." + std::to_string(k));
        if (fr_is_zero(xk)) {
            throw UnitProofError("ERR_DEGENERATE_CHALLENGE",
                                 "IPA challenge x[" + std::to_string(k) + "] is zero");
        }
        const UnitFr xinv = fr_inv(xk);

        std::vector<UnitFr> a_next(nh), b_next(nh);
        std::vector<UnitG1Affine> g_next(nh);
        for (std::size_t i = 0; i < nh; ++i) {
            a_next[i] = fr_add(fr_mul(aL[i], xk), fr_mul(aR[i], xinv));
            b_next[i] = fr_add(fr_mul(b_cur[i], xinv), fr_mul(b_cur[nh + i], xk));
            g_next[i] = g1_add(g1_mul(gL[i], xinv), g1_mul(gR[i], xk));
        }
        r_cur = fr_add(fr_add(fr_mul(fr_sqr(xk), l_k), r_cur),
                       fr_mul(fr_sqr(xinv), r_k));
        a_cur.swap(a_next);
        b_cur.swap(b_next);
        g_cur.swap(g_next);
    }

    const UnitFr d_a = unit_prf_fr(sk, "ipa-eph-v13", unit_prf_ctx_ipa_eph(fs.state(), "da", 0U));
    const UnitFr d_r = unit_prf_fr(sk, "ipa-eph-v13", unit_prf_ctx_ipa_eph(fs.state(), "dr", 0U));
    const UnitFr a0 = a_cur[0];
    const UnitFr b0 = b_cur[0];
    proof.A_zk = g1_add(
        g1_add(g1_mul(g_cur[0], d_a), g1_mul(u_prime, fr_mul(d_a, b0))),
        g1_mul(H_blind, d_r));
    fs.absorb_g1_aff96(prefix + ".ipa.A", proof.A_zk);
    const UnitFr c = fs.challenge_one(prefix + ".ipa.c");
    if (fr_is_zero(c)) {
        throw UnitProofError("ERR_DEGENERATE_CHALLENGE", "blind-claim IPA challenge c is zero");
    }
    proof.z_a = fr_add(d_a, fr_mul(c, a0));
    proof.z_r = fr_add(d_r, fr_mul(c, r_cur));
    fs.absorb_fr_vec(prefix + ".ipa.z", {proof.z_a, proof.z_r});
    return proof;
}

void verify_blind_claim_core(UnitTranscript& fs,
                             const std::string& prefix,
                             const std::uint8_t* target_bytes,
                             std::size_t target_len,
                             const std::vector<UnitG1Affine>& C_rows,
                             const std::vector<UnitFr>* p_col_opt,
                             const std::vector<UnitFr>* b_vec_opt,
                             const std::vector<UnitFr>& p_row,
                             const UnitG1Affine& C_claim,
                             const UnitIpaProof& proof,
                             const std::vector<UnitG1Affine>& G_col,
                             const UnitG1Affine& U_ipa,
                             const UnitG1Affine& H_blind) {
    const std::size_t d = (p_col_opt != nullptr) ? p_col_opt->size()
                                                 : exact_log2(b_vec_opt ? b_vec_opt->size() : 0U);
    validate_ipa_bit_dims(d, p_row.size());
    const std::size_t W = static_cast<std::size_t>(1) << d;
    const std::size_t R = static_cast<std::size_t>(1) << p_row.size();
    if (G_col.size() < W) {
        throw UnitProofError("ERR_RECORD_FRAMING", "IPA generator vector too short");
    }
    g1_validate_or_throw(U_ipa);
    g1_validate_or_throw(H_blind);
    if (U_ipa.infinity || H_blind.infinity) {
        throw UnitProofError("ERR_POINT_NOT_IN_SUBGROUP", "U_ipa and H_blind cannot be infinity");
    }

    const IpaReplayResult replay = validate_and_replay_ipa_ex(
        fs, prefix, target_bytes, target_len, C_rows, p_col_opt, b_vec_opt,
        p_row, &C_claim, proof, true, true);
    const std::vector<UnitFr> s_weights = compute_ipa_s_weights(replay.xs, replay.xinvs);
    UnitFr b_final = fr_zero();
    if (p_col_opt != nullptr) {
        b_final = compute_ipa_b_final(*p_col_opt, replay.xs, replay.xinvs);
    } else {
        for (std::size_t j = 0; j < W; ++j) {
            b_final = fr_add(b_final, fr_mul(s_weights[j], (*b_vec_opt)[j]));
        }
    }

    std::vector<UnitG1Affine> msm_pts;
    std::vector<UnitFr> msm_scalars;
    msm_pts.reserve(R + 2 * d + W + 4U);
    msm_scalars.reserve(R + 2 * d + W + 4U);

    const UnitFr c_scale = replay.c_zk;
    if (R == 1) {
        msm_pts.push_back(C_rows[0]);
        msm_scalars.push_back(c_scale);
    } else {
        const std::vector<UnitFr> w_row = unit_mle_weights(p_row);
        for (std::size_t i = 0; i < R; ++i) {
            msm_pts.push_back(C_rows[i]);
            msm_scalars.push_back(fr_mul(c_scale, w_row[i]));
        }
    }
    if (!C_claim.infinity) {
        msm_pts.push_back(C_claim);
        msm_scalars.push_back(fr_mul(c_scale, replay.w));
    }
    for (std::size_t k = 0; k < d; ++k) {
        msm_pts.push_back(proof.L[k]);
        msm_scalars.push_back(fr_mul(c_scale, fr_sqr(replay.xs[k])));
        msm_pts.push_back(proof.R[k]);
        msm_scalars.push_back(fr_mul(c_scale, fr_sqr(replay.xinvs[k])));
    }
    msm_pts.push_back(proof.A_zk);
    msm_scalars.push_back(fr_one());
    const UnitFr neg_za = fr_neg(proof.z_a);
    for (std::size_t j = 0; j < W; ++j) {
        msm_pts.push_back(G_col[j]);
        msm_scalars.push_back(fr_mul(neg_za, s_weights[j]));
    }
    msm_pts.push_back(U_ipa);
    msm_scalars.push_back(fr_neg(fr_mul(replay.w, fr_mul(proof.z_a, b_final))));
    msm_pts.push_back(H_blind);
    msm_scalars.push_back(fr_neg(proof.z_r));

    const UnitG1Affine residual = g1_msm(msm_pts, msm_scalars);
    if (!residual.infinity) {
        throw UnitProofError("ERR_OPENING_REJECTED",
                             "Hidden-claim blinded IPA group verification failed");
    }
}

}  // namespace

UnitIpaProof unit_ipa_prove_blind_claim_cpu(UnitTranscript& fs,
                                            const std::string& sk,
                                            const std::string& prefix,
                                            const std::uint8_t* target_bytes,
                                            std::size_t target_len,
                                            const std::vector<UnitFr>& matrix,
                                            const std::vector<UnitFr>& row_blinders,
                                            std::size_t rows,
                                            std::size_t cols,
                                            const std::vector<UnitFr>& p_col,
                                            const std::vector<UnitFr>& p_row,
                                            const UnitG1Affine& C_claim,
                                            const UnitFr& claim_blinder,
                                            const std::vector<UnitG1Affine>& G_col,
                                            const UnitG1Affine& U_ipa,
                                            const UnitG1Affine& H_blind) {
    const std::size_t d = p_col.size();
    validate_ipa_bit_dims(d, p_row.size());
    const std::uint64_t expected_cols = static_cast<std::uint64_t>(1) << d;
    const std::uint64_t expected_rows = static_cast<std::uint64_t>(1) << p_row.size();
    if (static_cast<std::uint64_t>(cols) != expected_cols ||
        static_cast<std::uint64_t>(rows) != expected_rows ||
        matrix.size() != static_cast<std::size_t>(expected_rows * expected_cols) ||
        row_blinders.size() != rows) {
        throw UnitProofError("ERR_BOUNDS", "unit_ipa_prove_blind_claim_cpu shape mismatch");
    }
    std::vector<UnitFr> a_cur(cols, fr_zero());
    UnitFr r_cur = fr_zero();
    if (rows == 1) {
        std::copy(matrix.begin(), matrix.end(), a_cur.begin());
        r_cur = row_blinders[0];
    } else {
        const std::vector<UnitFr> w_row = unit_mle_weights(p_row);
        for (std::size_t ri = 0; ri < rows; ++ri) {
            const UnitFr wr = w_row[ri];
            r_cur = fr_add(r_cur, fr_mul(wr, row_blinders[ri]));
            for (std::size_t ci = 0; ci < cols; ++ci) {
                a_cur[ci] = fr_add(a_cur[ci], fr_mul(wr, matrix[ri * cols + ci]));
            }
        }
    }
    std::vector<UnitFr> b_cur = unit_mle_weights(p_col);
    return prove_blind_claim_core_cpu(
        fs, sk, prefix, target_bytes, target_len, std::move(a_cur), r_cur,
        std::move(b_cur), &p_col, p_row, C_claim, claim_blinder, G_col, U_ipa, H_blind);
}

UnitIpaProof unit_ipa_prove_blind_claim_vec_cpu(UnitTranscript& fs,
                                                const std::string& sk,
                                                const std::string& prefix,
                                                const std::uint8_t* target_bytes,
                                                std::size_t target_len,
                                                const std::vector<UnitFr>& a_vec,
                                                const UnitFr& a_blinder,
                                                const std::vector<UnitFr>& b_vec,
                                                const UnitG1Affine& C_claim,
                                                const UnitFr& claim_blinder,
                                                const std::vector<UnitG1Affine>& G_col,
                                                const UnitG1Affine& U_ipa,
                                                const UnitG1Affine& H_blind) {
    const std::vector<UnitFr> empty_row;
    return prove_blind_claim_core_cpu(
        fs, sk, prefix, target_bytes, target_len, a_vec, a_blinder,
        b_vec, nullptr, empty_row, C_claim, claim_blinder, G_col, U_ipa, H_blind);
}

void unit_ipa_verify_blind_claim(UnitTranscript& fs,
                                 const std::string& prefix,
                                 const std::uint8_t* target_bytes,
                                 std::size_t target_len,
                                 const std::vector<UnitG1Affine>& C_rows,
                                 const std::vector<UnitFr>& p_col,
                                 const std::vector<UnitFr>& p_row,
                                 const UnitG1Affine& C_claim,
                                 const UnitIpaProof& proof,
                                 const std::vector<UnitG1Affine>& G_col,
                                 const UnitG1Affine& U_ipa,
                                 const UnitG1Affine& H_blind) {
    verify_blind_claim_core(fs, prefix, target_bytes, target_len, C_rows,
                            &p_col, nullptr, p_row, C_claim, proof, G_col, U_ipa, H_blind);
}

void unit_ipa_verify_blind_claim_vec(UnitTranscript& fs,
                                     const std::string& prefix,
                                     const std::uint8_t* target_bytes,
                                     std::size_t target_len,
                                     const UnitG1Affine& C_a,
                                     const std::vector<UnitFr>& b_vec,
                                     const UnitG1Affine& C_claim,
                                     const UnitIpaProof& proof,
                                     const std::vector<UnitG1Affine>& G_col,
                                     const UnitG1Affine& U_ipa,
                                     const UnitG1Affine& H_blind) {
    const std::vector<UnitG1Affine> rows = {C_a};
    const std::vector<UnitFr> empty_row;
    verify_blind_claim_core(fs, prefix, target_bytes, target_len, rows,
                            nullptr, &b_vec, empty_row, C_claim, proof, G_col, U_ipa, H_blind);
}

void unit_ipa_verify(UnitTranscript& fs,
                     const std::string& prefix,
                     const std::uint8_t* target_bytes,
                     std::size_t target_len,
                     const std::vector<UnitG1Affine>& C_rows,
                     const std::vector<UnitFr>& p_col,
                     const std::vector<UnitFr>& p_row,
                     const UnitIpaProof& proof,
                     const std::vector<UnitG1Affine>& G_col,
                     const UnitG1Affine& U_ipa,
                     const UnitG1Affine* H_blind_opt) {
    const std::size_t d = p_col.size();
    validate_ipa_bit_dims(d, p_row.size());
    const std::size_t W = static_cast<std::size_t>(1) << d;
    const std::size_t R = static_cast<std::size_t>(1) << p_row.size();
    if (G_col.size() < W) {
        throw UnitProofError("ERR_RECORD_FRAMING", "IPA generator vector too short");
    }
    g1_validate_or_throw(U_ipa);
    if (U_ipa.infinity) {
        throw UnitProofError("ERR_POINT_NOT_IN_SUBGROUP", "U_ipa cannot be infinity");
    }
    if (proof.blinded) {
        if (H_blind_opt == nullptr) {
            throw UnitProofError("ERR_UNSUPPORTED_FLAGS",
                                 "blinded IPA verification requires H_blind");
        }
        g1_validate_or_throw(*H_blind_opt);
        if (H_blind_opt->infinity) {
            throw UnitProofError("ERR_POINT_NOT_IN_SUBGROUP", "H_blind cannot be infinity");
        }
    }

    const IpaReplayResult replay = validate_and_replay_ipa(
        fs, prefix, target_bytes, target_len, C_rows, p_col, p_row, proof, true, true);
    const UnitFr b_final = compute_ipa_b_final(p_col, replay.xs, replay.xinvs);
    const std::vector<UnitFr> s_weights = compute_ipa_s_weights(replay.xs, replay.xinvs);

    std::vector<UnitG1Affine> msm_pts;
    std::vector<UnitFr> msm_scalars;
    msm_pts.reserve(R + 2 * d + W + (proof.blinded ? 3U : 1U));
    msm_scalars.reserve(R + 2 * d + W + (proof.blinded ? 3U : 1U));

    const UnitFr c_scale = proof.blinded ? replay.c_zk : fr_one();
    if (R == 1) {
        msm_pts.push_back(C_rows[0]);
        msm_scalars.push_back(c_scale);
    } else {
        const std::vector<UnitFr> w_row = unit_mle_weights(p_row);
        for (std::size_t i = 0; i < R; ++i) {
            msm_pts.push_back(C_rows[i]);
            msm_scalars.push_back(fr_mul(c_scale, w_row[i]));
        }
    }
    for (std::size_t k = 0; k < d; ++k) {
        msm_pts.push_back(proof.L[k]);
        msm_scalars.push_back(fr_mul(c_scale, fr_sqr(replay.xs[k])));
        msm_pts.push_back(proof.R[k]);
        msm_scalars.push_back(fr_mul(c_scale, fr_sqr(replay.xinvs[k])));
    }
    if (proof.blinded) {
        msm_pts.push_back(proof.A_zk);
        msm_scalars.push_back(fr_one());
    }
    const UnitFr g_scalar = proof.blinded ? proof.z_a : proof.a_final;
    const UnitFr neg_g = fr_neg(g_scalar);
    for (std::size_t j = 0; j < W; ++j) {
        msm_pts.push_back(G_col[j]);
        msm_scalars.push_back(fr_mul(neg_g, s_weights[j]));
    }
    const UnitFr u_coeff = fr_mul(
        replay.w,
        fr_sub(fr_mul(c_scale, proof.claim), fr_mul(g_scalar, b_final)));
    msm_pts.push_back(U_ipa);
    msm_scalars.push_back(u_coeff);
    if (proof.blinded) {
        msm_pts.push_back(*H_blind_opt);
        msm_scalars.push_back(fr_neg(proof.z_r));
    }

    const UnitG1Affine residual = g1_msm(msm_pts, msm_scalars);
    if (!residual.infinity) {
        throw UnitProofError("ERR_OPENING_REJECTED",
                             "Bulletproofs/Hyrax IPA group verification failed");
    }
}

void unit_ipa_verify_suite(std::uint16_t generator_suite_id,
                           UnitTranscript& fs,
                           const std::string& prefix,
                           const std::uint8_t* target_bytes,
                           std::size_t target_len,
                           const std::vector<UnitG1Affine>& C_rows,
                           const std::vector<UnitFr>& p_col,
                           const std::vector<UnitFr>& p_row,
                           const UnitIpaProof& proof) {
    validate_ipa_bit_dims(p_col.size(), p_row.size());
    const std::size_t W = static_cast<std::size_t>(1) << p_col.size();
    const std::vector<UnitG1Affine> G_col =
        derive_safe_generators(generator_suite_id, "hyrax-col", W);
    const UnitG1Affine U_ipa =
        derive_safe_generator(generator_suite_id, "hyrax-ipa-u", 0);
    if (proof.blinded) {
        const UnitG1Affine H_blind =
            derive_safe_generator(generator_suite_id, "hyrax-blind", 0);
        unit_ipa_verify(fs, prefix, target_bytes, target_len,
                        C_rows, p_col, p_row, proof, G_col, U_ipa, &H_blind);
    } else {
        unit_ipa_verify(fs, prefix, target_bytes, target_len,
                        C_rows, p_col, p_row, proof, G_col, U_ipa, nullptr);
    }
}

void UnitIpaBatchVerifier::enqueue(UnitTranscript& fs,
                                   const std::string& prefix,
                                   const std::uint8_t* target_bytes,
                                   std::size_t target_len,
                                   bool is_inline,
                                   std::uint32_t commit_id,
                                   const std::vector<UnitG1Affine>& C_rows,
                                   const std::vector<UnitFr>& p_col,
                                   const std::vector<UnitFr>& p_row,
                                   const UnitIpaProof& proof) {
    enqueue_impl(fs, prefix, target_bytes, target_len, is_inline, commit_id,
                 C_rows, p_col, p_row, proof, false);
}

void UnitIpaBatchVerifier::enqueue_blind_claim(UnitTranscript& fs,
                                               const std::string& prefix,
                                               const std::uint8_t* target_bytes,
                                               std::size_t target_len,
                                               bool is_inline,
                                               std::uint32_t commit_id,
                                               const std::vector<UnitG1Affine>& C_rows,
                                               const std::vector<UnitFr>& p_col,
                                               const std::vector<UnitFr>& p_row,
                                               const UnitG1Affine& C_claim,
                                               const UnitIpaProof& proof,
                                               bool prevalidated) {
    IpaReplayResult replay = validate_and_replay_ipa_ex(
        fs, prefix, target_bytes, target_len, C_rows, &p_col, nullptr, p_row,
        &C_claim, proof, false, !prevalidated);
    UnitDeferredIpaCheck item{};
    item.is_inline = is_inline;
    item.blinded = true;
    item.has_commit_claim = true;
    item.has_custom_b_final = false;
    item.commit_id = commit_id;
    item.p_col = p_col;
    item.p_row = p_row;
    item.commit_claim_pt = C_claim;
    item.w = replay.w;
    item.xs = std::move(replay.xs);
    item.xinvs = std::move(replay.xinvs);
    item.c_zk = replay.c_zk;
    item.A_zk = proof.A_zk;
    item.z_a = proof.z_a;
    item.z_r = proof.z_r;
    item.L = proof.L;
    item.R = proof.R;
    checks_.push_back(std::move(item));
}

void UnitIpaBatchVerifier::enqueue_blind_claim_vec(UnitTranscript& fs,
                                                   const std::string& prefix,
                                                   const std::uint8_t* target_bytes,
                                                   std::size_t target_len,
                                                   std::uint32_t inline_commit_id,
                                                   const UnitG1Affine& C_a,
                                                   const std::vector<UnitFr>& b_vec,
                                                   const UnitG1Affine& C_claim,
                                                   const UnitIpaProof& proof,
                                                   bool prevalidated) {
    const std::vector<UnitG1Affine> rows = {C_a};
    const std::vector<UnitFr> empty_row;
    IpaReplayResult replay = validate_and_replay_ipa_ex(
        fs, prefix, target_bytes, target_len, rows, nullptr, &b_vec, empty_row,
        &C_claim, proof, false, !prevalidated);
    const std::vector<UnitFr> s_weights = compute_ipa_s_weights(replay.xs, replay.xinvs);
    UnitFr b_final = fr_zero();
    for (std::size_t j = 0; j < s_weights.size(); ++j) {
        b_final = fr_add(b_final, fr_mul(s_weights[j], b_vec[j]));
    }
    UnitDeferredIpaCheck item{};
    item.is_inline = true;
    item.blinded = true;
    item.has_commit_claim = true;
    item.has_custom_b_final = true;
    item.commit_id = inline_commit_id;
    item.p_col.assign(proof.L.size(), fr_zero());  // length d for max_W sizing
    item.p_row.clear();
    item.custom_b_final = b_final;
    item.commit_claim_pt = C_claim;
    item.w = replay.w;
    item.xs = std::move(replay.xs);
    item.xinvs = std::move(replay.xinvs);
    item.c_zk = replay.c_zk;
    item.A_zk = proof.A_zk;
    item.z_a = proof.z_a;
    item.z_r = proof.z_r;
    item.L = proof.L;
    item.R = proof.R;
    checks_.push_back(std::move(item));
}

void UnitIpaBatchVerifier::enqueue_prevalidated(
    UnitTranscript& fs,
    const std::string& prefix,
    const std::uint8_t* target_bytes,
    std::size_t target_len,
    bool is_inline,
    std::uint32_t commit_id,
    const std::vector<UnitG1Affine>& C_rows,
    const std::vector<UnitFr>& p_col,
    const std::vector<UnitFr>& p_row,
    const UnitIpaProof& proof) {
    enqueue_impl(fs, prefix, target_bytes, target_len, is_inline, commit_id,
                 C_rows, p_col, p_row, proof, true);
}

void UnitIpaBatchVerifier::enqueue_impl(UnitTranscript& fs,
                                        const std::string& prefix,
                                        const std::uint8_t* target_bytes,
                                        std::size_t target_len,
                                        bool is_inline,
                                        std::uint32_t commit_id,
                                        const std::vector<UnitG1Affine>& C_rows,
                                        const std::vector<UnitFr>& p_col,
                                        const std::vector<UnitFr>& p_row,
                                        const UnitIpaProof& proof,
                                        bool proof_points_prevalidated) {
    IpaReplayResult replay = validate_and_replay_ipa(
        fs, prefix, target_bytes, target_len, C_rows, p_col, p_row, proof,
        false, !proof_points_prevalidated);
    UnitDeferredIpaCheck item{};
    item.is_inline = is_inline;
    item.blinded = proof.blinded;
    item.commit_id = commit_id;
    item.p_col = p_col;
    item.p_row = p_row;
    item.w = replay.w;
    item.xs = std::move(replay.xs);
    item.xinvs = std::move(replay.xinvs);
    item.claim = proof.claim;
    item.a_final = proof.a_final;
    item.c_zk = replay.c_zk;
    item.A_zk = proof.A_zk;
    item.z_a = proof.z_a;
    item.z_r = proof.z_r;
    item.L = proof.L;
    item.R = proof.R;
    checks_.push_back(std::move(item));
}

void UnitIpaBatchVerifier::verify_all(
    const std::array<std::uint8_t, 32>& statement_sha256,
    const std::array<std::uint8_t, 32>& proof_sha256,
    const std::array<std::uint8_t, 32>& final_transcript_digest,
    const std::vector<std::vector<UnitG1Affine>>& registered_rows,
    const std::vector<std::vector<UnitG1Affine>>& inline_rows,
    const std::vector<UnitG1Affine>& G_col,
    const UnitG1Affine& U_ipa,
    const UnitG1Affine* H_blind_opt) const {
    verify_all_impl(statement_sha256, proof_sha256, final_transcript_digest,
                    registered_rows, inline_rows, G_col, U_ipa, H_blind_opt, false);
}

void UnitIpaBatchVerifier::verify_all_prevalidated(
    const std::array<std::uint8_t, 32>& statement_sha256,
    const std::array<std::uint8_t, 32>& proof_sha256,
    const std::array<std::uint8_t, 32>& final_transcript_digest,
    const std::vector<std::vector<UnitG1Affine>>& registered_rows,
    const std::vector<std::vector<UnitG1Affine>>& inline_rows,
    const std::vector<UnitG1Affine>& G_col,
    const UnitG1Affine& U_ipa,
    const UnitG1Affine* H_blind_opt) const {
    verify_all_impl(statement_sha256, proof_sha256, final_transcript_digest,
                    registered_rows, inline_rows, G_col, U_ipa, H_blind_opt, true);
}

void UnitIpaBatchVerifier::verify_all_stage_prevalidated(
    const std::array<std::uint8_t, 32>& statement_sha256,
    std::uint32_t stage_idx,
    const std::array<std::uint8_t, 32>& stage_transcript_digest,
    const std::vector<std::vector<UnitG1Affine>>& registered_rows,
    const std::vector<std::vector<UnitG1Affine>>& inline_rows,
    const std::vector<UnitG1Affine>& G_col,
    const UnitG1Affine& U_ipa,
    const UnitG1Affine* H_blind_opt) const {
    if (checks_.empty()) return;
    static const char kDomain[] = "VeriLoRA-UnitVerify-StageBatchIPA-v1|";
    std::vector<std::uint8_t> seed_in;
    seed_in.reserve((sizeof(kDomain) - 1U) + 68U);
    seed_in.insert(seed_in.end(), kDomain, kDomain + (sizeof(kDomain) - 1U));
    seed_in.insert(seed_in.end(), statement_sha256.begin(), statement_sha256.end());
    seed_in.push_back(static_cast<std::uint8_t>(stage_idx & 0xFFU));
    seed_in.push_back(static_cast<std::uint8_t>((stage_idx >> 8) & 0xFFU));
    seed_in.push_back(static_cast<std::uint8_t>((stage_idx >> 16) & 0xFFU));
    seed_in.push_back(static_cast<std::uint8_t>((stage_idx >> 24) & 0xFFU));
    seed_in.insert(seed_in.end(), stage_transcript_digest.begin(),
                   stage_transcript_digest.end());
    const std::array<std::uint8_t, 32> batch_seed = verilora_sha256::hash(
        std::string(reinterpret_cast<const char*>(seed_in.data()), seed_in.size()));
    verify_all_with_seed(batch_seed, registered_rows, inline_rows, G_col, U_ipa,
                         H_blind_opt, true);
}

void UnitIpaBatchVerifier::verify_all_impl(
    const std::array<std::uint8_t, 32>& statement_sha256,
    const std::array<std::uint8_t, 32>& proof_sha256,
    const std::array<std::uint8_t, 32>& final_transcript_digest,
    const std::vector<std::vector<UnitG1Affine>>& registered_rows,
    const std::vector<std::vector<UnitG1Affine>>& inline_rows,
    const std::vector<UnitG1Affine>& G_col,
    const UnitG1Affine& U_ipa,
    const UnitG1Affine* H_blind_opt,
    bool trust_prevalidated_commits) const {
    if (checks_.empty()) return;

    static const char kDomain[] = "VeriLoRA-UnitVerify-BatchIPA-v1|";
    std::vector<std::uint8_t> seed_in;
    seed_in.reserve((sizeof(kDomain) - 1U) + 96U);
    seed_in.insert(seed_in.end(), kDomain, kDomain + (sizeof(kDomain) - 1U));
    seed_in.insert(seed_in.end(), statement_sha256.begin(), statement_sha256.end());
    seed_in.insert(seed_in.end(), proof_sha256.begin(), proof_sha256.end());
    seed_in.insert(seed_in.end(), final_transcript_digest.begin(),
                   final_transcript_digest.end());
    const std::array<std::uint8_t, 32> batch_seed = verilora_sha256::hash(
        std::string(reinterpret_cast<const char*>(seed_in.data()), seed_in.size()));
    verify_all_with_seed(batch_seed, registered_rows, inline_rows, G_col, U_ipa,
                         H_blind_opt, trust_prevalidated_commits);
}

void UnitIpaBatchVerifier::verify_all_with_seed(
    const std::array<std::uint8_t, 32>& batch_seed,
    const std::vector<std::vector<UnitG1Affine>>& registered_rows,
    const std::vector<std::vector<UnitG1Affine>>& inline_rows,
    const std::vector<UnitG1Affine>& G_col,
    const UnitG1Affine& U_ipa,
    const UnitG1Affine* H_blind_opt,
    bool trust_prevalidated_commits) const {
    if (checks_.empty()) return;
    g1_validate_or_throw(U_ipa);
    if (U_ipa.infinity) {
        throw UnitProofError("ERR_POINT_NOT_IN_SUBGROUP", "U_ipa cannot be infinity");
    }

    std::size_t max_W = 0;
    std::size_t total_lr_pts = 0;
    bool any_blinded = false;
    for (const UnitDeferredIpaCheck& chk : checks_) {
        const std::size_t d = chk.L.size();
        // Bound both halves of the fixed-size factor scratch before worker
        // dispatch, including checks enqueued with an explicit b vector.
        validate_ipa_bit_dims(d, chk.p_row.size());
        if (chk.xs.size() != d || chk.xinvs.size() != d || chk.R.size() != d) {
            throw UnitProofError("ERR_RECORD_FRAMING", "batched IPA round count mismatch");
        }
        const std::size_t W = static_cast<std::size_t>(1) << d;
        if (W > max_W) max_W = W;
        total_lr_pts += 2U * d + (chk.blinded ? 1U : 0U) + (chk.has_commit_claim ? 1U : 0U);
        if (chk.blinded) any_blinded = true;
        const auto& rows_table = chk.is_inline ? inline_rows : registered_rows;
        if (chk.commit_id >= rows_table.size()) {
            throw UnitProofError("ERR_BOUNDS", "batched IPA commit_id out of range");
        }
        const auto& rows_vec = rows_table[chk.commit_id];
        const std::size_t R = static_cast<std::size_t>(1) << chk.p_row.size();
        if (rows_vec.size() != R) {
            throw UnitProofError("ERR_RECORD_FRAMING",
                                 "batched IPA row commitment count mismatch");
        }
    }
    if (G_col.size() < max_W) {
        throw UnitProofError("ERR_BOUNDS", "batched IPA G_col vector too short");
    }
    if (any_blinded) {
        if (H_blind_opt == nullptr) {
            throw UnitProofError("ERR_UNSUPPORTED_FLAGS",
                                 "batched blinded IPA verification requires H_blind");
        }
        g1_validate_or_throw(*H_blind_opt);
        if (H_blind_opt->infinity) {
            throw UnitProofError("ERR_POINT_NOT_IN_SUBGROUP", "H_blind cannot be infinity");
        }
    }

    // Derive independent 255-bit randomizing scalar rho[t] for each opening t.
    const std::size_t M = checks_.size();
    std::vector<UnitFr> rhos(M);
    for (std::size_t t = 0; t < M; ++t) {
        std::uint8_t msg[37];
        std::memcpy(msg, batch_seed.data(), 32);
        const std::uint32_t t32 = static_cast<std::uint32_t>(t);
        msg[32] = static_cast<std::uint8_t>(t32 & 0xFFU);
        msg[33] = static_cast<std::uint8_t>((t32 >> 8) & 0xFFU);
        msg[34] = static_cast<std::uint8_t>((t32 >> 16) & 0xFFU);
        msg[35] = static_cast<std::uint8_t>((t32 >> 24) & 0xFFU);
        msg[36] = 0x00U;
        const auto h0 = verilora_sha256::hash(
            std::string(reinterpret_cast<const char*>(msg), sizeof(msg)));
        msg[36] = 0x01U;
        const auto h1 = verilora_sha256::hash(
            std::string(reinterpret_cast<const char*>(msg), sizeof(msg)));
        std::uint8_t wide[64];
        std::memcpy(wide, h0.data(), 32);
        std::memcpy(wide + 32, h1.data(), 32);
        rhos[t] = fr_from_wide_be64(wide);
        if (fr_is_zero(rhos[t])) {
            throw UnitProofError("ERR_DEGENERATE_CHALLENGE",
                                 "batched IPA randomizer rho is zero");
        }
    }

    // Accumulate G_col, U_ipa, and H_blind coefficients across threads (pure Fr ops).
    const unsigned hw = std::thread::hardware_concurrency();
    const std::size_t max_threads = hw == 0 ? 1 : std::min<std::size_t>(hw, 32);
    const std::size_t threads =
        (M < 32) ? 1 : std::max<std::size_t>(1, std::min(max_threads, M / 16));

    std::vector<std::vector<UnitFr>> g_acc_tl(threads, std::vector<UnitFr>(max_W, fr_zero()));
    std::vector<UnitFr> u_acc_tl(threads, fr_zero());
    std::vector<UnitFr> h_acc_tl(threads, fr_zero());
    std::vector<std::exception_ptr> errors(threads);
    {
        struct BatchPool {
            std::vector<std::thread> ths;
            ~BatchPool() noexcept {
                for (std::thread& th : ths) {
                    if (th.joinable()) th.join();
                }
            }
        } pool;
        pool.ths.reserve(threads);
        for (std::size_t th = 0; th < threads; ++th) {
            auto task = [&, th]() {
                try {
                    std::vector<UnitFr>& g_loc = g_acc_tl[th];
                    UnitFr u_loc = fr_zero();
                    UnitFr h_loc = fr_zero();
                    // Adjacent openings often have similar widths. Interleave
                    // them across workers to distribute the widest tensors.
                    for (std::size_t t = th; t < M; t += threads) {
                        const UnitDeferredIpaCheck& chk = checks_[t];
                        const UnitFr rho = rhos[t];
                        const UnitFr b_final = chk.has_custom_b_final
                            ? chk.custom_b_final
                            : compute_ipa_b_final(chk.p_col, chk.xs, chk.xinvs);
                        const UnitFr g_sc = chk.blinded ? chk.z_a : chk.a_final;
                        if (chk.has_commit_claim) {
                            const UnitFr u_term =
                                fr_neg(fr_mul(rho, fr_mul(chk.w, fr_mul(g_sc, b_final))));
                            u_loc = fr_add(u_loc, u_term);
                        } else {
                            const UnitFr c_claim =
                                chk.blinded ? fr_mul(chk.c_zk, chk.claim) : chk.claim;
                            const UnitFr u_term = fr_mul(
                                rho,
                                fr_mul(chk.w, fr_sub(c_claim, fr_mul(g_sc, b_final))));
                            u_loc = fr_add(u_loc, u_term);
                        }
                        if (chk.blinded) {
                            h_loc = fr_sub(h_loc, fr_mul(rho, chk.z_r));
                        }

                        const UnitFr neg_rho_g = fr_neg(fr_mul(rho, g_sc));
                        accumulate_ipa_factors(g_loc, neg_rho_g, chk);
                    }
                    u_acc_tl[th] = u_loc;
                    h_acc_tl[th] = h_loc;
                } catch (...) {
                    errors[th] = std::current_exception();
                }
            };
            if (threads == 1) {
                task();
            } else {
                try {
                    pool.ths.emplace_back(task);
                } catch (const std::system_error&) {
                    task();
                }
            }
        }
    }
    for (std::exception_ptr& err : errors) {
        if (err) std::rethrow_exception(err);
    }

    std::vector<UnitFr> g_acc(max_W, fr_zero());
    UnitFr u_acc = fr_zero();
    UnitFr h_acc = fr_zero();
    for (std::size_t th = 0; th < threads; ++th) {
        u_acc = fr_add(u_acc, u_acc_tl[th]);
        h_acc = fr_add(h_acc, h_acc_tl[th]);
        for (std::size_t j = 0; j < max_W; ++j) {
            g_acc[j] = fr_add(g_acc[j], g_acc_tl[th][j]);
        }
    }

    // Accumulate row commitment scalars per (registered tid, row) and (inline id, row)
    // so repeated openings of the same tensor share ONE point entry in the final MSM.
    std::vector<std::vector<UnitFr>> reg_row_acc(registered_rows.size());
    std::vector<std::vector<UnitFr>> inl_row_acc(inline_rows.size());
    for (std::size_t t = 0; t < M; ++t) {
        const UnitDeferredIpaCheck& chk = checks_[t];
        const UnitFr scale_c =
            chk.blinded ? fr_mul(rhos[t], chk.c_zk) : rhos[t];
        std::vector<UnitFr>& dst = chk.is_inline
                                       ? inl_row_acc[chk.commit_id]
                                       : reg_row_acc[chk.commit_id];
        const std::size_t R = static_cast<std::size_t>(1) << chk.p_row.size();
        if (dst.empty()) dst.assign(R, fr_zero());
        if (R == 1) {
            dst[0] = fr_add(dst[0], scale_c);
        } else {
            const std::vector<UnitFr> w_row = unit_mle_weights(chk.p_row);
            for (std::size_t r = 0; r < R; ++r) {
                dst[r] = fr_add(dst[r], fr_mul(scale_c, w_row[r]));
            }
        }
    }

    // Assemble one combined multi-scalar multiplication over all non-zero terms.
    std::vector<UnitG1Affine> msm_pts;
    std::vector<UnitFr> msm_scalars;
    msm_pts.reserve(max_W + 2U + total_lr_pts);
    msm_scalars.reserve(max_W + 2U + total_lr_pts);

    for (std::size_t j = 0; j < max_W; ++j) {
        if (!fr_is_zero(g_acc[j]) && !G_col[j].infinity) {
            msm_pts.push_back(G_col[j]);
            msm_scalars.push_back(g_acc[j]);
        }
    }
    if (!fr_is_zero(u_acc)) {
        msm_pts.push_back(U_ipa);
        msm_scalars.push_back(u_acc);
    }
    if (any_blinded && !fr_is_zero(h_acc)) {
        msm_pts.push_back(*H_blind_opt);
        msm_scalars.push_back(h_acc);
    }
    for (std::size_t tid = 0; tid < reg_row_acc.size(); ++tid) {
        const auto& acc = reg_row_acc[tid];
        if (acc.empty()) continue;
        const auto& pts = registered_rows[tid];
        for (std::size_t r = 0; r < acc.size(); ++r) {
            if (!trust_prevalidated_commits) g1_validate_or_throw(pts[r]);
            if (!fr_is_zero(acc[r]) && !pts[r].infinity) {
                msm_pts.push_back(pts[r]);
                msm_scalars.push_back(acc[r]);
            }
        }
    }
    for (std::size_t id = 0; id < inl_row_acc.size(); ++id) {
        const auto& acc = inl_row_acc[id];
        if (acc.empty()) continue;
        const auto& pts = inline_rows[id];
        for (std::size_t r = 0; r < acc.size(); ++r) {
            if (!trust_prevalidated_commits) g1_validate_or_throw(pts[r]);
            if (!fr_is_zero(acc[r]) && !pts[r].infinity) {
                msm_pts.push_back(pts[r]);
                msm_scalars.push_back(acc[r]);
            }
        }
    }
    for (std::size_t t = 0; t < M; ++t) {
        const UnitDeferredIpaCheck& chk = checks_[t];
        const UnitFr scale_c =
            chk.blinded ? fr_mul(rhos[t], chk.c_zk) : rhos[t];
        const std::size_t d = chk.L.size();
        for (std::size_t k = 0; k < d; ++k) {
            const UnitFr cL = fr_mul(scale_c, fr_sqr(chk.xs[k]));
            const UnitFr cR = fr_mul(scale_c, fr_sqr(chk.xinvs[k]));
            if (!fr_is_zero(cL) && !chk.L[k].infinity) {
                msm_pts.push_back(chk.L[k]);
                msm_scalars.push_back(cL);
            }
            if (!fr_is_zero(cR) && !chk.R[k].infinity) {
                msm_pts.push_back(chk.R[k]);
                msm_scalars.push_back(cR);
            }
        }
        if (chk.blinded && !chk.A_zk.infinity) {
            msm_pts.push_back(chk.A_zk);
            msm_scalars.push_back(rhos[t]);
        }
        if (chk.has_commit_claim && !chk.commit_claim_pt.infinity) {
            const UnitFr c_cl = fr_mul(scale_c, chk.w);
            if (!fr_is_zero(c_cl)) {
                msm_pts.push_back(chk.commit_claim_pt);
                msm_scalars.push_back(c_cl);
            }
        }
    }

    const UnitG1Affine residual = g1_msm(msm_pts, msm_scalars);
    if (!residual.infinity) {
        throw UnitProofError("ERR_OPENING_REJECTED",
                             "Batched Bulletproofs/Hyrax IPA group verification failed");
    }
}

}  // namespace verilora_unit
