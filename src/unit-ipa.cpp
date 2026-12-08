#include "unit-ipa.hpp"

#include <cstring>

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

}  // namespace

std::vector<UnitFr> unit_mle_weights(const std::vector<UnitFr>& point) {
    const std::size_t d = point.size();
    if (d > 26) {
        throw UnitProofError("ERR_BOUNDS", "MLE point dimension exceeds limit");
    }
    std::vector<UnitFr> cur(1, fr_one());
    const UnitFr one = fr_one();
    for (std::size_t bit = 0; bit < d; ++bit) {
        const UnitFr u = point[bit];
        const UnitFr one_minus_u = fr_sub(one, u);
        std::vector<UnitFr> next(cur.size() * 2);
        const std::size_t half = cur.size();
        for (std::size_t i = 0; i < half; ++i) {
            next[i] = fr_mul(cur[i], one_minus_u);
            next[i + half] = fr_mul(cur[i], u);
        }
        cur.swap(next);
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
    if (!fr_is_canonical(proof.claim) || !fr_is_canonical(proof.a_final)) {
        throw UnitProofError("ERR_NONCANONICAL_FR", "non-canonical IPA scalar");
    }
    const std::size_t d = proof.L.size();
    for (std::size_t k = 0; k < d; ++k) {
        g1_validate_or_throw(proof.L[k]);
        g1_validate_or_throw(proof.R[k]);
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

UnitIpaProof unit_ipa_deserialize(const std::uint8_t* data,
                                  std::size_t len,
                                  std::size_t d) {
    if (d == 0 || d > kUnitMaxIpaRounds) {
        throw UnitProofError("ERR_BOUNDS", "invalid IPA dimension d");
    }
    const std::size_t expected = 64 + 192 * d;
    if (len != expected) {
        throw UnitProofError("ERR_RECORD_FRAMING",
                             "IPA payload size mismatch");
    }
    UnitIpaProof out{};
    std::size_t off = 0;
    out.claim = fr_from_bytes_le32(data + off);
    off += 32;
    out.L.resize(d);
    for (std::size_t k = 0; k < d; ++k) {
        out.L[k] = g1_from_bytes_aff96(data + off);
        off += 96;
    }
    out.R.resize(d);
    for (std::size_t k = 0; k < d; ++k) {
        out.R[k] = g1_from_bytes_aff96(data + off);
        off += 96;
    }
    out.a_final = fr_from_bytes_le32(data + off);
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

void unit_ipa_verify(UnitTranscript& fs,
                     const std::string& prefix,
                     const std::uint8_t* target_bytes,
                     std::size_t target_len,
                     const std::vector<UnitG1Affine>& C_rows,
                     const std::vector<UnitFr>& p_col,
                     const std::vector<UnitFr>& p_row,
                     const UnitIpaProof& proof,
                     const std::vector<UnitG1Affine>& G_col,
                     const UnitG1Affine& U_ipa) {
    const std::size_t d = p_col.size();
    validate_ipa_bit_dims(d, p_row.size());
    const std::size_t W = static_cast<std::size_t>(1) << d;
    const std::size_t R = static_cast<std::size_t>(1) << p_row.size();
    if (C_rows.size() != R || G_col.size() < W ||
        proof.L.size() != d || proof.R.size() != d) {
        throw UnitProofError("ERR_RECORD_FRAMING", "IPA proof or commitment shape mismatch");
    }

    // Validate all field scalars and group points at the verifier boundary.
    if (!fr_is_canonical(proof.claim) || !fr_is_canonical(proof.a_final)) {
        throw UnitProofError("ERR_NONCANONICAL_FR", "non-canonical IPA scalar");
    }
    for (const UnitFr& c : p_col) {
        if (!fr_is_canonical(c)) {
            throw UnitProofError("ERR_NONCANONICAL_FR", "non-canonical p_col coordinate");
        }
    }
    for (const UnitFr& c : p_row) {
        if (!fr_is_canonical(c)) {
            throw UnitProofError("ERR_NONCANONICAL_FR", "non-canonical p_row coordinate");
        }
    }
    g1_validate_or_throw(U_ipa);
    if (U_ipa.infinity) {
        throw UnitProofError("ERR_POINT_NOT_IN_SUBGROUP", "U_ipa cannot be infinity");
    }
    for (const UnitG1Affine& row_c : C_rows) g1_validate_or_throw(row_c);
    for (std::size_t k = 0; k < d; ++k) {
        g1_validate_or_throw(proof.L[k]);
        g1_validate_or_throw(proof.R[k]);
    }

    // Transcript replay per VLUNIT v1.0 Section 7.3.
    fs.absorb(prefix + ".target", target_bytes, target_len);
    fs.absorb_fr_vec(prefix + ".u_col", p_col);
    fs.absorb_fr_vec(prefix + ".u_row", p_row);
    fs.absorb_fr(prefix + ".claim", proof.claim);
    const UnitFr w = fs.challenge_one(prefix + ".ipa.w");
    if (fr_is_zero(w)) {
        throw UnitProofError("ERR_DEGENERATE_CHALLENGE", "IPA challenge w is zero");
    }

    std::vector<UnitFr> xs(d), xinvs(d);
    for (std::size_t k = 0; k < d; ++k) {
        fs.absorb_g1_pair_aff96(prefix + ".ipa.LR." + std::to_string(k),
                                proof.L[k], proof.R[k]);
        xs[k] = fs.challenge_one(prefix + ".ipa.x." + std::to_string(k));
        if (fr_is_zero(xs[k])) {
            throw UnitProofError("ERR_DEGENERATE_CHALLENGE",
                                 "IPA challenge x[" + std::to_string(k) + "] is zero");
        }
        xinvs[k] = fr_inv(xs[k]);
    }
    fs.absorb_fr(prefix + ".ipa.a", proof.a_final);

    // Compute b_final in O(d) field operations (Section 6.2 Step 5).
    const UnitFr one = fr_one();
    UnitFr b_final = one;
    for (std::size_t k = 0; k < d; ++k) {
        const UnitFr u_bit = p_col[d - 1 - k];
        const UnitFr term = fr_add(
            fr_mul(xinvs[k], fr_sub(one, u_bit)),
            fr_mul(xs[k], u_bit));
        b_final = fr_mul(b_final, term);
    }

    // Compute generator folding weights s[0..W-1] in O(W) field operations (MSB-first).
    std::vector<UnitFr> s_weights(1, one);
    for (std::size_t k = 0; k < d; ++k) {
        std::vector<UnitFr> next(s_weights.size() * 2);
        for (std::size_t i = 0; i < s_weights.size(); ++i) {
            next[2 * i] = fr_mul(s_weights[i], xinvs[k]);
            next[2 * i + 1] = fr_mul(s_weights[i], xs[k]);
        }
        s_weights.swap(next);
    }

    // Single combined MSM check:
    // sum(eq(p_row, i) * C_rows[i]) + sum(x_k^2 * L_k + x_k^{-2} * R_k)
    //   - sum((a_final * s_j) * G_j) + (w * (claim - a_final * b_final)) * U == O_inf.
    std::vector<UnitG1Affine> msm_pts;
    std::vector<UnitFr> msm_scalars;
    msm_pts.reserve(R + 2 * d + W + 1);
    msm_scalars.reserve(R + 2 * d + W + 1);

    if (R == 1) {
        msm_pts.push_back(C_rows[0]);
        msm_scalars.push_back(one);
    } else {
        const std::vector<UnitFr> w_row = unit_mle_weights(p_row);
        for (std::size_t i = 0; i < R; ++i) {
            msm_pts.push_back(C_rows[i]);
            msm_scalars.push_back(w_row[i]);
        }
    }
    for (std::size_t k = 0; k < d; ++k) {
        msm_pts.push_back(proof.L[k]);
        msm_scalars.push_back(fr_sqr(xs[k]));
        msm_pts.push_back(proof.R[k]);
        msm_scalars.push_back(fr_sqr(xinvs[k]));
    }
    const UnitFr neg_a = fr_neg(proof.a_final);
    for (std::size_t j = 0; j < W; ++j) {
        msm_pts.push_back(G_col[j]);
        msm_scalars.push_back(fr_mul(neg_a, s_weights[j]));
    }
    const UnitFr u_coeff = fr_mul(w, fr_sub(proof.claim, fr_mul(proof.a_final, b_final)));
    msm_pts.push_back(U_ipa);
    msm_scalars.push_back(u_coeff);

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
    unit_ipa_verify(fs, prefix, target_bytes, target_len,
                    C_rows, p_col, p_row, proof, G_col, U_ipa);
}

}  // namespace verilora_unit
