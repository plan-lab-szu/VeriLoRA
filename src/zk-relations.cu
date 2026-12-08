#include "zk-relations.cuh"

#include "proof.cuh"
#include "proof-transcript.cuh"
#include "verify-timing.cuh"

#include <stdexcept>

namespace {

bool equal_fr(const Fr_t& a, const Fr_t& b) {
    for (int i = 0; i < 8; ++i)
        if (a.val[i] != b.val[i]) return false;
    return true;
}

void require_fr(const Fr_t& a, const Fr_t& b, const std::string& tag) {
    if (!equal_fr(a, b)) throw std::runtime_error(tag + " mismatch");
}

FrTensor pad_power_two_at_least_two(const FrTensor& input) {
    uint size = 2;
    while (size < input.size) size <<= 1;
    FrTensor out(size);
    cudaMemset(out.gpu_data, 0, sizeof(Fr_t) * size);
    cudaMemcpy(out.gpu_data, input.gpu_data, sizeof(Fr_t) * input.size,
               cudaMemcpyDeviceToDevice);
    cudaDeviceSynchronize();
    return out;
}

FrTensor prep_range_with_context(tLookupRange& range,
                                 const FrTensor& values,
                                 const std::string& tag) {
    try {
        return range.prep(values);
    } catch (const std::exception& error) {
        throw std::runtime_error(tag + ": " + error.what());
    }
}

}  // namespace

Fr_t relation_u128_to_fr(RelationUInt128 value) {
    Fr_t out{0, 0, 0, 0, 0, 0, 0, 0};
    for (uint i = 0; i < 4; ++i) {
        out.val[i] = static_cast<uint>(value);
        value >>= 32;
    }
    return out;
}

RelationUInt128 relation_fr_to_u128(const Fr_t& value) {
    if (value.val[7] || value.val[6] || value.val[5] || value.val[4])
        throw std::runtime_error("zkRelations: value exceeds 128-bit range");
    RelationUInt128 out = 0;
    for (int i = 3; i >= 0; --i) out = (out << 32) | value.val[i];
    return out;
}

void zkrel_prove_linear_equal(const FrTensor& left,
                                const FrTensor& right,
                                RelationProofStats& stats,
                                const std::string& tag) {
    if (left.size != right.size)
        throw std::runtime_error(tag + ": shape mismatch");
    proof_transcript_absorb("relation", tag + "/linear-equal");
    proof_transcript_absorb_uint("relation.size", left.size);
    proof_transcript_absorb_tensor("linear.left", left);
    proof_transcript_absorb_tensor("linear.right", right);
    const auto u = random_vec(ceilLog2(left.size));
    const Fr_t left_claim = left(u);
    const Fr_t right_claim = right(u);
    proof_transcript_absorb_fr("linear.left-claim", left_claim);
    proof_transcript_absorb_fr("linear.right-claim", right_claim);
    ImmediateVerifyTimer timer;
    require_fr(left_claim, right_claim, tag);
    timer.stop();
    ++stats.linear_claims;
}

void zkrel_prove_hadamard(const FrTensor& out,
                            const FrTensor& left,
                            const FrTensor& right,
                            RelationProofStats& stats,
                            const std::string& tag) {
    if (out.size != left.size || out.size != right.size)
        throw std::runtime_error(tag + ": shape mismatch");
    proof_transcript_absorb("relation", tag + "/hadamard");
    proof_transcript_absorb_uint("relation.size", out.size);
    proof_transcript_absorb_tensor("hadamard.output", out);
    proof_transcript_absorb_tensor("hadamard.left", left);
    proof_transcript_absorb_tensor("hadamard.right", right);
    FrTensor out_padded = pad_power_two_at_least_two(out);
    FrTensor left_padded = pad_power_two_at_least_two(left);
    FrTensor right_padded = pad_power_two_at_least_two(right);
    const uint rounds = ceilLog2(out_padded.size);
    const auto u = random_vec(rounds);
    std::vector<Fr_t> v(rounds);
    std::vector<Polynomial> proof;
    const Fr_t output_claim = out_padded(u);
    proof_transcript_absorb_fr("hadamard.output-claim", output_claim);
    Fr_t final_claim;
    try {
        final_claim = multi_hadamard_sumchecks(
            output_claim, {left_padded, right_padded}, u, v, proof);
    } catch (const std::exception& error) {
        throw std::runtime_error(tag + ": " + error.what());
    }
    proof_transcript_absorb_fr("hadamard.final-claim", final_claim);
    const Fr_t left_claim = left_padded(v);
    const Fr_t right_claim = right_padded(v);
    proof_transcript_absorb_fr("hadamard.left-claim", left_claim);
    proof_transcript_absorb_fr("hadamard.right-claim", right_claim);
    ImmediateVerifyTimer terminal_timer;
    require_fr(final_claim, left_claim * right_claim,
               tag + "/terminal");
    terminal_timer.stop();
    stats.hadamard_rounds += proof.size();
}

void zkrel_prove_binary(const FrTensor& bits,
                          RelationProofStats& stats,
                          const std::string& tag) {
    zkrel_prove_hadamard(bits, bits, bits, stats, tag);
}

void zkrel_prove_lookup_range(const FrTensor& values,
                                tLookupRange& range,
                                RelationProofStats& stats,
                                const std::string& tag) {
    proof_transcript_absorb("relation", tag + "/lookup-range");
    proof_transcript_absorb_uint("relation.size", values.size);
    FrTensor multiplicity = prep_range_with_context(range, values, tag);
    proof_transcript_absorb_tensor("lookup.query", values);
    proof_transcript_absorb_tensor("lookup.multiplicity", multiplicity);
    std::vector<Polynomial> proof;
    const auto challenges = random_vec(2);
    range.prove(values, multiplicity, challenges[0], challenges[1],
                random_vec(ceilLog2(values.size)),
                std::vector<Fr_t>(ceilLog2(values.size)), proof);
    stats.lookup_polynomials += proof.size();
}

void zkrel_prove_radix16(
    const FrTensor& values,
    const std::vector<std::array<std::uint16_t, 8>>& limbs,
    uint used_limbs,
    tLookupRange& u16_range,
    RelationProofStats& stats,
    const std::string& tag) {
    if (!used_limbs || used_limbs > 8 || limbs.size() != values.size)
        throw std::runtime_error(tag + ": invalid radix witness");

    std::vector<FrTensor> limb_tensors;
    std::vector<int> all_limb_values;
    all_limb_values.reserve(values.size * used_limbs);
    for (uint limb = 0; limb < used_limbs; ++limb) {
        std::vector<int> column(values.size);
        for (uint row = 0; row < values.size; ++row) {
            column[row] = limbs[row][limb];
            all_limb_values.push_back(column[row]);
        }
        limb_tensors.emplace_back(values.size, column.data());
    }

    FrTensor flat_limbs(all_limb_values.size(), all_limb_values.data());
    zkrel_prove_lookup_range(flat_limbs, u16_range, stats,
                               tag + "/limb-range");

    FrTensor recomposed(values.size);
    cudaMemset(recomposed.gpu_data, 0, sizeof(Fr_t) * values.size);
    RelationUInt128 weight = 1;
    for (uint limb = 0; limb < used_limbs; ++limb) {
        recomposed += limb_tensors[limb] * relation_u128_to_fr(weight);
        weight <<= 16;
    }
    zkrel_prove_linear_equal(values, recomposed, stats,
                               tag + "/recompose");
}
