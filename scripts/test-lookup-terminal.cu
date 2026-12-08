#include "proof-transcript.cuh"
#include "tlookup.cuh"

#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

std::string prove_range(bool prepared) {
    const int host_values[8] = {0, 1, 2, 3, 2, 1, 0, 3};
    FrTensor values(8, host_values);
    tLookupRange range(0, 4);
    FrTensor multiplicity = range.prep(values);
    ProofTranscript transcript;
    proof_transcript_activate(transcript);
    const std::vector<Fr_t> randomizers = random_vec(2);
    const std::vector<Fr_t> point = random_vec(3);
    std::vector<Fr_t> second_point(3);
    std::vector<Polynomial> rounds;
    if (prepared) {
        FrTensor inverse_query =
            tlookup_inverse_tensor(values, randomizers[1]);
        FrTensor inverse_table =
            tlookup_inverse_tensor(range.table, randomizers[1]);
        LookupProofArtifacts artifacts;
        tlookup_prove_prepared(
            inverse_query, values, inverse_table, range.table,
            multiplicity, randomizers[0], randomizers[1], point,
            rounds, &artifacts);
        std::vector<Fr_t> full_point = artifacts.phase2_point;
        full_point.insert(full_point.end(),
                          artifacts.phase1_point.begin(),
                          artifacts.phase1_point.end());
        if (artifacts.terminal_a != inverse_query(full_point) ||
            artifacts.terminal_s != values(full_point) ||
            artifacts.terminal_b != inverse_table(artifacts.phase2_point) ||
            artifacts.terminal_t != range.table(artifacts.phase2_point) ||
            artifacts.terminal_m != multiplicity(artifacts.phase2_point))
            throw std::runtime_error("prepared lookup terminal mismatch");
    } else {
        range.prove(values, multiplicity, randomizers[0], randomizers[1],
                    point, second_point, rounds);
    }
    const std::string digest = transcript.digest_hex();
    proof_transcript_deactivate();
    return digest;
}

}  // namespace

int main() {
    const std::string first = prove_range(true);
    std::cout << "LOOKUP_TERMINAL_ACCEPT " << first << '\n';
    if (first != prove_range(true) || first != prove_range(false))
        throw std::runtime_error("lookup transcript was not deterministic");
    std::cout << "LOOKUP_TERMINAL_DETERMINISM_ACCEPT\n";
    std::cout << "LOOKUP_PREPARED_ACCEPT\n";

    const Fr_t zero{0, 0, 0, 0, 0, 0, 0, 0};
    const Fr_t one{1, 0, 0, 0, 0, 0, 0, 0};
    const Fr_t two{2, 0, 0, 0, 0, 0, 0, 0};
    const Fr_t modulus_r{0x00000001U, 0xffffffffU, 0xfffe5bfeU, 0x53bda402U,
                         0x09a1d805U, 0x3339d808U, 0x299d7d48U, 0x73eda753U};
    if (!verify_lookup_terminal(one, one, zero, one, zero, zero,
                                one, zero, one, one) ||
        verify_lookup_terminal(two, one, zero, one, zero, zero,
                               one, zero, one, one) ||
        verify_lookup_terminal(one, one, modulus_r, one, zero, zero,
                               one, zero, one, one))
        throw std::runtime_error("lookup terminal tamper accepted");
    std::cout << "LOOKUP_TERMINAL_TAMPER_REJECT\n";
    return 0;
}
