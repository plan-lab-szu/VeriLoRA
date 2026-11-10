#include "proof-transcript.cuh"
#include "tlookup.cuh"

#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

std::string prove_range() {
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
    range.prove(values, multiplicity, randomizers[0], randomizers[1],
                point, second_point, rounds);
    const std::string digest = transcript.digest_hex();
    proof_transcript_deactivate();
    return digest;
}

}  // namespace

int main() {
    const std::string first = prove_range();
    std::cout << "LOOKUP_TERMINAL_ACCEPT " << first << '\n';
    if (first != prove_range())
        throw std::runtime_error("lookup transcript was not deterministic");
    std::cout << "LOOKUP_TERMINAL_DETERMINISM_ACCEPT\n";

    const Fr_t zero{0, 0, 0, 0, 0, 0, 0, 0};
    const Fr_t one{1, 0, 0, 0, 0, 0, 0, 0};
    const Fr_t two{2, 0, 0, 0, 0, 0, 0, 0};
    if (!verify_lookup_terminal(one, one, zero, one, zero, zero,
                                one, zero, one, one) ||
        verify_lookup_terminal(two, one, zero, one, zero, zero,
                               one, zero, one, one))
        throw std::runtime_error("lookup terminal tamper accepted");
    std::cout << "LOOKUP_TERMINAL_TAMPER_REJECT\n";
    return 0;
}
