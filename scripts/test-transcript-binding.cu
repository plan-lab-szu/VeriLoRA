#include "proof-transcript.cuh"

#include <iostream>

int main() {
    const Fr_t original{1, 0, 0, 0, 0, 0, 0, 0};
    const Fr_t flipped{0, 0, 0, 0, 0, 0, 0, 0};
    ProofTranscript first;
    proof_transcript_activate(first);
    proof_transcript_absorb_fr("prover.message", original);
    const auto first_a = proof_transcript_challenge_vec("binding", 4);
    const auto first_b = proof_transcript_challenge_vec("binding", 4);
    proof_transcript_deactivate();

    ProofTranscript second;
    proof_transcript_activate(second);
    proof_transcript_absorb_fr("prover.message", flipped);
    const auto second_a = proof_transcript_challenge_vec("binding", 4);
    const auto second_b = proof_transcript_challenge_vec("binding", 4);
    proof_transcript_deactivate();

    if (first.digest_hex() == second.digest_hex()) return 1;
    for (unsigned i = 0; i < 4; ++i) {
        bool first_differs = false, second_differs = false;
        for (unsigned limb = 0; limb < 8; ++limb) {
            first_differs |= first_a[i].val[limb] != second_a[i].val[limb];
            second_differs |= first_b[i].val[limb] != second_b[i].val[limb];
        }
        if (!first_differs || !second_differs) return 1;
    }
    std::cout << "FS_MESSAGE_BINDING_ACCEPT\n";
    ProofTranscript fresh;
    std::cout << "FS_WIDE_CHALLENGE "
              << fresh.challenge_vec("wide", 1)[0] << '\n';
    return 0;
}
