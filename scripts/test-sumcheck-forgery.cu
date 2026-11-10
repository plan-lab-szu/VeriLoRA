#include "polynomial.cuh"
#include "proof-transcript.cuh"
#include "proof.cuh"

#include <iostream>
#include <stdexcept>

int main() {
    const Fr_t zero{0, 0, 0, 0, 0, 0, 0, 0};
    const Fr_t one{1, 0, 0, 0, 0, 0, 0, 0};
    ProofTranscript predictor;
    proof_transcript_activate(predictor);
    const Fr_t predicted =
        proof_transcript_challenge_vec("legacy.random_vec", 1)[0];
    proof_transcript_deactivate();

    const Fr_t denominator = predicted + predicted - one;
    if (denominator == zero)
        throw std::runtime_error("exceptional predicted challenge");
    const Fr_t k = -(predicted * (predicted - one)) / denominator;
    Polynomial honest({one, -one - one, one});
    Polynomial perturbation({-k, -one + k + k, one});
    Polynomial forged = honest + perturbation;
    if (forged.getDegree() != 2 ||
        forged(zero) + forged(one) != one)
        throw std::runtime_error("invalid forgery fixture");

    const Fr_t old_terminal = (one - predicted) * (one - predicted);
    if (forged(predicted) != old_terminal)
        throw std::runtime_error("old ordering rejected the forgery");
    std::cout << "FS_LEGACY_FORGERY_ACCEPT\n";

    ProofTranscript verifier;
    proof_transcript_activate(verifier);
    proof_transcript_absorb_poly("sumcheck.inner-product.round", forged);
    const Fr_t actual =
        proof_transcript_challenge_vec("legacy.random_vec", 1)[0];
    proof_transcript_deactivate();
    const Fr_t new_terminal = (one - actual) * (one - actual);
    if (forged(actual) == new_terminal)
        throw std::runtime_error("new ordering accepted the forgery");
    std::cout << "FS_POSTMESSAGE_FORGERY_REJECT\n";
    return 0;
}
