#include "proof-transcript.cuh"

#include <iostream>

struct Result {
    std::string digest;
    Fr_t challenge;
};

Result run(unsigned low_limb) {
    const Fr_t values[2] = {{1, 0, 0, 0, 0, 0, 0, 0},
                            {low_limb, 0, 0, 0, 0, 0, 0, 0}};
    FrTensor tensor(2, values);
    ProofTranscript transcript;
    proof_transcript_activate(transcript);
    proof_transcript_absorb_tensor("test.message", tensor);
    const Fr_t challenge =
        proof_transcript_challenge_vec("after-message", 1)[0];
    proof_transcript_deactivate();
    return {transcript.digest_hex(), challenge};
}

int main() {
    const Result first = run(2);
    const Result repeated = run(2);
    const Result flipped = run(3);
    if (first.digest != repeated.digest || first.digest == flipped.digest)
        return 1;
    bool differs = false;
    for (unsigned i = 0; i < 8; ++i) {
        if (first.challenge.val[i] != repeated.challenge.val[i]) return 1;
        differs |= first.challenge.val[i] != flipped.challenge.val[i];
    }
    if (!differs) return 1;
    std::cout << "FS_TENSOR_BINDING_ACCEPT " << first.digest << '\n';
    return 0;
}
