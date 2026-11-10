#include "opening-file.cuh"
#include "proof-transcript.cuh"

#include <iostream>
#include <stdexcept>
#include <string>

namespace {

void absorb_opening(const char* label, const OpeningProofFile& proof) {
    proof_transcript_absorb_fr(std::string(label) + ".claim", proof.claim);
    proof_transcript_absorb_uint(std::string(label) + ".proof-size",
                                 proof.elements.size());
    for (const G1Jacobian_t& point : proof.elements)
        proof_transcript_absorb_g1(std::string(label) + ".proof-element", point);
}

}  // namespace

int main(int argc, char** argv) {
    if (argc != 5 && argc != 6) {
        std::cerr << "usage: write-linear-fixture LEFT_PUBLIC LEFT_PROOF "
                     "RIGHT_PUBLIC RIGHT_PROOF [--unequal]\n";
        return 1;
    }
    try {
        const bool unequal = argc == 6 && std::string(argv[5]) == "--unequal";
        if (argc == 6 && !unequal)
            throw std::runtime_error("unknown fixture option");
        const Fr_t values[4] = {
            {1, 0, 0, 0, 0, 0, 0, 0},
            {2, 0, 0, 0, 0, 0, 0, 0},
            {3, 0, 0, 0, 0, 0, 0, 0},
            {4, 0, 0, 0, 0, 0, 0, 0}
        };
        Fr_t right_values[4] = {values[0], values[1], values[2], values[3]};
        if (unequal) right_values[0].val[0] = 9;
        const FrTensor left_tensor(4, values);
        const FrTensor right_tensor(4, right_values);

        ProofTranscript transcript;
        transcript.absorb("program", "verilora-linear-file-v1");
        proof_transcript_activate(transcript);
        Commitment generators = Commitment::random(4);
        G1TensorJacobian left_commitment =
            generators.commit_rows(left_tensor, 1, 4);
        G1TensorJacobian right_commitment =
            generators.commit_rows(right_tensor, 1, 4);
        OpeningPublicFile left_public;
        left_public.rows = 1;
        left_public.cols = 4;
        left_public.commitments.push_back(left_commitment(0));
        OpeningPublicFile right_public;
        right_public.rows = 1;
        right_public.cols = 4;
        right_public.commitments.push_back(right_commitment(0));
        proof_transcript_absorb("relation", "linear-equal");
        proof_transcript_absorb_uint("linear.size", 4);
        proof_transcript_absorb_g1("linear.left-commitment",
                                    left_public.commitments[0]);
        proof_transcript_absorb_g1("linear.right-commitment",
                                    right_public.commitments[0]);
        const auto point = random_vec(ceilLog2(4));
        OpeningProofFile left_proof;
        left_proof.claim = prove_multilinear_opening(
            generators, left_tensor, left_commitment, point,
            left_proof.elements);
        absorb_opening("linear.left", left_proof);
        OpeningProofFile right_proof;
        right_proof.claim = prove_multilinear_opening(
            generators, right_tensor, right_commitment, point,
            right_proof.elements);
        absorb_opening("linear.right", right_proof);
        write_opening_public_file(argv[1], left_public);
        write_opening_proof_file(argv[2], left_proof);
        write_opening_public_file(argv[3], right_public);
        write_opening_proof_file(argv[4], right_proof);
        std::cout << "LINEAR_FILE_PROVER_ACCEPT transcript_digest="
                  << transcript.digest_hex() << '\n';
        proof_transcript_deactivate();
        return 0;
    } catch (const std::exception& error) {
        proof_transcript_deactivate();
        std::cerr << error.what() << '\n';
        return 1;
    }
}
