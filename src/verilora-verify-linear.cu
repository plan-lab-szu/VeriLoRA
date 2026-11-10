#include "opening-file.cuh"
#include "proof-transcript.cuh"

#include <iostream>
#include <stdexcept>

namespace {

bool equal_fr(const Fr_t& left, const Fr_t& right) {
    for (unsigned i = 0; i < 8; ++i)
        if (left.val[i] != right.val[i]) return false;
    return true;
}

void absorb_opening(const char* label, const OpeningProofFile& proof) {
    proof_transcript_absorb_fr(std::string(label) + ".claim", proof.claim);
    proof_transcript_absorb_uint(std::string(label) + ".proof-size",
                                 proof.elements.size());
    for (const G1Jacobian_t& point : proof.elements)
        proof_transcript_absorb_g1(std::string(label) + ".proof-element", point);
}

}  // namespace

int main(int argc, char** argv) {
    if (argc != 5) {
        std::cerr << "usage: verilora-verify-linear LEFT_PUBLIC LEFT_PROOF "
                     "RIGHT_PUBLIC RIGHT_PROOF\n";
        return 2;
    }
    try {
        const OpeningPublicFile left = read_opening_public_file(argv[1]);
        const OpeningProofFile left_proof = read_opening_proof_file(argv[2]);
        const OpeningPublicFile right = read_opening_public_file(argv[3]);
        const OpeningProofFile right_proof = read_opening_proof_file(argv[4]);
        if (left.rows != 1 || right.rows != 1 || left.cols != right.cols)
            throw std::runtime_error("linear statement shape mismatch");

        ProofTranscript transcript;
        transcript.absorb("program", "verilora-linear-file-v1");
        proof_transcript_activate(transcript);
        Commitment generators = Commitment::random(left.cols);
        proof_transcript_absorb("relation", "linear-equal");
        proof_transcript_absorb_uint("linear.size", left.cols);
        proof_transcript_absorb_g1("linear.left-commitment",
                                    left.commitments[0]);
        proof_transcript_absorb_g1("linear.right-commitment",
                                    right.commitments[0]);
        const auto point = random_vec(ceilLog2(left.cols));
        absorb_opening("linear.left", left_proof);
        absorb_opening("linear.right", right_proof);
        G1TensorJacobian left_commitment(1, left.commitments.data());
        G1TensorJacobian right_commitment(1, right.commitments.data());
        const bool valid = verify_multilinear_opening(
                generators, left_commitment, point,
                left_proof.claim, left_proof.elements) &&
            verify_multilinear_opening(
                generators, right_commitment, point,
                right_proof.claim, right_proof.elements) &&
            equal_fr(left_proof.claim, right_proof.claim);
        const std::string digest = transcript.digest_hex();
        proof_transcript_deactivate();
        if (!valid) {
            std::cout << "LINEAR_FILE_REJECT invalid equality proof\n";
            return 2;
        }
        std::cout << "LINEAR_FILE_ACCEPT transcript_digest=" << digest << '\n';
        return 0;
    } catch (const std::exception& error) {
        proof_transcript_deactivate();
        std::cout << "LINEAR_FILE_REJECT " << error.what() << '\n';
        return 2;
    }
}
