#include "opening-file.cuh"
#include "proof-transcript.cuh"

#include <iostream>
#include <stdexcept>

int main(int argc, char** argv) {
    if (argc != 3) {
        std::cerr << "usage: verilora-verify-opening PUBLIC PROOF\n";
        return 2;
    }
    try {
        const OpeningPublicFile statement = read_opening_public_file(argv[1]);
        const OpeningProofFile proof = read_opening_proof_file(argv[2]);
        ProofTranscript transcript;
        transcript.absorb("program", "verilora-opening-file-v1");
        proof_transcript_activate(transcript);
        Commitment generators = Commitment::random(statement.cols);
        proof_transcript_absorb_uint("opening.rows", statement.rows);
        proof_transcript_absorb_uint("opening.cols", statement.cols);
        for (const G1Jacobian_t& row : statement.commitments)
            proof_transcript_absorb_g1("opening.commitment", row);
        const auto ur = random_vec(ceilLog2(statement.rows));
        const auto uc = random_vec(ceilLog2(statement.cols));
        std::vector<Fr_t> point(uc);
        point.insert(point.end(), ur.begin(), ur.end());
        proof_transcript_absorb_fr("opening.claim", proof.claim);
        proof_transcript_absorb_uint("opening.proof-size", proof.elements.size());
        for (const G1Jacobian_t& element : proof.elements)
            proof_transcript_absorb_g1("opening.proof-element", element);
        G1TensorJacobian commitments(statement.rows,
                                     statement.commitments.data());
        const bool valid = verify_multilinear_opening(
            generators, commitments, point, proof.claim, proof.elements);
        const std::string digest = transcript.digest_hex();
        proof_transcript_deactivate();
        if (!valid) {
            std::cout << "OPENING_FILE_REJECT invalid opening\n";
            return 2;
        }
        std::cout << "OPENING_FILE_ACCEPT transcript_digest=" << digest << '\n';
        return 0;
    } catch (const std::exception& error) {
        proof_transcript_deactivate();
        std::cout << "OPENING_FILE_REJECT " << error.what() << '\n';
        return 2;
    }
}
