#include "opening-file.cuh"
#include "proof-transcript.cuh"

#include <iostream>
#include <stdexcept>

int main(int argc, char** argv) {
    if (argc != 3) {
        std::cerr << "usage: write-opening-fixture PUBLIC PROOF\n";
        return 1;
    }
    try {
        const Fr_t values[8] = {
            {1, 0, 0, 0, 0, 0, 0, 0},
            {2, 0, 0, 0, 0, 0, 0, 0},
            {3, 0, 0, 0, 0, 0, 0, 0},
            {4, 0, 0, 0, 0, 0, 0, 0},
            {5, 0, 0, 0, 0, 0, 0, 0},
            {6, 0, 0, 0, 0, 0, 0, 0},
            {7, 0, 0, 0, 0, 0, 0, 0},
            {8, 0, 0, 0, 0, 0, 0, 0}
        };
        const FrTensor tensor(8, values);
        ProofTranscript transcript;
        transcript.absorb("program", "verilora-opening-file-v1");
        proof_transcript_activate(transcript);
        Commitment generators = Commitment::random(4);
        G1TensorJacobian commitments = generators.commit_rows(tensor, 2, 4);
        OpeningPublicFile statement;
        statement.rows = 2;
        statement.cols = 4;
        for (unsigned row = 0; row < statement.rows; ++row)
            statement.commitments.push_back(commitments(row));
        proof_transcript_absorb_uint("opening.rows", statement.rows);
        proof_transcript_absorb_uint("opening.cols", statement.cols);
        for (const G1Jacobian_t& row : statement.commitments)
            proof_transcript_absorb_g1("opening.commitment", row);
        const auto ur = random_vec(ceilLog2(statement.rows));
        const auto uc = random_vec(ceilLog2(statement.cols));
        std::vector<Fr_t> point(uc);
        point.insert(point.end(), ur.begin(), ur.end());
        OpeningProofFile proof;
        proof.claim = prove_multilinear_opening(
            generators, tensor, commitments, point, proof.elements);
        proof_transcript_absorb_fr("opening.claim", proof.claim);
        proof_transcript_absorb_uint("opening.proof-size", proof.elements.size());
        for (const G1Jacobian_t& element : proof.elements)
            proof_transcript_absorb_g1("opening.proof-element", element);
        write_opening_public_file(argv[1], statement);
        write_opening_proof_file(argv[2], proof);
        std::cout << "OPENING_FILE_PROVER_ACCEPT transcript_digest="
                  << transcript.digest_hex() << '\n';
        proof_transcript_deactivate();
        return 0;
    } catch (const std::exception& error) {
        proof_transcript_deactivate();
        std::cerr << error.what() << '\n';
        return 1;
    }
}
