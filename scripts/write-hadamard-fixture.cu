#include "hadamard-file.cuh"
#include "proof.cuh"
#include "proof-transcript.cuh"

#include <iostream>
#include <stdexcept>
#include <string>

namespace {

void absorb_opening(const std::string& label, const OpeningProofFile& proof) {
    proof_transcript_absorb_fr(label + ".claim", proof.claim);
    proof_transcript_absorb_uint(label + ".size", proof.elements.size());
    for (const G1Jacobian_t& point : proof.elements)
        proof_transcript_absorb_g1(label + ".element", point);
}

void write_pair(const std::string& dir, const std::string& label,
                const OpeningPublicFile& statement,
                const OpeningProofFile& proof) {
    write_opening_public_file(dir + "/" + label + ".public", statement);
    write_opening_proof_file(dir + "/" + label + ".proof", proof);
}

}  // namespace

int main(int argc, char** argv) {
    if (argc != 2) {
        std::cerr << "usage: write-hadamard-fixture DIRECTORY\n";
        return 1;
    }
    try {
        const std::string dir = argv[1];
        const Fr_t left_values[4] = {
            {1, 0, 0, 0, 0, 0, 0, 0}, {2, 0, 0, 0, 0, 0, 0, 0},
            {3, 0, 0, 0, 0, 0, 0, 0}, {4, 0, 0, 0, 0, 0, 0, 0}
        };
        const Fr_t right_values[4] = {
            {5, 0, 0, 0, 0, 0, 0, 0}, {6, 0, 0, 0, 0, 0, 0, 0},
            {7, 0, 0, 0, 0, 0, 0}, {8, 0, 0, 0, 0, 0, 0}
        };
        const Fr_t output_values[4] = {
            {5, 0, 0, 0, 0, 0, 0, 0}, {12, 0, 0, 0, 0, 0, 0, 0},
            {21, 0, 0, 0, 0, 0, 0, 0}, {32, 0, 0, 0, 0, 0, 0, 0}
        };
        const FrTensor left_tensor(4, left_values);
        const FrTensor right_tensor(4, right_values);
        const FrTensor output_tensor(4, output_values);

        ProofTranscript transcript;
        transcript.absorb("program", "verilora-hadamard-file-v1");
        proof_transcript_activate(transcript);
        Commitment generators = Commitment::random(4);
        G1TensorJacobian output_commitment =
            generators.commit_rows(output_tensor, 1, 4);
        G1TensorJacobian left_commitment =
            generators.commit_rows(left_tensor, 1, 4);
        G1TensorJacobian right_commitment =
            generators.commit_rows(right_tensor, 1, 4);
        OpeningPublicFile output_public;
        output_public.rows = 1;
        output_public.cols = 4;
        output_public.commitments.push_back(output_commitment(0));
        OpeningPublicFile left_public;
        left_public.rows = 1;
        left_public.cols = 4;
        left_public.commitments.push_back(left_commitment(0));
        OpeningPublicFile right_public;
        right_public.rows = 1;
        right_public.cols = 4;
        right_public.commitments.push_back(right_commitment(0));
        proof_transcript_absorb("relation", "hadamard");
        proof_transcript_absorb_uint("hadamard.size", 4);
        proof_transcript_absorb_g1("hadamard.output-commitment",
                                    output_public.commitments[0]);
        proof_transcript_absorb_g1("hadamard.left-commitment",
                                    left_public.commitments[0]);
        proof_transcript_absorb_g1("hadamard.right-commitment",
                                    right_public.commitments[0]);
        const std::vector<Fr_t> u = random_vec(2);
        std::vector<Fr_t> v(2);
        OpeningProofFile output_proof;
        const Fr_t output_claim = output_tensor(u);
        proof_transcript_absorb_fr("hadamard.output-claim", output_claim);
        std::vector<Polynomial> polynomials;
        HadamardProofFile rounds;
        rounds.size = 4;
        rounds.final_claim = multi_hadamard_sumchecks(
            output_claim, {left_tensor, right_tensor}, u, v, polynomials);
        for (const Polynomial& polynomial : polynomials) {
            const auto coefficients = polynomial.coefficients();
            if (coefficients.size() != 3)
                throw std::runtime_error("unexpected hadamard polynomial degree");
            rounds.rounds.push_back(
                {{coefficients[0], coefficients[1], coefficients[2]}});
        }
        proof_transcript_absorb_fr("hadamard.final-claim", rounds.final_claim);
        output_proof.claim = prove_multilinear_opening(
            generators, output_tensor, output_commitment, u,
            output_proof.elements);
        OpeningProofFile left_proof;
        left_proof.claim = prove_multilinear_opening(
            generators, left_tensor, left_commitment, v,
            left_proof.elements);
        OpeningProofFile right_proof;
        right_proof.claim = prove_multilinear_opening(
            generators, right_tensor, right_commitment, v,
            right_proof.elements);
        proof_transcript_absorb_fr("hadamard.left-claim", left_proof.claim);
        proof_transcript_absorb_fr("hadamard.right-claim", right_proof.claim);
        absorb_opening("hadamard.output-opening", output_proof);
        absorb_opening("hadamard.left-opening", left_proof);
        absorb_opening("hadamard.right-opening", right_proof);
        write_hadamard_proof_file(dir + "/rounds.proof", rounds);
        write_pair(dir, "output", output_public, output_proof);
        write_pair(dir, "left", left_public, left_proof);
        write_pair(dir, "right", right_public, right_proof);
        std::cout << "HADAMARD_FILE_PROVER_ACCEPT transcript_digest="
                  << transcript.digest_hex() << '\n';
        proof_transcript_deactivate();
        return 0;
    } catch (const std::exception& error) {
        proof_transcript_deactivate();
        std::cerr << error.what() << '\n';
        return 1;
    }
}
