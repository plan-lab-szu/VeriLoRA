#include "hadamard-file.cuh"
#include "polynomial.cuh"
#include "proof-transcript.cuh"

#include <iostream>
#include <stdexcept>
#include <string>

namespace {

bool equal_fr(const Fr_t& left, const Fr_t& right) {
    for (unsigned i = 0; i < 8; ++i)
        if (left.val[i] != right.val[i]) return false;
    return true;
}

void absorb_opening(const std::string& label, const OpeningProofFile& proof) {
    proof_transcript_absorb_fr(label + ".claim", proof.claim);
    proof_transcript_absorb_uint(label + ".size", proof.elements.size());
    for (const G1Jacobian_t& point : proof.elements)
        proof_transcript_absorb_g1(label + ".element", point);
}

void require_shape(const OpeningPublicFile& value, std::uint32_t size) {
    if (value.rows != 1 || value.cols != size)
        throw std::runtime_error("hadamard commitment shape mismatch");
}

}  // namespace

int main(int argc, char** argv) {
    if (argc != 2) {
        std::cerr << "usage: verilora-verify-hadamard DIRECTORY\n";
        return 2;
    }
    try {
        const std::string dir = argv[1];
        const HadamardProofFile rounds =
            read_hadamard_proof_file(dir + "/rounds.proof");
        const OpeningPublicFile output =
            read_opening_public_file(dir + "/output.public");
        const OpeningPublicFile left =
            read_opening_public_file(dir + "/left.public");
        const OpeningPublicFile right =
            read_opening_public_file(dir + "/right.public");
        const OpeningProofFile output_proof =
            read_opening_proof_file(dir + "/output.proof");
        const OpeningProofFile left_proof =
            read_opening_proof_file(dir + "/left.proof");
        const OpeningProofFile right_proof =
            read_opening_proof_file(dir + "/right.proof");
        require_shape(output, rounds.size);
        require_shape(left, rounds.size);
        require_shape(right, rounds.size);

        ProofTranscript transcript;
        transcript.absorb("program", "verilora-hadamard-file-v1");
        proof_transcript_activate(transcript);
        Commitment generators = Commitment::random(rounds.size);
        proof_transcript_absorb("relation", "hadamard");
        proof_transcript_absorb_uint("hadamard.size", rounds.size);
        proof_transcript_absorb_g1("hadamard.output-commitment",
                                    output.commitments[0]);
        proof_transcript_absorb_g1("hadamard.left-commitment",
                                    left.commitments[0]);
        proof_transcript_absorb_g1("hadamard.right-commitment",
                                    right.commitments[0]);
        const std::vector<Fr_t> u = random_vec(rounds.rounds.size());
        std::vector<Fr_t> v(rounds.rounds.size());
        Fr_t claim = output_proof.claim;
        proof_transcript_absorb_fr("hadamard.output-claim", claim);
        const Fr_t zero{0, 0, 0, 0, 0, 0, 0, 0};
        const Fr_t one{1, 0, 0, 0, 0, 0, 0, 0};
        for (std::size_t i = 0; i < rounds.rounds.size(); ++i) {
            Polynomial q(std::vector<Fr_t>(rounds.rounds[i].begin(),
                                           rounds.rounds[i].end()));
            proof_transcript_absorb_poly("sumcheck.hadamard.round", q);
            Polynomial weighted = q * Polynomial::eq(u[rounds.rounds.size() - 1 - i]);
            if (!equal_fr(claim, weighted(zero) + weighted(one)))
                throw std::runtime_error("hadamard round mismatch");
            const std::size_t index = rounds.rounds.size() - 1 - i;
            v[index] = random_vec(1)[0];
            claim = q(v[index]);
        }
        if (!equal_fr(claim, rounds.final_claim))
            throw std::runtime_error("hadamard final claim mismatch");
        proof_transcript_absorb_fr("hadamard.final-claim", rounds.final_claim);
        proof_transcript_absorb_fr("hadamard.left-claim", left_proof.claim);
        proof_transcript_absorb_fr("hadamard.right-claim", right_proof.claim);
        if (!equal_fr(claim, left_proof.claim * right_proof.claim))
            throw std::runtime_error("hadamard terminal mismatch");
        absorb_opening("hadamard.output-opening", output_proof);
        absorb_opening("hadamard.left-opening", left_proof);
        absorb_opening("hadamard.right-opening", right_proof);
        G1TensorJacobian output_commitment(1, output.commitments.data());
        G1TensorJacobian left_commitment(1, left.commitments.data());
        G1TensorJacobian right_commitment(1, right.commitments.data());
        const bool valid = verify_multilinear_opening(
                generators, output_commitment, u,
                output_proof.claim, output_proof.elements) &&
            verify_multilinear_opening(
                generators, left_commitment, v,
                left_proof.claim, left_proof.elements) &&
            verify_multilinear_opening(
                generators, right_commitment, v,
                right_proof.claim, right_proof.elements);
        const std::string digest = transcript.digest_hex();
        proof_transcript_deactivate();
        if (!valid) {
            std::cout << "HADAMARD_FILE_REJECT invalid opening\n";
            return 2;
        }
        std::cout << "HADAMARD_FILE_ACCEPT transcript_digest=" << digest << '\n';
        return 0;
    } catch (const std::exception& error) {
        proof_transcript_deactivate();
        std::cout << "HADAMARD_FILE_REJECT " << error.what() << '\n';
        return 2;
    }
}
