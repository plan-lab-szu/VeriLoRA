#include "lookup-file.cuh"
#include "proof-transcript.cuh"
#include "tlookup.cuh"

#include <iostream>
#include <stdexcept>
#include <string>

namespace {

void absorb_opening(const std::string& label, const OpeningProofFile& proof) {
    proof_transcript_absorb_fr(label + ".claim", proof.claim);
    proof_transcript_absorb_uint(label + ".size", proof.elements.size());
    for (const G1Jacobian_t& element : proof.elements)
        proof_transcript_absorb_g1(label + ".element", element);
}

void write_pair(const std::string& dir, const std::string& label,
                const G1TensorJacobian& commitment, std::uint32_t size,
                const OpeningProofFile& proof) {
    OpeningPublicFile public_file;
    public_file.rows = 1;
    public_file.cols = size;
    public_file.commitments.push_back(commitment(0));
    write_opening_public_file(dir + "/" + label + ".public", public_file);
    write_opening_proof_file(dir + "/" + label + ".proof", proof);
}

}  // namespace

int main(int argc, char** argv) {
    if (argc != 2) {
        std::cerr << "usage: write-lookup-fixture DIRECTORY\n";
        return 1;
    }
    try {
        const std::string dir = argv[1];
        const int host_values[8] = {0, 1, 2, 3, 2, 1, 0, 3};
        FrTensor query(8, host_values);
        tLookupRange range(0, 4);
        FrTensor multiplicity = range.prep(query);
        ProofTranscript transcript;
        transcript.absorb("program", "verilora-lookup-file-v1");
        proof_transcript_activate(transcript);
        Commitment query_generators = Commitment::random(8);
        Commitment table_generators = Commitment::random(4);
        G1TensorJacobian query_commitment =
            query_generators.commit_rows(query, 1, 8);
        G1TensorJacobian multiplicity_commitment =
            table_generators.commit_rows(multiplicity, 1, 4);
        proof_transcript_absorb("relation", "lookup-range");
        proof_transcript_absorb_uint("lookup.query-size", 8);
        proof_transcript_absorb_uint("lookup.table-size", 4);
        proof_transcript_absorb("lookup.table-low", "0");
        proof_transcript_absorb_g1("lookup.query-commitment",
                                    query_commitment(0));
        proof_transcript_absorb_g1("lookup.multiplicity-commitment",
                                    multiplicity_commitment(0));
        const Fr_t beta = random_vec(1)[0];
        FrTensor inverse_query =
            tlookup_inverse_tensor(query, beta);
        FrTensor inverse_table =
            tlookup_inverse_tensor(range.table, beta);
        G1TensorJacobian inverse_commitment =
            query_generators.commit_rows(inverse_query, 1, 8);
        proof_transcript_absorb_g1("lookup.inverse-query-commitment",
                                    inverse_commitment(0));
        const Fr_t alpha = random_vec(1)[0];
        const std::vector<Fr_t> u = random_vec(3);
        std::vector<Polynomial> polynomials;
        LookupProofArtifacts artifacts;
        tlookup_prove_prepared(inverse_query, query, inverse_table,
                              range.table, multiplicity, alpha,
                              beta, u, polynomials, &artifacts);
        LookupProofFile rounds;
        rounds.query_size = 8;
        rounds.table_size = 4;
        rounds.table_low = 0;
        rounds.multiplicity_claim = artifacts.multiplicity_claim;
        rounds.final_claim = artifacts.final_claim;
        rounds.terminal = {{artifacts.terminal_a, artifacts.terminal_s,
                            artifacts.terminal_b, artifacts.terminal_t,
                            artifacts.terminal_m}};
        for (const Polynomial& polynomial : polynomials) {
            const std::vector<Fr_t> coefficients = polynomial.coefficients();
            if (coefficients.size() != 4)
                throw std::runtime_error("unexpected lookup round degree");
            rounds.rounds.push_back({{coefficients[0], coefficients[1],
                                      coefficients[2], coefficients[3]}});
        }
        std::vector<Fr_t> full_point = artifacts.phase2_point;
        full_point.insert(full_point.end(), artifacts.phase1_point.begin(),
                          artifacts.phase1_point.end());
        OpeningProofFile query_proof, inverse_proof, multiplicity_proof;
        query_proof.claim = prove_multilinear_opening(
            query_generators, query, query_commitment, full_point,
            query_proof.elements);
        inverse_proof.claim = prove_multilinear_opening(
            query_generators, inverse_query, inverse_commitment, full_point,
            inverse_proof.elements);
        multiplicity_proof.claim = prove_multilinear_opening(
            table_generators, multiplicity, multiplicity_commitment,
            artifacts.phase2_point, multiplicity_proof.elements);
        absorb_opening("lookup.query-opening", query_proof);
        absorb_opening("lookup.inverse-query-opening", inverse_proof);
        absorb_opening("lookup.multiplicity-opening", multiplicity_proof);
        write_lookup_proof_file(dir + "/rounds.proof", rounds);
        write_pair(dir, "query", query_commitment, 8, query_proof);
        write_pair(dir, "inverse-query", inverse_commitment, 8,
                   inverse_proof);
        write_pair(dir, "multiplicity", multiplicity_commitment, 4,
                   multiplicity_proof);
        std::cout << "LOOKUP_FILE_PROVER_ACCEPT transcript_digest="
                  << transcript.digest_hex() << '\n';
        proof_transcript_deactivate();
        return 0;
    } catch (const std::exception& error) {
        proof_transcript_deactivate();
        std::cerr << error.what() << '\n';
        return 1;
    }
}
