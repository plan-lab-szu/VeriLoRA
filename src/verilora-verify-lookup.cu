#include "lookup-file.cuh"
#include "polynomial.cuh"
#include "proof-transcript.cuh"
#include "tlookup.cuh"

#include <chrono>
#include <cstdint>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

void require_shape(const OpeningPublicFile& value, std::uint32_t size) {
    if (value.rows != 1 || value.cols != size ||
        value.commitments.size() != 1)
        throw std::runtime_error("lookup commitment shape mismatch");
}

void absorb_opening(const std::string& label, const OpeningProofFile& proof) {
    proof_transcript_absorb_fr(label + ".claim", proof.claim);
    proof_transcript_absorb_uint(label + ".size", proof.elements.size());
    for (const G1Jacobian_t& element : proof.elements)
        proof_transcript_absorb_g1(label + ".element", element);
}

bool check_opening(const Commitment& generators,
                   const OpeningPublicFile& statement,
                   const OpeningProofFile& proof,
                   const std::vector<Fr_t>& point) {
    G1TensorJacobian commitment(1, statement.commitments.data());
    return verify_multilinear_opening(generators, commitment, point,
                                      proof.claim, proof.elements);
}

std::int32_t parse_low(const std::string& text) {
    std::size_t end = 0;
    const long long value = std::stoll(text, &end, 10);
    if (end != text.size() ||
        value < std::numeric_limits<std::int32_t>::min() ||
        value > std::numeric_limits<std::int32_t>::max())
        throw std::runtime_error("invalid expected range lower bound");
    return static_cast<std::int32_t>(value);
}

std::uint32_t parse_size(const std::string& text) {
    std::size_t end = 0;
    const unsigned long long value = std::stoull(text, &end, 10);
    if (end != text.size() || value > (1U << 16) || value < 2)
        throw std::runtime_error("invalid expected range size");
    return static_cast<std::uint32_t>(value);
}

}  // namespace

int main(int argc, char** argv) {
    if (argc != 4) {
        std::cerr << "usage: verilora-verify-lookup DIRECTORY EXPECTED_LOW EXPECTED_SIZE\n";
        return 2;
    }
    const auto start = std::chrono::steady_clock::now();
    try {
        const std::string dir = argv[1];
        const std::int32_t expected_low = parse_low(argv[2]);
        const std::uint32_t expected_size = parse_size(argv[3]);
        const LookupProofFile rounds =
            read_lookup_proof_file(dir + "/rounds.proof");
        if (rounds.table_low != expected_low ||
            rounds.table_size != expected_size)
            throw std::runtime_error("lookup public range mismatch");
        const OpeningPublicFile query =
            read_opening_public_file(dir + "/query.public");
        const OpeningPublicFile inverse =
            read_opening_public_file(dir + "/inverse-query.public");
        const OpeningPublicFile multiplicity =
            read_opening_public_file(dir + "/multiplicity.public");
        const OpeningProofFile query_proof =
            read_opening_proof_file(dir + "/query.proof");
        const OpeningProofFile inverse_proof =
            read_opening_proof_file(dir + "/inverse-query.proof");
        const OpeningProofFile multiplicity_proof =
            read_opening_proof_file(dir + "/multiplicity.proof");
        require_shape(query, rounds.query_size);
        require_shape(inverse, rounds.query_size);
        require_shape(multiplicity, rounds.table_size);

        ProofTranscript transcript;
        transcript.absorb("program", "verilora-lookup-file-v1");
        proof_transcript_activate(transcript);
        Commitment query_generators = Commitment::random(rounds.query_size);
        Commitment table_generators = Commitment::random(rounds.table_size);
        proof_transcript_absorb("relation", "lookup-range");
        proof_transcript_absorb_uint("lookup.query-size", rounds.query_size);
        proof_transcript_absorb_uint("lookup.table-size", rounds.table_size);
        proof_transcript_absorb("lookup.table-low",
                                 std::to_string(rounds.table_low));
        proof_transcript_absorb_g1("lookup.query-commitment",
                                    query.commitments[0]);
        proof_transcript_absorb_g1("lookup.multiplicity-commitment",
                                    multiplicity.commitments[0]);
        const Fr_t beta = random_vec(1)[0];
        proof_transcript_absorb_g1("lookup.inverse-query-commitment",
                                    inverse.commitments[0]);
        const Fr_t alpha = random_vec(1)[0];
        const std::vector<Fr_t> u = random_vec(
            ceilLog2(rounds.query_size));
        const std::size_t phase1_count =
            ceilLog2(rounds.query_size / rounds.table_size);
        const std::size_t phase2_count = ceilLog2(rounds.table_size);
        std::vector<Fr_t> v1(phase1_count), v2(phase2_count);
        const Fr_t zero{0, 0, 0, 0, 0, 0, 0, 0};
        const Fr_t one{1, 0, 0, 0, 0, 0, 0, 0};
        Fr_t claim = alpha + alpha * alpha;
        proof_transcript_absorb_fr("lookup.initial-claim", claim);
        proof_transcript_absorb_fr("lookup.multiplicity-claim",
                                    rounds.multiplicity_claim);
        for (std::size_t i = 0; i < rounds.rounds.size(); ++i) {
            Polynomial polynomial(std::vector<Fr_t>(
                rounds.rounds[i].begin(), rounds.rounds[i].end()));
            proof_transcript_absorb_poly(
                i < phase1_count ? "lookup.phase1.round" :
                                   "lookup.phase2.round", polynomial);
            if (claim != polynomial(zero) + polynomial(one))
                throw std::runtime_error("lookup sumcheck round mismatch");
            const Fr_t challenge = random_vec(1)[0];
            if (i < phase1_count)
                v1[phase1_count - i - 1] = challenge;
            else
                v2[phase2_count - (i - phase1_count) - 1] = challenge;
            claim = polynomial(challenge);
        }
        if (claim != rounds.final_claim)
            throw std::runtime_error("lookup final claim mismatch");
        proof_transcript_absorb_fr("lookup.terminal-A", rounds.terminal[0]);
        proof_transcript_absorb_fr("lookup.terminal-S", rounds.terminal[1]);
        proof_transcript_absorb_fr("lookup.terminal-B", rounds.terminal[2]);
        proof_transcript_absorb_fr("lookup.terminal-T", rounds.terminal[3]);
        proof_transcript_absorb_fr("lookup.terminal-m", rounds.terminal[4]);
        std::vector<Fr_t> full_point = v2;
        full_point.insert(full_point.end(), v1.begin(), v1.end());
        Fr_t alpha_final = alpha, alpha_square = alpha * alpha;
        for (std::size_t i = 0; i < full_point.size(); ++i) {
            const Fr_t equality = Polynomial::eq(u[i], full_point[i]);
            alpha_final = alpha_final * equality;
            if (i < phase2_count)
                alpha_square = alpha_square * equality;
        }
        const Fr_t N{rounds.table_size, 0, 0, 0, 0, 0, 0, 0};
        const Fr_t D{rounds.query_size, 0, 0, 0, 0, 0, 0, 0};
        if (!verify_lookup_terminal(
                claim, rounds.terminal[0], rounds.terminal[1],
                rounds.terminal[2], rounds.terminal[3], rounds.terminal[4],
                alpha_final, beta, N / D, alpha_square))
            throw std::runtime_error("lookup terminal mismatch");
        proof_transcript_absorb_fr("lookup.final-claim", rounds.final_claim);

        tLookupRange public_table(rounds.table_low, rounds.table_size);
        FrTensor inverse_table =
            tlookup_inverse_tensor(public_table.table, beta);
        if (rounds.terminal[0] != inverse_proof.claim ||
            rounds.terminal[1] != query_proof.claim ||
            rounds.terminal[2] != inverse_table(v2) ||
            rounds.terminal[3] != public_table.table(v2) ||
            rounds.terminal[4] != multiplicity_proof.claim)
            throw std::runtime_error("lookup terminal opening mismatch");
        absorb_opening("lookup.query-opening", query_proof);
        absorb_opening("lookup.inverse-query-opening", inverse_proof);
        absorb_opening("lookup.multiplicity-opening", multiplicity_proof);
        if (!check_opening(query_generators, query, query_proof,
                           full_point) ||
            !check_opening(query_generators, inverse, inverse_proof,
                           full_point) ||
            !check_opening(table_generators, multiplicity,
                           multiplicity_proof, v2))
            throw std::runtime_error("lookup opening rejected");
        const double seconds = std::chrono::duration<double>(
            std::chrono::steady_clock::now() - start).count();
        std::cout << "LOOKUP_FILE_ACCEPT verify_s=" << seconds
                  << " transcript_digest=" << transcript.digest_hex()
                  << '\n';
        proof_transcript_deactivate();
        return 0;
    } catch (const std::exception& error) {
        proof_transcript_deactivate();
        std::cout << "LOOKUP_FILE_REJECT " << error.what() << '\n';
        return 2;
    }
}
