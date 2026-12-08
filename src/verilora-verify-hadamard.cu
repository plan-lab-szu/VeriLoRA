#include "legacy-opening-cpu.hpp"
#include "unit-bls12-381.hpp"

#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using namespace verilora_legacy_cpu;
using namespace verilora_unit;

std::vector<UnitG1Affine> absorb_opening(LegacyTranscriptCpu& transcript,
                                         const std::string& label,
                                         const LegacyOpeningProofFile& proof) {
    transcript.absorb_fr(label + ".claim", proof.claim);
    transcript.absorb_uint(label + ".size",
                           static_cast<std::uint32_t>(proof.elements.size()));
    std::vector<UnitG1Affine> out;
    out.reserve(proof.elements.size());
    for (const LegacyG1Jacobian& point : proof.elements) {
        transcript.absorb_g1(label + ".element", point);
        out.push_back(legacy_g1_to_unit_checked(point));
    }
    return out;
}

void require_shape(const LegacyOpeningPublicFile& value, std::uint32_t size) {
    if (value.rows != 1 || value.cols != size) {
        throw std::runtime_error("hadamard commitment shape mismatch");
    }
}

}  // namespace

int main(int argc, char** argv) {
    if (argc != 2) {
        std::cerr << "usage: verilora-verify-hadamard DIRECTORY\n";
        return 2;
    }
    try {
        const std::string dir = argv[1];
        const LegacyHadamardProofFile rounds =
            read_legacy_hadamard_proof_file(dir + "/rounds.proof");
        const LegacyOpeningPublicFile output =
            read_legacy_opening_public_file(dir + "/output.public");
        const LegacyOpeningPublicFile left =
            read_legacy_opening_public_file(dir + "/left.public");
        const LegacyOpeningPublicFile right =
            read_legacy_opening_public_file(dir + "/right.public");
        const LegacyOpeningProofFile output_proof =
            read_legacy_opening_proof_file(dir + "/output.proof");
        const LegacyOpeningProofFile left_proof =
            read_legacy_opening_proof_file(dir + "/left.proof");
        const LegacyOpeningProofFile right_proof =
            read_legacy_opening_proof_file(dir + "/right.proof");
        require_shape(output, rounds.size);
        require_shape(left, rounds.size);
        require_shape(right, rounds.size);

        LegacyTranscriptCpu transcript;
        transcript.absorb("program", "verilora-hadamard-file-v1");
        transcript.absorb("commitment.generator-suite",
                          "sha256-tai-cofactor-v1");
        transcript.absorb_uint("commitment.generator-width", rounds.size);
        const std::vector<UnitG1Affine> generators = derive_safe_generators(
            kGeneratorSuiteSha256TaiCofactorV1, "hyrax-col", rounds.size);

        transcript.absorb("relation", "hadamard");
        transcript.absorb_uint("hadamard.size", rounds.size);
        transcript.absorb_g1("hadamard.output-commitment",
                             output.commitments[0]);
        transcript.absorb_g1("hadamard.left-commitment", left.commitments[0]);
        transcript.absorb_g1("hadamard.right-commitment", right.commitments[0]);

        const std::vector<LegacyFr> u_raw = transcript.random_vec(
            static_cast<std::uint32_t>(rounds.rounds.size()));
        std::vector<UnitFr> u(u_raw.size()), v(u_raw.size());
        for (std::size_t i = 0; i < u_raw.size(); ++i) {
            u[i] = legacy_fr_to_unit_checked(u_raw[i]);
        }

        UnitFr claim = legacy_fr_to_unit_checked(output_proof.claim);
        transcript.absorb_fr("hadamard.output-claim", output_proof.claim);
        const UnitFr zero = fr_zero();
        const UnitFr one = fr_one();
        for (std::size_t i = 0; i < rounds.rounds.size(); ++i) {
            const std::vector<LegacyFr> raw_coeffs(
                rounds.rounds[i].begin(), rounds.rounds[i].end());
            transcript.absorb_poly("sumcheck.hadamard.round", raw_coeffs);
            std::vector<UnitFr> q(3);
            for (std::size_t c = 0; c < 3; ++c) {
                q[c] = legacy_fr_to_unit_checked(raw_coeffs[c]);
            }
            const std::size_t index = rounds.rounds.size() - 1 - i;
            const UnitFr u_cur = u[index];
            const UnitFr weighted_sum = fr_add(
                fr_mul(fr_sub(one, u_cur), eval_poly_cpu(q, zero)),
                fr_mul(u_cur, eval_poly_cpu(q, one)));
            if (claim != weighted_sum) {
                throw std::runtime_error("hadamard round mismatch");
            }
            v[index] = legacy_fr_to_unit_checked(transcript.random_vec(1)[0]);
            claim = eval_poly_cpu(q, v[index]);
        }
        const UnitFr final_claim = legacy_fr_to_unit_checked(rounds.final_claim);
        if (claim != final_claim) {
            throw std::runtime_error("hadamard final claim mismatch");
        }
        transcript.absorb_fr("hadamard.final-claim", rounds.final_claim);
        transcript.absorb_fr("hadamard.left-claim", left_proof.claim);
        transcript.absorb_fr("hadamard.right-claim", right_proof.claim);

        const UnitFr left_claim = legacy_fr_to_unit_checked(left_proof.claim);
        const UnitFr right_claim = legacy_fr_to_unit_checked(right_proof.claim);
        if (claim != fr_mul(left_claim, right_claim)) {
            throw std::runtime_error("hadamard terminal mismatch");
        }

        const std::vector<UnitG1Affine> output_elems =
            absorb_opening(transcript, "hadamard.output-opening", output_proof);
        const std::vector<UnitG1Affine> left_elems =
            absorb_opening(transcript, "hadamard.left-opening", left_proof);
        const std::vector<UnitG1Affine> right_elems =
            absorb_opening(transcript, "hadamard.right-opening", right_proof);

        const std::vector<UnitG1Affine> output_com(
            1, legacy_g1_to_unit_checked(output.commitments[0]));
        const std::vector<UnitG1Affine> left_com(
            1, legacy_g1_to_unit_checked(left.commitments[0]));
        const std::vector<UnitG1Affine> right_com(
            1, legacy_g1_to_unit_checked(right.commitments[0]));
        const UnitFr output_claim = legacy_fr_to_unit_checked(output_proof.claim);

        const bool valid =
            verify_legacy_multilinear_opening_cpu(
                generators, output_com, u, output_claim, output_elems) &&
            verify_legacy_multilinear_opening_cpu(
                generators, left_com, v, left_claim, left_elems) &&
            verify_legacy_multilinear_opening_cpu(
                generators, right_com, v, right_claim, right_elems);
        const std::string digest = transcript.digest_hex();
        if (!valid) {
            std::cout << "HADAMARD_FILE_REJECT invalid opening\n";
            return 2;
        }
        std::cout << "HADAMARD_FILE_ACCEPT transcript_digest=" << digest << '\n';
        return 0;
    } catch (const std::exception& error) {
        std::cout << "HADAMARD_FILE_REJECT " << error.what() << '\n';
        return 2;
    }
}
