#include "legacy-opening-cpu.hpp"
#include "unit-bls12-381.hpp"

#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <vector>

int main(int argc, char** argv) {
    if (argc != 3) {
        std::cerr << "usage: verilora-verify-opening PUBLIC PROOF\n";
        return 2;
    }
    try {
        using namespace verilora_legacy_cpu;
        using namespace verilora_unit;

        const LegacyOpeningPublicFile statement =
            read_legacy_opening_public_file(argv[1]);
        const LegacyOpeningProofFile proof =
            read_legacy_opening_proof_file(argv[2]);

        LegacyTranscriptCpu transcript;
        transcript.absorb("program", "verilora-opening-file-v1");
        transcript.absorb("commitment.generator-suite",
                          "sha256-tai-cofactor-v1");
        transcript.absorb_uint("commitment.generator-width", statement.cols);
        const std::vector<UnitG1Affine> generators = derive_safe_generators(
            kGeneratorSuiteSha256TaiCofactorV1, "hyrax-col", statement.cols);

        transcript.absorb_uint("opening.rows", statement.rows);
        transcript.absorb_uint("opening.cols", statement.cols);
        std::vector<UnitG1Affine> commitments;
        commitments.reserve(statement.commitments.size());
        for (const LegacyG1Jacobian& row : statement.commitments) {
            transcript.absorb_g1("opening.commitment", row);
            commitments.push_back(legacy_g1_to_unit_checked(row));
        }

        const std::vector<LegacyFr> ur =
            transcript.random_vec(ceil_log2(statement.rows));
        const std::vector<LegacyFr> uc =
            transcript.random_vec(ceil_log2(statement.cols));
        std::vector<UnitFr> point;
        point.reserve(uc.size() + ur.size());
        for (const LegacyFr& c : uc) point.push_back(legacy_fr_to_unit_checked(c));
        for (const LegacyFr& r : ur) point.push_back(legacy_fr_to_unit_checked(r));

        transcript.absorb_fr("opening.claim", proof.claim);
        transcript.absorb_uint("opening.proof-size",
                               static_cast<std::uint32_t>(proof.elements.size()));
        std::vector<UnitG1Affine> proof_points;
        proof_points.reserve(proof.elements.size());
        for (const LegacyG1Jacobian& element : proof.elements) {
            transcript.absorb_g1("opening.proof-element", element);
            proof_points.push_back(legacy_g1_to_unit_checked(element));
        }

        const UnitFr claim = legacy_fr_to_unit_checked(proof.claim);
        const bool valid = verify_legacy_multilinear_opening_cpu(
            generators, commitments, point, claim, proof_points);
        const std::string digest = transcript.digest_hex();
        if (!valid) {
            std::cout << "OPENING_FILE_REJECT invalid opening\n";
            return 2;
        }
        std::cout << "OPENING_FILE_ACCEPT transcript_digest=" << digest << '\n';
        return 0;
    } catch (const std::exception& error) {
        std::cout << "OPENING_FILE_REJECT " << error.what() << '\n';
        return 2;
    }
}
