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
                                         const char* label,
                                         const LegacyOpeningProofFile& proof) {
    transcript.absorb_fr(std::string(label) + ".claim", proof.claim);
    transcript.absorb_uint(std::string(label) + ".proof-size",
                           static_cast<std::uint32_t>(proof.elements.size()));
    std::vector<UnitG1Affine> out;
    out.reserve(proof.elements.size());
    for (const LegacyG1Jacobian& point : proof.elements) {
        transcript.absorb_g1(std::string(label) + ".proof-element", point);
        out.push_back(legacy_g1_to_unit_checked(point));
    }
    return out;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc != 5) {
        std::cerr << "usage: verilora-verify-linear LEFT_PUBLIC LEFT_PROOF "
                     "RIGHT_PUBLIC RIGHT_PROOF\n";
        return 2;
    }
    try {
        const LegacyOpeningPublicFile left =
            read_legacy_opening_public_file(argv[1]);
        const LegacyOpeningProofFile left_proof =
            read_legacy_opening_proof_file(argv[2]);
        const LegacyOpeningPublicFile right =
            read_legacy_opening_public_file(argv[3]);
        const LegacyOpeningProofFile right_proof =
            read_legacy_opening_proof_file(argv[4]);
        if (left.rows != 1 || right.rows != 1 || left.cols != right.cols) {
            throw std::runtime_error("linear statement shape mismatch");
        }

        LegacyTranscriptCpu transcript;
        transcript.absorb("program", "verilora-linear-file-v1");
        transcript.absorb("commitment.generator-suite",
                          "sha256-tai-cofactor-v1");
        transcript.absorb_uint("commitment.generator-width", left.cols);
        const std::vector<UnitG1Affine> generators = derive_safe_generators(
            kGeneratorSuiteSha256TaiCofactorV1, "hyrax-col", left.cols);

        transcript.absorb("relation", "linear-equal");
        transcript.absorb_uint("linear.size", left.cols);
        transcript.absorb_g1("linear.left-commitment", left.commitments[0]);
        transcript.absorb_g1("linear.right-commitment", right.commitments[0]);

        const std::vector<LegacyFr> point_raw =
            transcript.random_vec(ceil_log2(left.cols));
        std::vector<UnitFr> point;
        point.reserve(point_raw.size());
        for (const LegacyFr& coord : point_raw) {
            point.push_back(legacy_fr_to_unit_checked(coord));
        }

        const std::vector<UnitG1Affine> left_elems =
            absorb_opening(transcript, "linear.left", left_proof);
        const std::vector<UnitG1Affine> right_elems =
            absorb_opening(transcript, "linear.right", right_proof);

        const std::vector<UnitG1Affine> left_com(
            1, legacy_g1_to_unit_checked(left.commitments[0]));
        const std::vector<UnitG1Affine> right_com(
            1, legacy_g1_to_unit_checked(right.commitments[0]));
        const UnitFr left_claim = legacy_fr_to_unit_checked(left_proof.claim);
        const UnitFr right_claim = legacy_fr_to_unit_checked(right_proof.claim);

        const bool valid =
            verify_legacy_multilinear_opening_cpu(
                generators, left_com, point, left_claim, left_elems) &&
            verify_legacy_multilinear_opening_cpu(
                generators, right_com, point, right_claim, right_elems) &&
            left_claim == right_claim;
        const std::string digest = transcript.digest_hex();
        if (!valid) {
            std::cout << "LINEAR_FILE_REJECT invalid equality proof\n";
            return 2;
        }
        std::cout << "LINEAR_FILE_ACCEPT transcript_digest=" << digest << '\n';
        return 0;
    } catch (const std::exception& error) {
        std::cout << "LINEAR_FILE_REJECT " << error.what() << '\n';
        return 2;
    }
}
