#include "unit-bls12-381.hpp"
#include "unit-format.hpp"
#include "unit-verifier-core.hpp"

#include <chrono>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

int main(int argc, char** argv) {
    try {
        using namespace verilora_unit;
        if (argc < 3 || argc > 4) {
            std::cerr << "usage: test-unit-prove-cpu-check <stmt.vlustm> <proof.vluprf> [--no-batch-ipa]\n";
            return 2;
        }
        bool batch_ipa = true;
        if (argc == 4) {
            if (std::string(argv[3]) != "--no-batch-ipa") {
                std::cerr << "UNIT_PROOF_REJECT ERR_IO unknown option: " << argv[3] << '\n';
                return 2;
            }
            batch_ipa = false;
        }
        const auto t0 = std::chrono::steady_clock::now();
        const std::vector<UnitG1Affine> G_col = derive_safe_generators(
            kGeneratorSuiteSha256TaiCofactorV1, "hyrax-col", kUnitMaxPhysCols);
        const UnitG1Affine U_ipa = derive_safe_generator(
            kGeneratorSuiteSha256TaiCofactorV1, "hyrax-ipa-u", 0ULL);
        const UnitVerifyResult res = unit_verify_unit_proof_files(
            argv[1], argv[2], G_col, U_ipa, batch_ipa);
        const double total_s =
            std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        std::cout << std::fixed << std::setprecision(6)
                  << "UNIT_PROOF_ACCEPT verify_s=" << total_s
                  << " core_s=" << res.verify_s
                  << " records=" << res.record_count
                  << " ipa_openings=" << res.ipa_opening_count
                  << " batch_ipa=" << (batch_ipa ? 1 : 0)
                  << " transcript_digest=0x" << res.transcript_digest_hex << '\n';
        return 0;
    } catch (const verilora_unit::UnitProofError& err) {
        std::cout << "UNIT_PROOF_REJECT " << err.what() << '\n';
        return 2;
    } catch (const std::exception& err) {
        std::cout << "UNIT_PROOF_REJECT ERR_IO " << err.what() << '\n';
        return 2;
    }
}
