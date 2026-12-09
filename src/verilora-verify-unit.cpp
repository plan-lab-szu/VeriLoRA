#include "unit-bls12-381.hpp"
#include "unit-format.hpp"
#include "unit-verifier-core.hpp"

#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>

namespace {

using namespace verilora_unit;

void print_usage(std::ostream& os) {
    os << "usage: verilora-verify-unit <statement.vlustm> <proof.vluprf> [--no-batch-ipa]\n";
}

}  // namespace

int main(int argc, char** argv) {
    try {
        std::string stmt_path;
        std::string proof_path;
        bool has_stmt = false;
        bool has_proof = false;
        bool has_no_batch = false;

        for (int i = 1; i < argc; ++i) {
            const std::string arg = argv[i];
            if (arg == "--no-batch-ipa") {
                if (has_no_batch) {
                    print_usage(std::cerr);
                    throw UnitProofError("ERR_IO", "duplicate --no-batch-ipa flag");
                }
                has_no_batch = true;
            } else if (!arg.empty() && arg[0] == '-') {
                print_usage(std::cerr);
                throw UnitProofError("ERR_IO", "unknown option: " + arg);
            } else if (!has_stmt) {
                if (arg.empty()) {
                    print_usage(std::cerr);
                    throw UnitProofError("ERR_IO", "empty statement path");
                }
                stmt_path = arg;
                has_stmt = true;
            } else if (!has_proof) {
                if (arg.empty()) {
                    print_usage(std::cerr);
                    throw UnitProofError("ERR_IO", "empty proof path");
                }
                proof_path = arg;
                has_proof = true;
            } else {
                print_usage(std::cerr);
                throw UnitProofError("ERR_IO", "unexpected extra positional argument: " + arg);
            }
        }

        if (!has_stmt || !has_proof) {
            print_usage(std::cerr);
            throw UnitProofError("ERR_IO", "expected <statement.vlustm> and <proof.vluprf>");
        }

        const bool batch_ipa = !has_no_batch;
        const UnitVerifyResult res =
            unit_verify_unit_proof_files_auto_suite(stmt_path, proof_path, batch_ipa);

        std::cout << std::fixed << std::setprecision(6)
                  << "UNIT_PROOF_ACCEPT"
                  << " verify_s=" << res.verify_s
                  << " records=" << res.record_count
                  << " transcript_digest=0x" << res.transcript_digest_hex
                  << '\n';
        return 0;
    } catch (const UnitProofError& err) {
        std::cout << "UNIT_PROOF_REJECT " << err.what() << '\n';
        return 2;
    } catch (const std::exception& err) {
        std::cout << "UNIT_PROOF_REJECT ERR_IO " << err.what() << '\n';
        return 2;
    }
}
