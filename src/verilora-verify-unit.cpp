#include "unit-bls12-381.hpp"
#include "unit-format.hpp"
#include "unit-verifier-core.hpp"

#include <chrono>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>

namespace {

using namespace verilora_unit;
using Clock = std::chrono::steady_clock;

void print_usage(std::ostream& os) {
    os << "usage: verilora-verify-unit <statement.vlustm> <proof.vluprf> [--no-batch-ipa]\n";
}

// Enforce frozen Section 8.4 single-line stdout verdict format even if input
// paths or options contain embedded newlines or control characters.
std::string sanitize_single_line(const std::string& raw) {
    std::string out;
    out.reserve(raw.size());
    for (unsigned char c : raw) {
        if (c < 0x20U || c == 0x7fU) {
            out.push_back(' ');
        } else {
            out.push_back(static_cast<char>(c));
        }
    }
    return out;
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

        // Measure wall-clock time strictly from before opening files through
        // full verification and state teardown immediately prior to emitting
        // the Section 8.4 verdict line.
        const auto t_wall0 = Clock::now();
        const bool batch_ipa = !has_no_batch;
        const UnitVerifyResult res =
            unit_verify_unit_proof_files_auto_suite(stmt_path, proof_path, batch_ipa);
        const double verify_s =
            std::chrono::duration<double>(Clock::now() - t_wall0).count();

        std::cout << std::fixed << std::setprecision(6)
                  << "UNIT_PROOF_ACCEPT"
                  << " verify_s=" << verify_s
                  << " records=" << res.record_count
                  << " transcript_digest=0x" << res.transcript_digest_hex
                  << '\n';
        return 0;
    } catch (const UnitProofError& err) {
        std::cout << "UNIT_PROOF_REJECT " << sanitize_single_line(err.what()) << '\n';
        return 2;
    } catch (const std::exception& err) {
        std::cout << "UNIT_PROOF_REJECT ERR_IO " << sanitize_single_line(err.what()) << '\n';
        return 2;
    }
}
