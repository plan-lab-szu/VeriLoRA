#include "unit-format.hpp"
#include "unit-layer-driver.cuh"
#include "unit-prover-registry.cuh"
#include "unit-relation-prover.cuh"

#include <array>
#include <cerrno>
#include <chrono>
#include <climits>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <sys/stat.h>
#include <unistd.h>
#include <vector>

namespace {

using namespace verilora_unit;
using namespace verilora_gpu;
using Clock = std::chrono::steady_clock;

void print_usage(std::ostream& os) {
    os << "usage: verilora-prove-unit <batch_size: 1|2> <seq_len: 64>"
       << " --statement <path.vlustm> --proof <path.vluprf>"
       << " [--layer <u16=0>]"
       << " [--weight-dir <dir> --model-digest <64hex> --model-revision <str>]\n";
}

bool parse_u32_strict(const std::string& s, std::uint32_t& out) {
    if (s.empty()) return false;
    for (unsigned char c : s) {
        if (c < '0' || c > '9') return false;
    }
    errno = 0;
    char* end = nullptr;
    const unsigned long long v = std::strtoull(s.c_str(), &end, 10);
    if (errno == ERANGE || !end || *end != '\0' || v > 0xFFFFFFFFULL) return false;
    out = static_cast<std::uint32_t>(v);
    return true;
}

std::string canonicalize_output_path(const std::string& path, int depth = 0) {
    if (path.empty() || depth > 16) return path;
    char resolved[PATH_MAX];
    if (::realpath(path.c_str(), resolved) != nullptr) {
        return std::string(resolved);
    }

    // Handle dangling symlinks (lstat succeeds on link, realpath fails on target).
    struct stat lst{};
    if (::lstat(path.c_str(), &lst) == 0 && S_ISLNK(lst.st_mode)) {
        char link_buf[PATH_MAX];
        const ssize_t n = ::readlink(path.c_str(), link_buf, sizeof(link_buf) - 1U);
        if (n > 0) {
            link_buf[n] = '\0';
            std::string target(link_buf);
            if (!target.empty() && target[0] != '/') {
                const std::size_t slash = path.find_last_of('/');
                const std::string parent =
                    (slash == std::string::npos) ? "." : (slash == 0U ? "/" : path.substr(0U, slash));
                target = parent + "/" + target;
            }
            return canonicalize_output_path(target, depth + 1);
        }
    }

    // Strip redundant trailing slashes (unless root "/").
    std::string trimmed = path;
    while (trimmed.size() > 1U && trimmed.back() == '/') {
        trimmed.pop_back();
    }
    const std::size_t slash = trimmed.find_last_of('/');
    const std::string parent =
        (slash == std::string::npos) ? "." : (slash == 0U ? "/" : trimmed.substr(0U, slash));
    const std::string base =
        (slash == std::string::npos) ? trimmed : trimmed.substr(slash + 1U);

    if (::realpath(parent.c_str(), resolved) != nullptr) {
        std::string canon_parent(resolved);
        if (base.empty() || base == ".") return canon_parent;
        if (canon_parent == "/") return "/" + base;
        return canon_parent + "/" + base;
    }
    return trimmed;
}

bool paths_refer_to_same_target(const std::string& a, const std::string& b) {
    if (a == b) return true;
    struct stat sa{};
    struct stat sb{};
    if (::stat(a.c_str(), &sa) == 0 && ::stat(b.c_str(), &sb) == 0) {
        if (sa.st_dev == sb.st_dev && sa.st_ino == sb.st_ino) {
            return true;
        }
    }
    return canonicalize_output_path(a) == canonicalize_output_path(b);
}

bool parse_hex32_strict(const std::string& hex_in, std::array<std::uint8_t, 32>& out) {
    std::string hex = hex_in;
    if (hex.size() == 66U && hex[0] == '0' && (hex[1] == 'x' || hex[1] == 'X')) {
        hex = hex.substr(2U);
    }
    if (hex.size() != 64U) return false;
    auto nib = [](char c) -> int {
        if (c >= '0' && c <= '9') return c - '0';
        if (c >= 'a' && c <= 'f') return 10 + (c - 'a');
        if (c >= 'A' && c <= 'F') return 10 + (c - 'A');
        return -1;
    };
    for (std::size_t i = 0; i < 32U; ++i) {
        const int hi = nib(hex[2U * i]);
        const int lo = nib(hex[2U * i + 1U]);
        if (hi < 0 || lo < 0) return false;
        out[i] = static_cast<std::uint8_t>((hi << 4) | lo);
    }
    return true;
}

void write_proof_file_streaming(const std::string& path,
                                const UnitProofHeader& hdr,
                                const std::vector<std::uint8_t>& record_stream,
                                const UnitProofFooter& ftr) {
    UnitByteWriter hw;
    hdr.serialize(hw);
    UnitByteWriter fw;
    ftr.serialize(fw);

    std::ofstream ofs(path, std::ios::binary | std::ios::trunc);
    if (!ofs) {
        throw UnitProofError("ERR_IO", "failed to open proof output file for write: " + path);
    }
    ofs.write(reinterpret_cast<const char*>(hw.buf.data()),
              static_cast<std::streamsize>(hw.buf.size()));
    if (!record_stream.empty()) {
        ofs.write(reinterpret_cast<const char*>(record_stream.data()),
                  static_cast<std::streamsize>(record_stream.size()));
    }
    ofs.write(reinterpret_cast<const char*>(fw.buf.data()),
              static_cast<std::streamsize>(fw.buf.size()));
    ofs.flush();
    ofs.close();
    if (!ofs) {
        throw UnitProofError("ERR_IO", "failed writing proof output file: " + path);
    }
}

}  // namespace

int main(int argc, char** argv) {
    try {
        if (argc < 7) {
            print_usage(std::cerr);
            std::cerr << "UNIT_PROVE_REJECT ERR_IO insufficient arguments\n";
            return 2;
        }
        std::uint32_t batch_size = 0U;
        std::uint32_t seq_len = 0U;
        if (!parse_u32_strict(argv[1], batch_size) ||
            !parse_u32_strict(argv[2], seq_len)) {
            print_usage(std::cerr);
            std::cerr << "UNIT_PROVE_REJECT ERR_UNSUPPORTED_SCOPE invalid batch_size or seq_len\n";
            return 2;
        }
        if ((batch_size != 1U && batch_size != 2U) || seq_len != kUnitS1SeqLen) {
            std::cerr << "UNIT_PROVE_REJECT ERR_UNSUPPORTED_SCOPE "
                      << "VLUNIT v1.0 supports batch_size in {1,2} and seq_len=64\n";
            return 2;
        }

        std::string stmt_path;
        std::string proof_path;
        UnitLayerRunConfig cfg{};
        cfg.batch_size = batch_size;
        cfg.layer_start = 0U;
        cfg.model_revision = "synthetic-s1";
        bool has_stmt = false;
        bool has_proof = false;
        bool has_layer = false;
        bool has_weight_dir = false;
        bool has_digest = false;
        bool has_revision = false;

        for (int i = 3; i < argc; ++i) {
            const std::string arg = argv[i];
            auto require_val = [&](const std::string& flag) -> std::string {
                if (i + 1 >= argc) {
                    throw UnitProofError("ERR_IO", "missing value for " + flag);
                }
                return argv[++i];
            };
            if (arg == "--statement") {
                if (has_stmt) throw UnitProofError("ERR_IO", "duplicate --statement flag");
                stmt_path = require_val(arg);
                has_stmt = true;
            } else if (arg == "--proof") {
                if (has_proof) throw UnitProofError("ERR_IO", "duplicate --proof flag");
                proof_path = require_val(arg);
                has_proof = true;
            } else if (arg == "--layer") {
                if (has_layer) throw UnitProofError("ERR_IO", "duplicate --layer flag");
                std::uint32_t layer_val = 0U;
                if (!parse_u32_strict(require_val(arg), layer_val) || layer_val > 65535U) {
                    throw UnitProofError("ERR_STATEMENT_SCHEMA", "invalid --layer value (must fit u16)");
                }
                cfg.layer_start = layer_val;
                has_layer = true;
            } else if (arg == "--weight-dir") {
                if (has_weight_dir) throw UnitProofError("ERR_IO", "duplicate --weight-dir flag");
                cfg.weight_dir = require_val(arg);
                if (cfg.weight_dir.empty()) {
                    throw UnitProofError("ERR_IO", "--weight-dir cannot be empty");
                }
                has_weight_dir = true;
            } else if (arg == "--model-digest") {
                if (has_digest) throw UnitProofError("ERR_IO", "duplicate --model-digest flag");
                if (!parse_hex32_strict(require_val(arg), cfg.model_digest)) {
                    throw UnitProofError("ERR_STATEMENT_SCHEMA", "invalid 64-hex --model-digest");
                }
                has_digest = true;
            } else if (arg == "--model-revision") {
                if (has_revision) throw UnitProofError("ERR_IO", "duplicate --model-revision flag");
                cfg.model_revision = require_val(arg);
                has_revision = true;
            } else {
                throw UnitProofError("ERR_IO", "unknown argument: " + arg);
            }
        }

        if (!has_stmt || !has_proof || stmt_path.empty() || proof_path.empty()) {
            print_usage(std::cerr);
            throw UnitProofError("ERR_IO", "--statement and --proof are required");
        }
        if (paths_refer_to_same_target(stmt_path, proof_path)) {
            throw UnitProofError("ERR_IO", "--statement and --proof must resolve to distinct files");
        }
        if (cfg.weight_dir.empty() && has_digest) {
            throw UnitProofError("ERR_STATEMENT_SCHEMA",
                                 "--model-digest cannot be set without --weight-dir");
        }
        if (!cfg.weight_dir.empty() && !has_digest) {
            throw UnitProofError("ERR_STATEMENT_SCHEMA",
                                 "--weight-dir requires non-zero --model-digest");
        }
        if (!cfg.weight_dir.empty()) {
            bool all_zero = true;
            for (std::uint8_t b : cfg.model_digest) {
                if (b != 0U) {
                    all_zero = false;
                    break;
                }
            }
            if (all_zero) {
                throw UnitProofError("ERR_STATEMENT_SCHEMA",
                                     "--weight-dir requires non-zero --model-digest");
            }
            if (!has_revision) {
                cfg.model_revision = "real-weights-s1";
            }
        }
        if (cfg.model_revision.size() > kUnitMaxModelRevisionLen) {
            throw UnitProofError("ERR_BOUNDS", "--model-revision exceeds 128 bytes");
        }

        const auto t_total0 = Clock::now();
        const auto t_setup0 = Clock::now();
        UnitProverContext ctx(kUnitMaxPhysCols);
        const double setup_s =
            std::chrono::duration<double>(Clock::now() - t_setup0).count();

        UnitProverRelationSink sink;
        const UnitLayerRunResult res = unit_run_single_layer_schedule(ctx, cfg, sink);

        const std::uint32_t expected_records = (cfg.batch_size == 1U) ? 4591U : 8655U;
        const std::uint32_t expected_tensors = (cfg.batch_size == 1U) ? 2963U : 5555U;
        const std::uint32_t expected_relations = (cfg.batch_size == 1U) ? 1645U : 3117U;
        if (res.processed_records != expected_records ||
            res.committed_tensors != expected_tensors ||
            sink.proved_relations != expected_relations) {
            throw UnitProofError("ERR_UNEXPECTED_RECORD",
                                 "single-layer prover schedule counts mismatch");
        }

        const auto t_io0 = Clock::now();
        UnitProofHeader hdr{};
        hdr.flags = kUnitFlagsV1;
        hdr.statement_sha256 = res.statement_sha256;
        hdr.record_count = res.processed_records;
        hdr.body_byte_length = static_cast<std::uint64_t>(res.record_stream.size());

        UnitProofFooter ftr{};
        ftr.transcript_digest = res.final_transcript_digest;

        unit_write_file_bytes(stmt_path, res.statement_bytes.data(), res.statement_bytes.size());
        if (paths_refer_to_same_target(stmt_path, proof_path)) {
            throw UnitProofError("ERR_IO", "--statement and --proof resolved to the same file after write");
        }
        write_proof_file_streaming(proof_path, hdr, res.record_stream, ftr);
        const double io_s =
            std::chrono::duration<double>(Clock::now() - t_io0).count();
        const double total_s =
            std::chrono::duration<double>(Clock::now() - t_total0).count();

        const std::uint64_t proof_bytes = 56ULL + hdr.body_byte_length + 40ULL;
        std::cout << std::fixed << std::setprecision(6)
                  << "UNIT_PROVE_ACCEPT"
                  << " batch_size=" << cfg.batch_size
                  << " seq_len=" << kUnitS1SeqLen
                  << " layer_start=" << cfg.layer_start
                  << " records=" << res.processed_records
                  << " proved_relations=" << sink.proved_relations
                  << " committed_tensors=" << res.committed_tensors
                  << " stmt_bytes=" << res.statement_bytes.size()
                  << " proof_bytes=" << proof_bytes
                  << " setup_s=" << setup_s
                  << " witness_s=" << res.witness_s
                  << " boundary_commit_s=" << res.boundary_commit_s
                  << " replay_s=" << res.replay_s
                  << " io_s=" << io_s
                  << " total_s=" << total_s
                  << " statement_sha256=0x"
                  << unit_bytes_to_hex(res.statement_sha256.data(), res.statement_sha256.size())
                  << " transcript_digest=0x"
                  << unit_bytes_to_hex(res.final_transcript_digest.data(),
                                       res.final_transcript_digest.size())
                  << '\n';
        return 0;
    } catch (const UnitProofError& err) {
        std::cerr << "UNIT_PROVE_REJECT " << err.what() << '\n';
        return 2;
    } catch (const std::exception& err) {
        std::cerr << "UNIT_PROVE_REJECT ERR_IO " << err.what() << '\n';
        return 2;
    }
}
