#include "unit-ext-commit.hpp"
#include "unit-format.hpp"
#include "unit-prf.hpp"
#include "unit-prover-registry.cuh"
#include "unit-s2-driver.cuh"

#include <array>
#include <cerrno>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using namespace verilora_unit;
using namespace verilora_gpu;
using Clock = std::chrono::steady_clock;

void print_usage(std::ostream& os) {
    os << "usage: verilora-commit-base --out <path.vlubase>"
       << " [--blinding-key-file <path> | --unblinded]"
       << " [--num-layers <L=24>] [--hidden-dim <D=2048>] [--ffn-dim <FF=5504>]"
       << " [--num-heads <H=16>] [--head-dim <HD=128>] [--vocab-size <V=32000>]"
       << " [--weight-dir <dir> --model-digest <64hex> --model-revision <str>]"
       << " [--v13] [--timing-json <path>]\n";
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

bool parse_hex32_strict(const std::string& s, std::array<std::uint8_t, 32>& out) {
    if (s.size() != 64U) return false;
    auto hex_nibble = [](char c) -> int {
        if (c >= '0' && c <= '9') return c - '0';
        if (c >= 'a' && c <= 'f') return 10 + (c - 'a');
        if (c >= 'A' && c <= 'F') return 10 + (c - 'A');
        return -1;
    };
    for (std::size_t i = 0; i < 32U; ++i) {
        const int hi = hex_nibble(s[2U * i]);
        const int lo = hex_nibble(s[2U * i + 1U]);
        if (hi < 0 || lo < 0) return false;
        out[i] = static_cast<std::uint8_t>((hi << 4) | lo);
    }
    return true;
}

void write_base_timing_json(const std::string& path,
                            const UnitS2Config& cfg,
                            bool blinded,
                            std::size_t tensor_count,
                            std::size_t archive_bytes,
                            const std::array<std::uint8_t, 32>& archive_sha256,
                            double setup_s,
                            const UnitBaseCommitTiming& t) {
    std::ofstream ofs(path, std::ios::trunc);
    if (!ofs) {
        throw UnitProofError("ERR_IO", "failed writing base commit timing JSON: " + path);
    }
    ofs << std::fixed << std::setprecision(6);
    ofs << "{\n"
        << "  \"num_layers\": " << cfg.num_layers << ",\n"
        << "  \"hidden_dim\": " << cfg.hidden_dim << ",\n"
        << "  \"ffn_dim\": " << cfg.ffn_dim << ",\n"
        << "  \"num_heads\": " << cfg.num_heads << ",\n"
        << "  \"head_dim\": " << cfg.head_dim << ",\n"
        << "  \"vocab_size\": " << cfg.vocab_size << ",\n"
        << "  \"vocab_sharded2\": " << (cfg.vocab_sharded2() ? "true" : "false") << ",\n"
        << "  \"blinded\": " << (blinded ? "true" : "false") << ",\n"
        << "  \"tensor_count\": " << tensor_count << ",\n"
        << "  \"archive_bytes\": " << archive_bytes << ",\n"
        << "  \"archive_sha256\": \""
        << unit_bytes_to_hex(archive_sha256.data(), archive_sha256.size()) << "\",\n"
        << "  \"setup_s\": " << setup_s << ",\n"
        << "  \"embed_s\": " << t.embed_s << ",\n"
        << "  \"head_s\": " << t.head_s << ",\n"
        << "  \"layers_s\": " << t.layers_s << ",\n"
        << "  \"total_s\": " << t.total_s << ",\n"
        << "  \"layer_s\": [";
    for (std::size_t i = 0; i < t.layer_s.size(); ++i) {
        if (i > 0U) ofs << ", ";
        ofs << t.layer_s[i];
    }
    ofs << "]\n}\n";
    ofs.flush();
    ofs.close();
    if (!ofs) {
        throw UnitProofError("ERR_IO", "failed closing base commit timing JSON: " + path);
    }
}

}  // namespace

int main(int argc, char** argv) {
    try {
        UnitS2Config cfg{};
        cfg.num_layers = 24U;
        cfg.layer_start = 0U;
        cfg.batch_size = 1U;
        cfg.seq_len = 64U;
        cfg.hidden_dim = 2048U;
        cfg.ffn_dim = 5504U;
        cfg.num_heads = 16U;
        cfg.head_dim = 128U;
        cfg.lora_rank = 8U;
        cfg.vocab_size = 32000U;

        std::string out_path;
        std::string weight_dir;
        std::array<std::uint8_t, 32> model_digest{};
        std::string model_revision = "synthetic-s3";
        std::string blinding_key;
        std::string timing_json_path;
        bool has_key = false;
        bool unblinded = false;
        bool has_digest = false;
        bool has_rev = false;

        for (int i = 1; i < argc; ++i) {
            const std::string arg = argv[i];
            auto require_val = [&](const std::string& flag) -> std::string {
                if (i + 1 >= argc) {
                    throw UnitProofError("ERR_IO", "missing value for " + flag);
                }
                return argv[++i];
            };
            auto parse_flag_u32 = [&](const std::string& flag) -> std::uint32_t {
                std::uint32_t v = 0U;
                if (!parse_u32_strict(require_val(flag), v)) {
                    throw UnitProofError("ERR_STATEMENT_SCHEMA", "invalid u32 for " + flag);
                }
                return v;
            };
            if (arg == "--out") {
                out_path = require_val(arg);
            } else if (arg == "--blinding-key-file") {
                blinding_key = unit_read_blinding_key_file(require_val(arg));
                has_key = true;
            } else if (arg == "--unblinded") {
                unblinded = true;
            } else if (arg == "--num-layers") {
                cfg.num_layers = parse_flag_u32(arg);
            } else if (arg == "--hidden-dim") {
                cfg.hidden_dim = parse_flag_u32(arg);
            } else if (arg == "--ffn-dim") {
                cfg.ffn_dim = parse_flag_u32(arg);
            } else if (arg == "--num-heads") {
                cfg.num_heads = parse_flag_u32(arg);
            } else if (arg == "--head-dim") {
                cfg.head_dim = parse_flag_u32(arg);
            } else if (arg == "--vocab-size") {
                cfg.vocab_size = parse_flag_u32(arg);
            } else if (arg == "--weight-dir") {
                weight_dir = require_val(arg);
                if (weight_dir.empty()) {
                    throw UnitProofError("ERR_IO", "--weight-dir cannot be empty");
                }
            } else if (arg == "--model-digest") {
                if (!parse_hex32_strict(require_val(arg), model_digest)) {
                    throw UnitProofError("ERR_STATEMENT_SCHEMA", "invalid 64-hex --model-digest");
                }
                has_digest = true;
            } else if (arg == "--model-revision") {
                model_revision = require_val(arg);
                has_rev = true;
            } else if (arg == "--v13") {
                cfg.is_v13 = true;
            } else if (arg == "--timing-json") {
                timing_json_path = require_val(arg);
            } else if (arg == "--help" || arg == "-h") {
                print_usage(std::cout);
                return 0;
            } else {
                throw UnitProofError("ERR_IO", "unknown argument: " + arg);
            }
        }

        if (out_path.empty()) {
            print_usage(std::cerr);
            throw UnitProofError("ERR_IO", "--out is required");
        }
        if (has_key && unblinded) {
            throw UnitProofError("ERR_UNSUPPORTED_FLAGS",
                                 "cannot specify both --blinding-key-file and --unblinded");
        }
        if (!has_key && !unblinded) {
            throw UnitProofError("ERR_UNSUPPORTED_FLAGS",
                                 "must specify --blinding-key-file (or explicit --unblinded)");
        }
        if (weight_dir.empty() && has_digest) {
            throw UnitProofError("ERR_STATEMENT_SCHEMA",
                                 "--model-digest cannot be set without --weight-dir");
        }
        if (!weight_dir.empty()) {
            if (!has_digest) {
                throw UnitProofError("ERR_STATEMENT_SCHEMA",
                                     "--weight-dir requires non-zero --model-digest");
            }
            bool all_zero = true;
            for (std::uint8_t b : model_digest) {
                if (b != 0U) {
                    all_zero = false;
                    break;
                }
            }
            if (all_zero) {
                throw UnitProofError("ERR_STATEMENT_SCHEMA",
                                     "--weight-dir requires non-zero --model-digest");
            }
            if (!has_rev) model_revision = cfg.is_v13 ? "real-weights-s4" : "real-weights-s3";
        } else if (!has_rev && cfg.is_v13) {
            model_revision = "synthetic-s4";
        }
        if (model_revision.size() > kUnitMaxModelRevisionLen) {
            throw UnitProofError("ERR_BOUNDS", "--model-revision exceeds 128 bytes");
        }

        if (cfg.vocab_size > kUnitVocabShard0Rows &&
            static_cast<std::uint64_t>(unit_next_pow2_u32(cfg.vocab_size)) *
                    static_cast<std::uint64_t>(cfg.hidden_dim) >
                kUnitMaxPhysElems) {
            cfg.is_v13 = true;
        }
        cfg.numeric_spec_version = kUnitS2NumericSpecVersion;
        cfg.fixed_point_q = kUnitS1FixedPointQ;
        cfg.prob_scale_p = kUnitS2ProbScaleP;
        cfg.rms_eps_den_raw = UnitS2Config::default_rms_eps_den_raw(cfg.hidden_dim);
        cfg.attn_scale_q = UnitS2Config::expected_attn_scale_q(cfg.head_dim);
        cfg.rope_theta_num = kUnitS2RopeThetaNum;
        cfg.validate_bounds();

        const auto t_setup0 = Clock::now();
        UnitProverContext ctx(kUnitMaxPhysCols);
        const double setup_s =
            std::chrono::duration<double>(Clock::now() - t_setup0).count();

        UnitBaseCommitTiming timing{};
        const UnitBaseCommitArchive archive = unit_commit_base_archive_gpu(
            ctx, cfg, weight_dir, model_digest, model_revision, blinding_key, &timing);
        const std::vector<std::uint8_t> bytes = archive.serialize();
        const std::array<std::uint8_t, 32> sha =
            unit_sha256_bytes(bytes.data(), bytes.size());
        unit_write_file_bytes(out_path, bytes.data(), bytes.size());

        if (!timing_json_path.empty()) {
            write_base_timing_json(timing_json_path, cfg, has_key, archive.tensors.size(),
                                   bytes.size(), sha, setup_s, timing);
        }

        std::cout << std::fixed << std::setprecision(6)
                  << "BASE_COMMIT_ACCEPT"
                  << " layers=" << cfg.num_layers
                  << " tensors=" << archive.tensors.size()
                  << " blinded=" << (has_key ? 1 : 0)
                  << " archive_bytes=" << bytes.size()
                  << " setup_s=" << setup_s
                  << " embed_s=" << timing.embed_s
                  << " head_s=" << timing.head_s
                  << " layers_s=" << timing.layers_s
                  << " total_s=" << timing.total_s
                  << " sha256=0x" << unit_bytes_to_hex(sha.data(), sha.size())
                  << '\n';
        return 0;
    } catch (const UnitProofError& err) {
        std::cerr << "BASE_COMMIT_REJECT " << err.what() << '\n';
        return 2;
    } catch (const std::exception& err) {
        std::cerr << "BASE_COMMIT_ERROR " << err.what() << '\n';
        return 1;
    }
}
