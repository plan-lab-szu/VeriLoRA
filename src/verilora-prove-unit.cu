#include "unit-format.hpp"
#include "unit-layer-driver.cuh"
#include "unit-prf.hpp"
#include "unit-prover-registry.cuh"
#include "unit-relation-prover.cuh"
#include "unit-s2-driver.cuh"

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
#include <utility>
#include <vector>

namespace {

using namespace verilora_unit;
using namespace verilora_gpu;
using Clock = std::chrono::steady_clock;

void print_usage(std::ostream& os) {
    os << "usage (v1.0): verilora-prove-unit <batch_size: 1|2> <seq_len: 64>"
       << " --statement <path.vlustm> --proof <path.vluprf>"
       << " [--layer <u16=0>]"
       << " [--weight-dir <dir> --model-digest <64hex> --model-revision <str>]\n"
       << "usage (v1.1): verilora-prove-unit --v11"
       << " --statement <path.vlustm> --proof <path.vluprf>"
       << " [--num-layers <L>] [--layer-start <0>] [--batch-size <B>] [--seq-len <S>]"
       << " [--hidden-dim <D>] [--ffn-dim <FF>] [--num-heads <H>] [--head-dim <HD>]"
       << " [--lora-rank <R>] [--vocab-size <V>]"
       << " [--tokens <csv> | --tokens-file <path>]"
       << " [--targets <csv> | --targets-file <path>]"
       << " [--weight-dir <dir> --model-digest <64hex> --model-revision <str>]"
       << " [--timing-json <path>] [--dump-oracle-dir <dir>]\n"
       << "usage (v1.2): verilora-prove-unit --v12 --blinding-key-file <path>"
       << " --statement <path.vlustm> --proof <path.vluprf>"
       << " [--step-id <u64=1>] [--unit-id <u32=0>] [--lora-state-dir <dir>] [--state-shift <e>]"
       << " [--base-commit <path.vlubase>] [--dataset-commit <path.vludata>]"
       << " [--dataset-key-file <path>] [--sample-indices <csv>] [--kappa <u64=1>]"
       << " [--sigma-id <64hex>] [--seal-chain-root <64hex>] [--oracle-only]"
       << " [plus all --v11 shape/weight/token/timing flags]\n"
       << "usage (v1.3): verilora-prove-unit --v13 --blinding-key-file <path>"
       << " --statement <path.vlustm> --proof <path.vluprf>"
       << " [full zero-knowledge Libra-masked sumchecks, hidden claims, private tokens/loss, 2-shard 7B vocab]\n";
}

bool parse_u64_strict(const std::string& s, std::uint64_t& out) {
    if (s.empty()) return false;
    for (unsigned char c : s) {
        if (c < '0' || c > '9') return false;
    }
    errno = 0;
    char* end = nullptr;
    const unsigned long long v = std::strtoull(s.c_str(), &end, 10);
    if (errno == ERANGE || !end || *end != '\0') return false;
    out = static_cast<std::uint64_t>(v);
    return true;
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

    // Component-by-component POSIX resolution from left to right:
    // resolves every existing symlink BEFORE any following `..` is applied,
    // and resolves dangling symlinks recursively, while lexically normalizing
    // `.`, `..`, and duplicate `/` in any non-existent trailing suffix.
    std::string cur;
    if (path[0] == '/') {
        cur = "/";
    } else {
        char cwd_buf[PATH_MAX];
        if (::getcwd(cwd_buf, sizeof(cwd_buf)) != nullptr) {
            if (::realpath(cwd_buf, resolved) != nullptr) {
                cur = std::string(resolved);
            } else {
                cur = std::string(cwd_buf);
            }
        } else {
            cur = "/";
        }
    }

    std::size_t i = 0U;
    const std::size_t n = path.size();
    while (i < n) {
        while (i < n && path[i] == '/') ++i;
        std::size_t j = i;
        while (j < n && path[j] != '/') ++j;
        if (j == i) break;
        const std::string comp = path.substr(i, j - i);
        i = j;

        if (comp == ".") {
            continue;
        }
        if (comp == "..") {
            if (cur != "/") {
                const std::size_t slash = cur.find_last_of('/');
                cur = (slash == std::string::npos || slash == 0U) ? "/" : cur.substr(0U, slash);
            }
            continue;
        }
        const std::string cand = (cur == "/") ? ("/" + comp) : (cur + "/" + comp);
        if (::realpath(cand.c_str(), resolved) != nullptr) {
            cur = std::string(resolved);
            continue;
        }
        struct stat lst{};
        if (::lstat(cand.c_str(), &lst) == 0 && S_ISLNK(lst.st_mode)) {
            char link_buf[PATH_MAX];
            const ssize_t ln = ::readlink(cand.c_str(), link_buf, sizeof(link_buf) - 1U);
            if (ln > 0) {
                link_buf[ln] = '\0';
                std::string target(link_buf);
                if (target.empty() || target[0] != '/') {
                    target = (cur == "/") ? ("/" + target) : (cur + "/" + target);
                }
                cur = canonicalize_output_path(target, depth + 1);
                continue;
            }
        }
        cur = cand;
    }
    return cur;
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

std::vector<std::uint32_t> parse_u32_list(const std::string& text) {
    std::vector<std::uint32_t> out;
    std::size_t i = 0;
    while (i < text.size()) {
        while (i < text.size() &&
               (text[i] == ',' || text[i] == ' ' || text[i] == '\t' ||
                text[i] == '\r' || text[i] == '\n')) {
            ++i;
        }
        if (i >= text.size()) break;
        std::size_t j = i;
        while (j < text.size() && text[j] != ',' && text[j] != ' ' &&
               text[j] != '\t' && text[j] != '\r' && text[j] != '\n') {
            ++j;
        }
        std::uint32_t v = 0U;
        if (!parse_u32_strict(text.substr(i, j - i), v)) {
            throw UnitProofError("ERR_STATEMENT_SCHEMA",
                                 "invalid unsigned integer in token/target list");
        }
        out.push_back(v);
        i = j;
    }
    return out;
}

std::vector<std::uint32_t> read_u32_list_file(const std::string& path) {
    std::ifstream ifs(path);
    if (!ifs) {
        throw UnitProofError("ERR_IO", "failed to open token/target file: " + path);
    }
    std::string content((std::istreambuf_iterator<char>(ifs)),
                        std::istreambuf_iterator<char>());
    return parse_u32_list(content);
}

int run_v11_cli(int argc, char** argv, bool is_v12, bool is_v13 = false) {
    UnitS2RunConfig rcfg{};
    rcfg.is_v12 = is_v12 || is_v13;
    rcfg.is_v13 = is_v13;
    rcfg.cfg.is_v13 = is_v13;
    const bool allow_v12_flags = is_v12 || is_v13;
    rcfg.cfg.num_layers = 2U;
    rcfg.cfg.layer_start = 0U;
    rcfg.cfg.batch_size = 1U;
    rcfg.cfg.seq_len = 64U;
    rcfg.cfg.hidden_dim = 2048U;
    rcfg.cfg.ffn_dim = 5504U;
    rcfg.cfg.num_heads = 16U;
    rcfg.cfg.head_dim = 128U;
    rcfg.cfg.lora_rank = 8U;
    rcfg.cfg.vocab_size = 32000U;
    rcfg.model_revision = is_v13 ? "synthetic-s4" : (is_v12 ? "synthetic-s3" : "synthetic-s2");

    bool has_stmt = false, has_proof = false, has_digest = false, has_rev = false;
    bool has_tokens = false, has_targets = false;
    bool has_ext_flag = false;
    std::string tokens_file_path;
    std::string targets_file_path;
    std::string blinding_key_path;
    std::string dataset_key_path;

    for (int i = 2; i < argc; ++i) {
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
        auto parse_flag_u64 = [&](const std::string& flag) -> std::uint64_t {
            std::uint64_t v = 0ULL;
            if (!parse_u64_strict(require_val(flag), v)) {
                throw UnitProofError("ERR_STATEMENT_SCHEMA", "invalid u64 for " + flag);
            }
            return v;
        };
        if (arg == "--statement") {
            rcfg.statement_path = require_val(arg);
            has_stmt = true;
        } else if (arg == "--proof") {
            rcfg.proof_path = require_val(arg);
            has_proof = true;
        } else if (arg == "--num-layers") {
            rcfg.cfg.num_layers = parse_flag_u32(arg);
        } else if (arg == "--layer-start") {
            rcfg.cfg.layer_start = parse_flag_u32(arg);
        } else if (arg == "--batch-size") {
            rcfg.cfg.batch_size = parse_flag_u32(arg);
        } else if (arg == "--seq-len") {
            rcfg.cfg.seq_len = parse_flag_u32(arg);
        } else if (arg == "--hidden-dim") {
            rcfg.cfg.hidden_dim = parse_flag_u32(arg);
        } else if (arg == "--ffn-dim") {
            rcfg.cfg.ffn_dim = parse_flag_u32(arg);
        } else if (arg == "--num-heads") {
            rcfg.cfg.num_heads = parse_flag_u32(arg);
        } else if (arg == "--head-dim") {
            rcfg.cfg.head_dim = parse_flag_u32(arg);
        } else if (arg == "--lora-rank") {
            rcfg.cfg.lora_rank = parse_flag_u32(arg);
        } else if (arg == "--vocab-size") {
            rcfg.cfg.vocab_size = parse_flag_u32(arg);
        } else if (arg == "--tokens") {
            if (has_tokens) throw UnitProofError("ERR_IO", "duplicate --tokens/--tokens-file");
            rcfg.token_ids = parse_u32_list(require_val(arg));
            has_tokens = true;
        } else if (arg == "--tokens-file") {
            if (has_tokens) throw UnitProofError("ERR_IO", "duplicate --tokens/--tokens-file");
            tokens_file_path = require_val(arg);
            rcfg.token_ids = read_u32_list_file(tokens_file_path);
            has_tokens = true;
        } else if (arg == "--targets") {
            if (has_targets) throw UnitProofError("ERR_IO", "duplicate --targets/--targets-file");
            rcfg.targets = parse_u32_list(require_val(arg));
            has_targets = true;
        } else if (arg == "--targets-file") {
            if (has_targets) throw UnitProofError("ERR_IO", "duplicate --targets/--targets-file");
            targets_file_path = require_val(arg);
            rcfg.targets = read_u32_list_file(targets_file_path);
            has_targets = true;
        } else if (arg == "--weight-dir") {
            rcfg.weight_dir = require_val(arg);
            if (rcfg.weight_dir.empty()) {
                throw UnitProofError("ERR_IO", "--weight-dir cannot be empty");
            }
        } else if (arg == "--model-digest") {
            if (!parse_hex32_strict(require_val(arg), rcfg.model_digest)) {
                throw UnitProofError("ERR_STATEMENT_SCHEMA", "invalid 64-hex --model-digest");
            }
            has_digest = true;
        } else if (arg == "--model-revision") {
            rcfg.model_revision = require_val(arg);
            has_rev = true;
        } else if (arg == "--timing-json") {
            rcfg.timing_json_path = require_val(arg);
        } else if (arg == "--dump-oracle-dir") {
            rcfg.dump_oracle_dir = require_val(arg);
        } else if (arg == "--lora-state-dir") {
            rcfg.lora_state_dir = require_val(arg);
        } else if (arg == "--state-shift") {
            const unsigned long e = std::stoul(require_val(arg));
            if (e < 1UL || e > kUnitMaxStateShift) {
                std::cerr << "--state-shift must be in [1,16]\n";
                return 2;
            }
            rcfg.cfg.state_shift = static_cast<std::uint32_t>(e);
        } else if (arg == "--oracle-only") {
            rcfg.oracle_only = true;
        } else if (allow_v12_flags && arg == "--blinding-key-file") {
            blinding_key_path = require_val(arg);
            rcfg.blinding_key = unit_read_blinding_key_file(blinding_key_path);
        } else if (allow_v12_flags && arg == "--step-id") {
            rcfg.step_id = parse_flag_u64(arg);
        } else if (allow_v12_flags && arg == "--unit-id") {
            rcfg.unit_id = parse_flag_u32(arg);
        } else if (allow_v12_flags && arg == "--base-commit") {
            rcfg.base_commit_path = require_val(arg);
        } else if (allow_v12_flags && arg == "--dataset-commit") {
            rcfg.dataset_commit_path = require_val(arg);
            has_ext_flag = true;
        } else if (allow_v12_flags && arg == "--dataset-key-file") {
            dataset_key_path = require_val(arg);
            rcfg.dataset_blinding_key = unit_read_blinding_key_file(dataset_key_path);
            has_ext_flag = true;
        } else if (allow_v12_flags && arg == "--sample-indices") {
            rcfg.sample_indices = parse_u32_list(require_val(arg));
            has_ext_flag = true;
        } else if (allow_v12_flags && arg == "--kappa") {
            rcfg.kappa = parse_flag_u64(arg);
            has_ext_flag = true;
        } else if (allow_v12_flags && arg == "--sigma-id") {
            if (!parse_hex32_strict(require_val(arg), rcfg.sigma_id)) {
                throw UnitProofError("ERR_STATEMENT_SCHEMA", "invalid 64-hex --sigma-id");
            }
            has_ext_flag = true;
        } else if (allow_v12_flags && arg == "--seal-chain-root") {
            if (!parse_hex32_strict(require_val(arg), rcfg.seal_chain_root)) {
                throw UnitProofError("ERR_STATEMENT_SCHEMA", "invalid 64-hex --seal-chain-root");
            }
            has_ext_flag = true;
        } else {
            throw UnitProofError("ERR_IO",
                                 std::string(is_v13 ? "unknown --v13 argument: "
                                                    : (is_v12 ? "unknown --v12 argument: "
                                                              : "unknown --v11 argument: ")) +
                                     arg);
        }
    }

    if (allow_v12_flags && has_ext_flag) {
        rcfg.has_external_bindings = true;
    }

    if (rcfg.oracle_only) {
        if (rcfg.dump_oracle_dir.empty()) {
            throw UnitProofError("ERR_IO", "--oracle-only requires --dump-oracle-dir");
        }
    } else {
        if (!has_stmt || !has_proof || rcfg.statement_path.empty() || rcfg.proof_path.empty()) {
            print_usage(std::cerr);
            throw UnitProofError("ERR_IO", "--statement and --proof are required");
        }
        if (paths_refer_to_same_target(rcfg.statement_path, rcfg.proof_path)) {
            throw UnitProofError("ERR_IO",
                                 "--statement and --proof must resolve to distinct files");
        }
        if (!rcfg.timing_json_path.empty()) {
            if (paths_refer_to_same_target(rcfg.timing_json_path, rcfg.statement_path) ||
                paths_refer_to_same_target(rcfg.timing_json_path, rcfg.proof_path)) {
                throw UnitProofError(
                    "ERR_IO",
                    "--timing-json must resolve to a file distinct from --statement and --proof");
            }
        }
        if (allow_v12_flags && rcfg.blinding_key.empty()) {
            throw UnitProofError("ERR_BOUNDS",
                                 is_v13 ? "--v13 requires --blinding-key-file"
                                        : "--v12 requires --blinding-key-file");
        }
    }
    if (rcfg.weight_dir.empty() && has_digest) {
        throw UnitProofError("ERR_STATEMENT_SCHEMA",
                             "--model-digest cannot be set without --weight-dir");
    }
    if (!rcfg.weight_dir.empty()) {
        if (!has_digest) {
            throw UnitProofError("ERR_STATEMENT_SCHEMA",
                                 "--weight-dir requires non-zero --model-digest");
        }
        bool all_zero = true;
        for (std::uint8_t b : rcfg.model_digest) {
            if (b != 0U) {
                all_zero = false;
                break;
            }
        }
        if (all_zero) {
            throw UnitProofError("ERR_STATEMENT_SCHEMA",
                                 "--weight-dir requires non-zero --model-digest");
        }
        if (!has_rev) rcfg.model_revision = "real-weights-s2";
    }
    if (rcfg.model_revision.size() > kUnitMaxModelRevisionLen) {
        throw UnitProofError("ERR_BOUNDS", "--model-revision exceeds 128 bytes");
    }

    rcfg.cfg.numeric_spec_version = kUnitS2NumericSpecVersion;
    rcfg.cfg.fixed_point_q = kUnitS1FixedPointQ;
    rcfg.cfg.prob_scale_p = kUnitS2ProbScaleP;
    rcfg.cfg.rms_eps_den_raw = UnitS2Config::default_rms_eps_den_raw(rcfg.cfg.hidden_dim);
    rcfg.cfg.attn_scale_q = UnitS2Config::expected_attn_scale_q(rcfg.cfg.head_dim);
    rcfg.cfg.rope_theta_num = kUnitS2RopeThetaNum;
    rcfg.cfg.validate_bounds();

    // Protect all read-only input files (--weight-dir contents, --tokens-file,
    // --targets-file) and sibling outputs against overwrite via path or inode aliasing.
    std::vector<std::pair<std::string, std::string>> output_targets;
    if (!rcfg.statement_path.empty()) {
        output_targets.push_back({"--statement", rcfg.statement_path});
    }
    if (!rcfg.proof_path.empty()) {
        output_targets.push_back({"--proof", rcfg.proof_path});
    }
    if (!rcfg.timing_json_path.empty()) {
        output_targets.push_back({"--timing-json", rcfg.timing_json_path});
    }
    if (!rcfg.dump_oracle_dir.empty()) {
        auto check_not_oracle_collision = [&](const std::string& out_path, const char* flag_name) {
            if (out_path.empty()) return;
            if (paths_refer_to_same_target(out_path, rcfg.dump_oracle_dir)) {
                throw UnitProofError(
                    "ERR_IO",
                    std::string(flag_name) + " must not alias --dump-oracle-dir");
            }
            const std::string base = (rcfg.dump_oracle_dir.back() == '/')
                                         ? rcfg.dump_oracle_dir
                                         : (rcfg.dump_oracle_dir + "/");
            if (paths_refer_to_same_target(out_path, base + "oracle_meta.json")) {
                throw UnitProofError(
                    "ERR_IO",
                    std::string(flag_name) + " collides with --dump-oracle-dir output");
            }
            for (std::uint32_t l = 0; l <= rcfg.cfg.num_layers; ++l) {
                if (paths_refer_to_same_target(out_path, base + "H_" + std::to_string(l) + ".i64") ||
                    paths_refer_to_same_target(out_path, base + "GH_" + std::to_string(l) + ".i64")) {
                    throw UnitProofError(
                        "ERR_IO",
                        std::string(flag_name) + " collides with --dump-oracle-dir output");
                }
            }
            for (std::uint32_t l = 0; l < rcfg.cfg.num_layers; ++l) {
                if (paths_refer_to_same_target(out_path, base + "dA_" + std::to_string(l) + ".i64") ||
                    paths_refer_to_same_target(out_path, base + "dB_" + std::to_string(l) + ".i64")) {
                    throw UnitProofError(
                        "ERR_IO",
                        std::string(flag_name) + " collides with --dump-oracle-dir output");
                }
            }
        };
        check_not_oracle_collision(rcfg.statement_path, "--statement");
        check_not_oracle_collision(rcfg.proof_path, "--proof");
        check_not_oracle_collision(rcfg.timing_json_path, "--timing-json");

        const std::string obase = (rcfg.dump_oracle_dir.back() == '/')
                                      ? rcfg.dump_oracle_dir
                                      : (rcfg.dump_oracle_dir + "/");
        output_targets.push_back({"--dump-oracle-dir", obase + "oracle_meta.json"});
        for (std::uint32_t l = 0; l <= rcfg.cfg.num_layers; ++l) {
            output_targets.push_back({"--dump-oracle-dir", obase + "H_" + std::to_string(l) + ".i64"});
            output_targets.push_back({"--dump-oracle-dir", obase + "GH_" + std::to_string(l) + ".i64"});
        }
        for (std::uint32_t l = 0; l < rcfg.cfg.num_layers; ++l) {
            output_targets.push_back({"--dump-oracle-dir", obase + "dA_" + std::to_string(l) + ".i64"});
            output_targets.push_back({"--dump-oracle-dir", obase + "dB_" + std::to_string(l) + ".i64"});
        }
    }

    auto check_no_input_collision = [&](const std::string& input_path, const char* input_label) {
        if (input_path.empty()) return;
        for (const auto& kv : output_targets) {
            if (paths_refer_to_same_target(kv.second, input_path)) {
                throw UnitProofError(
                    "ERR_IO",
                    kv.first + " collides with read-only input " + std::string(input_label));
            }
        }
    };
    check_no_input_collision(tokens_file_path, "--tokens-file");
    check_no_input_collision(targets_file_path, "--targets-file");
    check_no_input_collision(blinding_key_path, "--blinding-key-file");
    check_no_input_collision(dataset_key_path, "--dataset-key-file");
    check_no_input_collision(rcfg.base_commit_path, "--base-commit");
    check_no_input_collision(rcfg.dataset_commit_path, "--dataset-commit");
    if (!rcfg.weight_dir.empty()) {
        const std::string wdir_canon = canonicalize_output_path(rcfg.weight_dir);
        const std::string wdir_prefix = (wdir_canon == "/") ? "/" : (wdir_canon + "/");
        for (const auto& kv : output_targets) {
            const std::string out_canon = canonicalize_output_path(kv.second);
            if (out_canon == wdir_canon ||
                (out_canon.size() >= wdir_prefix.size() &&
                 out_canon.compare(0U, wdir_prefix.size(), wdir_prefix) == 0)) {
                throw UnitProofError(
                    "ERR_IO",
                    kv.first + " must not write inside --weight-dir");
            }
        }
        const std::string wbase = (rcfg.weight_dir.back() == '/')
                                      ? rcfg.weight_dir
                                      : (rcfg.weight_dir + "/");
        check_no_input_collision(wbase + "embed_tokens.weight-int.bin", "--weight-dir");
        check_no_input_collision(wbase + "model.norm.weight-int.bin", "--weight-dir");
        check_no_input_collision(wbase + "lm_head.weight-int.bin", "--weight-dir");
        static const char* kLayerWeightSuffixes[] = {
            "input_layernorm.weight-int.bin",
            "post_attention_layernorm.weight-int.bin",
            "self_attn.q_proj.weight-int.bin",
            "self_attn.k_proj.weight-int.bin",
            "self_attn.v_proj.weight-int.bin",
            "self_attn.o_proj.weight-int.bin",
            "mlp.up_proj.weight-int.bin",
            "mlp.gate_proj.weight-int.bin",
            "mlp.down_proj.weight-int.bin",
            "lora_a-int.bin",
            "lora_b-int.bin",
        };
        for (std::uint32_t l = 0; l < rcfg.cfg.num_layers; ++l) {
            const std::string lp = wbase + "layer-" + std::to_string(l) + "-";
            for (const char* suf : kLayerWeightSuffixes) {
                check_no_input_collision(lp + suf, "--weight-dir");
            }
        }
    }

    const std::uint32_t T = rcfg.cfg.total_tokens();
    if (!has_tokens) {
        rcfg.token_ids.resize(T);
        for (std::uint32_t t = 0; t < T; ++t) {
            rcfg.token_ids[t] = (t * 7U + 3U) % rcfg.cfg.vocab_size;
        }
    }
    if (!has_targets) {
        rcfg.targets.resize(T);
        for (std::uint32_t t = 0; t < T; ++t) {
            rcfg.targets[t] = (t * 11U + 5U) % rcfg.cfg.vocab_size;
        }
    }

    const auto t_setup0 = Clock::now();
    UnitProverContext ctx(rcfg.oracle_only ? 1U : kUnitMaxPhysCols);
    const double setup_s =
        std::chrono::duration<double>(Clock::now() - t_setup0).count();

    FrTensorScratchScope scratch(!rcfg.oracle_only);
    const UnitS2RunResult res = unit_run_s2_multilayer_proof(ctx, rcfg);

    if (rcfg.oracle_only) {
        std::cout << std::fixed << std::setprecision(6)
                  << "UNIT_ORACLE_ACCEPT"
                  << " num_layers=" << rcfg.cfg.num_layers
                  << " batch_size=" << rcfg.cfg.batch_size
                  << " seq_len=" << rcfg.cfg.seq_len
                  << " hidden_dim=" << rcfg.cfg.hidden_dim
                  << " vocab_size=" << rcfg.cfg.vocab_size
                  << " loss_mean_q=" << res.loss_mean_q
                  << " setup_s=" << setup_s
                  << " total_s=" << res.total_s << '\n';
        return 0;
    }

    std::cout << std::fixed << std::setprecision(6)
              << (is_v13 ? "UNIT_PROVE_V13_ACCEPT"
                         : (is_v12 ? "UNIT_PROVE_V12_ACCEPT" : "UNIT_PROVE_V11_ACCEPT"))
              << " num_layers=" << rcfg.cfg.num_layers
              << " batch_size=" << rcfg.cfg.batch_size
              << " seq_len=" << rcfg.cfg.seq_len
              << " hidden_dim=" << rcfg.cfg.hidden_dim
              << " vocab_size=" << rcfg.cfg.vocab_size
              << " records=" << res.total_records
              << " tensors=" << res.total_tensors;
    if (!is_v13) {
        std::cout << " loss_mean_q=" << res.loss_mean_q;
    }
    std::cout << " stmt_bytes=" << res.stmt_bytes
              << " proof_bytes=" << res.proof_bytes
              << " setup_s=" << setup_s
              << " pass1_s="
              << (res.pass1_embed_s + res.pass1_fwd_s + res.pass1_head_ce_s + res.pass1_bwd_s)
              << " pass2_embed_s=" << res.pass2_embed_s
              << " pass2_layers_s=" << res.pass2_layers_s
              << " pass2_head_ce_s=" << res.pass2_head_ce_s
              << " total_s=" << res.total_s
              << " peak_gpu_mb=" << (static_cast<double>(res.peak_gpu_alloc_bytes) / (1024.0 * 1024.0))
              << " statement_sha256=0x"
              << unit_bytes_to_hex(res.statement_sha256.data(), res.statement_sha256.size())
              << " transcript_digest=0x"
              << unit_bytes_to_hex(res.final_transcript_digest.data(),
                                   res.final_transcript_digest.size())
              << '\n';
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    try {
        if (argc >= 2 && std::string(argv[1]) == "--v11") {
            return run_v11_cli(argc, argv, false);
        }
        if (argc >= 2 && std::string(argv[1]) == "--v12") {
            return run_v11_cli(argc, argv, true, false);
        }
        if (argc >= 2 && std::string(argv[1]) == "--v13") {
            return run_v11_cli(argc, argv, true, true);
        }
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

        FrTensorScratchScope scratch;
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
