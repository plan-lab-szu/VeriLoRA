// Training-side external commitments for VLUNIT v1.2/v1.3 unit proofs.
// Pure CPU, zero CUDA. Produces VLUDATA (dataset), VLULORA (LoRA state or
// scaled gradient) and VLUBND (per-unit binding bundle) files that
// `verilora-verify-unit --dataset-commit/--audit-bundle` checks against.
#include "unit-bls12-381.hpp"
#include "unit-ext-commit.hpp"
#include "unit-format.hpp"
#include "unit-lora-commit.hpp"
#include "unit-prf.hpp"

#include <array>
#include <cerrno>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <iterator>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using namespace verilora_unit;
using Clock = std::chrono::steady_clock;

void print_usage(std::ostream& os) {
    os << "usage: verilora-commit-ext <subcommand> [options]\n"
       << "subcommands (pure CPU, zero CUDA):\n"
       << "  commit-dataset --tokens-file <f> --targets-file <f> --num-samples <N>\n"
       << "                 --seq-len <S> --vocab-size <V> --out <path.vludata>\n"
       << "                 [--v1 | --v2] [--blinding-key-file <sk>]\n"
       << "                 v1 is the default. v2 requires --blinding-key-file.\n"
       << "  commit-lora    --kind <state|raw-grad|scaled-grad> --dir <dir>\n"
       << "                 --num-layers <L> --lora-rank <R> --hidden-dim <D>\n"
       << "                 --step-id <u64> [--unit-id <u32=0>] [--kappa <u64=1>]\n"
       << "                 --blinding-key-file <sk> --out <path.vlulora>\n"
       << "  make-bundle    --state <step-1.vlulora> --scaled-grad <unit.vlulora>\n"
       << "                 --sample-indices <i,j,...> --sigma-id <64hex>\n"
       << "                 [--chain-root <64hex>] --out <path.vlubnd>\n";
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

std::vector<std::uint8_t> parse_hex_bytes_strict(const std::string& s) {
    std::string h = s;
    if (h.size() >= 2U && h[0] == '0' && (h[1] == 'x' || h[1] == 'X')) {
        h = h.substr(2U);
    }
    if (h.empty() || (h.size() % 2U) != 0U) {
        throw UnitProofError("ERR_BOUNDS", "invalid hex string length");
    }
    auto nib = [](char c) -> int {
        if (c >= '0' && c <= '9') return c - '0';
        if (c >= 'a' && c <= 'f') return 10 + (c - 'a');
        if (c >= 'A' && c <= 'F') return 10 + (c - 'A');
        return -1;
    };
    std::vector<std::uint8_t> out(h.size() / 2U);
    for (std::size_t i = 0; i < out.size(); ++i) {
        const int hi = nib(h[2U * i]);
        const int lo = nib(h[2U * i + 1U]);
        if (hi < 0 || lo < 0) {
            throw UnitProofError("ERR_BOUNDS", "invalid hex character");
        }
        out[i] = static_cast<std::uint8_t>((hi << 4) | lo);
    }
    return out;
}

std::array<std::uint8_t, 32> parse_hex32_strict(const std::string& s) {
    const std::vector<std::uint8_t> v = parse_hex_bytes_strict(s);
    if (v.size() != 32U) {
        throw UnitProofError("ERR_BOUNDS", "expected 32-byte (64-hex) digest");
    }
    std::array<std::uint8_t, 32> out{};
    for (std::size_t i = 0; i < 32U; ++i) out[i] = v[i];
    return out;
}

template <class UInt>
std::vector<UInt> parse_uint_list(const std::string& text, bool (*parse)(const std::string&, UInt&)) {
    std::vector<UInt> out;
    std::size_t i = 0U;
    const std::size_t n = text.size();
    while (i < n) {
        while (i < n && (text[i] == ',' || text[i] == ' ' || text[i] == '\t' ||
                         text[i] == '\n' || text[i] == '\r')) {
            ++i;
        }
        if (i >= n) break;
        std::size_t j = i;
        while (j < n && text[j] != ',' && text[j] != ' ' && text[j] != '\t' &&
               text[j] != '\n' && text[j] != '\r') {
            ++j;
        }
        UInt v = 0;
        if (!parse(text.substr(i, j - i), v)) {
            throw UnitProofError("ERR_BOUNDS", "invalid integer in list");
        }
        out.push_back(v);
        i = j;
    }
    return out;
}

std::vector<std::uint32_t> read_u32_list_file(const std::string& path) {
    std::ifstream ifs(path);
    if (!ifs) throw UnitProofError("ERR_IO", "failed opening integer list file: " + path);
    std::string content((std::istreambuf_iterator<char>(ifs)),
                        std::istreambuf_iterator<char>());
    return parse_uint_list(content, parse_u32_strict);
}

std::vector<UnitG1Affine> derive_col_generators_cpu(std::uint32_t width) {
    std::vector<UnitG1Affine> G(width);
    for (std::uint32_t j = 0; j < width; ++j) {
        G[j] = derive_safe_generator(kGeneratorSuiteSha256TaiCofactorV1, "hyrax-col", j);
    }
    return G;
}

int cmd_commit_dataset(int argc, char** argv) {
    std::string tokens_file, targets_file, key_file, out_path;
    std::uint32_t num_samples = 0U, seq_len = 0U, vocab_size = 0U;
    bool v1 = false, v2 = false;
    for (int i = 2; i < argc; ++i) {
        const std::string arg = argv[i];
        auto val = [&]() -> std::string {
            if (i + 1 >= argc) throw UnitProofError("ERR_IO", "missing value for " + arg);
            return argv[++i];
        };
        if (arg == "--v1") v1 = true;
        else if (arg == "--v2") v2 = true;
        else if (arg == "--tokens-file") tokens_file = val();
        else if (arg == "--targets-file") targets_file = val();
        else if (arg == "--blinding-key-file") key_file = val();
        else if (arg == "--out") out_path = val();
        else if (arg == "--num-samples") {
            if (!parse_u32_strict(val(), num_samples)) throw UnitProofError("ERR_BOUNDS", "bad --num-samples");
        } else if (arg == "--seq-len") {
            if (!parse_u32_strict(val(), seq_len)) throw UnitProofError("ERR_BOUNDS", "bad --seq-len");
        } else if (arg == "--vocab-size") {
            if (!parse_u32_strict(val(), vocab_size)) throw UnitProofError("ERR_BOUNDS", "bad --vocab-size");
        } else {
            throw UnitProofError("ERR_IO", "unknown commit-dataset flag: " + arg);
        }
    }
    if (v1 && v2) {
        throw UnitProofError("ERR_UNSUPPORTED_FLAGS", "--v1 and --v2 are mutually exclusive");
    }
    if (v2 && key_file.empty()) {
        throw UnitProofError("ERR_IO", "commit-dataset --v2 requires --blinding-key-file");
    }
    if (tokens_file.empty() || targets_file.empty() || out_path.empty() ||
        num_samples == 0U || seq_len == 0U || vocab_size == 0U) {
        throw UnitProofError("ERR_IO", "missing required commit-dataset options");
    }
    if (num_samples > kUnitMaxPhysRows || seq_len < 2U || !unit_is_pow2(seq_len) ||
        static_cast<std::uint64_t>(seq_len) * 2ULL > kUnitMaxPhysCols) {
        throw UnitProofError("ERR_BOUNDS",
                             "invalid dataset num_samples or seq_len (2*S must be <= 32768)");
    }
    const std::uint32_t phys_rows = unit_next_pow2_u32(num_samples);
    if (static_cast<std::uint64_t>(phys_rows) * static_cast<std::uint64_t>(2U * seq_len) >
        kUnitMaxPhysElems) {
        throw UnitProofError("ERR_BOUNDS",
                             "dataset phys_rows * (2 * seq_len) exceeds 2^26 element limit");
    }
    const std::vector<std::uint32_t> toks = read_u32_list_file(tokens_file);
    const std::vector<std::uint32_t> tgts = read_u32_list_file(targets_file);
    const std::string sk = key_file.empty() ? std::string() : unit_read_blinding_key_file(key_file);
    const std::vector<UnitG1Affine> G_col = derive_col_generators_cpu(2U * seq_len);
    const UnitG1Affine H_blind =
        derive_safe_generator(kGeneratorSuiteSha256TaiCofactorV1, "hyrax-blind", 0U);

    const auto t0 = Clock::now();
    const auto commit_dataset = v2 ? unit_commit_dataset_v2_cpu : unit_commit_dataset_cpu;
    const UnitDatasetCommit ds = commit_dataset(
        num_samples, seq_len, vocab_size, toks, tgts, sk, G_col, H_blind);
    const std::vector<std::uint8_t> bytes = ds.serialize();
    const std::array<std::uint8_t, 32> sha = unit_sha256_bytes(bytes.data(), bytes.size());
    unit_write_file_bytes(out_path, bytes.data(), bytes.size());
    const double elapsed = std::chrono::duration<double>(Clock::now() - t0).count();

    std::cout << std::fixed << std::setprecision(6)
              << "COMMIT_DATASET_ACCEPT"
              << (ds.is_v2 ? " version=2" : "")
              << " num_samples=" << ds.num_samples
              << " phys_rows=" << ds.phys_rows
              << " blinded=" << ((ds.flags & kUnitFlagBlindedCommitments) ? 1 : 0)
              << " bytes=" << bytes.size()
              << " time_s=" << elapsed
              << (ds.is_v2 ? " dataset_id=0x" : " dataset_digest=0x")
              << unit_bytes_to_hex(ds.dataset_digest.data(), 32U)
              << " sha256=0x" << unit_bytes_to_hex(sha.data(), 32U) << '\n';
    return 0;
}

int cmd_commit_lora(int argc, char** argv) {
    std::string kind_str, dir, key_file, out_path;
    std::uint32_t num_layers = 0U, lora_rank = 0U, hidden_dim = 0U, unit_id = 0U;
    std::uint64_t step_id = 0ULL, kappa = 1ULL;
    for (int i = 2; i < argc; ++i) {
        const std::string arg = argv[i];
        auto val = [&]() -> std::string {
            if (i + 1 >= argc) throw UnitProofError("ERR_IO", "missing value for " + arg);
            return argv[++i];
        };
        if (arg == "--kind") kind_str = val();
        else if (arg == "--dir") dir = val();
        else if (arg == "--blinding-key-file") key_file = val();
        else if (arg == "--out") out_path = val();
        else if (arg == "--num-layers") {
            if (!parse_u32_strict(val(), num_layers)) throw UnitProofError("ERR_BOUNDS", "bad --num-layers");
        } else if (arg == "--lora-rank") {
            if (!parse_u32_strict(val(), lora_rank)) throw UnitProofError("ERR_BOUNDS", "bad --lora-rank");
        } else if (arg == "--hidden-dim") {
            if (!parse_u32_strict(val(), hidden_dim)) throw UnitProofError("ERR_BOUNDS", "bad --hidden-dim");
        } else if (arg == "--step-id") {
            if (!parse_u64_strict(val(), step_id)) throw UnitProofError("ERR_BOUNDS", "bad --step-id");
        } else if (arg == "--unit-id") {
            if (!parse_u32_strict(val(), unit_id)) throw UnitProofError("ERR_BOUNDS", "bad --unit-id");
        } else if (arg == "--kappa") {
            if (!parse_u64_strict(val(), kappa)) throw UnitProofError("ERR_BOUNDS", "bad --kappa");
        } else {
            throw UnitProofError("ERR_IO", "unknown commit-lora flag: " + arg);
        }
    }
    if (kind_str.empty() || dir.empty() || key_file.empty() || out_path.empty() ||
        num_layers == 0U || lora_rank == 0U || hidden_dim == 0U) {
        throw UnitProofError("ERR_IO", "missing required commit-lora options");
    }
    UnitLoraCommitKind kind = UnitLoraCommitKind::State;
    if (kind_str == "state") kind = UnitLoraCommitKind::State;
    else if (kind_str == "raw-grad") kind = UnitLoraCommitKind::RawGrad;
    else if (kind_str == "scaled-grad") kind = UnitLoraCommitKind::ScaledGrad;
    else throw UnitProofError("ERR_BOUNDS", "invalid --kind: " + kind_str);

    std::uint32_t phys_r = 0U, phys_c = 0U;
    unit_compute_phys_shape(UnitLayoutKind::FlatFolded, lora_rank, hidden_dim, phys_r, phys_c);
    const std::string sk = unit_read_blinding_key_file(key_file);
    const std::vector<UnitG1Affine> G_col = derive_col_generators_cpu(phys_c);
    const UnitG1Affine H_blind =
        derive_safe_generator(kGeneratorSuiteSha256TaiCofactorV1, "hyrax-blind", 0U);

    const auto t0 = Clock::now();
    const UnitLoraCommit lc = unit_commit_lora_dir_cpu(
        kind, dir, num_layers, lora_rank, hidden_dim, step_id, unit_id, kappa,
        sk, G_col, H_blind);
    const std::vector<std::uint8_t> bytes = lc.serialize();
    unit_write_file_bytes(out_path, bytes.data(), bytes.size());
    const double elapsed = std::chrono::duration<double>(Clock::now() - t0).count();

    std::cout << std::fixed << std::setprecision(6)
              << "COMMIT_LORA_ACCEPT"
              << " kind=" << kind_str
              << " step_id=" << lc.step_id
              << " unit_id=" << lc.unit_id
              << " kappa=" << lc.kappa
              << " layers=" << lc.num_layers
              << " rows=" << lc.lora_rows_per_mat
              << " bytes=" << bytes.size()
              << " time_s=" << elapsed << '\n';
    return 0;
}

int cmd_make_bundle(int argc, char** argv) {
    std::string state_path, grad_path, sample_text, sigma_hex, chain_hex, out_path;
    for (int i = 2; i < argc; ++i) {
        const std::string arg = argv[i];
        auto val = [&]() -> std::string {
            if (i + 1 >= argc) throw UnitProofError("ERR_IO", "missing value for " + arg);
            return argv[++i];
        };
        if (arg == "--state") state_path = val();
        else if (arg == "--scaled-grad") grad_path = val();
        else if (arg == "--sample-indices") sample_text = val();
        else if (arg == "--sigma-id") sigma_hex = val();
        else if (arg == "--chain-root") chain_hex = val();
        else if (arg == "--out") out_path = val();
        else throw UnitProofError("ERR_IO", "unknown make-bundle flag: " + arg);
    }
    if (state_path.empty() || grad_path.empty() || sample_text.empty() ||
        sigma_hex.empty() || out_path.empty()) {
        throw UnitProofError("ERR_IO",
                             "make-bundle requires --state, --scaled-grad, --sample-indices, --sigma-id, --out");
    }
    const UnitLoraCommit st = UnitLoraCommit::deserialize_file(state_path);
    const UnitLoraCommit gr = UnitLoraCommit::deserialize_file(grad_path);
    if (st.kind != UnitLoraCommitKind::State || gr.kind != UnitLoraCommitKind::ScaledGrad) {
        throw UnitProofError("ERR_EXT_STATE_MISMATCH",
                             "make-bundle needs a state commitment and a scaled-grad commitment");
    }
    if (st.generator_suite_id != gr.generator_suite_id || st.num_layers != gr.num_layers ||
        st.lora_rows_per_mat != gr.lora_rows_per_mat || st.step_id + 1ULL != gr.step_id) {
        throw UnitProofError("ERR_EXT_STATE_MISMATCH",
                             "state commitment must be for step_id - 1 with matching shape");
    }
    UnitAuditBundle b{};
    b.generator_suite_id = gr.generator_suite_id;
    b.num_layers = gr.num_layers;
    b.lora_rows_per_mat = gr.lora_rows_per_mat;
    b.step_id = gr.step_id;
    b.unit_id = gr.unit_id;
    b.kappa = gr.kappa;
    b.sigma_id = parse_hex32_strict(sigma_hex);
    if (!chain_hex.empty()) b.seal_chain_root = parse_hex32_strict(chain_hex);
    b.sample_indices = parse_uint_list(sample_text, parse_u32_strict);
    b.state_A = st.mat_A;
    b.state_B = st.mat_B;
    b.scaled_grad_A = gr.mat_A;
    b.scaled_grad_B = gr.mat_B;
    b.validate(false);
    const std::vector<std::uint8_t> bytes = b.serialize();
    unit_write_file_bytes(out_path, bytes.data(), bytes.size());

    std::cout << "COMMIT_BUNDLE_ACCEPT"
              << " step_id=" << b.step_id
              << " unit_id=" << b.unit_id
              << " kappa=" << b.kappa
              << " bytes=" << bytes.size() << '\n';
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    try {
        if (argc < 2) {
            print_usage(std::cerr);
            std::cerr << "COMMIT_REJECT ERR_IO missing subcommand\n";
            return 2;
        }
        const std::string sub = argv[1];
        if (sub == "--help" || sub == "-h") {
            print_usage(std::cout);
            return 0;
        }
        if (sub == "commit-dataset") return cmd_commit_dataset(argc, argv);
        if (sub == "commit-lora") return cmd_commit_lora(argc, argv);
        if (sub == "make-bundle") return cmd_make_bundle(argc, argv);
        print_usage(std::cerr);
        std::cerr << "COMMIT_REJECT ERR_IO unknown subcommand: " << sub << '\n';
        return 2;
    } catch (const UnitProofError& err) {
        std::cerr << "COMMIT_REJECT " << err.what() << '\n';
        return 2;
    } catch (const std::exception& err) {
        std::cerr << "COMMIT_ERROR " << err.what() << '\n';
        return 1;
    }
}
