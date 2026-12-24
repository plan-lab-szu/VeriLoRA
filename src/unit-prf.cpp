#include "unit-prf.hpp"
#include "unit-parallel.hpp"

#include <algorithm>
#include <cstring>
#include <fstream>
#include <iterator>

namespace verilora_unit {
namespace {

void append_u32_le(std::string& dst, std::uint32_t v) {
    dst.push_back(static_cast<char>(v & 0xFFU));
    dst.push_back(static_cast<char>((v >> 8) & 0xFFU));
    dst.push_back(static_cast<char>((v >> 16) & 0xFFU));
    dst.push_back(static_cast<char>((v >> 24) & 0xFFU));
}

void append_u64_le(std::string& dst, std::uint64_t v) {
    for (int i = 0; i < 8; ++i) {
        dst.push_back(static_cast<char>((v >> (8 * i)) & 0xFFU));
    }
}

bool is_valid_prf_tag(const std::string& tag) noexcept {
    if (tag.empty() || tag.size() > 64U) return false;
    for (unsigned char ch : tag) {
        if (ch < 0x20U || ch > 0x7EU || ch == static_cast<unsigned char>('|')) {
            return false;
        }
    }
    return true;
}

}  // namespace

verilora_sha256::Digest unit_hmac_sha256(const std::string& key,
                                         const std::uint8_t* msg,
                                         std::size_t len) {
    std::array<std::uint8_t, 64> k_pad{};
    if (key.size() > 64U) {
        const auto hk = verilora_sha256::hash(key);
        std::memcpy(k_pad.data(), hk.data(), 32U);
    } else if (!key.empty()) {
        std::memcpy(k_pad.data(), key.data(), key.size());
    }

    std::string inner;
    inner.resize(64U + len);
    for (std::size_t i = 0; i < 64U; ++i) {
        inner[i] = static_cast<char>(k_pad[i] ^ 0x36U);
    }
    if (len > 0U && msg != nullptr) {
        std::memcpy(&inner[64U], msg, len);
    }
    const auto inner_hash = verilora_sha256::hash(inner);

    std::string outer;
    outer.resize(64U + 32U);
    for (std::size_t i = 0; i < 64U; ++i) {
        outer[i] = static_cast<char>(k_pad[i] ^ 0x5CU);
    }
    std::memcpy(&outer[64U], inner_hash.data(), 32U);
    return verilora_sha256::hash(outer);
}

UnitWitnessTag detail::finish_witness_tag(const std::string& sk, const std::string& scope,
    std::uint32_t rows, std::uint32_t cols,
    const std::vector<verilora_sha256::Digest>& chunks) {
    const std::size_t elems = static_cast<std::size_t>(rows) * cols;
    if (sk.empty() || !elems || chunks.size() != 1 + (elems-1)/kWitnessChunkElems) {
        throw UnitProofError("ERR_BOUNDS", "invalid witness tag input");
    }
    std::string input = "VeriLoRA-WitnessTag-v1|" + scope;
    append_u32_le(input, rows);
    append_u32_le(input, cols);
    append_u64_le(input, elems);
    for (const auto& digest : chunks) {
        input.append(reinterpret_cast<const char*>(digest.data()), digest.size());
    }
    return unit_hmac_sha256(sk, reinterpret_cast<const std::uint8_t*>(input.data()), input.size());
}

UnitWitnessTag unit_witness_tag(const std::string& sk, const std::string& scope,
    std::uint32_t rows, std::uint32_t cols,
    const std::function<void(std::size_t, std::size_t, std::uint8_t*)>& read_chunk) {
    const std::size_t elems = static_cast<std::size_t>(rows) * cols;
    if (sk.empty() || elems == 0) throw UnitProofError("ERR_BOUNDS", "missing tensor or blinding key");
    constexpr auto step = detail::kWitnessChunkElems;
    const std::size_t count = 1 + (elems-1)/step;
    std::vector<verilora_sha256::Digest> digests(count);
    std::vector<std::string> batch(std::min<std::size_t>(count, 16U));
    for (std::size_t base = 0; base < count; base += batch.size()) {
        const auto n = std::min(batch.size(), count-base);
        // Readers may rely on a single thread, a selected CUDA device or
        // stream ordering. Only the independent SHA-256 calls run in parallel.
        for (std::size_t j = 0; j < n; ++j) {
            const auto first = (base+j)*step;
            const auto length = std::min(step, elems-first);
            batch[j].resize(length*32);
            read_chunk(first, length, reinterpret_cast<std::uint8_t*>(&batch[j][0]));
        }
        unit_parallel_for(n, [&](std::size_t j) {
            digests[base+j] = verilora_sha256::hash(batch[j]);
        });
    }
    return detail::finish_witness_tag(sk, scope, rows, cols, digests);
}

std::string unit_witness_row_key(const std::string& sk, const UnitWitnessTag& tag) {
    if (sk.empty()) throw UnitProofError("ERR_BOUNDS", "missing row blinding key");
    std::string input = "VeriLoRA-RowKey-v1|";
    input.append(reinterpret_cast<const char*>(tag.data()), tag.size());
    const auto key = unit_hmac_sha256(sk, reinterpret_cast<const std::uint8_t*>(input.data()), input.size());
    return std::string(reinterpret_cast<const char*>(key.data()), key.size());
}

UnitFr unit_prf_fr(const std::string& sk,
                   const std::string& tag,
                   const std::string& ctx) {
    if (sk.empty()) {
        throw UnitProofError("ERR_BOUNDS", "PRF secret key must not be empty");
    }
    if (!is_valid_prf_tag(tag)) {
        throw UnitProofError("ERR_BOUNDS", "invalid PRF domain tag");
    }
    std::string buf;
    buf.reserve(16U + tag.size() + 1U + ctx.size() + 1U);
    buf.append("VeriLoRA-PRF-v1|");
    buf.append(tag);
    buf.push_back('|');
    buf.append(ctx);
    buf.push_back('\x00');

    const auto h0 = unit_hmac_sha256(
        sk, reinterpret_cast<const std::uint8_t*>(buf.data()), buf.size());
    buf.back() = '\x01';
    const auto h1 = unit_hmac_sha256(
        sk, reinterpret_cast<const std::uint8_t*>(buf.data()), buf.size());

    std::uint8_t wide[64];
    std::memcpy(wide, h0.data(), 32U);
    std::memcpy(wide + 32U, h1.data(), 32U);
    return fr_from_wide_be64(wide);
}

std::string unit_prf_ctx_ext_base(const std::array<std::uint8_t, 32>& model_digest,
                                  std::uint32_t layer,
                                  std::uint32_t role,
                                  std::uint32_t row) {
    std::string c;
    c.reserve(44U);
    c.append(reinterpret_cast<const char*>(model_digest.data()), 32U);
    append_u32_le(c, layer);
    append_u32_le(c, role);
    append_u32_le(c, row);
    return c;
}

std::string unit_prf_ctx_ext_state(std::uint64_t step_id,
                                   std::uint32_t layer,
                                   std::uint32_t role,
                                   std::uint32_t row) {
    std::string c;
    c.reserve(20U);
    append_u64_le(c, step_id);
    append_u32_le(c, layer);
    append_u32_le(c, role);
    append_u32_le(c, row);
    return c;
}

std::string unit_prf_ctx_ext_grad(std::uint64_t step_id,
                                  std::uint32_t unit_id,
                                  std::uint32_t layer,
                                  std::uint32_t role,
                                  std::uint32_t row) {
    std::string c;
    c.reserve(24U);
    append_u64_le(c, step_id);
    append_u32_le(c, unit_id);
    append_u32_le(c, layer);
    append_u32_le(c, role);
    append_u32_le(c, row);
    return c;
}

std::string unit_prf_ctx_ext_data(const std::array<std::uint8_t, 32>& dataset_digest,
                                  std::uint32_t row) {
    std::string c;
    c.reserve(36U);
    c.append(reinterpret_cast<const char*>(dataset_digest.data()), 32U);
    append_u32_le(c, row);
    return c;
}

std::string unit_prf_ctx_row_inter(std::uint64_t step_id,
                                   std::uint32_t unit_id,
                                   std::uint32_t tid,
                                   std::uint32_t row) {
    std::string c;
    c.reserve(20U);
    append_u64_le(c, step_id);
    append_u32_le(c, unit_id);
    append_u32_le(c, tid);
    append_u32_le(c, row);
    return c;
}

std::string unit_prf_ctx_row_inline_inv(std::uint64_t step_id,
                                        std::uint32_t unit_id,
                                        std::uint32_t seq_idx,
                                        std::uint32_t sub_id,
                                        std::uint32_t row) {
    std::string c;
    c.reserve(24U);
    append_u64_le(c, step_id);
    append_u32_le(c, unit_id);
    append_u32_le(c, seq_idx);
    append_u32_le(c, sub_id);
    append_u32_le(c, row);
    return c;
}

std::string unit_prf_ctx_ipa_eph(const std::array<std::uint8_t, 32>& fs_state,
                                 const std::string& kind,
                                 std::uint32_t k) {
    std::string c;
    c.reserve(32U + 4U + kind.size() + 4U);
    c.append(reinterpret_cast<const char*>(fs_state.data()), 32U);
    append_u32_le(c, static_cast<std::uint32_t>(kind.size()));
    c.append(kind);
    append_u32_le(c, k);
    return c;
}

namespace {
template <typename F>
std::vector<UnitFr> derive_rows(std::uint32_t rows, const F& derive) {
    std::vector<UnitFr> out(rows);
    if (rows < 32) {
        for (std::uint32_t r = 0; r < rows; ++r) out[r] = derive(r);
    } else {
        unit_parallel_for(rows, [&](std::size_t r) {
            out[r] = derive(static_cast<std::uint32_t>(r));
        });
    }
    return out;
}
}  // namespace

std::vector<UnitFr> unit_derive_base_blinders(const std::string& sk,
                                              const std::array<std::uint8_t, 32>& model_digest,
                                              std::uint32_t layer,
                                              std::uint32_t role,
                                              std::uint32_t rows) {
    return derive_rows(rows, [&](std::uint32_t r) {
        return unit_prf_fr(sk, "ext-base",
                             unit_prf_ctx_ext_base(model_digest, layer, role, r));
    });
}

std::vector<UnitFr> unit_derive_state_blinders(const std::string& sk,
                                               std::uint64_t step_id,
                                               std::uint32_t layer,
                                               std::uint32_t role,
                                               std::uint32_t rows) {
    return derive_rows(rows, [&](std::uint32_t r) {
        return unit_prf_fr(sk, "ext-state",
                             unit_prf_ctx_ext_state(step_id, layer, role, r));
    });
}

std::vector<UnitFr> unit_derive_grad_blinders(const std::string& sk,
                                              std::uint64_t step_id,
                                              std::uint32_t unit_id,
                                              std::uint32_t layer,
                                              std::uint32_t role,
                                              std::uint32_t rows) {
    return derive_rows(rows, [&](std::uint32_t r) {
        return unit_prf_fr(sk, "ext-grad",
                             unit_prf_ctx_ext_grad(step_id, unit_id, layer, role, r));
    });
}

std::vector<UnitFr> unit_derive_data_blinders(const std::string& sk,
                                              const std::array<std::uint8_t, 32>& dataset_digest,
                                              std::uint32_t rows) {
    return derive_rows(rows, [&](std::uint32_t r) {
        return unit_prf_fr(sk, "ext-data",
                             unit_prf_ctx_ext_data(dataset_digest, r));
    });
}

std::vector<UnitFr> unit_derive_inter_blinders(const std::string& sk,
                                               std::uint64_t step_id,
                                               std::uint32_t unit_id,
                                               std::uint32_t tid,
                                               std::uint32_t rows) {
    return derive_rows(rows, [&](std::uint32_t r) {
        return unit_prf_fr(sk, "row-inter",
                             unit_prf_ctx_row_inter(step_id, unit_id, tid, r));
    });
}

std::vector<UnitFr> unit_derive_inline_inv_blinders(const std::string& sk,
                                                    std::uint64_t step_id,
                                                    std::uint32_t unit_id,
                                                    std::uint32_t seq_idx,
                                                    std::uint32_t sub_id,
                                                    std::uint32_t rows) {
    return derive_rows(rows, [&](std::uint32_t r) {
        return unit_prf_fr(
            sk, "row-inline-inv",
            unit_prf_ctx_row_inline_inv(step_id, unit_id, seq_idx, sub_id, r));
    });
}

std::string unit_read_blinding_key_file(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) {
        throw UnitProofError("ERR_IO", "failed to open blinding key file: " + path);
    }
    std::string key((std::istreambuf_iterator<char>(in)),
                    std::istreambuf_iterator<char>());
    if (in.bad()) {
        throw UnitProofError("ERR_IO", "failed while reading blinding key file: " + path);
    }
    if (key.empty() || key.size() > 4096U) {
        throw UnitProofError("ERR_BOUNDS",
                             "blinding key file must contain 1..4096 bytes");
    }
    return key;
}

}  // namespace verilora_unit
