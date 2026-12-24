#ifndef VERILORA_UNIT_PRF_HPP
#define VERILORA_UNIT_PRF_HPP

#include "sha256.hpp"
#include "unit-bls12-381.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <string>
#include <vector>

namespace verilora_unit {

// RFC 2104 HMAC-SHA256 (pure CPU, zero external crypto dependencies).
verilora_sha256::Digest unit_hmac_sha256(const std::string& key,
                                         const std::uint8_t* msg,
                                         std::size_t len);

// read_chunk(first, count, dst) supplies count canonical LE32 field elements.
// Only the keyed tag may leave the producer. Row keys also require the master key.
using UnitWitnessTag = std::array<std::uint8_t, 32>;
namespace detail {
constexpr std::size_t kWitnessChunkElems = 32768;
// Internal CPU/GPU join point. The producer keeps all unkeyed digests private.
UnitWitnessTag finish_witness_tag(const std::string& sk, const std::string& scope,
    std::uint32_t rows, std::uint32_t cols,
    const std::vector<verilora_sha256::Digest>& chunks);
}  // namespace detail

UnitWitnessTag unit_witness_tag(const std::string& sk, const std::string& scope,
    std::uint32_t rows, std::uint32_t cols,
    const std::function<void(std::size_t, std::size_t, std::uint8_t*)>& read_chunk);
std::string unit_witness_row_key(const std::string& sk, const UnitWitnessTag& tag);

// Domain-separated storage-free PRF into BLS12-381 Fr (VLUNIT v1.2 Section 2.1):
//   h0 = HMAC-SHA256(sk, "VeriLoRA-PRF-v1|" || tag || "|" || ctx || 0x00)
//   h1 = HMAC-SHA256(sk, "VeriLoRA-PRF-v1|" || tag || "|" || ctx || 0x01)
//   out = uint512_be(h0 || h1) mod r.
// Throws UnitProofError("ERR_BOUNDS", ...) if `sk` is empty or `tag` is empty /
// contains '|' or non-ASCII bytes.
UnitFr unit_prf_fr(const std::string& sk,
                   const std::string& tag,
                   const std::string& ctx);

// Structured little-endian context builders (VLUNIT v1.2 Section 2.1).
std::string unit_prf_ctx_ext_base(const std::array<std::uint8_t, 32>& model_digest,
                                  std::uint32_t layer,
                                  std::uint32_t role,
                                  std::uint32_t row);

std::string unit_prf_ctx_ext_state(std::uint64_t step_id,
                                   std::uint32_t layer,
                                   std::uint32_t role,
                                   std::uint32_t row);

std::string unit_prf_ctx_ext_grad(std::uint64_t step_id,
                                  std::uint32_t unit_id,
                                  std::uint32_t layer,
                                  std::uint32_t role,
                                  std::uint32_t row);

std::string unit_prf_ctx_ext_data(const std::array<std::uint8_t, 32>& dataset_digest,
                                  std::uint32_t row);

std::string unit_prf_ctx_row_inter(std::uint64_t step_id,
                                   std::uint32_t unit_id,
                                   std::uint32_t tid,
                                   std::uint32_t row);

std::string unit_prf_ctx_row_inline_inv(std::uint64_t step_id,
                                        std::uint32_t unit_id,
                                        std::uint32_t seq_idx,
                                        std::uint32_t sub_id,
                                        std::uint32_t row);

std::string unit_prf_ctx_ipa_eph(const std::array<std::uint8_t, 32>& fs_state,
                                 const std::string& kind,
                                 std::uint32_t k);

// Batch row-blinder derivation helpers (derive rows [0..rows-1]).
std::vector<UnitFr> unit_derive_base_blinders(const std::string& sk,
                                              const std::array<std::uint8_t, 32>& model_digest,
                                              std::uint32_t layer,
                                              std::uint32_t role,
                                              std::uint32_t rows);

std::vector<UnitFr> unit_derive_state_blinders(const std::string& sk,
                                               std::uint64_t step_id,
                                               std::uint32_t layer,
                                               std::uint32_t role,
                                               std::uint32_t rows);

std::vector<UnitFr> unit_derive_grad_blinders(const std::string& sk,
                                              std::uint64_t step_id,
                                              std::uint32_t unit_id,
                                              std::uint32_t layer,
                                              std::uint32_t role,
                                              std::uint32_t rows);

std::vector<UnitFr> unit_derive_data_blinders(const std::string& sk,
                                              const std::array<std::uint8_t, 32>& dataset_digest,
                                              std::uint32_t rows);

std::vector<UnitFr> unit_derive_inter_blinders(const std::string& sk,
                                               std::uint64_t step_id,
                                               std::uint32_t unit_id,
                                               std::uint32_t tid,
                                               std::uint32_t rows);

std::vector<UnitFr> unit_derive_inline_inv_blinders(const std::string& sk,
                                                    std::uint64_t step_id,
                                                    std::uint32_t unit_id,
                                                    std::uint32_t seq_idx,
                                                    std::uint32_t sub_id,
                                                    std::uint32_t rows);

// Read a secret blinding key from disk (non-empty, <= 4096 bytes).
std::string unit_read_blinding_key_file(const std::string& path);

}  // namespace verilora_unit

#endif
