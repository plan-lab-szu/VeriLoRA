#ifndef VERILORA_UNIT_TRANSCRIPT_HPP
#define VERILORA_UNIT_TRANSCRIPT_HPP

#include "unit-bls12-381.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace verilora_unit {

// Pure-CPU implementation of VeriLoRA-UnitProof-FS-v1 (VLUNIT v1.0 Section 7.1).
// Raw 32-byte SHA-256 state with length-prefixed domain separation; zero env bypasses.
class UnitTranscript {
 public:
    UnitTranscript();

    void absorb(const std::string& tag_ascii,
                const std::uint8_t* val_bytes,
                std::size_t val_len);
    void absorb(const std::string& tag_ascii, const std::string& val_bytes);

    void absorb_u8(const std::string& tag_ascii, std::uint8_t v);
    void absorb_u16_le(const std::string& tag_ascii, std::uint16_t v);
    void absorb_u32_le(const std::string& tag_ascii, std::uint32_t v);
    void absorb_i32_le(const std::string& tag_ascii, std::int32_t v);
    void absorb_fr(const std::string& tag_ascii, const UnitFr& v);
    void absorb_fr_vec(const std::string& tag_ascii,
                       const std::vector<UnitFr>& vec);
    void absorb_g1_aff96(const std::string& tag_ascii, const UnitG1Affine& p);
    void absorb_g1_pair_aff96(const std::string& tag_ascii,
                              const UnitG1Affine& a,
                              const UnitG1Affine& b);

    std::vector<UnitFr> challenge(const std::string& tag_ascii,
                                  std::size_t count);
    UnitFr challenge_one(const std::string& tag_ascii);

    const std::array<std::uint8_t, 32>& state() const noexcept { return state_; }
    std::uint64_t counter() const noexcept { return counter_; }
    std::string digest_hex() const;

 private:
    std::array<std::uint8_t, 32> state_{};
    std::uint64_t counter_ = 0;
};

}  // namespace verilora_unit

#endif
