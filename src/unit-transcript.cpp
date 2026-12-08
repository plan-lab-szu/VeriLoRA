#include "unit-transcript.hpp"

#include "sha256.hpp"

#include <cstring>
#include <limits>

namespace verilora_unit {
namespace {

constexpr const char* kDomain = "VeriLoRA-UnitProof-FS-v1";

inline void append_u32_le(std::string& dst, std::uint32_t v) {
    dst.push_back(static_cast<char>(v & 0xffU));
    dst.push_back(static_cast<char>((v >> 8) & 0xffU));
    dst.push_back(static_cast<char>((v >> 16) & 0xffU));
    dst.push_back(static_cast<char>((v >> 24) & 0xffU));
}

}  // namespace

UnitTranscript::UnitTranscript() {
    state_ = verilora_sha256::hash(kDomain);
    counter_ = 0;
    absorb("domain", kDomain);
}

void UnitTranscript::absorb(const std::string& tag_ascii,
                            const std::uint8_t* val_bytes,
                            std::size_t val_len) {
    if (tag_ascii.size() > std::numeric_limits<std::uint32_t>::max() ||
        val_len > std::numeric_limits<std::uint32_t>::max()) {
        throw UnitProofError("ERR_BOUNDS", "transcript absorb length overflow");
    }
    std::string buf;
    buf.reserve(32 + 1 + 4 + tag_ascii.size() + 4 + val_len);
    buf.append(reinterpret_cast<const char*>(state_.data()), 32);
    buf.push_back(static_cast<char>(0x01));
    append_u32_le(buf, static_cast<std::uint32_t>(tag_ascii.size()));
    buf.append(tag_ascii);
    append_u32_le(buf, static_cast<std::uint32_t>(val_len));
    if (val_len > 0) {
        buf.append(reinterpret_cast<const char*>(val_bytes), val_len);
    }
    state_ = verilora_sha256::hash(buf);
}

void UnitTranscript::absorb(const std::string& tag_ascii,
                            const std::string& val_bytes) {
    absorb(tag_ascii,
           reinterpret_cast<const std::uint8_t*>(val_bytes.data()),
           val_bytes.size());
}

void UnitTranscript::absorb_u8(const std::string& tag_ascii, std::uint8_t v) {
    absorb(tag_ascii, &v, 1);
}

void UnitTranscript::absorb_u16_le(const std::string& tag_ascii,
                                   std::uint16_t v) {
    std::uint8_t b[2] = {
        static_cast<std::uint8_t>(v & 0xffU),
        static_cast<std::uint8_t>((v >> 8) & 0xffU)};
    absorb(tag_ascii, b, 2);
}

void UnitTranscript::absorb_u32_le(const std::string& tag_ascii,
                                   std::uint32_t v) {
    std::uint8_t b[4] = {
        static_cast<std::uint8_t>(v & 0xffU),
        static_cast<std::uint8_t>((v >> 8) & 0xffU),
        static_cast<std::uint8_t>((v >> 16) & 0xffU),
        static_cast<std::uint8_t>((v >> 24) & 0xffU)};
    absorb(tag_ascii, b, 4);
}

void UnitTranscript::absorb_i32_le(const std::string& tag_ascii,
                                   std::int32_t v) {
    absorb_u32_le(tag_ascii, static_cast<std::uint32_t>(v));
}

void UnitTranscript::absorb_fr(const std::string& tag_ascii, const UnitFr& v) {
    std::uint8_t b[32];
    fr_to_bytes_le32(v, b);
    absorb(tag_ascii, b, 32);
}

void UnitTranscript::absorb_fr_vec(const std::string& tag_ascii,
                                   const std::vector<UnitFr>& vec) {
    std::vector<std::uint8_t> buf(vec.size() * 32);
    for (std::size_t i = 0; i < vec.size(); ++i) {
        fr_to_bytes_le32(vec[i], buf.data() + i * 32);
    }
    absorb(tag_ascii, buf.data(), buf.size());
}

void UnitTranscript::absorb_g1_aff96(const std::string& tag_ascii,
                                     const UnitG1Affine& p) {
    std::uint8_t b[96];
    g1_to_bytes_aff96(p, b);
    absorb(tag_ascii, b, 96);
}

void UnitTranscript::absorb_g1_pair_aff96(const std::string& tag_ascii,
                                          const UnitG1Affine& a,
                                          const UnitG1Affine& b) {
    std::uint8_t buf[192];
    g1_to_bytes_aff96(a, buf);
    g1_to_bytes_aff96(b, buf + 96);
    absorb(tag_ascii, buf, 192);
}

std::vector<UnitFr> UnitTranscript::challenge(const std::string& tag_ascii,
                                              std::size_t count) {
    if (count > std::numeric_limits<std::uint32_t>::max()) {
        throw UnitProofError("ERR_BOUNDS", "challenge count overflow");
    }
    const std::string req = tag_ascii + "." + std::to_string(counter_);
    ++counter_;
    absorb("challenge.request", req);
    absorb_u32_le("challenge.length", static_cast<std::uint32_t>(count));

    const std::array<std::uint8_t, 32> base_state = state_;
    std::vector<UnitFr> out;
    out.reserve(count);
    for (std::size_t i = 0; i < count; ++i) {
        std::string base;
        base.reserve(32 + 1 + 4 + req.size() + 4 + 1);
        base.append(reinterpret_cast<const char*>(base_state.data()), 32);
        base.push_back(static_cast<char>(0x02));
        append_u32_le(base, static_cast<std::uint32_t>(req.size()));
        base.append(req);
        append_u32_le(base, static_cast<std::uint32_t>(i));

        std::string in0 = base;
        in0.push_back(static_cast<char>(0x00));
        std::string in1 = base;
        in1.push_back(static_cast<char>(0x01));

        const verilora_sha256::Digest d0 = verilora_sha256::hash(in0);
        const verilora_sha256::Digest d1 = verilora_sha256::hash(in1);
        std::uint8_t wide[64];
        std::memcpy(wide, d0.data(), 32);
        std::memcpy(wide + 32, d1.data(), 32);
        out.push_back(fr_from_wide_be64(wide));
    }
    for (std::size_t i = 0; i < count; ++i) {
        absorb_fr("challenge.response." + std::to_string(i), out[i]);
    }
    return out;
}

UnitFr UnitTranscript::challenge_one(const std::string& tag_ascii) {
    return challenge(tag_ascii, 1)[0];
}

std::string UnitTranscript::digest_hex() const {
    return verilora_sha256::hex(state_);
}

}  // namespace verilora_unit
