#include "proof-transcript.cuh"

#include <cstdlib>
#include <iomanip>
#include <openssl/sha.h>
#include <sstream>
#include <stdexcept>

namespace {

ProofTranscript* active_transcript = nullptr;
std::uint64_t challenge_counter = 0;

std::string sha256_hex(const std::string& input) {
    unsigned char digest[SHA256_DIGEST_LENGTH];
    SHA256(reinterpret_cast<const unsigned char*>(input.data()), input.size(),
           digest);
    std::ostringstream os;
    os << std::hex << std::setfill('0');
    for (uint i = 0; i < SHA256_DIGEST_LENGTH; ++i)
        os << std::setw(2) << static_cast<unsigned int>(digest[i]);
    return os.str();
}

std::string to_string_fr(const Fr_t& value) {
    std::ostringstream os;
    os << value;
    return os.str();
}

std::string to_string_g1(const G1Jacobian_t& value) {
    std::ostringstream os;
    os << value;
    return os.str();
}

Fr_t scalar_from_sha256_block(const std::string& input) {
    unsigned char digest[SHA256_DIGEST_LENGTH];
    SHA256(reinterpret_cast<const unsigned char*>(input.data()), input.size(),
           digest);
    Fr_t out{};
    for (uint i = 0; i < 8; ++i) {
        out.val[i] = static_cast<uint>(digest[4 * i]) |
            (static_cast<uint>(digest[4 * i + 1]) << 8) |
            (static_cast<uint>(digest[4 * i + 2]) << 16) |
            (static_cast<uint>(digest[4 * i + 3]) << 24);
    }
    out.val[7] %= 1944954707;
    return out;
}

ProofTranscript& active() {
    if (!active_transcript)
        throw std::runtime_error("proof transcript is not active");
    return *active_transcript;
}

}  // namespace

ProofTranscript::ProofTranscript()
    : state_hex(sha256_hex("VeriLoRA-ZK-Training-FiatShamir-v1")) {
    absorb("domain", "VeriLoRA-ZK-Training-FiatShamir-v1");
    const char* root = std::getenv("VERILORA_FS_ROOT");
    if (root && *root) absorb("verilora.fs_root", std::string(root));
}

void ProofTranscript::absorb(const std::string& tag,
                             const std::string& value) {
    state_hex = sha256_hex(state_hex + "|absorb|" + tag + "|" + value);
}

void ProofTranscript::absorb_uint(const std::string& tag, uint value) {
    absorb(tag, std::to_string(value));
}

void ProofTranscript::absorb_fr(const std::string& tag, const Fr_t& value) {
    absorb(tag, to_string_fr(value));
}

void ProofTranscript::absorb_g1(const std::string& tag,
                                const G1Jacobian_t& value) {
    absorb(tag, to_string_g1(value));
}

std::vector<Fr_t> ProofTranscript::challenge_vec(const std::string& tag,
                                                 uint len) const {
    std::vector<Fr_t> out;
    out.reserve(len);
    for (uint i = 0; i < len; ++i) {
        out.push_back(scalar_from_sha256_block(
            state_hex + "|challenge|" + tag + "|" + std::to_string(i)));
    }
    return out;
}

std::string ProofTranscript::digest_hex() const {
    return "0x" + state_hex;
}

void proof_transcript_activate(ProofTranscript& transcript) {
    if (active_transcript && active_transcript != &transcript)
        throw std::runtime_error(
            "a different proof transcript is already active");
    active_transcript = &transcript;
    challenge_counter = 0;
}

void proof_transcript_deactivate() {
    active_transcript = nullptr;
    challenge_counter = 0;
}

bool proof_transcript_is_active() { return active_transcript != nullptr; }

void proof_transcript_absorb(const std::string& tag, const std::string& value) {
    active().absorb(tag, value);
}

void proof_transcript_absorb_uint(const std::string& tag, uint value) {
    active().absorb_uint(tag, value);
}

void proof_transcript_absorb_fr(const std::string& tag, const Fr_t& value) {
    active().absorb_fr(tag, value);
}

void proof_transcript_absorb_g1(const std::string& tag,
                             const G1Jacobian_t& value) {
    active().absorb_g1(tag, value);
}

std::vector<Fr_t> proof_transcript_challenge_vec(const std::string& tag,
                                              uint len) {
    ProofTranscript& transcript = active();
    const std::string request = tag + "." +
        std::to_string(challenge_counter++);
    transcript.absorb("challenge.request", request);
    transcript.absorb_uint("challenge.length", len);
    std::vector<Fr_t> out = transcript.challenge_vec(request, len);
    for (uint i = 0; i < out.size(); ++i)
        transcript.absorb_fr("challenge.response." + std::to_string(i),
                             out[i]);
    return out;
}
