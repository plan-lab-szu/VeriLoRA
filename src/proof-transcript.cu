#include "proof-transcript.cuh"
#include "polynomial.cuh"
#include "sha256.hpp"

#include <algorithm>
#include <cstdlib>
#include <fstream>
#include <sstream>
#include <stdexcept>

namespace {

ProofTranscript* active_transcript = nullptr;
ProofTranscript* trace_owner = nullptr;
std::ofstream trace_file;
std::uint64_t challenge_counter = 0;

std::string sha256_hex(const std::string& input) {
    return verilora_sha256::hex(verilora_sha256::hash(input));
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
    const auto first = verilora_sha256::hash(input + "|wide|0");
    const auto second = verilora_sha256::hash(input + "|wide|1");
    // Same scalar modulus as blstrs__scalar__Scalar_P, little-endian limbs.
    const std::uint32_t modulus[8] = {1, 4294967295U, 4294859774U,
        1404937218U, 161601541U, 859428872U, 698187080U,
        1944954707U};
    std::uint32_t remainder[9] = {};
    for (unsigned block = 0; block < 2; ++block) {
        const auto& digest = block == 0 ? first : second;
        for (std::uint8_t byte : digest) {
            for (int bit = 7; bit >= 0; --bit) {
                std::uint64_t carry = (byte >> bit) & 1U;
                for (unsigned limb = 0; limb < 9; ++limb) {
                    const std::uint64_t shifted =
                        (static_cast<std::uint64_t>(remainder[limb]) << 1) |
                        carry;
                    remainder[limb] = static_cast<std::uint32_t>(shifted);
                    carry = shifted >> 32;
                }
                bool reduce = remainder[8] != 0;
                if (!reduce) {
                    reduce = true;
                    for (int limb = 7; limb >= 0; --limb) {
                        if (remainder[limb] != modulus[limb]) {
                            reduce = remainder[limb] > modulus[limb];
                            break;
                        }
                    }
                }
                if (reduce) {
                    std::uint64_t borrow = 0;
                    for (unsigned limb = 0; limb < 8; ++limb) {
                        const std::uint64_t subtrahend =
                            static_cast<std::uint64_t>(modulus[limb]) + borrow;
                        const std::uint64_t old = remainder[limb];
                        remainder[limb] = static_cast<std::uint32_t>(
                            old - subtrahend);
                        borrow = old < subtrahend;
                    }
                    remainder[8] -= static_cast<std::uint32_t>(borrow);
                }
            }
        }
    }
    Fr_t out{};
    for (unsigned limb = 0; limb < 8; ++limb)
        out.val[limb] = remainder[limb];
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

void ProofTranscript::start_trace(const std::string& path) {
    if (trace_owner || path.empty())
        throw std::runtime_error("invalid transcript trace path");
    trace_file.open(path, std::ios::binary | std::ios::trunc);
    if (!trace_file)
        throw std::runtime_error("transcript trace could not be created");
    const unsigned char magic[8] = {'V', 'L', 'T', 'R', 'C', 'E', 1, 0};
    trace_file.write(reinterpret_cast<const char*>(magic), sizeof(magic));
    trace_file.write(state_hex.data(), state_hex.size());
    if (!trace_file)
        throw std::runtime_error("transcript trace header write failed");
    trace_owner = this;
}

void ProofTranscript::finish_trace() {
    if (!trace_owner) return;
    if (trace_owner != this)
        throw std::runtime_error("different transcript owns trace");
    trace_file.put(static_cast<char>(255));
    trace_file.write(state_hex.data(), state_hex.size());
    trace_file.close();
    trace_owner = nullptr;
    if (!trace_file)
        throw std::runtime_error("transcript trace footer write failed");
}

void ProofTranscript::absorb(const std::string& tag,
                             const std::string& value) {
    state_hex = sha256_hex(state_hex + "|absorb|" + tag + "|" + value);
    if (trace_owner == this) {
        if (tag.size() > 1024 || value.size() > (1U << 20))
            throw std::runtime_error("transcript trace event too large");
        trace_file.put(static_cast<char>(1));
        const std::uint32_t lengths[2] = {
            static_cast<std::uint32_t>(tag.size()),
            static_cast<std::uint32_t>(value.size())};
        for (std::uint32_t length : lengths)
            for (unsigned i = 0; i < 4; ++i)
                trace_file.put(static_cast<char>(length >> (8 * i)));
        trace_file.write(tag.data(), tag.size());
        trace_file.write(value.data(), value.size());
        if (!trace_file)
            throw std::runtime_error("transcript trace event write failed");
    }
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

void proof_transcript_absorb_poly(const std::string& tag,
                                 const Polynomial& value) {
    ProofTranscript& transcript = active();
    transcript.absorb_uint(tag + ".degree", value.getDegree());
    const std::vector<Fr_t> coefficients = value.coefficients();
    for (uint i = 0; i < coefficients.size(); ++i)
        transcript.absorb_fr(tag + ".coefficient." + std::to_string(i),
                             coefficients[i]);
}

void proof_transcript_absorb_tensor(const std::string& tag,
                                   const FrTensor& value) {
    ProofTranscript& transcript = active();
    transcript.absorb_uint(tag + ".size", value.size);
    const uint chunk_size = 4096;
    std::vector<Fr_t> chunk(chunk_size);
    for (uint offset = 0; offset < value.size; offset += chunk_size) {
        const uint count = std::min(chunk_size, value.size - offset);
        const cudaError_t status = cudaMemcpy(
            chunk.data(), value.gpu_data + offset, count * sizeof(Fr_t),
            cudaMemcpyDeviceToHost);
        if (status != cudaSuccess)
            throw std::runtime_error("transcript tensor copy failed");
        const std::string bytes(reinterpret_cast<const char*>(chunk.data()),
                                count * sizeof(Fr_t));
        transcript.absorb(tag + ".chunk." + std::to_string(offset / chunk_size),
                          sha256_hex(bytes));
    }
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
