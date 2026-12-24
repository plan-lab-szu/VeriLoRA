#include "legacy-opening-cpu.hpp"
#include "opening-trace.cuh"

#include <cstdint>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using verilora_legacy_cpu::LegacyFr;
using verilora_legacy_cpu::LegacyTranscriptCpu;
using verilora_legacy_cpu::format_fr;

std::string read_bytes(std::istream& in, std::size_t size) {
    std::string out(size, '\0');
    if (size) in.read(&out[0], static_cast<std::streamsize>(size));
    if (!in) throw std::runtime_error("transcript trace truncated");
    return out;
}

std::uint32_t read_u32(std::istream& in) {
    const std::string bytes = read_bytes(in, 4);
    std::uint32_t value = 0;
    for (unsigned i = 0; i < 4; ++i)
        value |= static_cast<std::uint32_t>(
            static_cast<unsigned char>(bytes[i])) << (8 * i);
    return value;
}

void check_hex(const std::string& value) {
    if (value.size() != 64)
        throw std::runtime_error("invalid transcript trace digest");
    for (char c : value)
        if (!((c >= '0' && c <= '9') || (c >= 'a' && c <= 'f')))
            throw std::runtime_error("invalid transcript trace digest");
}

std::uint32_t parse_length(const std::string& value) {
    if (value.empty())
        throw std::runtime_error("invalid challenge length");
    std::uint64_t result = 0;
    for (char c : value) {
        if (c < '0' || c > '9')
            throw std::runtime_error("invalid challenge length");
        result = result * 10 + static_cast<unsigned>(c - '0');
        if (result > (1U << 20))
            throw std::runtime_error("challenge length too large");
    }
    if (std::to_string(result) != value)
        throw std::runtime_error("noncanonical challenge length");
    return static_cast<std::uint32_t>(result);
}

}  // namespace

int main(int argc, char** argv) {
    const bool check_update = argc == 3 &&
        std::string(argv[2]) == "--check-update";
    const bool check_openings = check_update || (argc == 3 &&
        std::string(argv[2]) == "--check-openings");
    if (argc != 2 && !check_openings) {
        std::cerr << "usage: verilora-replay-transcript TRACE "
                     "[--check-openings|--check-update]\n";
        return 2;
    }
    try {
        std::ifstream in(argv[1], std::ios::binary);
        if (!in) throw std::runtime_error("transcript trace could not be opened");
        const std::string magic = read_bytes(in, 8);
        if (magic != std::string("VLTRCE\1\0", 8))
            throw std::runtime_error("transcript trace version mismatch");
        const std::string initial_state = read_bytes(in, 64);
        check_hex(initial_state);
        LegacyTranscriptCpu transcript;
        if (initial_state != transcript.state_hex())
            throw std::runtime_error("transcript trace initial state mismatch");
        OpeningTraceVerifier opening_verifier;
        UpdateTraceVerifier update_verifier;

        enum Phase { Normal, AwaitLength, AwaitResponses } phase = Normal;
        std::string request;
        std::vector<LegacyFr> expected;
        std::size_t response_index = 0;
        std::uint64_t events = 0;
        for (;;) {
            const int kind = in.get();
            if (kind == std::char_traits<char>::eof())
                throw std::runtime_error("transcript trace footer missing");
            if (kind == 255) {
                if (phase != Normal)
                    throw std::runtime_error("incomplete challenge in trace");
                if (check_openings) opening_verifier.finish();
                if (check_update) update_verifier.finish(opening_verifier);
                const std::string footer = read_bytes(in, 64);
                check_hex(footer);
                if (footer != transcript.state_hex())
                    throw std::runtime_error("transcript trace digest mismatch");
                if (in.peek() != std::char_traits<char>::eof())
                    throw std::runtime_error("transcript trace has trailing bytes");
                std::cout << (check_update
                    ? "TRANSCRIPT_UPDATE_ACCEPT openings=" +
                        std::to_string(opening_verifier.verified_count() +
                                       update_verifier.verified_count()) +
                        " update=1 "
                    : check_openings
                    ? "TRANSCRIPT_OPENINGS_ACCEPT openings=" +
                        std::to_string(opening_verifier.verified_count()) + " "
                    : "TRANSCRIPT_TRACE_ACCEPT ")
                          << "events=" << events
                          << " transcript_digest=0x" << footer << '\n';
                return 0;
            }
            if (kind != 1)
                throw std::runtime_error("invalid transcript trace record");
            const std::uint32_t tag_len = read_u32(in);
            const std::uint32_t value_len = read_u32(in);
            if (!tag_len || tag_len > 1024 || value_len > (1U << 20))
                throw std::runtime_error("invalid transcript trace event length");
            const std::string tag = read_bytes(in, tag_len);
            const std::string value = read_bytes(in, value_len);

            if (tag == "challenge.request") {
                if (phase != Normal)
                    throw std::runtime_error("nested challenge request");
                request = value;
                phase = AwaitLength;
                transcript.absorb(tag, value);
            } else if (tag == "challenge.length") {
                if (phase != AwaitLength)
                    throw std::runtime_error("unexpected challenge length");
                const std::uint32_t count = parse_length(value);
                transcript.absorb(tag, value);
                expected = transcript.challenge_vec(request, count);
                if (check_openings)
                    opening_verifier.on_challenge(request, expected);
                if (check_update)
                    update_verifier.on_challenge(request, expected);
                response_index = 0;
                phase = count ? AwaitResponses : Normal;
            } else if (tag.compare(0, 19, "challenge.response.") == 0) {
                if (phase != AwaitResponses ||
                    tag != "challenge.response." +
                        std::to_string(response_index) ||
                    value != format_fr(expected[response_index]))
                    throw std::runtime_error("challenge response mismatch");
                transcript.absorb(tag, value);
                if (++response_index == expected.size()) phase = Normal;
            } else {
                if (phase != Normal)
                    throw std::runtime_error("missing challenge response");
                transcript.absorb(tag, value);
            }
            if (check_openings) opening_verifier.on_event(tag, value);
            if (check_update) update_verifier.on_event(tag, value);
            ++events;
        }
    } catch (const std::exception& error) {
        std::cout << "TRANSCRIPT_TRACE_REJECT " << error.what() << '\n';
        return 2;
    }
}
