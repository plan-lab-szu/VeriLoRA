#include "proof-transcript.cuh"

#include <iostream>
#include <stdexcept>

int main(int argc, char** argv) {
    if (argc != 2) {
        std::cerr << "usage: write-transcript-trace TRACE\n";
        return 1;
    }
    try {
        ProofTranscript transcript;
        transcript.start_trace(argv[1]);
        proof_transcript_activate(transcript);
        proof_transcript_absorb("public", "fixed");
        const auto first = random_vec(3);
        proof_transcript_absorb_fr("prover.message", first[0]);
        const auto second = random_vec(2);
        proof_transcript_absorb_fr("prover.final", second[1]);
        const std::string digest = transcript.digest_hex();
        transcript.finish_trace();
        proof_transcript_deactivate();
        std::cout << "TRANSCRIPT_TRACE_PROVER_ACCEPT transcript_digest="
                  << digest << '\n';
        return 0;
    } catch (const std::exception& error) {
        proof_transcript_deactivate();
        std::cerr << error.what() << '\n';
        return 1;
    }
}
