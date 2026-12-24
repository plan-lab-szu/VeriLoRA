#ifndef VERILORA_UNIT_TIMING_HPP
#define VERILORA_UNIT_TIMING_HPP

#include <array>
#include <chrono>
#include <cstdint>
#include <iomanip>
#include <ostream>
#include <string>

namespace verilora_unit {

// Stage S4 T4.4 fine-grained timing matrix:
//   Phases:     embed, forward, loss, backward
//   Categories: witness, sumcheck, lookup, commit, opening, hash, transfer
enum UnitTimingPhase : std::uint8_t {
    kPhaseEmbed = 0U,
    kPhaseForward = 1U,
    kPhaseLoss = 2U,
    kPhaseBackward = 3U,
    kPhaseCount = 4U,
};

enum UnitTimingCategory : std::uint8_t {
    kCatWitness = 0U,
    kCatSumcheck = 1U,
    kCatLookup = 2U,
    kCatCommit = 3U,
    kCatOpening = 4U,
    kCatHash = 5U,
    kCatTransfer = 6U,
    kCatCount = 7U,
};

struct UnitTimingBreakdown {
    double matrix_s[kPhaseCount][kCatCount]{};
    UnitTimingPhase current_phase = kPhaseForward;

    void reset() noexcept {
        for (std::uint8_t p = 0U; p < kPhaseCount; ++p) {
            for (std::uint8_t c = 0U; c < kCatCount; ++c) {
                matrix_s[p][c] = 0.0;
            }
        }
        current_phase = kPhaseForward;
    }

    void set_phase(UnitTimingPhase p) noexcept { current_phase = p; }

    void add(UnitTimingPhase p, UnitTimingCategory c, double dt_s) noexcept {
        if (p < kPhaseCount && c < kCatCount && dt_s > 0.0) {
            matrix_s[p][c] += dt_s;
        }
    }

    void add_current(UnitTimingCategory c, double dt_s) noexcept {
        add(current_phase, c, dt_s);
    }

    double phase_total(UnitTimingPhase p) const noexcept {
        double s = 0.0;
        for (std::uint8_t c = 0U; c < kCatCount; ++c) s += matrix_s[p][c];
        return s;
    }

    double category_total(UnitTimingCategory c) const noexcept {
        double s = 0.0;
        for (std::uint8_t p = 0U; p < kPhaseCount; ++p) s += matrix_s[p][c];
        return s;
    }

    static const char* phase_name(std::uint8_t p) noexcept {
        static const char* kNames[kPhaseCount] = {"embed", "forward", "loss", "backward"};
        return (p < kPhaseCount) ? kNames[p] : "unknown";
    }

    static const char* category_name(std::uint8_t c) noexcept {
        static const char* kNames[kCatCount] = {
            "witness", "sumcheck", "lookup", "commit", "opening", "hash", "transfer"};
        return (c < kCatCount) ? kNames[c] : "unknown";
    }

    // Emit JSON object fragment (indented by `indent`, no private witness fields).
    void write_json_fields(std::ostream& os, const std::string& indent = "  ") const {
        os << indent << "\"by_phase_s\": {\n";
        for (std::uint8_t p = 0U; p < kPhaseCount; ++p) {
            os << indent << "  \"" << phase_name(p) << "\": " << phase_total(static_cast<UnitTimingPhase>(p));
            if (p + 1U < kPhaseCount) os << ",";
            os << "\n";
        }
        os << indent << "},\n";
        os << indent << "\"by_category_s\": {\n";
        for (std::uint8_t c = 0U; c < kCatCount; ++c) {
            os << indent << "  \"" << category_name(c) << "\": "
               << category_total(static_cast<UnitTimingCategory>(c));
            if (c + 1U < kCatCount) os << ",";
            os << "\n";
        }
        os << indent << "},\n";
        os << indent << "\"phase_x_category_s\": {\n";
        for (std::uint8_t p = 0U; p < kPhaseCount; ++p) {
            os << indent << "  \"" << phase_name(p) << "\": {";
            for (std::uint8_t c = 0U; c < kCatCount; ++c) {
                if (c > 0U) os << ", ";
                os << "\"" << category_name(c) << "\": " << matrix_s[p][c];
            }
            os << "}";
            if (p + 1U < kPhaseCount) os << ",";
            os << "\n";
        }
        os << indent << "}";
    }
};

class UnitScopedTimer {
   public:
    UnitScopedTimer(UnitTimingBreakdown* tb, UnitTimingCategory cat) noexcept
        : tb_(tb),
          phase_(tb ? tb->current_phase : kPhaseForward),
          cat_(cat),
          t0_(tb ? std::chrono::steady_clock::now()
                 : std::chrono::steady_clock::time_point{}) {}

    UnitScopedTimer(UnitTimingBreakdown* tb, UnitTimingPhase phase,
                    UnitTimingCategory cat) noexcept
        : tb_(tb),
          phase_(phase),
          cat_(cat),
          t0_(tb ? std::chrono::steady_clock::now()
                 : std::chrono::steady_clock::time_point{}) {}

    ~UnitScopedTimer() noexcept {
        if (tb_ != nullptr) {
            const double dt =
                std::chrono::duration<double>(std::chrono::steady_clock::now() - t0_).count();
            tb_->add(phase_, cat_, dt);
        }
    }

   private:
    UnitTimingBreakdown* tb_;
    UnitTimingPhase phase_;
    UnitTimingCategory cat_;
    std::chrono::steady_clock::time_point t0_;
};

}  // namespace verilora_unit

#endif
