#pragma once

// Prototype: program/site-bound typed frame images. The host remains
// responsible for executing bytecode and tracking the pending request.
#include "typed_result_frame.hpp"

namespace cards::r1::results {

inline constexpr std::size_t max_program_instructions = 4096;

struct ProgramIdentity {
    Word first = 0;
    Word second = 0;
    constexpr bool valid() const noexcept { return first || second; }
    constexpr bool operator==(const ProgramIdentity&) const = default;
};

struct ResumeSite {
    std::size_t choice_pc = 0;
    std::size_t resume_pc = 0;
    SuspensionSite frame{};
};

struct ProgramSites {
    ProgramIdentity identity{};
    Word layout_fingerprint = 0;
    std::size_t main_size = 0; // Includes halt; excludes query fragments.
    std::span<const ResumeSite> sites{};

    constexpr bool valid_for(const Layout& layout) const noexcept {
        if (!identity.valid() || !layout.valid_for(max_words)
            || layout_fingerprint != layout.fingerprint()
            || !main_size || main_size > max_program_instructions
            || sites.size() >= main_size) return false;
        std::size_t previous_resume = 0;
        for (auto site : sites) {
            if (site.choice_pc < previous_resume || site.choice_pc >= main_size - 1
                || site.resume_pc != site.choice_pc + 1 || !site.frame.valid_for(layout))
                return false;
            previous_resume = site.resume_pc;
        }
        return true;
    }
};

template<std::size_t N>
struct BoundContinuation {
    ProgramIdentity program{};
    std::size_t site_index = 0;
    std::size_t resume_pc = 0;
    FrameImage<N> image{};
};

template<std::size_t N>
constexpr std::optional<BoundContinuation<N>> capture_continuation(
        const Frame<N>& frame, const ProgramSites& program,
        std::size_t site_index, std::size_t choice_pc) noexcept {
    if (!program.valid_for(frame.layout()) || site_index >= program.sites.size())
        return std::nullopt;
    const auto& site = program.sites[site_index];
    if (choice_pc != site.choice_pc) return std::nullopt;
    const auto image = frame.capture(site.frame);
    if (!image) return std::nullopt;
    return BoundContinuation<N>{program.identity, site_index, site.resume_pc, *image};
}

// Accept a response only at the host's expected program/site/PC. Validation
// precedes mutation; a typed binary result is assigned only after restoring
// the snapshot. This is not a one-shot request token or authentication.
template<std::size_t N>
constexpr bool resume_continuation(
        Frame<N>& frame, const ProgramSites& program,
        std::size_t site_index, std::size_t resume_pc,
        const BoundContinuation<N>& saved,
        std::optional<bool> result = std::nullopt) noexcept {
    if (!program.valid_for(frame.layout()) || site_index >= program.sites.size()
        || saved.program != program.identity || saved.site_index != site_index)
        return false;
    const auto& site = program.sites[site_index];
    if (resume_pc != site.resume_pc || saved.resume_pc != resume_pc
        || result.has_value() != (site.frame.result_slot >= 0))
        return false;
    if (!frame.restore(saved.image, site.frame)) return false;
    // valid_for guarantees that a nonnegative slot is a boolean slot.
    if (result.has_value())
        return frame.store_boolean(static_cast<std::size_t>(site.frame.result_slot), *result);
    return true;
}

} // namespace cards::r1::results
