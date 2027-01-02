#pragma once

// Experimental adapter for the existing scalar bytecode evaluator. The
// installed runtime does not use this session or change its position ABI.
#include "bound_continuation.hpp"
#include "semantic_vm.hpp"

namespace cards::r1::results {

static_assert(max_slots == lexical_slots && semantic_local_capacity == lexical_slots);

// Verify the compiler-produced descriptor pair at the interpreter boundary.
// The code and descriptors must be immutable and generated together; this
// checks their structural agreement, not cryptographic content authenticity.
constexpr bool scalar_sites_match(const Program& code, const Layout& layout,
                                  const ProgramSites& program) noexcept {
    if (!program.valid_for(layout) || code.locals < 0 || code.locals > max_slots
        || code.code.size() < program.main_size || code.code.size() > max_program_instructions
        || code.can_suspend != !program.sites.empty()) return false;
    const auto available = (Mask{1} << code.locals) - 1;
    if ((code.persistent_locals & ~available) || (code.binary_locals & ~code.persistent_locals))
        return false;
    Mask used = 0;
    for (auto site : program.sites) {
        used |= site.frame.live_mask;
        if (site.frame.result_slot >= 0)
            used |= slot_bit(static_cast<std::size_t>(site.frame.result_slot));
    }
    if (used != layout.occupied() || (used & ~static_cast<Mask>(code.persistent_locals)))
        return false;
    for (std::size_t slot = 0; slot < slot_count; ++slot) {
        const auto kind = layout.slots[slot].kind;
        if (kind == Kind::unused) continue;
        if (kind != Kind::integer && kind != Kind::boolean && kind != Kind::player)
            return false;
        const bool binary = (code.binary_locals & slot_bit(slot)) != 0;
        if (binary != (kind != Kind::integer)) return false;
    }
    std::size_t index = 0;
    for (std::size_t pc = 0; pc < code.code.size(); ++pc) {
        const auto i = code.code[pc];
        if ((i.op == Opcode::halt) != (pc == program.main_size - 1)) return false;
        if (i.op != Opcode::choice) continue;
        if (index >= program.sites.size() || pc != program.sites[index].choice_pc
            || i.a < 0 || i.a > static_cast<int>(Choice::binary)) return false;
        const auto result = program.sites[index].frame.result_slot;
        if (i.a == static_cast<int>(Choice::binary)) {
            if (result < 0 || result != i.b) return false;
        } else if (result != -1) return false;
        ++index;
    }
    return index == program.sites.size();
}

enum class SessionState : std::uint8_t { ready, running, waiting, complete, failed };

// The caller allocates a unique, nonzero execution identity for each live
// logical execution. The sequence is local to that execution. These are
// correlation identifiers, not security tokens.
struct RequestToken {
    Word execution = 0;
    std::uint32_t sequence = 0;
    constexpr bool operator==(const RequestToken&) const = default;
};

template<std::size_t N>
struct PendingScalarRequest {
    RequestToken token{};
    BoundContinuation<N> checkpoint{};
};

// Single-owner, one-shot session. Each segment creates a new existing Machine;
// the legacy scalar frame exists only as a stack-local bridge. All state across
// suspension is the typed checkpoint and request metadata. Host effects are
// opaque, not replayed or rolled back by this class.
template<std::size_t N, class Host>
class TypedScalarSession {
    const Program& code_;
    Host& host_;
    const Layout layout_;
    const ProgramSites program_;
    const Word execution_;
    std::uint32_t sequence_ = 0;
    SessionState state_ = SessionState::ready;
    std::optional<PendingScalarRequest<N>> pending_;

    static bool save_scalar(Frame<N>& frame, std::size_t slot, Value value) noexcept {
        switch (frame.layout().slots[slot].kind) {
        case Kind::integer: return frame.store_integer(slot, value);
        case Kind::boolean:
            return (value == 0 || value == 1) && frame.store_boolean(slot, value != 0);
        case Kind::player:
            // Match the existing evaluator's scalar identity domain.
            return (value == 0 || value == 1)
                && frame.store_player(slot, {static_cast<std::uint32_t>(value)});
        default: return false;
        }
    }

    static Value read_scalar(const Frame<N>& frame, std::size_t slot) {
        switch (frame.layout().slots[slot].kind) {
        case Kind::integer: return frame.integer(slot).value();
        case Kind::boolean: return frame.boolean(slot).value() ? 1 : 0;
        case Kind::player: {
            const auto v = frame.player(slot).value().value;
            if (v > 1) throw std::logic_error("R1 invalid player scalar");
            return v;
        }
        default: throw std::logic_error("R1 invalid scalar slot");
        }
    }

    bool execute(Machine<Host>& machine, int pc) {
        // Called only in running state. If execution or checkpointing fails,
        // never allow an already-started segment to be repeated.
        try {
            const auto resume = machine.run(pc);
            if (!resume) {
                state_ = SessionState::complete;
                return true;
            }
            const auto it = std::lower_bound(program_.sites.begin(), program_.sites.end(),
                static_cast<std::size_t>(resume),
                [](const ResumeSite& site, std::size_t next) { return site.resume_pc < next; });
            if (it == program_.sites.end() || it->resume_pc != static_cast<std::size_t>(resume))
                throw std::logic_error("R1 unmapped suspension");
            const auto index = static_cast<std::size_t>(it - program_.sites.begin());
            SemanticContinuation bridge{};
            machine.capture(bridge);
            Frame<N> frame(layout_);
            for (std::size_t slot = 0; slot < lexical_slots; ++slot) {
                if ((it->frame.live_mask & slot_bit(slot)) && !save_scalar(frame, slot, bridge.locals[slot]))
                    throw std::logic_error("R1 invalid scalar checkpoint value");
            }
            const auto saved = capture_continuation(frame, program_, index, it->choice_pc);
            if (!saved) throw std::logic_error("R1 invalid suspension checkpoint");
            // Forward-only bytecode bounds the number of suspensions, even
            // when the host resumes every explicit request.
            if (sequence_ >= program_.sites.size())
                throw std::logic_error("R1 suspension sequence overflow");
            pending_.emplace(PendingScalarRequest<N>{{execution_, ++sequence_}, *saved});
            state_ = SessionState::waiting;
            return true;
        } catch (...) {
            pending_.reset();
            state_ = SessionState::failed;
            throw;
        }
    }

public:
    TypedScalarSession(const Program& code, Host& host, const Layout& layout,
                       const ProgramSites& program, Word execution)
        : code_(code), host_(host), layout_(layout), program_(program), execution_(execution) {
        if (!execution_ || layout_.words() != N || !scalar_sites_match(code_, layout_, program_))
            throw std::invalid_argument("R1 invalid scalar session descriptor");
    }
    TypedScalarSession(const TypedScalarSession&) = delete;
    TypedScalarSession& operator=(const TypedScalarSession&) = delete;
    TypedScalarSession(TypedScalarSession&&) = delete;
    TypedScalarSession& operator=(TypedScalarSession&&) = delete;

    SessionState state() const noexcept { return state_; }
    const PendingScalarRequest<N>* pending() const noexcept {
        return pending_ ? &*pending_ : nullptr;
    }

    // True means accepted and executed until completion or the next wait;
    // false means rejected without executing. Host exceptions propagate.
    bool start() {
        if (state_ != SessionState::ready) return false;
        Machine<Host> machine(code_, host_);
        state_ = SessionState::running;
        return execute(machine, 0);
    }

    bool resume(RequestToken token, std::optional<bool> result = std::nullopt) {
        if (state_ != SessionState::waiting || !pending_ || pending_->token != token)
            return false;
        const auto& saved = pending_->checkpoint;
        Frame<N> frame(layout_);
        if (!resume_continuation(frame, program_, saved.site_index, saved.resume_pc, saved, result))
            return false;

        // Prepare the fresh interpreter before consuming the request. This
        // does not call the host; all invalid responses leave it untouched.
        SemanticContinuation bridge{};
        for (std::size_t slot = 0; slot < lexical_slots; ++slot)
            if (frame.initialized(slot)) bridge.locals[slot] = static_cast<std::int32_t>(read_scalar(frame, slot));
        const auto pc = static_cast<int>(saved.resume_pc);
        Machine<Host> machine(code_, host_);
        machine.restore(bridge);
        pending_.reset();
        state_ = SessionState::running;
        return execute(machine, pc);
    }
};

} // namespace cards::r1::results
