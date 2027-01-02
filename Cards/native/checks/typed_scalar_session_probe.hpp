#pragma once

// Included after Python-generated synthetic Program and ProgramSites fixtures.
// No engine, game state, or catalog linkage: the host records opaque calls.
#include <functional>
#include <iostream>
#include <type_traits>
#include <vector>

using namespace cards;
using namespace cards::r1;
using namespace cards::r1::results;

#define CHECK(...) do { if (!(__VA_ARGS__)) throw std::runtime_error(#__VA_ARGS__); } while (false)

struct RecordedCall {
    int category, actor, value;
    bool operator==(const RecordedCall&) const = default;
};

struct ProbeHost {
    int actor = 1, reading = 17, active = 0;
    bool defer = true;
    std::vector<bool> defer_script;
    std::size_t next_choice = 0;
    int fail_amount = -1;
    std::function<void()> callback;
    std::vector<RecordedCall> trace;

    int controller() const { return actor; }
    int active_player() const { return active; }
    Value player_read(Opcode, int) const { return reading; }
    template<class Fn> void each(Zone, bool, Fn fn) {
        fn(object_ref(0, 1));
        fn(object_ref(1, 1));
    }
    void effect(Effect, int player, int amount) {
        if (amount == fail_amount) throw std::runtime_error("host failure");
        trace.push_back({0, player, amount});
        if (callback) callback();
    }
    bool choice(Choice kind, int player, int amount, const LibrarySearch*) {
        trace.push_back({1 + static_cast<int>(kind), player, amount});
        return next_choice < defer_script.size() ? static_cast<bool>(defer_script[next_choice++]) : defer;
    }

    // All unrelated host services fail if accidentally executed.
    [[noreturn]] static void unexpected() { throw std::logic_error("unexpected probe host service"); }
    Value source() const { unexpected(); }
    Value target(Binding) const { unexpected(); }
    Value second_target() const { unexpected(); }
    Value payment_x() const { unexpected(); }
    Value payment_bonus() const { unexpected(); }
    Value land_count_by_source_color(int) const { unexpected(); }
    void apply_layers(const LayerProgram&, Value) { unexpected(); }
    Value event_subject(Binding) const { unexpected(); }
    Value deaths() const { unexpected(); }
    Value source_read(Opcode) const { unexpected(); }
    bool exists(Value) const { unexpected(); }
    bool in_zone(Value, Zone) const { unexpected(); }
    bool moved_to(Value, Zone) const { unexpected(); }
    Value attached_to(Value) const { unexpected(); }
    Value object_read(Opcode, Value, int) const { unexpected(); }
    void object_effect(ObjectEffect, Zone, std::span<const Value>, Value, Value, int) { unexpected(); }
    void damage(Binding, std::span<const Value>, Value) { unexpected(); }
    void damage_from(Value, Binding, std::span<const Value>, Value) { unexpected(); }
    void counter_spell(Value) { unexpected(); }
    void fight(Value, Value) { unexpected(); }
    void create_tokens(int, int, int, int, DelayedAction) { unexpected(); }
};

using Session = TypedScalarSession<4, ProbeHost>;
static_assert(!std::is_copy_constructible_v<Session> && !std::is_move_constructible_v<Session>);
static_assert(scalar_sites_match(r1_program_probe, r1_result_probe, r1_result_probe_program));
static_assert(scalar_sites_match(r1_program_simple, r1_result_simple, r1_result_simple_program));
static_assert(scalar_sites_match(r1_program_zero, r1_result_zero, r1_result_zero_program));
static_assert(scalar_sites_match(r1_program_domain, r1_result_domain, r1_result_domain_program));

static void set_input(ProbeHost& host, unsigned segment) {
    switch (segment) {
    case 1: host.actor = 0; host.reading = 101; break;
    case 2: host.actor = 0; host.reading = 31; break;
    case 3: host.actor = 1; host.reading = 44; break;
    default: CHECK(false);
    }
}

// Differential control: execute the legacy scalar capture/restore path with
// exactly the same synthetic bytecode, host input changes and response.
static std::vector<RecordedCall> legacy_trace(bool answer) {
    ProbeHost host;
    SemanticContinuation frame{};
    int pc = 0;
    unsigned segment = 0;
    do {
        Machine<ProbeHost> machine(r1_program_probe, host);
        if (pc) machine.restore(frame);
        pc = machine.run(pc);
        if (!pc) break;
        machine.capture(frame);
        set_input(host, ++segment);
        if (pc == static_cast<int>(r1_result_probe_program.sites[1].resume_pc))
            frame.locals[4] = answer ? 1 : 0;
    } while (pc);
    CHECK(segment == (answer ? 3u : 2u));
    return host.trace;
}

static void session_trace(bool answer) {
    ProbeHost host;
    Session session(r1_program_probe, host, r1_result_probe, r1_result_probe_program, 23);
    CHECK(session.state() == SessionState::ready && !session.pending());
    CHECK(!session.resume({23, 1}));
    // Reentrant calls while the host executes must not duplicate the prefix.
    host.callback = [&] {
        CHECK(session.state() == SessionState::running);
        CHECK(!session.start() && !session.resume({23, 1}));
    };
    CHECK(session.start() && session.state() == SessionState::waiting);
    auto first = *session.pending();
    CHECK(first.token == RequestToken{23, 1});
    CHECK(first.checkpoint.site_index == 0 && first.checkpoint.image.initialized == 7);
    CHECK(host.trace.size() == 2);
    CHECK(!session.start() && !session.resume({24, 1}) && !session.resume(first.token, false));
    CHECK(host.trace.size() == 2 && session.pending()->token == first.token);

    set_input(host, 1);
    CHECK(session.resume(first.token));
    CHECK(session.state() == SessionState::waiting);
    auto second = *session.pending();
    CHECK(second.token == RequestToken{23, 2});
    CHECK(second.checkpoint.site_index == 1 && second.checkpoint.image.initialized == 6);
    CHECK(second.checkpoint.image.words[0] == 0); // Dead captured integer erased.
    CHECK(host.trace.size() == 4 && host.trace[2] == RecordedCall{0, 1, 17});
    CHECK(!session.resume(first.token) && !session.resume(second.token));
    CHECK(host.trace.size() == 4 && session.pending()->token == second.token);

    set_input(host, 2);
    CHECK(session.resume(second.token, answer));
    if (answer) {
        CHECK(session.state() == SessionState::waiting);
        auto third = *session.pending();
        CHECK(third.token == RequestToken{23, 3});
        CHECK(third.checkpoint.site_index == 2 && third.checkpoint.image.initialized == 0);
        CHECK(std::ranges::all_of(third.checkpoint.image.words, [](auto w) { return w == 0; }));
        CHECK(!session.resume(second.token, true));
        set_input(host, 3);
        CHECK(session.resume(third.token));
    }
    CHECK(session.state() == SessionState::complete && !session.pending());
    CHECK(!session.start() && !session.resume(second.token, answer));
    CHECK(host.trace == legacy_trace(answer));
}

static void empty_and_inline() {
    ProbeHost h;
    TypedScalarSession<0, ProbeHost> simple(r1_program_simple, h, r1_result_simple, r1_result_simple_program, 31);
    CHECK(simple.start() && simple.state() == SessionState::complete && !simple.pending());
    CHECK(h.trace == std::vector<RecordedCall>{{0, 1, 4}});

    ProbeHost a, b;
    TypedScalarSession<0, ProbeHost> one(r1_program_zero, a, r1_result_zero, r1_result_zero_program, 32);
    TypedScalarSession<0, ProbeHost> two(r1_program_zero, b, r1_result_zero, r1_result_zero_program, 33);
    CHECK(one.start() && two.start());
    const auto old = one.pending()->token;
    CHECK(!two.resume(old));
    CHECK(one.pending()->checkpoint.image.words.empty());
    CHECK(one.resume(old) && one.state() == SessionState::waiting);
    CHECK(one.pending()->checkpoint.resume_pc == r1_result_zero_program.main_size - 1);
    CHECK(!one.resume(old) && one.resume(one.pending()->token));
    CHECK(one.state() == SessionState::complete && a.trace.size() == 3);

    ProbeHost inline_host;
    inline_host.defer = false;
    Session synchronous(r1_program_probe, inline_host, r1_result_probe, r1_result_probe_program, 34);
    CHECK(synchronous.start() && synchronous.state() == SessionState::complete && !synchronous.pending());
    CHECK(inline_host.trace == std::vector<RecordedCall>{
        {0, 1, 1}, {1 + static_cast<int>(Choice::scry), 1, 1}, {0, 1, 17},
        {1 + static_cast<int>(Choice::binary), 1, 1}, {0, 1, 6}, {0, 1, 17}, {0, 1, 2}});
}

static void mixed_inline_and_deferred() {
    ProbeHost h;
    h.defer_script = {false, true, true};
    Session session(r1_program_probe, h, r1_result_probe, r1_result_probe_program, 35);
    CHECK(session.start() && session.state() == SessionState::waiting);
    // The first static choice completed inline. A request sequence numbers
    // actual suspensions, never static site indices.
    auto first = *session.pending();
    CHECK(first.token == RequestToken{35, 1} && first.checkpoint.site_index == 1);
    CHECK(first.checkpoint.image.initialized == 6 && h.trace.size() == 4);
    CHECK(session.resume(first.token, true) && session.state() == SessionState::waiting);
    const auto second = *session.pending();
    CHECK(second.token == RequestToken{35, 2} && second.checkpoint.site_index == 2);
    CHECK(!session.resume(first.token, true));
    CHECK(session.resume(second.token) && session.state() == SessionState::complete);
    CHECK(h.trace.size() == 8);
}

static void malformed_descriptors() {
    ProbeHost h;
    auto bad_program = r1_result_probe_program;
    auto sites = r1_result_probe_resume_sites;
    ++sites[0].choice_pc; ++sites[0].resume_pc;
    bad_program.sites = sites;
    CHECK(!scalar_sites_match(r1_program_probe, r1_result_probe, bad_program));
    sites = r1_result_probe_resume_sites;
    sites[1].frame.result_slot = 2; // Valid boolean layout slot, but wrong bytecode destination.
    CHECK(!scalar_sites_match(r1_program_probe, r1_result_probe, bad_program));
    auto bad_code = r1_program_probe;
    bad_code.binary_locals = 0;
    CHECK(!scalar_sites_match(bad_code, r1_result_probe, r1_result_probe_program));
    auto bad_layout = r1_result_probe;
    bad_layout.slots[0].kind = Kind::boolean;
    bad_program = r1_result_probe_program;
    bad_program.layout_fingerprint = bad_layout.fingerprint();
    CHECK(!scalar_sites_match(r1_program_probe, bad_layout, bad_program));
    try {
        Session invalid(r1_program_probe, h, r1_result_probe, r1_result_probe_program, 0);
        CHECK(false);
    } catch (const std::invalid_argument&) {}
    try {
        TypedScalarSession<5, ProbeHost> invalid(r1_program_probe, h, r1_result_probe, r1_result_probe_program, 41);
        CHECK(false);
    } catch (const std::invalid_argument&) {}
    CHECK(h.trace.empty());
}

static void terminal_failure() {
    ProbeHost h;
    Session session(r1_program_probe, h, r1_result_probe, r1_result_probe_program, 51);
    CHECK(session.start());
    const auto token = session.pending()->token;
    h.fail_amount = 17;
    bool threw = false;
    try { session.resume(token); }
    catch (const std::runtime_error&) { threw = true; }
    CHECK(threw && session.state() == SessionState::failed && !session.pending());
    CHECK(!session.resume(token) && !session.start() && h.trace.size() == 2);

    ProbeHost bad;
    bad.active = 7; // Invalid scalar domain at checkpoint capture.
    TypedScalarSession<1, ProbeHost> invalid(r1_program_domain, bad, r1_result_domain, r1_result_domain_program, 52);
    threw = false;
    try { invalid.start(); }
    catch (const std::logic_error&) { threw = true; }
    CHECK(threw && invalid.state() == SessionState::failed && !invalid.pending());
    CHECK(!invalid.start());
}

int main() {
    try {
        session_trace(true);
        session_trace(false);
        empty_and_inline();
        mixed_inline_and_deferred();
        malformed_descriptors();
        terminal_failure();
        return 0;
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
