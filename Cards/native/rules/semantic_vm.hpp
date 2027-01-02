#pragma once

// R1 experimental immutable bytecode. Independent of card identity, model ABI,
// state layout, and choice enumeration. A host owns all game mutations.
#include "priority.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <span>
#include <stdexcept>

namespace cards { struct LibrarySearch; struct LayerProgram; }
namespace cards::r1 {
using Value = std::int64_t;
inline constexpr int max_slots = 32, max_stack = 64, max_depth = 2;
inline constexpr Value limit = 1000000, missing_object = -1;
constexpr Value bounded(Value value) noexcept { return std::clamp(value, -limit, limit); }
constexpr Value object_ref(int slot, int revision) noexcept {
    return slot < 0 || revision < 0 ? missing_object :
        (static_cast<Value>(revision) << 32) | static_cast<std::uint32_t>(slot);
}
constexpr int object_slot(Value value) noexcept {
    return value == missing_object ? -1 : static_cast<int>(static_cast<std::uint32_t>(value));
}
constexpr int object_revision(Value value) noexcept {
    return value == missing_object ? -1 : static_cast<int>(value >> 32);
}

enum class Opcode : std::uint8_t {
    push, load, store, controller, active_player, source, target, second_target, event_subject,
    payment_x, payment_bonus, land_count_by_source_color, apply_layers,
    add, sub, mul, min, max, lt, le, gt, ge, eq, ne, logical_not,
    opponent, life, owner, controller_of, power, toughness, mana_value,
    tapped, token, exists, has_type, has_subtype, has_keyword, has_color, counters, attacking, declared_attacker,
    source_power_lki, source_toughness_lki, source_counters_lki, same_as_source, attached_to, in_zone, moved_to,
    life_lost, life_gained, attack_groups, spells_cast, cards_drawn, creatures_died,
    jump, jump_false, aggregate, effect, bind_live, object_effect, batch_effect, create_tokens, damage, batch_damage, counter_spell, fight, choice, result, halt
};
enum class Effect : std::uint8_t { gain_life, lose_life, draw, mill };

enum class Choice : std::uint8_t { scry, surveil, discard, library_search, force_sacrifice, binary };

enum class Binding : std::uint8_t { none, object, player, damageable, spell, optional_object, object_range };
enum class ObjectEffect : std::uint8_t { tap, untap, add_counters, destroy, exile, return_hand, modify_until_cleanup, sacrifice, return_battlefield, return_battlefield_tapped, tap_skip_untap };

struct Instruction { Opcode op; int a = 0, b = 0, c = 0; };
struct Query { Zone zone; int slot, predicate, value; bool targets = false; };
struct Program {
    std::span<const Instruction> code;
    std::span<const Query> queries;
    int locals;
    bool reads_library, reads_history;
    Binding target = Binding::none;
    bool creates_tokens = false, modifies_toughness = false, grants_keywords = false;
    bool can_suspend = false;
    std::uint32_t persistent_locals = 0, binary_locals = 0;
    std::span<const LibrarySearch* const> searches{};
    Binding event = Binding::none;
    bool reads_source_facts = false, schedules_delays = false, skips_untap = false;
    Binding second_target = Binding::none;
    std::span<const LayerProgram* const> layers{};
    bool reads_payment = false;
};

// No allocation on the executing path; lexical slots contain a scalar or
// incarnation-qualified reference. A query is a pure, synchronous fold over
// a public zone. The query-local reference cannot escape the semantic scope.
template<class Host>
class Machine {
    const Program& program;
    Host& host;
    std::array<Value, max_slots> locals{};
    Value evaluate(int pc, int depth, bool expression) {
        if (depth > max_depth) throw std::logic_error("R1 query nesting");
        std::array<Value, max_stack> stack;
        int n = 0;
        auto push = [&](Value v) {
            if (n == max_stack) throw std::logic_error("R1 operand overflow");
            stack[n++] = v;
        };
        auto pop = [&]() {
            if (!n) throw std::logic_error("R1 operand underflow");
            return stack[--n];
        };
        auto binary = [&](auto fn) { const auto rhs = pop(), lhs = pop(); push(fn(lhs, rhs)); };
        auto local = [&](int slot) -> Value& {
            if (slot < 0 || slot >= program.locals) throw std::logic_error("R1 invalid local");
            return locals[slot];
        };
        auto jump = [&](int to) {
            if (to < pc || to >= static_cast<int>(program.code.size()))
                throw std::logic_error("R1 invalid branch");
            pc = to;
        };
        while (pc >= 0 && pc < static_cast<int>(program.code.size())) {
            const auto i = program.code[pc++];
            switch (i.op) {
            case Opcode::push: push(i.a); break;
            case Opcode::load: push(local(i.a)); break;
            case Opcode::store:
                if (expression) throw std::logic_error("R1 effectful query");
                local(i.a) = pop(); break;
            case Opcode::controller: push(host.controller()); break;
            case Opcode::active_player: push(host.active_player()); break;
            case Opcode::source: push(host.source()); break;
            case Opcode::target: push(host.target(program.target)); break;
            case Opcode::second_target: push(host.second_target()); break;
            case Opcode::payment_x: push(host.payment_x()); break;
            case Opcode::payment_bonus: push(host.payment_bonus()); break;
            case Opcode::land_count_by_source_color: push(host.land_count_by_source_color(static_cast<int>(pop()))); break;
            case Opcode::apply_layers:
                if (expression || i.a<0 || static_cast<std::size_t>(i.a)>=program.layers.size())
                    throw std::logic_error("R1 invalid continuous program");
                host.apply_layers(*program.layers[i.a],i.b?missing_object:pop());
                break;
            case Opcode::event_subject: push(host.event_subject(program.event)); break;
            case Opcode::add: binary([](auto a,auto b){return bounded(a+b);}); break;
            case Opcode::sub: binary([](auto a,auto b){return bounded(a-b);}); break;
            case Opcode::mul: binary([](auto a,auto b){return bounded(a*b);}); break;
            case Opcode::min: binary([](auto a,auto b){return std::min(a,b);}); break;
            case Opcode::max: binary([](auto a,auto b){return std::max(a,b);}); break;
            case Opcode::lt: binary([](auto a,auto b){return a<b;}); break;
            case Opcode::le: binary([](auto a,auto b){return a<=b;}); break;
            case Opcode::gt: binary([](auto a,auto b){return a>b;}); break;
            case Opcode::ge: binary([](auto a,auto b){return a>=b;}); break;
            case Opcode::eq: binary([](auto a,auto b){return a==b;}); break;
            case Opcode::ne: binary([](auto a,auto b){return a!=b;}); break;
            case Opcode::logical_not: push(!pop()); break;
            case Opcode::opponent: push(1-pop()); break;
            case Opcode::life: case Opcode::life_lost: case Opcode::life_gained:
            case Opcode::attack_groups: case Opcode::spells_cast: case Opcode::cards_drawn:
                push(bounded(host.player_read(i.op, static_cast<int>(pop())))); break;
            case Opcode::creatures_died: push(bounded(host.deaths())); break;
            case Opcode::source_power_lki: case Opcode::source_toughness_lki: case Opcode::source_counters_lki:
                push(bounded(host.source_read(i.op))); break;
            case Opcode::exists: push(host.exists(pop())); break;
            case Opcode::in_zone: push(host.in_zone(pop(),static_cast<Zone>(i.a))); break;
            case Opcode::moved_to: push(host.moved_to(pop(),static_cast<Zone>(i.a))); break;
            case Opcode::attached_to: push(host.attached_to(pop())); break;
            case Opcode::owner: case Opcode::controller_of: case Opcode::power: case Opcode::toughness:
            case Opcode::mana_value: case Opcode::tapped: case Opcode::token:
            case Opcode::has_type: case Opcode::has_subtype: case Opcode::has_keyword: case Opcode::has_color:
            case Opcode::counters: case Opcode::attacking: case Opcode::declared_attacker: case Opcode::same_as_source:
                push(host.object_read(i.op, pop(), i.a)); break;
            case Opcode::jump: jump(i.a); break;
            case Opcode::jump_false: if (!pop()) jump(i.a); break;
            case Opcode::aggregate: {
                if (i.a < 0 || i.a >= static_cast<int>(program.queries.size()))
                    throw std::logic_error("R1 unknown query");
                const auto& q = program.queries[i.a];
                auto& slot = local(q.slot);
                const auto old = slot;
                Value total = 0;
                if (i.b) {
                    if (q.value<0) throw std::logic_error("R1 distinct aggregate needs a value");
                    std::array<Value,cards_capacity> distinct;
                    std::size_t size=0;
                    host.each(q.zone,q.targets,[&](Value object) {
                        slot=object;
                        if (evaluate(q.predicate,depth+1,true)) distinct.at(size++)=evaluate(q.value,depth+1,true);
                    });
                    auto values=std::span(distinct).first(size);
                    std::sort(values.begin(),values.end());
                    total=std::unique(values.begin(),values.end())-values.begin();
                } else host.each(q.zone,q.targets,[&](Value object) {
                    slot = object;
                    if (evaluate(q.predicate, depth+1, true))
                        total += q.value < 0 ? 1 : evaluate(q.value, depth+1, true);
                });
                slot = old;
                push(bounded(total));
                break;
            }
            case Opcode::bind_live: {
                const auto ref = pop();
                const bool live = host.in_zone(ref, static_cast<Zone>(i.b));
                local(i.a) = live ? ref : missing_object;
                push(live);
                break;
            }
            case Opcode::object_effect: case Opcode::batch_effect: {
                if (expression) throw std::logic_error("R1 effectful query");
                const auto second = pop(), first = pop();
                if (i.a < 0 || i.a > static_cast<int>(ObjectEffect::tap_skip_untap))
                    throw std::logic_error("R1 unknown object operation");
                const auto op = static_cast<ObjectEffect>(i.a);
                if (i.op == Opcode::object_effect) {
                    const Value ref = pop();
                    host.object_effect(op, static_cast<Zone>(i.b), std::span(&ref, 1), first, second, i.c);
                } else {
                    if (i.b < 0 || i.b >= static_cast<int>(program.queries.size()))
                        throw std::logic_error("R1 unknown batch selector");
                    const auto& q = program.queries[i.b];
                    auto& slot = local(q.slot);
                    const auto old = slot;
                    // Snapshot membership and incarnations before *any* mutation.
                    // Only the batch path pays for this fixed scratch space.
                    std::array<Value, cards_capacity> selected;
                    std::size_t count = 0;
                    host.each(q.zone,q.targets,[&](Value object) {
                        slot = object;
                        if (evaluate(q.predicate, depth+1, true)) {
                            if (count == selected.size()) throw std::logic_error("R1 object batch overflow");
                            selected[count++] = object;
                        }
                    });
                    slot = old;
                    host.object_effect(op, q.zone, std::span(selected).first(count), first, second, i.c);
                }
                break;
            }
            case Opcode::damage: {
                if (expression) throw std::logic_error("R1 effectful query");
                const auto origin=i.b?pop():missing_object;
                const auto amount=pop(), recipient=pop();
                if (amount>0) {
                    if (i.b) host.damage_from(origin,static_cast<Binding>(i.a),std::span(&recipient,1),amount);
                    else host.damage(static_cast<Binding>(i.a),std::span(&recipient,1),amount);
                }
                break;
            }
            case Opcode::batch_damage: {
                if (expression || i.a<0 || i.a>=static_cast<int>(program.queries.size()))
                    throw std::logic_error("R1 invalid damage selection");
                const auto origin=i.b?pop():missing_object;
                const auto amount=pop();
                const auto& q=program.queries[i.a];
                auto& slot=local(q.slot); const auto old=slot;
                std::array<Value,cards_capacity> selected; std::size_t count=0;
                host.each(q.zone,q.targets,[&](Value ref){
                    slot=ref;
                    if (evaluate(q.predicate,depth+1,true)) selected.at(count++)=ref;
                });
                slot=old;
                if (amount>0) {
                    if (i.b) host.damage_from(origin,Binding::object,std::span(selected).first(count),amount);
                    else host.damage(Binding::object,std::span(selected).first(count),amount);
                }
                break;
            }
            case Opcode::counter_spell:
                if (expression) throw std::logic_error("R1 effectful query");
                host.counter_spell(pop()); break;
            case Opcode::fight: {
                if (expression) throw std::logic_error("R1 effectful query");
                const auto rhs=pop(), lhs=pop(); host.fight(lhs,rhs); break;
            }
            case Opcode::create_tokens: {
                if (expression) throw std::logic_error("R1 effectful query");
                const auto defender=i.c?pop():-1;
                const auto amount = pop(), player = pop();
                if (player < 0 || player > 1 || (i.c && defender!=1-player)) throw std::logic_error("R1 invalid token recipient");
                if (amount > 0) host.create_tokens(i.a, static_cast<int>(player), static_cast<int>(amount),static_cast<int>(defender),static_cast<DelayedAction>(i.b));
                break;
            }
            case Opcode::effect: {
                if (expression) throw std::logic_error("R1 effectful query");
                const auto amount = pop(), player = pop();
                if (player < 0 || player > 1 || i.a < 0 || i.a > static_cast<int>(Effect::mill))
                    throw std::logic_error("R1 invalid effect operands");
                if (i.b==1) {
                    if (i.a!=static_cast<int>(Effect::draw) && i.a!=static_cast<int>(Effect::lose_life))
                        throw std::logic_error("R1 invalid effect result");
                    if (amount<=0) push(0);
                    else if constexpr (requires { host.effect_result(static_cast<Effect>(i.a),static_cast<int>(player),static_cast<int>(amount)); })
                        push(host.effect_result(static_cast<Effect>(i.a),static_cast<int>(player),static_cast<int>(amount)));
                    else throw std::logic_error("R1 host cannot capture effect result");
                } else if (i.b==0) {
                    if (amount > 0) host.effect(static_cast<Effect>(i.a), static_cast<int>(player), static_cast<int>(amount));
                } else throw std::logic_error("R1 invalid effect mode");
                break;
            }
            case Opcode::choice: {
                if (expression || !program.can_suspend) throw std::logic_error("R1 unexpected choice");
                const auto amount = pop(), player = pop();
                if (n || player < 0 || player > 1 || i.a < 0 || i.a > static_cast<int>(Choice::binary))
                    throw std::logic_error("R1 invalid choice");
                const LibrarySearch* search=nullptr;
                if (i.a==static_cast<int>(Choice::library_search)) {
                    if (i.b<0 || static_cast<std::size_t>(i.b)>=program.searches.size())
                        throw std::logic_error("R1 invalid library selection");
                    search=program.searches[i.b];
                }
                if (i.a==static_cast<int>(Choice::binary)) local(i.b)=0;
                if (amount > 0 && host.choice(static_cast<Choice>(i.a), static_cast<int>(player), static_cast<int>(amount),search))
                    return pc;
                break;
            }
            case Opcode::result:
                if (!expression || n != 1) throw std::logic_error("R1 malformed expression");
                return pop();
            case Opcode::halt:
                if (expression || n) throw std::logic_error("R1 malformed program");
                return 0;
            }
        }
        throw std::logic_error("R1 bytecode ran off end");
    }
public:
    Machine(const Program& p, Host& h) : program(p), host(h) {
        if (p.locals < 0 || p.locals > max_slots || p.code.empty())
            throw std::logic_error("R1 invalid program");
    }
    int run(int pc = 0) { return static_cast<int>(evaluate(pc, 0, false)); }
    void restore(const SemanticContinuation& frame) {
        for (int i=0;i<program.locals;++i) if (program.persistent_locals & (1u<<i)) locals[i]=frame.locals[i];
    }
    void capture(SemanticContinuation& frame) const {
        for (int i=0;i<program.locals;++i) if (program.persistent_locals & (1u<<i)) {
            if (locals[i] < -limit || locals[i] > limit) throw std::logic_error("R1 scalar frame overflow");
            frame.locals[i]=static_cast<int>(locals[i]);
        }
    }
};
} // namespace cards::r1
