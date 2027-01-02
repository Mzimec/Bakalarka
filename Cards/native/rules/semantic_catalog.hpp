#pragma once

// Included inside namespace cards, after unlinked_catalog has been defined.
// These constexpr helpers validate each link using the actual owning wrapper.
// They never parse or mutate text, and keep all non-body rule metadata intact.
namespace r1_linked {
constexpr r1::Binding binding(TargetSpec target) {
    using B = r1::Binding;
    if (target.optional) {
        if (target.type == Target::none || target.type == Target::player ||
            target.type == Target::player_or_creature || target.type == Target::spell)
            throw "R1 unsupported optional target";
        return B::optional_object;
    }
    switch (target.type) {
    case Target::none: return B::none;
    case Target::player: return B::player;
    case Target::player_or_creature: return B::damageable;
    case Target::spell: return B::spell;
    default: return B::object;
    }
}
constexpr r1::Binding event_binding(EventBinding event) {
    switch (event) {
    case EventBinding::none: return r1::Binding::none;
    case EventBinding::player: return r1::Binding::player;
    case EventBinding::creature: return r1::Binding::object;
    }
    throw "R1 unsupported event";
}
constexpr Command body(const r1::Program& program) {
    return {.op = Op::semantic_program, .semantic = &program};
}
template<class T, std::size_t N>
constexpr std::array<T,N> copy(std::span<const T> rows) {
    if (rows.size() != N) throw "R1 authored/native wrapper count mismatch";
    std::array<T,N> result{};
    for (std::size_t i=0;i<N;++i) result[i]=rows[i];
    return result;
}
constexpr void spell(Definition& def, const r1::Program& program) {
    using B=r1::Binding;
    if ((def.effect!=Effect::command && def.effect!=Effect::program && def.effect!=Effect::counter)
        || !def.modes.empty() || program.event!=B::none
        || program.target!=(def.has_target_range()?B::object_range:binding(def.target))
        || program.second_target!=binding(def.second_target)
        || (def.has_target_range() && program.can_suspend))
        throw "R1 spell wrapper mismatch";
    def.effect=Effect::command;
    def.immediate=body(program);
    def.spell_commands={};
}
constexpr void trigger(Trigger& entry, const r1::Program& program) {
    using B=r1::Binding;
    if (program.target!=binding(entry.target) || program.event!=event_binding(entry.binding)
        || program.second_target!=B::none || program.reads_payment
        || (entry.optional && program.can_suspend))
        throw "R1 trigger wrapper mismatch";
    entry.command=body(program);
    entry.continuation={};
}
constexpr void activation(Activation& entry, const r1::Program& program) {
    using B=r1::Binding;
    if (entry.mana || program.target!=binding(entry.target)
        || program.event!=B::none || program.second_target!=B::none)
        throw "R1 activation wrapper mismatch";
    entry.command=body(program);
    entry.continuation={};
}
constexpr void mode(SpellMode& entry, std::span<const Command> commands, const r1::Program& program) {
    using B=r1::Binding;
    if (program.target!=binding(entry.targets.first) || program.second_target!=binding(entry.targets.second)
        || program.event!=B::none || program.can_suspend || program.reads_payment
        || commands.size()!=1 || commands.front().semantic!=&program)
        throw "R1 mode wrapper mismatch";
    entry.commands=commands;
}
} // namespace r1_linked
