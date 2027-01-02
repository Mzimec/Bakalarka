// Serialize values, not struct bytes, addresses, or C++ source text.
// This probe does not link the gameplay engine or modify the installed catalog.
#include "rules/card_rules.hpp"
#include <iostream>
#include <string_view>
#include <type_traits>
#include <array>
#include <span>
#include <cstdlib>

#ifdef LEGACY_ROUNDTRIP
namespace cards {
#include "roundtrip_rows.inc"
}
#endif

namespace dump {
using namespace cards;
void write(std::ostream& out, std::string_view value) {
    out << '"';
    for (unsigned char c : value) {
        if (c == '"' || c == '\\') out << '\\' << static_cast<char>(c);
        else if (c < 32) {
            constexpr char hex[] = "0123456789abcdef";
            out << "\\u00" << hex[c>>4] << hex[c&15];
        } else out << static_cast<char>(c);
    }
    out << '"';
}
void write(std::ostream& out, bool b) { out << (b ? "true" : "false"); }
template<class T> requires (std::is_enum_v<T> || (std::is_integral_v<T> && !std::is_same_v<T,bool>))
void write(std::ostream& out, T n) {
    if constexpr (std::is_enum_v<T>) write(out, static_cast<std::underlying_type_t<T>>(n));
    else if constexpr (std::is_signed_v<T>) out << static_cast<long long>(n);
    else out << static_cast<unsigned long long>(n);
}
#define DECL(T) void write(std::ostream&, const T&);
DECL(CreatureFilter) DECL(CardTargetFilter) DECL(TargetSpec) DECL(CreatureGroup) DECL(CountSelector) DECL(RulePredicate) DECL(ScalarExpr)
DECL(TypeSelector) DECL(LayerChange) DECL(LayerProgram) DECL(Command) DECL(AuraRule)
DECL(TriggerFilter) DECL(Trigger) DECL(ManaCost) DECL(PaymentForm) DECL(SpellTargets) DECL(SpellMode)
DECL(ManaProduction) DECL(Activation) DECL(StaticRule) DECL(CastDiscount) DECL(EntryRule) DECL(Definition)
#undef DECL

template<class T> void write(std::ostream& out, const T* value) {
    if (value) write(out,*value); else out << "null";
}
template<class T, std::size_t N> void write(std::ostream&, std::span<T,N>);
template<class T,std::size_t N> void write(std::ostream&, const std::array<T,N>&);
template<class Range> void array(std::ostream& out, const Range& range) {
    out << '[';
    bool first=true;
    for (const auto& member:range) {
        if (!first) out << ',';
        first=false;
        write(out,member);
    }
    out << ']';
}
template<class T, std::size_t N> void write(std::ostream& out, std::span<T,N> value) { array(out,value); }
template<class T,std::size_t N> void write(std::ostream& out, const std::array<T,N>& value) { array(out,value); }

struct Object {
    std::ostream& out;
    bool first=true;
    explicit Object(std::ostream& stream):out(stream) { out << '{'; }
    ~Object() { out << '}'; }
    template<class T> void add(std::string_view name, const T& value) {
        if (!first) out << ',';
        first=false;
        write(out,name);
        out << ':';
        write(out,value);
    }
};
#define START(T) void write(std::ostream& out,const T& d) { Object o(out);
#define F(name) o.add(#name,d.name);
#define END }
START(CreatureFilter)
F(subtype) F(excluded_keywords) F(required_keywords)
F(minimum_power) F(maximum_power) F(minimum_toughness) F(maximum_toughness)
END
START(CardTargetFilter)
F(exclude_source) F(attacking_or_blocking) F(minimum_mana_value) F(maximum_mana_value) F(any_subtypes) F(excluded_subtypes)
END
START(TargetSpec)
F(type) F(relation) F(maximum_power) F(blocking_or_blocked) F(zone) F(creature_filter) F(any_types) F(excluded_types) F(card_filter) F(optional)
END
START(CreatureGroup)
F(player) F(members) F(unless_controls) F(exclude_source) F(same_definition) F(skip_next_untap) F(declared_attackers_only) F(attacking)
END
START(CountSelector)
F(zone) F(relation) F(types) F(subtype) F(minimum_power) F(has_counter) F(exclude_source) F(any_colors) F(token) F(excluded_types) F(attacking)
END
START(RulePredicate)
F(op) F(field) F(comparison) F(value) F(children) F(count)
END
START(TypeSelector)
F(required) F(excluded) F(controller)
END
START(LayerChange)
F(layer) F(power) F(toughness) F(grant) F(remove) F(tag) F(dependencies)
END
START(LayerProgram)
F(changes) F(until_cleanup) F(selector)
END
START(ScalarExpr)
F(kind) F(count) F(multiplier) F(condition) F(when_true) F(when_false) F(minimum_zero) F(slot)
END
START(Command)
F(op) F(amount) F(token) F(group) F(granted_keywords) F(toughness_delta) F(destination)
F(use_second_target) F(source_amount) F(layers) F(condition) F(player) F(amount_expr) F(toughness_expr) F(result_slot)
END
START(AuraRule)
F(modifier) F(restrict_combat) F(skip_untap) F(grant)
END
START(TriggerFilter)
F(controller) F(active_player) F(any_types) F(excluded_types) F(subtype) F(excluded_subtype) F(minimum_power) F(nontoken) F(occurrence)
END
START(Trigger)
F(event) F(command) F(binding) F(maximum_event_power) F(required_event_keywords)
F(allow_own_entry) F(own_creature_minimum_power) F(requires_opponent_life_loss) F(continuation) F(optional) F(target) F(filter) F(condition) F(once_per_turn)
END
START(ManaCost)
F(color) F(colored) F(generic) F(extra)
END
START(PaymentForm)
F(mana) F(life) F(generic_per_x) F(effect_bonus)
END
START(SpellTargets)
F(first) F(second) F(distinct)
END
START(SpellMode)
F(name) F(targets) F(commands) F(condition)
END
START(ManaProduction)
F(color) F(amount) F(power_threshold) F(enhanced_amount)
END
START(Activation)
F(cost) F(command) F(zones) F(target) F(tap) F(mana) F(sacrifice_subtype) F(payments) F(add_x_to_command) F(sacrifice_kind) F(continuation) F(sorcery) F(exile_self)
END
START(StaticRule)
F(recipient) F(minimum_life) F(required_keywords) F(power_delta) F(toughness_delta) F(generic_discount)
F(per_basic_land) F(required_subtype) F(characteristic_defining) F(any_subtypes) F(condition) F(any_colors)
END
START(CastDiscount)
F(amount) F(condition) F(selectors) F(sum_power)
END
START(EntryRule)
F(tapped) F(plus_counters) F(condition)
END
START(Definition)
F(color) F(colored_cost) F(generic_cost) F(effect) F(target) F(power) F(toughness)
F(instant) F(keywords) F(triggers) F(activations) F(continuous) F(gain_replacement_bonus)
F(spell_commands) F(immediate) F(uncounterable) F(requires_attacker) F(token) F(own_flying_discount)
F(subtype) F(aura) F(extra_mana) F(second_target) F(discard_cost) F(artifact) F(payments)
F(add_x_to_immediate) F(modes) F(non_aura_enchantment) F(cast_zones)
o.add("additional_subtypes",d.additional_subtypes.words);
F(mode_combinations) F(minimum_targets) F(maximum_targets) F(target_maximum_is_x) F(enters_tapped) F(printed_color_mask) F(cast_discounts) F(entry_rules) F(legendary)
END
#undef F
#undef START
#undef END

void row(int id, std::string_view name,const Definition& def,bool first) {
    if (!first) std::cout << ",\n";
    Object o(std::cout);
    o.add("native_id",id);
    o.add("name",name);
    o.add("rule",def);
}
}
int main() {
    std::cout << "[\n";
#ifdef LEGACY_ROUNDTRIP
    bool first=true;
    for (const auto& row:cards::legacy_roundtrip_rows) {
        dump::row(row.id,cards::names[row.id-1],*row.definition,first);
        first=false;
    }
#else
    for (int id=1;cards::valid_definition(id);++id)
        dump::row(id,cards::names[id-1],cards::definition(id),id==1);
#endif
    std::cout << "\n]\n";
}
