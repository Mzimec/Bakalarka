#include "rules/card_rules.hpp"

namespace cards {
constexpr const auto& land = definition(static_cast<int>(CardKind::c35_probe_land));
constexpr const auto& creature = definition(static_cast<int>(CardKind::c35_probe_creature));
constexpr const auto& group = definition(static_cast<int>(CardKind::c35_probe_group));
constexpr const auto& mana = definition(static_cast<int>(CardKind::c35_probe_mana));
constexpr const auto& x_spell = definition(static_cast<int>(CardKind::c35_probe_x));
constexpr const auto& escaped = definition(static_cast<int>(CardKind::c35_probe_class));
constexpr const auto& modal = definition(static_cast<int>(CardKind::c35_probe_modes));

static_assert(static_cast<int>(CardKind::c35_probe_modes) ==
              static_cast<int>(CardKind::c35_probe_land) + 6);
static_assert(land.land() && land.enters_tapped && land.activations.size() == 2);
static_assert(land.triggers[0].event == Event::self_enters);
static_assert(land.triggers[0].command.op == Op::gain_life);
static_assert(land.triggers[0].command.amount == 2);
static_assert(creature.has_subtype(Subtype::rabbit) && creature.has_subtype(Subtype::wizard));
static_assert(creature.triggers[0].target.relation == Relation::opposing);
static_assert(creature.triggers[0].target.creature_filter->maximum_power == 2);
static_assert(creature.triggers[0].command.destination == Zone::hand);
static_assert(creature.continuous[0].required_subtype == Subtype::rabbit);
static_assert(group.immediate.op == Op::modify_group);
static_assert(group.immediate.group.members.minimum_toughness == 2);
static_assert(group.immediate.granted_keywords == trample);
static_assert(mana.artifact && mana.activations[0].mana.amount == 2);
static_assert(x_spell.payments[0].generic_per_x == 1 && x_spell.add_x_to_immediate);
static_assert(escaped.has_subtype(Subtype::catalog_kw_class));
static_assert(escaped.activations[0].tap && escaped.activations[0].command.op == Op::draw);
static_assert(modal.modes.size() == 2);
}

int main() {}
