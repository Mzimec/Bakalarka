// Built only with the synthetic C05 staged catalog.
#include "../rules/card_rules.hpp"

using cards::Subtype;
constexpr auto& probe = cards::definition(static_cast<int>(CardKind::catalog_subtype_probe));
static_assert(static_cast<unsigned>(Subtype::wall) == 1);
static_assert(static_cast<unsigned>(Subtype::shaman) == 8);
static_assert(static_cast<unsigned>(Subtype::warrior) >= 32);
static_assert(static_cast<unsigned>(Subtype::elemental) >= 32);
static_assert(probe.subtype == Subtype::elemental);
static_assert(probe.has_subtype(Subtype::elemental));
static_assert(probe.has_subtype(Subtype::warrior));
static_assert(probe.has_subtype(Subtype::elf));
static_assert(probe.has_subtype(Subtype::beast));
static_assert(!probe.has_subtype(Subtype::goblin));
static_assert(!probe.has_subtype(Subtype::count));
static_assert(cards::subtype_bit(Subtype::warrior).contains(static_cast<unsigned>(Subtype::warrior)));
static_assert(cards::subtype_bit(Subtype::count) == cards::SubtypeMask{});

int main() { return 0; }
