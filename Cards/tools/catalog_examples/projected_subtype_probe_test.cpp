// Built only with the isolated C09 stage and its extended subtype enum.
#include "../rules/card_rules.hpp"

using cards::Subtype;
constexpr auto& probe = cards::definition(static_cast<int>(CardKind::catalog_subtype_probe));
static_assert(static_cast<unsigned>(Subtype::catalog_extension_17) == 65);
static_assert(probe.subtype == Subtype::elemental);
static_assert(probe.has_subtype(Subtype::elemental));
static_assert(probe.has_subtype(Subtype::warrior));
static_assert(probe.has_subtype(Subtype::elf));
static_assert(probe.has_subtype(Subtype::beast));
static_assert(probe.has_subtype(Subtype::catalog_extension_17));
static_assert(!probe.has_subtype(Subtype::catalog_extension_16));
static_assert(!probe.has_subtype(Subtype::count));
int main() { return 0; }
