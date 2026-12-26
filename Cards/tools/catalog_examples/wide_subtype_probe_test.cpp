// Only built in a copied native tree with synthetic high-ID enum entries.
#include "../rules/card_rules.hpp"

using cards::Subtype;
using cards::subtype_bit;

// Cross each of the relevant machine-word boundaries. Keep a low subtype too.
constexpr cards::Definition probe{
    .subtype = Subtype::goblin,
    .additional_subtypes = subtype_bit(Subtype::elf)
        | subtype_bit(Subtype::catalog_wide_probe_63)
        | subtype_bit(Subtype::catalog_wide_probe_64)
        | subtype_bit(Subtype::catalog_wide_probe_127)
        | subtype_bit(Subtype::catalog_wide_probe_128)
        | subtype_bit(Subtype::catalog_wide_probe_255)
        | subtype_bit(Subtype::catalog_wide_probe_256)
        | subtype_bit(Subtype::catalog_wide_probe_511)
};
static_assert(static_cast<unsigned>(Subtype::catalog_wide_probe_64) == 64);
static_assert(static_cast<unsigned>(Subtype::catalog_wide_probe_511) == 511);
static_assert(static_cast<unsigned>(Subtype::count) == cards::subtype_capacity);
static_assert(probe.has_subtype(Subtype::goblin));
static_assert(probe.has_subtype(Subtype::elf));
static_assert(probe.has_subtype(Subtype::catalog_wide_probe_63));
static_assert(probe.has_subtype(Subtype::catalog_wide_probe_64));
static_assert(probe.has_subtype(Subtype::catalog_wide_probe_127));
static_assert(probe.has_subtype(Subtype::catalog_wide_probe_128));
static_assert(probe.has_subtype(Subtype::catalog_wide_probe_255));
static_assert(probe.has_subtype(Subtype::catalog_wide_probe_256));
static_assert(probe.has_subtype(Subtype::catalog_wide_probe_511));
static_assert(!probe.has_subtype(Subtype::catalog_wide_probe_65));
static_assert(!probe.has_subtype(Subtype::catalog_wide_probe_510));
static_assert(!probe.has_subtype(Subtype::count));
static_assert(!probe.has_subtype(static_cast<Subtype>(65535)));
static_assert(subtype_bit(Subtype::count) == cards::SubtypeMask{});
static_assert(!cards::SubtypeMask::single(512).contains(512));

int main() {
    // Runtime membership for every ID in the enlarged vocabulary.
    for (unsigned i = 0; i < cards::subtype_capacity; ++i) {
        const auto id = static_cast<Subtype>(i);
        const bool expected = id == Subtype::goblin || id == Subtype::elf
            || i == 63 || i == 64 || i == 127 || i == 128 || i == 255 || i == 256 || i == 511;
        if (probe.has_subtype(id) != expected) return 1;
    }
    return 0;
}
