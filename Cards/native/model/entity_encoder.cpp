#include "arena_sparse_scope.hpp"
#include <cstdlib>
#include <string>

namespace {
inline bool p65f2c2_enabled() {
    static const bool enabled = [] { const char* p = std::getenv("CARDS_CACHED_ARENA_FLAGS"); return p && p[0]=='1' && p[1]=='\0'; }();
    return enabled;
}
inline const char* p65f2c2_cards_entity_direct_sparse() {
    if (!p65f2c2_enabled() || cards::detail::arena_sparse::candidate != nullptr)
        return cards::detail::arena_sparse::flag("CARDS_ENTITY_DIRECT_SPARSE");
    struct Saved { bool present; std::string value; };
    static const Saved saved = [] { const char* p = cards::detail::arena_sparse::flag("CARDS_ENTITY_DIRECT_SPARSE"); return Saved{p != nullptr, p ? p : ""}; }();
    return saved.present ? saved.value.c_str() : nullptr;
}
inline const char* p65f2c2_cards_entity_sparse_first() {
    if (!p65f2c2_enabled() || cards::detail::arena_sparse::candidate != nullptr)
        return cards::detail::arena_sparse::flag("CARDS_ENTITY_SPARSE_FIRST");
    struct Saved { bool present; std::string value; };
    static const Saved saved = [] { const char* p = cards::detail::arena_sparse::flag("CARDS_ENTITY_SPARSE_FIRST"); return Saved{p != nullptr, p ? p : ""}; }();
    return saved.present ? saved.value.c_str() : nullptr;
}
inline const char* p65f2c2_cards_entity_sparse_only_input() {
    if (!p65f2c2_enabled() || cards::detail::arena_sparse::candidate != nullptr)
        return cards::detail::arena_sparse::flag("CARDS_ENTITY_SPARSE_ONLY_INPUT");
    struct Saved { bool present; std::string value; };
    static const Saved saved = [] { const char* p = cards::detail::arena_sparse::flag("CARDS_ENTITY_SPARSE_ONLY_INPUT"); return Saved{p != nullptr, p ? p : ""}; }();
    return saved.present ? saved.value.c_str() : nullptr;
}
inline const char* p65f2c2_cards_entity_sparse_reserve() {
    if (!p65f2c2_enabled() || cards::detail::arena_sparse::candidate != nullptr)
        return cards::detail::arena_sparse::flag("CARDS_ENTITY_SPARSE_RESERVE");
    struct Saved { bool present; std::string value; };
    static const Saved saved = [] { const char* p = cards::detail::arena_sparse::flag("CARDS_ENTITY_SPARSE_RESERVE"); return Saved{p != nullptr, p ? p : ""}; }();
    return saved.present ? saved.value.c_str() : nullptr;
}
inline const char* p65f2c2_cards_relation_sparse_first() {
    if (!p65f2c2_enabled() || cards::detail::arena_sparse::candidate != nullptr)
        return cards::detail::arena_sparse::flag("CARDS_RELATION_SPARSE_FIRST");
    struct Saved { bool present; std::string value; };
    static const Saved saved = [] { const char* p = cards::detail::arena_sparse::flag("CARDS_RELATION_SPARSE_FIRST"); return Saved{p != nullptr, p ? p : ""}; }();
    return saved.present ? saved.value.c_str() : nullptr;
}
inline const char* p65f2c2_cards_relation_sparse_track() {
    if (!p65f2c2_enabled() || cards::detail::arena_sparse::candidate != nullptr)
        return cards::detail::arena_sparse::flag("CARDS_RELATION_SPARSE_TRACK");
    struct Saved { bool present; std::string value; };
    static const Saved saved = [] { const char* p = cards::detail::arena_sparse::flag("CARDS_RELATION_SPARSE_TRACK"); return Saved{p != nullptr, p ? p : ""}; }();
    return saved.present ? saved.value.c_str() : nullptr;
}
}

#include "../ai/frontier_profile.hpp"
/*!
 * @file entity_encoder.cpp
 * @brief Encode visible cards, relationships and action arguments for the entity models.
 *
 * Combines generated card and action templates with live entities, tactical links
 * and action arguments. The resulting row groups carry ownership information for pooling.
 */
#include "entity_encoder.hpp"
#include "exact_inference_input.hpp"
#include "../engine/priority_state.hpp"

#include <cmath>
#include <algorithm>
#include <tuple>
#include <bit>
#include <cstring>
#include <cstdlib>
#include <string>
namespace {
inline bool p65f2c_enabled() {
    static const bool enabled = [] { const char* p = std::getenv("CARDS_CACHED_RUNTIME_CONFIG"); return p && p[0] == '1' && p[1] == '\0'; }();
    return enabled;
}
inline const char* p65f2c_cards_entity_mask_mode() {
    if (!p65f2c_enabled()) return std::getenv("CARDS_ENTITY_MASK_MODE");
    static const std::string value = [] { const char* p = std::getenv("CARDS_ENTITY_MASK_MODE"); return std::string(p ? p : ""); }();
    return value.empty() ? nullptr : value.c_str();
}
inline const char* p65f2c_cards_entity_sparse_audit() {
    if (!p65f2c_enabled()) return std::getenv("CARDS_ENTITY_SPARSE_AUDIT");
    static const std::string value = [] { const char* p = std::getenv("CARDS_ENTITY_SPARSE_AUDIT"); return std::string(p ? p : ""); }();
    return value.empty() ? nullptr : value.c_str();
}
inline const char* p65f2c_cards_relation_coverage_audit() {
    if (!p65f2c_enabled()) return std::getenv("CARDS_RELATION_COVERAGE_AUDIT");
    static const std::string value = [] { const char* p = std::getenv("CARDS_RELATION_COVERAGE_AUDIT"); return std::string(p ? p : ""); }();
    return value.empty() ? nullptr : value.c_str();
}
inline const char* p65f2c_cards_relation_key_audit() {
    if (!p65f2c_enabled()) return std::getenv("CARDS_RELATION_KEY_AUDIT");
    static const std::string value = [] { const char* p = std::getenv("CARDS_RELATION_KEY_AUDIT"); return std::string(p ? p : ""); }();
    return value.empty() ? nullptr : value.c_str();
}
inline const char* p65f2c_cards_entity_sparse_first_parity() {
    if (!p65f2c_enabled()) return std::getenv("CARDS_ENTITY_SPARSE_FIRST_PARITY");
    static const std::string value = [] { const char* p = std::getenv("CARDS_ENTITY_SPARSE_FIRST_PARITY"); return std::string(p ? p : ""); }();
    return value.empty() ? nullptr : value.c_str();
}
inline const char* p65f2c_cards_entity_inference_parity() {
    if (!p65f2c_enabled()) return std::getenv("CARDS_ENTITY_INFERENCE_PARITY");
    static const std::string value = [] { const char* p = std::getenv("CARDS_ENTITY_INFERENCE_PARITY"); return std::string(p ? p : ""); }();
    return value.empty() ? nullptr : value.c_str();
}
inline const char* p65f2c_cards_information_cache_light() {
    if (!p65f2c_enabled()) return std::getenv("CARDS_INFORMATION_CACHE_LIGHT");
    static const std::string value = [] { const char* p = std::getenv("CARDS_INFORMATION_CACHE_LIGHT"); return std::string(p ? p : ""); }();
    return value.empty() ? nullptr : value.c_str();
}
inline const char* p65f2c_cards_information_cache_fast() {
    if (!p65f2c_enabled()) return std::getenv("CARDS_INFORMATION_CACHE_FAST");
    static const std::string value = [] { const char* p = std::getenv("CARDS_INFORMATION_CACHE_FAST"); return std::string(p ? p : ""); }();
    return value.empty() ? nullptr : value.c_str();
}
}

#include <cstdio>
#include <limits>
#include <map>
#include <mutex>
#include <set>

namespace cards::detail {
namespace {
constexpr int groups = entity_group_count, base_globals = 24, action_width = 36;
constexpr auto one = 0.69314718055994530942;  // log1p(1)

struct Range { int begin, end; };
struct SparseFeature { int index; double value; };
struct EntityWidths { std::size_t globals, entity, relation, argument; };
/*!
 * @brief Collect static semantic features and ability references for a card definition.
 *
 * Binds generated feature and ability ranges to a definition used by a visible entity.
 */
struct CardEntityTemplate {
    std::uint64_t subtypes;
    std::array<int, 5> semantics;
    int granted_trigger;
    std::array<int, 4> triggered_stack;
    int granted_stack;
};
/*!
 * @brief Describe the semantic group and arguments needed to encode an action.
 *
 * Describes static action features and the recipes used to construct arguments and tactical effects.
 */
struct EntityActionTemplate {
    bool supported;
    int semantics;
    Range bindings;
    std::array<int, 2> x_counts;
    int stack_semantics;
    std::array<int, 2> stack_targets;
    Range effects;
    bool has_mana;
};
struct ExtraEntityActivation { int definition, index; EntityActionTemplate recipe; };
struct ChoiceActionTemplate {
    CardKind definition;
    int mode;
    bool variable;
    unsigned x_roles;
    EntityActionTemplate recipe;
};
struct ArgumentTemplate { int role, group, order, selector, semantics; };
enum SignalSubject { any_subject, source_subject, another_subject, controlled_subject,
                     another_controlled_subject, created_subject, controller_subject,
                     target_subject, unspecified_subject };
struct MechanicSignal {
    int event, subject, origin, destination, type, counter;
};
struct LiveAbility {
    Range produces, reacts;
    int zones;
    std::uint64_t printed, requirements;
    int rule;
    Range guards;
    bool tap;
    struct Trigger { int flags, origin, destination, type, counter, max_power; } trigger;
};
/*!
 * @brief Hold the effective ability features used to build the current tactical view.
 *
 * Groups the active mechanical signals and their related ability data for a visible card.
 */
struct LiveProfile {
    Range abilities;
    std::array<int, 12> roles;
    int unknowns;
    unsigned types;
};
/*!
 * @brief Describes a generated tactical prerequisite and the ranges used by its children.
 */
struct RequirementTemplate {
    int kind, phase, subject, semantics;
    Range features, children;
    int zone, color;
    double amount;
    bool has_amount, committed;
    int resource;
};
struct EventGuard { int event, requirement; };
enum TacticalEffectKind { unknown_effect, move_effect, tap_effect, sacrifice_effect, damage_effect,
                          destroy_effect, counter_effect, modify_effect, spell_event };
/*!
 * @brief Describes a generated effect recipe before an action binds its operands.
 */
struct TacticalEffect {
    int kind, role, recipient, destination, requirement;
    Range signals;
    unsigned bindings;
    bool protection;
};
#include "generated/entity_catalog.inc"
#include "generated/ability_bundles.inc"

const EntityActionTemplate* activation_recipe(int schema, int definition, int index) noexcept {
    if (!index) return &activation_entities[schema-2][definition];
#ifdef CARDS_EXTRA_ENTITY_ACTIVATIONS
    const auto table=schema==2 ? std::span<const ExtraEntityActivation>(extra_activation_v2)
        : schema==3 ? std::span<const ExtraEntityActivation>(extra_activation_v3)
        : std::span<const ExtraEntityActivation>(extra_activation_v4);
    const auto key=std::pair{definition,index};
    const auto it=std::lower_bound(table.begin(),table.end(),key,
        [](const auto& row,const auto& k){return std::pair{row.definition,row.index}<k;});
    if (it!=table.end() && it->definition==definition && it->index==index) return &it->recipe;
#endif
    return nullptr;
}

// Generated only for explicitly enabled authored choice definitions.
// Ordinary casts keep the direct indexed static recipe path.
const ChoiceActionTemplate* authored_choice(int schema, int definition, int key) noexcept {
#ifdef CARDS_AUTHORED_CHOICE_RECIPES
    const auto table = schema == 2 ? std::span<const ChoiceActionTemplate>(choice_v2)
        : schema == 3 ? std::span<const ChoiceActionTemplate>(choice_v3)
        : std::span<const ChoiceActionTemplate>(choice_v4);
    if (key < 0 || cards::payment_form(cards::cast_payment(key)) != 0) return nullptr;
    for (const auto& entry : table) {
        if (static_cast<int>(entry.definition) == definition && entry.mode == cards::cast_mode(key)
                && (entry.variable || cards::cast_payment(key) == 0)) return &entry;
    }
#else
    (void)schema; (void)definition; (void)key;
#endif
    return nullptr;
}

static_assert(std::size(cards_v2) == static_cast<int>(CardKind::count));
static_assert(std::size(cards_v3) == std::size(cards_v2) && std::size(cards_v4) == std::size(cards_v2));
// The generated masks describe the legacy neural column ABI, not the
// expanded rule subtype bitset. Reject any mask that overlaps later features.
constexpr unsigned neural_subtype_columns = 48;
static_assert([] {
    for (const auto* table : {cards_v2, cards_v3, cards_v4})
        for (std::size_t id = 0; id < std::size(cards_v2); ++id)
            if (table[id].subtypes >> neural_subtype_columns) return false;
    return true;
}(), "generated neural subtype mask exceeds the frozen feature vocabulary");
static_assert(std::size(ability_groups) == std::size(cards_v4));

static_assert(std::size(spell_v2) == std::size(cards_v2));
static_assert(std::size(spell_v3) == std::size(cards_v3));
static_assert(std::size(spell_v4) == std::size(cards_v4));

static_assert(std::size(activation_v2) == std::size(cards_v2));
static_assert(std::size(activation_v3) == std::size(cards_v3));
static_assert(std::size(activation_v4) == std::size(cards_v4));

static_assert(std::size(mana_v2) == std::size(cards_v2));
static_assert(std::size(mana_v3) == std::size(cards_v3));
static_assert(std::size(mana_v4) == std::size(cards_v4));

static_assert(std::size(profiles_3) == std::size(cards_v3));
static_assert(std::size(profiles_4) == std::size(cards_v4));

constexpr auto legacy_bundle_count = std::size(semantic_bundles);
constexpr auto identity_base = legacy_bundle_count + std::size(ability_semantic_bundles);
constexpr auto identity_count = static_cast<std::size_t>(CardKind::count) - 1;
// Only the experimental identity-only model needs one dedicated input
// column for every definition. The semantic encoder uses shared features.
constexpr bool identity_supported = identity_count <= entity_semantic_width;

int card_bundle(const PooledModel& model, int definition, int semantic) {
    if (!model.identity_semantics) return semantic;
    return definition > 0 ? static_cast<int>(identity_base + definition - 1) : 0;
}

static_assert([] {
    for (const auto& recipe : req_templates) {
        for (int i = recipe.features.begin + 1; i < recipe.features.end; ++i) {
            if (req_features[i - 1].index >= req_features[i].index) return false;
        }
    }
    return true;
}());

constexpr std::size_t requirement_tree_size(int id) {
    std::size_t size = 1;
    const auto children = req_templates[id].children;
    for (int i = children.begin; i < children.end; ++i) size += requirement_tree_size(req_children[i]);
    return size;
}

constexpr auto requirement_tree_sizes = [] {
    std::array<std::size_t, std::size(req_templates)> sizes{};
    for (int i = 0; i < static_cast<int>(sizes.size()); ++i) sizes[i] = requirement_tree_size(i);
    return sizes;
}();

double norm(double n) { return n == 0 ? 0. : std::copysign(std::log1p(std::abs(n)), n); }

// Integer-valued rows contain repeated small counts and flags. Build
// the table with the reference transform, including signed values.
constexpr int norm_min = -64, norm_max = 256;
const auto integer_norms = [] {
    std::array<double, norm_max - norm_min + 1> result{};
    for (int i = norm_min; i <= norm_max; ++i) result[i - norm_min] = norm(i);
    return result;
}();

double norm_integer(int n) {
    return n >= norm_min && n <= norm_max ? integer_norms[n - norm_min] : norm(n);
}


bool compatible(const MechanicSignal& signal, const MechanicSignal& required, bool same, bool tactical) {
    if (signal.event != required.event) return false;
    const auto matches = [&](int actual, int wanted) { return wanted < 0 || actual == wanted || (tactical && actual < 0); };
    if (!matches(signal.origin, required.origin) || !matches(signal.destination, required.destination)
            || !matches(signal.type, required.type) || !matches(signal.counter, required.counter)) return false;
    if (required.subject == source_subject && ((!same && signal.subject == source_subject)
            || (!tactical && signal.subject != source_subject))) return false;
    return !same || signal.subject != source_subject
        || (required.subject != another_subject && required.subject != another_controlled_subject);
}

/*!
 * @brief Connects a visible card slot to its current zone and the tactical data derived for it.
 */
struct LiveCard {
    int slot, entity, controller, zone;
    const LiveProfile* profile;
    std::array<int, 12> roles;
    std::uint64_t enablers = 0, payoffs = 0;
    int missing = 0;
    bool operator==(const LiveCard&) const = default;
};

/*!
 * @brief Associates a live ability with a mechanic and the checks that can enable it.
 */
struct LiveLink {
    int source, target, source_ability, target_ability, event, status, requirements;
    int check = -1;
    bool operator==(const LiveLink&) const = default;
};

enum Assessment { satisfied, unsatisfied, unknown };
constexpr int requirement_source = 0, requirement_controller = 1, requirement_target = 2;
constexpr int phase_cost = 0, phase_effect = 1;
// Most requirement recipes have at most four direct children. Larger
// generated recipes and compound actions retain an unbounded fallback.
struct CheckChildren {
    std::array<int, 4> local{};
    std::vector<int> overflow;
    std::size_t count = 0;

    const int* begin() const { return overflow.empty() ? local.data() : overflow.data(); }
    const int* end() const { return begin() + count; }
    std::size_t size() const { return count; }
    bool empty() const { return count == 0; }
    bool operator==(const CheckChildren& other) const { return std::ranges::equal(*this, other); }

    void push_back(int child) {
        if (count < local.size()) local[count] = child;
        else {
            if (overflow.empty()) overflow.assign(local.begin(), local.end());
            overflow.push_back(child);
        }
        ++count;
    }
};

/*!
 * @brief Records whether one tactical requirement holds on the visible board, including
 * the results of any nested checks.
 */
struct Check {
    int recipe;
    Assessment status = unknown;
    std::array<int, 3> subjects{-1, -1, -1};
    CheckChildren children;
    int available = 0;
    bool has_available = false;
    int amount = -1;
    bool operator==(const Check&) const = default;
};

/*!
 * @brief Carries a tactical effect with operands resolved for a particular action.
 */
struct BoundEffect {
    const TacticalEffect* recipe;
    int source;
    std::array<int, 3> targets{-1, -1, -1};
};

template<class T, class Modify>
void track_relation_growth(RequirementPredictionProfile* profile, std::vector<T>& buffer, Modify modify) {
    const auto old_capacity = profile ? buffer.capacity() : 0;
    modify();
    if (profile && buffer.capacity() != old_capacity) {
        ++profile->relation_allocations;
        profile->relation_allocated_bytes += buffer.capacity() * sizeof(T);
    }
}

/*!
 * @brief Own contiguous feature rows and their reference columns until inference or export.
 *
 * Owns feature values and parallel reference columns. A batch view borrows
 * their current storage until the rows change.
 */
struct Rows {
    std::size_t width;
    std::vector<double> values;
    std::vector<std::int64_t> owner, source, target, bundle, parent;
    RequirementPredictionProfile* profile = nullptr;

    // P62c: optional row-major nonzero masks. Dense values remain authoritative.
    std::vector<std::uint64_t> nonzero_masks;
    bool track_nonzero = false;

    // P63b1: internal sparse row storage; not enabled by production paths yet.
    std::vector<std::vector<SparseRelationFeature>> sparse_rows;
    bool track_sparse = false;
    bool sparse_first = false;

    void set_sparse_feature(std::size_t r, std::size_t c, double value) {
        auto& features = sparse_rows[r];
        if (features.empty() || features.back().column < c) {
            if (value != 0.) features.push_back({static_cast<std::uint16_t>(c), value});
            return;
        }
        auto it = std::lower_bound(features.begin(), features.end(), c,
            [](const SparseRelationFeature& f, std::size_t column) { return f.column < column; });
        if (it != features.end() && it->column == c) {
            if (value == 0.) features.erase(it);
            else it->value = value;
        } else if (value != 0.) {
            features.insert(it, {static_cast<std::uint16_t>(c), value});
        }
    }

    std::size_t mask_stride() const { return (width + 63) / 64; }
    void enable_nonzero_tracking() {
        track_nonzero = true;
        nonzero_masks.assign(owner.size() * mask_stride(), 0);
        for (std::size_t r = 0; r < owner.size(); ++r)
            for (std::size_t c = 0; c < width; ++c)
                if (values[r * width + c] != 0.)
                    nonzero_masks[r * mask_stride() + c / 64] |= std::uint64_t{1} << (c % 64);
    }
    void set_relation_feature(std::size_t c, double value) {
        const auto r = owner.size() - 1;
        set_feature(r, c, value);
        if (track_sparse && !sparse_first) set_sparse_feature(r, c, value);
    }
    void set_feature(std::size_t r, std::size_t c, double value) {
        if (sparse_first) {
            set_sparse_feature(r, c, value);
            return;
        }
        values[r * width + c] = value;
        if (track_nonzero) {
            auto& word = nonzero_masks[r * mask_stride() + c / 64];
            const auto bit = std::uint64_t{1} << (c % 64);
            if (value != 0.) word |= bit;
            else word &= ~bit;
        }
    }

    explicit Rows(std::size_t width) : width(width) {}
    void append_references(int who, int from, int to, int semantics, int ancestor) {
        owner.push_back(who);
        source.push_back(from);
        target.push_back(to);
        bundle.push_back(semantics);
        parent.push_back(ancestor);
    }
    std::span<double> append(int who = 0, int from = -1, int to = -1, int semantics = 0, int ancestor = -1) {
        const auto offset = values.size();
        if (!sparse_first)
            track_relation_growth(profile, values, [&] { values.resize(offset + width); });
        append_references(who, from, to, semantics, ancestor);
        if (track_sparse) {
            if (sparse_rows.size() < owner.size()) sparse_rows.resize(owner.size());
            auto& sparse_row = sparse_rows[owner.size() - 1];
            sparse_row.clear();
            // P63c6: reserve once per retained row, only in the experimental mode.
            const bool reserve_sparse = [] {
                const char* mode = p65f2c2_cards_entity_sparse_reserve();
                return mode && std::strcmp(mode, "1") == 0;
            }();
            if (sparse_first && reserve_sparse && sparse_row.capacity() < 32)
                sparse_row.reserve(32);
        }
        if (track_nonzero) nonzero_masks.resize(owner.size() * mask_stride(), 0);
        if (sparse_first) return {};
        return std::span(values).subspan(offset, width);
    }
    bool exact(const Rows& other) const {
        if (width != other.width || owner != other.owner || source != other.source
            || target != other.target || bundle != other.bundle || parent != other.parent) return false;
        if (!sparse_first && !other.sparse_first)
            return values.size() == other.values.size()
                && (values.empty() || !std::memcmp(values.data(), other.values.data(), values.size()*sizeof(double)));
        if (!sparse_first) return other.exact(*this);
        if (sparse_rows.size() < owner.size()) return false;
        if (other.sparse_first && other.sparse_rows.size() < owner.size()) return false;
        if (!other.sparse_first && other.values.size() != owner.size()*width) return false;
        for (std::size_t r=0; r<owner.size(); ++r) {
            const auto& a=sparse_rows[r];
            std::size_t next=0;
            for (std::size_t c=0; c<width; ++c) {
                double expected=0.;
                if (other.sparse_first) {
                    const auto& b=other.sparse_rows[r];
                    if (next<b.size() && b[next].column==c) expected=b[next++].value;
                } else expected=other.values[r*width+c];
                if (expected==0.) continue;
                // Compare nonzero features bitwise; sparse storage canonicalizes signed zero.
                if (a.empty()) return false;
                const auto it=std::lower_bound(a.begin(),a.end(),c,
                    [](const SparseRelationFeature& f,std::size_t col){return f.column<col;});
                if (it==a.end() || it->column!=c || std::memcmp(&it->value,&expected,sizeof(double))) return false;
            }
            if (other.sparse_first && next!=other.sparse_rows[r].size()) return false;
            std::size_t previous=0;
            bool first=true;
            for (const auto& f:a) {
                if (f.column>=width || f.value==0. || (!first && f.column<=previous)) return false;
                if (!other.sparse_first && std::memcmp(&f.value,&other.values[r*width+f.column],sizeof(double))) return false;
                previous=f.column; first=false;
            }
            if (other.sparse_first && a.size()!=other.sparse_rows[r].size()) return false;
        }
        return true;
    }
    PolicyValueRows view() const {
        return {owner.size(), width, values.data(), owner.data(), source.data(), target.data(), bundle.data(), parent.data()};
    }
    void clear() {
        values.clear();
        nonzero_masks.clear();
        // Retain row buffers; append clears each row before reuse.
        owner.clear();
        source.clear();
        target.clear();
        bundle.clear();
        parent.clear();
    }
};

struct RequirementRelations {
    std::vector<SparseRelationRow> rows;
    std::vector<SparseRelationFeature> features;
    RequirementPredictionProfile* profile = nullptr;

    void clear() {
        rows.clear();
        features.clear();
    }

    SparseRelationView view() const { return {rows, features}; }

    bool exact(const RequirementRelations& other) const {
        if (rows.size() != other.rows.size() || features.size() != other.features.size()) return false;
        for (std::size_t i = 0; i < rows.size(); ++i) {
            const auto& a=rows[i]; const auto& b=other.rows[i];
            if (a.offset != b.offset || a.source != b.source || a.target != b.target || a.count != b.count) return false;
        }
        for (std::size_t i = 0; i < features.size(); ++i) {
            const auto& a=features[i]; const auto& b=other.features[i];
            if (a.column != b.column || std::memcmp(&a.value,&b.value,sizeof(double))) return false;
        }
        return true;
    }

    void reserve(std::size_t row_count) {
        track_relation_growth(profile, rows, [&] { rows.reserve(row_count); });
        // The row count is exact. The nonzero count varies with each check.
        track_relation_growth(profile, features, [&] { features.reserve(row_count * 12); });
    }

    void append_feature(std::uint16_t column, double value) {
        if (value != 0.) track_relation_growth(profile, features, [&] { features.push_back({column, value}); });
    }

    void finish_row(std::size_t offset, int source, int target) {
        const auto count = static_cast<std::uint16_t>(features.size() - offset);
        track_relation_growth(profile, rows, [&] { rows.push_back({offset, source, target, count}); });
    }

    void append_dense(Rows& output) const {
        for (const auto& relation : rows) {
            auto row = output.append(0, relation.source, relation.target);
            for (const auto feature : std::span(features).subspan(relation.offset, relation.count)) {
                row[feature.column] = feature.value;
            }
        }
    }
};

void append_ability_entities(const PooledModel& model, Rows& entities, Rows& relations, int from, int group, int definition, int location) {
    P58B_ALLOC_SCOPE(ability_rows);
    const auto range = ability_groups[definition][location];
    for (int item = range.begin; item < range.end; ++item) {
        const auto to = static_cast<int>(entities.owner.size());
        const auto bundle = legacy_bundle_count + ability_group_members[item];
        entities.append(group, -1, -1, card_bundle(model, definition, static_cast<int>(bundle)));
        entities.set_feature(static_cast<std::size_t>(to), 0, -one);
        // Negative marks the intrinsic card-to-ability edge.
        relations.append(0, from, to);
        relations.set_relation_feature(7, -one);
    }
}

std::array<double, 15> append_deck_rows(const PooledModel& model, const DeckModelProfile& deck, int group,
                                      Rows& entities, Rows& relations) {
    P58B_ALLOC_SCOPE(deck_rows);
    const int base = static_cast<int>(entities.owner.size());
    std::array<int, 15> summary{};
    for (const auto& card : deck.cards) {
        const auto entity = entities.owner.size();
        entities.append(group, -1, -1, printed_semantics[model.schema - 3][card.kind]);
        entities.set_feature(entity, entity_base_width + 1, one);
        for (std::size_t role = 0; role < card.roles.size(); ++role) {
            entities.set_feature(entity, entity_base_width + 2 + role, norm_integer(card.roles[role]));
            summary[role] += card.copies * card.roles[role];
        }
        entities.set_feature(entity, entity_base_width + 14, norm_integer(card.copies));
        entities.set_feature(entity, entity_base_width + 15, norm_integer(card.unknowns));
        entities.set_feature(entity, entity_base_width + 16, norm_integer(card.missing));
        summary[12] += card.copies;
        summary[13] += card.copies * card.unknowns;
    }
    for (const auto& link : deck.links) {
        relations.append(0, base + link.source, base + link.target);
        if (link.mechanic >= 0 && link.mechanic < mechanic_width) relations.set_relation_feature(8 + link.mechanic, one);
        relations.set_relation_feature(18, norm_integer(link.requirements));
        relations.set_relation_feature(19, one);
    }
    if (model.dynamic_decks) {
        for (int i = 0; i < static_cast<int>(deck.cards.size()); ++i) {
            append_ability_entities(model, entities, relations, base + i, group, deck.cards[i].kind, 6);
        }
    }
    summary[14] = 1;
    std::array<double, 15> result{};
    std::transform(summary.begin(), summary.end(), result.begin(), norm_integer);
    return result;
}

std::shared_ptr<const DeckFeatureEmbeddings> cached_deck(const PooledModel& model,
                                                         const std::shared_ptr<const DeckModelProfile>& deck) {
    {
        std::scoped_lock lock(model.deck_cache_mutex);
        if (const auto found = model.deck_cache.find(deck); found != model.deck_cache.end()) return found->second;
    }
    auto encoded = std::make_shared<DeckFeatureEmbeddings>();
    const auto& widths = entity_widths[model.schema - 1];
    Rows entities(widths.entity), relations(widths.relation);
    // Layer inputs are independent of relative group. Only the merge assigns ownership.
    encoded->globals = append_deck_rows(model, *deck, 10, entities, relations);
    embed_deck_features(model.weights, entities.view(), relations.view(), model.semantic_embeddings, *encoded);
    std::scoped_lock lock(model.deck_cache_mutex);
    if (const auto found = model.deck_cache.find(deck); found != model.deck_cache.end()) return found->second;
    if (model.deck_cache.size() >= 128) model.deck_cache.erase(model.deck_cache.begin());
    return model.deck_cache.emplace(deck, std::move(encoded)).first->second;
}
}

} // namespace cards::detail

std::shared_ptr<const GameDeckProfiles> build_game_deck_profiles(const GameConfig& game) {
#ifdef CARDS_RUNTIME_ONLY_CATALOG
    // Do not interpret disabled compatibility rows as a real deck profile.
    (void)game;
    return {};
#endif
    using namespace cards::detail;
    using Roster = std::array<int, static_cast<int>(CardKind::count)>;
    static std::mutex mutex;
    static std::map<Roster, std::shared_ptr<const DeckModelProfile>> cache;
    auto result = std::make_shared<GameDeckProfiles>();
    result->public_lists = (game.menu_flags & MenuFlag::open_decklists) != 0;
    const int* next = game.definitions;
    for (int seat = 0; seat < 2; ++seat) {
        Roster counts{};
        for (int copy = 0; copy < game.deck_size[seat]; ++copy) ++counts[*next++];
        std::scoped_lock lock(mutex);
        if (const auto found = cache.find(counts); found != cache.end()) {
            result->decks[seat] = found->second;
            continue;
        }
        auto profile = std::make_shared<DeckModelProfile>();
        for (int kind = 1; kind < static_cast<int>(counts.size()); ++kind) {
            if (!counts[kind]) continue;
            const auto& printed = profiles_4[kind][0];
            profile->cards.push_back({kind, counts[kind], printed.unknowns, 0, printed.roles, {}});
        }
        const auto add_role = [](DeckModelProfile::Card& card, const LiveAbility& ability, int role) {
            for (auto mask = ability.printed; mask; mask &= mask - 1) {
                const auto addition = std::pair{std::countr_zero(mask), role};
                if (std::ranges::find(card.additions, addition) != card.additions.end()) continue;
                card.additions.push_back(addition);
                ++card.roles[role];
            }
        };
        for (int dst = 0; dst < static_cast<int>(profile->cards.size()); ++dst) {
            auto& target = profile->cards[dst];
            const auto consumers = profiles_4[target.kind][0].abilities;
            for (int d = consumers.begin; d < consumers.end; ++d) {
                const auto& consumer = live_abilities[d];
                for (int r = consumer.reacts.begin; r < consumer.reacts.end; ++r) {
                    const auto& required = mechanic_signals[r];
                    bool found = false;
                    for (int src = 0; src < static_cast<int>(profile->cards.size()); ++src) {
                        auto& source = profile->cards[src];
                        const auto producers = profiles_4[source.kind][0].abilities;
                        for (int s = producers.begin; s < producers.end; ++s) {
                            const auto& producer = live_abilities[s];
                            for (int q = producer.produces.begin; q < producer.produces.end; ++q) {
                                const auto& signal = mechanic_signals[q];
                                if (!compatible(signal, required, src == dst, true)
                                        && !(src == dst && source.copies > 1
                                             && compatible(signal, required, false, true))) continue;
                                found = true;
                                add_role(source, producer, role_enabler);
                                add_role(target, consumer, role_payoff);
                                const auto requirements = std::popcount(producer.requirements | consumer.requirements);
                                const auto duplicate = [&](const DeckModelProfile::Link& link) {
                                    return link.source == src && link.target == dst && link.mechanic == signal.event
                                        && link.requirements == requirements;
                                };
                                if (std::ranges::none_of(profile->links, duplicate)) {
                                    profile->links.push_back({src, dst, signal.event, requirements});
                                }
                            }
                        }
                    }
                    target.missing += !found;
                }
            }
        }
        if (cache.size() >= 128) cache.erase(cache.begin());
        result->decks[seat] = cache.emplace(counts, std::move(profile)).first->second;
    }
    return result;
}

namespace cards::detail {
std::array<std::size_t, 6> model_layer_widths(int schema, std::size_t hidden) {
    if (schema == 1) return {pooled_state_width, pooled_action_width, 0, 0, 0, 0};
    const auto& widths = entity_widths[schema - 1];
    return {widths.globals + groups * (hidden + 1) + hidden + 1, action_width + 3 * hidden,
        entity_semantic_width, widths.entity + hidden, widths.relation + 2 * hidden, widths.argument + 3 * hidden};
}

/*!
 * @brief Precompute the semantic embeddings for the model's shared feature bundles.
 */
void prepare_entity_model(PooledModel& model) {
    const auto hidden = model.weights.hidden;
    const auto append = [&](const auto& rows, const auto& entries, const auto& bundles, const auto& members) {
        std::vector<double> parts(std::size(rows) * hidden);
        for (std::size_t i = 0; i < std::size(rows); ++i) {
            std::array<double, entity_semantic_width> row{};
            for (int j = rows[i].begin; j < rows[i].end; ++j) {
                const auto feature = entries[j];
                row[feature.index] = feature.value;
            }
            semantic_embedding(model.weights, row, std::span(parts).subspan(i * hidden, hidden));
        }
        const auto offset = model.semantic_embeddings.size();
        model.semantic_embeddings.resize(offset + std::size(bundles) * hidden);
        for (std::size_t i = 0; i < std::size(bundles); ++i) {
            auto target = std::span(model.semantic_embeddings).subspan(offset + i * hidden, hidden);
            for (int j = bundles[i].begin; j < bundles[i].end; ++j) {
                const auto source = std::span(parts).subspan(members[j] * hidden, hidden);
                for (std::size_t k = 0; k < hidden; ++k) target[k] += source[k];
            }
        }
    };
    append(semantic_rows, semantic_entries, semantic_bundles, semantic_members);
    if (model.dynamic_decks) {
        append(ability_semantic_rows, ability_semantic_entries, ability_semantic_bundles, ability_semantic_members);
    }
    if (model.identity_semantics) {
        if constexpr (identity_supported) {
            const auto offset = model.semantic_embeddings.size();
            model.semantic_embeddings.resize(offset + identity_count * hidden);
            for (std::size_t i = 0; i < identity_count; ++i) {
                std::array<double, entity_semantic_width> row{};
                row[i] = 1.;
                semantic_embedding(model.weights, row, std::span(model.semantic_embeddings).subspan(offset + i * hidden, hidden));
            }
        } else {
            // Defensive guard for callers constructing a model outside the loader.
            throw std::invalid_argument("identity model exceeds semantic input width");
        }
    }
    if (model.schema == 4) {
        prepare_argument_semantics(model.weights, entity_widths[model.schema - 1].argument,
                                   model.semantic_embeddings, model.argument_semantic_projections);
    }
}

/*!
 * @brief Keep feature buffers and inference scratch capacity for one search.
 * Each prediction clears the logical rows before reading a viewer's state.
 */
// Only derived live-graph inputs are keyed. No raw hidden cards or sampled
// world identity, and no hash-only equality. Graph checks read zone/control,
// tapped and summoning sickness, player life/mana; links additionally read
// the initial profile/roles and exact entity indices. Stack, globals and
// action-dependent features remain live on every call.
struct GraphCardKey {
    LiveCard card;
    int tapped, sick;
    bool operator==(const GraphCardKey&) const = default;
};
struct GraphKey {
    int viewer = -1;
    std::array<int, 2 + 2*color_count> resources{};
    std::vector<GraphCardKey> cards;
    bool operator==(const GraphKey&) const = default;
};
struct FeatureGraphEntry {
    std::uint64_t age = 0;
    GraphKey key;
    std::vector<LiveCard> visible;
    std::vector<LiveLink> links;
    std::vector<Check> checks;
    RequirementRelations requirements;
};
struct NormalizedNode {
    bool valid = false;
    PooledEncoder::Node key{};
    std::array<double, std::tuple_size_v<PooledEncoder::Node>> values{};
    std::array<std::uint64_t, (std::tuple_size_v<PooledEncoder::Node> + 63) / 64> masks{};
};
struct FeatureCache {
    std::uint64_t epoch = 0, age = 0;
    GraphKey scratch;
    // Keep at most four complete graph versions per inference workspace.
    std::array<FeatureGraphEntry, 4> graphs;
    std::vector<NormalizedNode> nodes;
};
struct EntityWorkspace {
    struct Producer { int card, ability, signal; };
    // Per-inference scratch. Retain capacity across boards and preserve
    // producer insertion order within each event.
    std::array<std::vector<Producer>, live_event_count> producers;

    Rows state{0}, entities{0}, relations{0}, actions{0}, arguments{0};
    LeafInferenceStatus failure = LeafInferenceStatus::projection_rejected;
    RequirementRelations requirements;
    std::vector<LiveCard> visible;
    std::vector<LiveLink> links;
    std::vector<Check> checks;
    struct AssessmentEntry { int recipe, check, next; };
    using RequirementKey = std::tuple<int, int, int, int, int>;
    struct BoundLink { RequirementKey key; int counterpart, status, check; };
    std::vector<AssessmentEntry> assessments;
    std::vector<BoundLink> bound_links;
    struct ActionLink {
        int kind, from, to, event, status, check;
        bool operator==(const ActionLink&) const = default;
    };
    // These are temporary rows for one action. They do not escape the
    // encoder or participate in the board feature cache.
    std::vector<BoundEffect> bound_effects;
    std::vector<ActionLink> action_links;

    PredictionWorkspace prediction;
    std::unique_ptr<PredictionWorkspace> incremental_reference;
    std::vector<double> incremental_reference_logits;
    std::unique_ptr<FeatureCache> feature_cache;
    std::unique_ptr<EntityWorkspace> feature_reference;
    std::vector<std::size_t> argument_ends;
    std::vector<SparseRelationFeature> argument_features;

    void clear_arguments() {
        arguments.clear();
        argument_ends.clear();
        argument_features.clear();
    }

    void reset(const EntityWidths& widths) {
        failure = LeafInferenceStatus::projection_rejected;
        { P57_SCOPE(reset_entity_clear);
        state.clear();
        state.width = widths.globals;
        entities.clear();
        entities.width = widths.entity;
        }
        { P57_SCOPE(reset_entity_flags);
        const char* mask_mode = p65f2c_cards_entity_mask_mode();
        const char* sparse_mode = p65f2c_cards_entity_sparse_audit();
        const char* direct_mode = p65f2c2_cards_entity_direct_sparse();
        entities.track_sparse = (sparse_mode && std::strcmp(sparse_mode, "1") == 0)
            || (direct_mode && std::strcmp(direct_mode, "1") == 0);
        entities.track_nonzero = false;
        const char* first_mode = p65f2c2_cards_entity_sparse_first();
        const char* only_mode = p65f2c2_cards_entity_sparse_only_input();
        entities.sparse_first = first_mode && std::strcmp(first_mode, "1") == 0;
        if (entities.sparse_first && (!direct_mode || std::strcmp(direct_mode, "1") != 0 ||
                !only_mode || std::strcmp(only_mode, "1") != 0 ||
                (sparse_mode && std::strcmp(sparse_mode, "1") == 0) ||
                (mask_mode && std::strcmp(mask_mode, "2") == 0)))
            throw std::invalid_argument("incompatible sparse-first configuration");
        if (!entities.sparse_first && (entities.track_sparse || (mask_mode && (std::strcmp(mask_mode, "1") == 0 ||
                          std::strcmp(mask_mode, "2") == 0)))) {
            entities.enable_nonzero_tracking();
        }
        }
        { P57_SCOPE(reset_relation_flags);
        relations.clear();
        relations.sparse_first = false;
        const char* relation_mode = p65f2c2_cards_relation_sparse_track();
        relations.track_sparse = relation_mode && std::strcmp(relation_mode, "1") == 0;
        relations.width = widths.relation;
        }
        { P57_SCOPE(reset_other);
        actions.clear();
        actions.width = action_width;
        clear_arguments();
        arguments.width = widths.argument;
        requirements.clear();
        visible.clear();
        links.clear();
        checks.clear();
        }
    }
};

PooledInference::PooledInference() = default;
PooledInference::~PooledInference() = default;

std::span<const double> PooledInference::state_embedding() const noexcept {
    if (!entity_workspace || entity_workspace->failure != LeafInferenceStatus::ok) return {};
    return entity_workspace->prediction.states;
}

LeafInferenceStatus PooledInference::failure_stage() const noexcept {
    return entity_workspace ? entity_workspace->failure : LeafInferenceStatus::unsupported_request;
}

std::size_t PooledInference::copy_state_inputs(std::vector<double>& output) const {
    output.clear();
    if (!entity_workspace || entity_workspace->failure != LeafInferenceStatus::ok) return 0;
    const auto& w = *entity_workspace;
    const auto& p = w.prediction;
    if (w.state.owner.size() != 1 || p.group_counts.size() != entity_group_count
            || p.relation_counts.size() != 1) return 0;
    const auto append = [&](const auto& values) { output.insert(output.end(), values.begin(), values.end()); };
    append(w.state.values);
    append(p.groups);
    append(p.group_counts);
    append(p.relations);
    output.push_back(std::log1p(p.relation_counts[0]));
    return w.state.width;
}

// Relations and action arguments use the visible entity indices from this decision.
struct EntityEncoder {
    const PooledModel& model;
    const PriorityPosition& p;
    const int viewer;
    PooledEncoder view;
    EntityWorkspace& workspace;
    Rows &state, &entities, &relations, &actions, &arguments;
    RequirementRelations& relation_requirements;
    std::array<int, cards_capacity + 2> indices;
    std::array<int, cards_capacity> card_indices;
    std::array<int, cards_capacity> stack_spell_indices;
    std::vector<LiveCard>& visible;
    std::vector<LiveLink>& links;
    std::vector<Check>& checks;
    std::array<std::shared_ptr<const DeckFeatureEmbeddings>, 2> cached_decks;
    std::size_t deck_relation_offset = 0;
    std::size_t dense_requirement_count = 0;
    bool dense_requirements, sparse_arguments;
    NeuralForwardWork* detailed_work;
    FeatureCache* feature_cache = nullptr;
    FeatureGraphEntry* held_graph = nullptr;
    std::size_t held_checks = 0;
    bool graph_hit = false, topology_hit = false;
    std::array<std::uint64_t, feature_count> feature_stats{};
    int feature_mode = 0;

    EntityEncoder(const PooledModel& model, const PriorityPosition& position, int actor,
                  const SearchKnowledge& knowledge, EntityWorkspace& workspace, bool dense = false,
                  RequirementPredictionProfile* profile = nullptr, bool sparse = false, NeuralForwardWork* detail = nullptr, int cache_mode = 0)
        : model(model), p(position), viewer(actor), view(position, actor, knowledge, -1, false,
              model.extended_entities, model.skip_untap_features),
          workspace(workspace),
          state(workspace.state), entities(workspace.entities), relations(workspace.relations), actions(workspace.actions),
          arguments(workspace.arguments), relation_requirements(workspace.requirements), visible(workspace.visible),
          links(workspace.links), checks(workspace.checks), dense_requirements(dense), sparse_arguments(sparse),
          detailed_work(detail) {
        { P57_SCOPE(encoder_reset);
        workspace.reset(entity_widths[model.schema - 1]); }
        relations.profile = profile;
        relation_requirements.profile = profile;
        { P57_SCOPE(encoder_indices);
        indices.fill(-1);
        card_indices.fill(-1);
        if (model.stack_context == StackContext::arguments) stack_spell_indices.fill(-1); }
        feature_mode = cache_mode;
        if (feature_mode) {
            if (!workspace.feature_cache || workspace.feature_cache->epoch != model.feature_cache_epoch) {
                workspace.feature_cache = std::make_unique<FeatureCache>();
                workspace.feature_cache->epoch = model.feature_cache_epoch;
            }
            feature_cache = workspace.feature_cache.get();
        }
    }

    // Return borrowed graph buffers to the slot. Action checks appended after
    // board encoding are never stored. RAII also covers rejected actions.
    ~EntityEncoder() {
        if (!held_graph) return;
        checks.resize(held_checks);
        held_graph->visible.swap(visible);
        held_graph->links.swap(links);
        held_graph->checks.swap(checks);
        held_graph->requirements.rows.swap(relation_requirements.rows);
        held_graph->requirements.features.swap(relation_requirements.features);
    }

    int entity(int slot) const {
        return slot >= 0 && slot < static_cast<int>(indices.size()) ? indices[slot] : -1;
    }

    void fill_entity(int slot, int group, int semantics) {
        P57_SCOPE(entity);
        indices[slot] = static_cast<int>(entities.owner.size());
        auto row = entities.append(group, -1, -1, semantics);
        const auto& node = view.node(slot);
        if (feature_mode == 2 || feature_mode == 3) {
            ++feature_stats[feature_node_queries];
            auto& nodes = feature_cache->nodes;
            if (nodes.empty()) nodes.resize(cards_capacity + 2);
            auto& cached = nodes[slot];
            if (cached.valid && cached.key == node) {
                ++feature_stats[feature_node_hits];
            } else {
                cached.key = node;
                std::transform(node.begin(), node.end(), cached.values.begin(), norm_integer);
                cached.masks.fill(0);
                for (std::size_t c = 0; c < cached.values.size(); ++c) {
                    if (cached.values[c] != 0.)
                        cached.masks[c / 64] |= std::uint64_t{1} << (c % 64);
                }
                cached.valid = true;
            }
            if (entities.sparse_first) {
                for (std::size_t c = 0; c < cached.values.size(); ++c)
                    entities.set_feature(indices[slot], c, cached.values[c]);
            } else std::copy(cached.values.begin(), cached.values.end(), row.begin());
            if (entities.track_nonzero) {
                // The row was just appended and its mask words are zero.
                // Later feature writes still update the mask through set_feature.
                const auto offset = static_cast<std::size_t>(indices[slot]) * entities.mask_stride();
                std::copy(cached.masks.begin(), cached.masks.end(),
                          entities.nonzero_masks.begin() + offset);
            }
        } else if (entities.track_nonzero || entities.track_sparse) {
            for (std::size_t c = 0; c < node.size(); ++c)
                entities.set_feature(indices[slot], c, norm_integer(node[c]));
        } else std::transform(node.begin(), node.end(), row.begin(), norm_integer);
    }

    const DeckModelProfile* deck_for(int seat) const {
        if (!model.deck_features) return nullptr;
        if (!model.dynamic_decks) return &model.decks[seat];
        const auto& context = p.deck_profiles;
        return context && (seat == viewer || context->public_lists) ? context->decks[seat].get() : nullptr;
    }

    void relation(int kind, int from, int to, int order = 0) {
        P57_SCOPE(relation);
        if (from < 0 || to < 0) return;
        relations.append(0, from, to);
        relations.set_relation_feature(kind, one);
        relations.set_relation_feature(6, one);
        relations.set_relation_feature(7, one);
        relations.set_relation_feature(5, norm_integer(order));
    }

    void ability_entities(int from, int group, int definition, int location) {
        if (model.dynamic_decks) append_ability_entities(model, entities, relations, from, group, definition, location);
    }

    /*!
     * @brief Encode the visible board and its relationships for this decision.
     *
     * Build state features and index visible entities before adding any action rows.
     */
    bool board(const PublicHistorySummary* history, bool reuse_decks = false) {
        P57_SCOPE(board);
        if (!view.supported) {
            workspace.failure = view.failure;
            return false;
        }
        const auto boundary = p.current_decision();
        const bool opening = model.pregame_features && p.fields[phase] == code(Phase::pregame);
        const bool effect_move = boundary == Decision::choose_move;
        const bool legend_choice = boundary == Decision::legend_keep;
        const bool search_choice = boundary == Decision::library_search;
        const bool partial_discard = boundary == Decision::discard
            && (p.fields[decision_remaining] != 1 || p.next_in_mask(p.layout.discarded, no_target) >= 0);
        // Preserve the original feature contract on ordinary single-card cleanup.
        const bool compound_move = model.compound_move_features && (effect_move || partial_discard || legend_choice || search_choice);
        const bool sacrifice = effect_move && !p.fields[program_counter];
        const int move_actor = compound_move ? p.actor() : -1;
        int request = -1;
        switch (boundary) {
        case Decision::starter: if (opening) request = 13; break;
        case Decision::mulligan: if (opening) request = 4; break;
        case Decision::bottom: if (opening) request = 5; break;
        case Decision::priority: request = 0; break;
        case Decision::attackers: case Decision::blockers: request = 17; break; // CombatNextRequest
        case Decision::scry: case Decision::surveil: request = 7; break;
        case Decision::optional_effect: request = 11; break;
        case Decision::combat_damage: if (model.extended_entities) request = 12; break;
        case Decision::trigger_order: if (model.extended_entities) request = 14; break;
        case Decision::trigger_target: if (model.extended_entities) request = 16; break;
        case Decision::discard:
            if (partial_discard && !compound_move) {
                workspace.failure = LeafInferenceStatus::partial_discard;
                return false;
            }
            request = 6;
            break;
        case Decision::legend_keep:
            if (compound_move) request = 6;
            break;
        case Decision::library_search:
        case Decision::choose_move:
            // Same selection request family, distinguished by typed player context below.
            if (compound_move) request = 6;
            break;
        default:
            workspace.failure = LeafInferenceStatus::unsupported_request;
            return false;
        }
        if (request < 0) {
            workspace.failure = LeafInferenceStatus::unsupported_request;
            return false;
        }
        auto globals = state.append();
        std::copy_n(view.state.begin(), base_globals, globals.begin());
        globals[base_globals + request] = one;
        const auto& f = p.fields;
        if (opening) {
            // Setup has its own actor; ordinary priority is not meaningful here.
            globals[2] = p.actor() == viewer ? one : 0.;
            if (boundary == Decision::starter) globals[1] = 0.;
        }
        // Order visible cards by observable features, not determinization slots.
        // Equal keys retain slot order; exact input verification remains mandatory.
        std::array<int, cards_capacity> ordered_slots;
        std::array<bool, cards_capacity> grants_trigger{};
        std::size_t ordered_count = 0;
        { P57_SCOPE(board_order);
        for (int slot = 0; slot < f[card_count]; ++slot) {
            if (view.node(slot)[0]) ordered_slots[ordered_count++] = slot;
            const int target = f[p.layout.attached + slot] - 1;
            if (target >= 0 && target < f[card_count] && p.definition(slot).aura.grant != GrantedTrigger::none)
                grants_trigger[target] = true;
        }
        // Compare cheap scalar fields before accessing the feature arrays.
        // Leave the feature arrays in place, including when two cards tie.
        const auto prefix = [&](int slot) {
            return std::tuple{code(p.zone_of(slot)), p.controller_of(slot), p.definition_id(slot)};
        };
        std::sort(ordered_slots.begin(), ordered_slots.begin() + ordered_count,
            [&](int lhs, int rhs) {
                if (auto order = prefix(lhs) <=> prefix(rhs); order != 0) return order < 0;
                const auto& left = view.node(lhs);
                const auto& right = view.node(rhs);
                if (left != right) return left < right;
                return std::tie(f[p.layout.counters + lhs], lhs) < std::tie(f[p.layout.counters + rhs], rhs);
            });
        }
        { P57_SCOPE(board_cards);
        for (std::size_t order = 0; order < ordered_count; ++order) {
            const int slot = ordered_slots[order];
            const auto& node = view.node(slot);
            if (p.zone_of(slot) == Zone::library) {
                if (!search_choice || !compound_move || viewer != move_actor) continue;
                const int id = p.definition_id(slot);
                const auto& entry = card_entities[model.schema - 2][id];
                fill_entity(slot, 0, card_bundle(model, id, entry.semantics[0]));
                const auto index = entities.owner.size() - 1;
                for (auto flags = entry.subtypes; flags; flags &= flags - 1)
                    entities.set_feature(index, node.size() + std::countr_zero(flags), one);
                entities.set_feature(index, 54, p.has_bit(p.layout.discarded, slot) ? one : 0.);
                entities.set_feature(index, 57, one); // Private inspected object, not a hand/permanent.
                const auto& q = *p.current_library_search();
                if (q.look_count) {
                    entities.set_feature(index, 58, matches_library_search(q, id) ? one : 0.);
                    Word current = f[library_top + viewer];
                    for (Word i = 0; i < q.look_count && current != no_target; ++i) {
                        if (current == slot) { entities.set_feature(index, 59, norm_integer(i + 1)); break; }
                        current = f[p.layout.library_next + current] - 1;
                    }
                }
                continue;
            }
            const auto zone = code(p.zone_of(slot)) - code(Zone::hand);
            const auto definition = p.definition_id(slot);
            const auto& entry = card_entities[model.schema - 2][definition];
            const bool granted = zone == 1 && grants_trigger[slot]
                && (model.schema >= 3 || entry.granted_trigger != entry.semantics[zone]);
            const auto group = (p.controller_of(slot) == viewer ? 0 : 5) + zone;
            fill_entity(slot, group, card_bundle(model, definition, granted ? entry.granted_trigger : entry.semantics[zone]));
            const auto entity_row = entities.owner.size() - 1;
            for (auto flags = entry.subtypes; flags; flags &= flags - 1) {
                entities.set_feature(entity_row, node.size() + std::countr_zero(flags), one);
            }
            entities.set_feature(entity_row, entity_base_width - 6, norm_integer(f[p.layout.counters + slot]));
            // Type-dependent base column: unused on physical cards, "resolves next"
            // on stack-item entities. Card identity/type and stack markers distinguish them.
            if (model.skip_untap_features && p.zone_of(slot) == Zone::battlefield
                    && p.layout.untap_storage && p.has_bit(p.layout.skip_untap, slot)) {
                if (entities.sparse_first) {
                    const auto& features = entities.sparse_rows[entity_row];
                    if (std::any_of(features.begin(), features.end(), [](const auto& feature) {
                        return feature.column == entity_base_width - 1;
                    })) return false;
                } else if (entities.values[entity_row * entities.width + entity_base_width - 1] != 0.)
                    return false;
                entities.set_feature(entity_row, entity_base_width - 1, one);
            }
            if (opening && boundary == Decision::bottom && p.owner_of(slot) == viewer
                    && p.zone_of(slot) == Zone::hand) {
                // The ordered draft remains in the hand until every bottom choice
                // in the round is committed. Never reveal the opponent's draft.
                const auto start = p.layout.bottom + viewer * f[opening_hand_size];
                for (int i = 0; i < f[mulligans + viewer]; ++i) {
                    if (f[start + i] == slot + 1) entities.set_feature(entity_row, 54, norm_integer(i + 1));
                }
            }
            if (compound_move) {
                // Physical card rows do not use player-stat columns 54â€“67.
                // Do not expose the other player's uncommitted selections to a value viewer.
                entities.set_feature(entity_row, 54, viewer == move_actor && p.has_bit(p.layout.discarded, slot) ? one : 0.);
                // A suspended source is encoded only if already visible in this view.
                entities.set_feature(entity_row, 56, (effect_move || search_choice) && f[resolving_card] == slot + 1 ? one : 0.);
            }
            if (model.schema >= 3 && model.live_features) insert_live(slot, zone + code(Zone::hand), granted);
            ability_entities(entity(slot), group, definition, granted ? 5 : zone);
        }
        if (p.layout.stores_delayed_batches()) {
            for (Word i=0;i<delayed_batch_capacity;++i) {
                const auto d=p.delayed_batch(i);
                if(!d.state) continue;
                for(Word n=0;n<d.count;++n) {
                    const Word slot=event_subject(d.members[n]);
                    if (!p.in_zone(slot,Zone::battlefield) || f[p.layout.revisions+slot]!=event_revision(d.members[n])
                            || entity(slot)<0) continue;
                    const auto row=static_cast<std::size_t>(entity(slot));
                    // Reserved physical-card columns encode delayed operation,
                    // its controller and whether the trigger is already captured.
                    entities.set_feature(row,d.action==DelayedAction::sacrifice ? 60 : 61,one);
                    entities.set_feature(row,d.controller==viewer ? 62 : 63,one);
                    if(d.state==2) entities.set_feature(row,64,one);
                }
            }
        }
        if (compound_move && viewer == move_actor) {
            // The simulator's exact staged menu captures both the cursor and the
            // requirement to leave enough later cards. Never encode a raw slot ID.
            p.enumerate([&](PriorityAction move) {
                if (move.kind != code(ActionKind::discard) && move.kind != code(ActionKind::sacrifice) && move.kind != code(ActionKind::choose_legend) && move.kind != code(ActionKind::search_select)) return;
                const int index = entity(move.card);
                if (index >= 0) entities.set_feature(static_cast<std::size_t>(index), 55, one);
            });
        }
        }
        { P57_SCOPE(board_players);
        for (int relative = 0; relative < 2; ++relative) {
            const int seat = relative == 0 ? viewer : 1 - viewer;
            fill_entity(first_player_target + seat, 10 + relative, 0);
            const auto player_row = entities.owner.size() - 1;
            if (opening) {
                // These player-row columns belong to card stats and are unused
                // on player entities. All counts and setup flags are public.
                entities.set_feature(player_row, 8, norm_integer(f[mulligans + seat]));
                entities.set_feature(player_row, 9, (f[setup_pending] & (1 << seat)) ? one : 0.);
                entities.set_feature(player_row, 10, (f[setup_redraw] & (1 << seat)) ? one : 0.);
                entities.set_feature(player_row, 11, norm_integer(f[opening_hand_size]));
                entities.set_feature(player_row, 12, boundary == Decision::bottom && p.actor() == seat
                    ? norm_integer(f[decision_remaining]) : 0.);
                entities.set_feature(player_row, 13, p.actor() == seat ? one : 0.);
            }
            if (compound_move) {
                // Player rows do not use the card-stat columns 2â€“53.
                if (seat == move_actor) {
                    entities.set_feature(player_row, 2, norm_integer(f[decision_remaining]));
                    entities.set_feature(player_row, search_choice ? 15 : legend_choice ? 14 : effect_move ? (sacrifice ? 5 : 4) : 3, one);
                    if (search_choice && viewer == move_actor) {
                        const auto& q = *p.current_library_search();
                        entities.set_feature(player_row, 16, norm_integer(q.minimum));
                        entities.set_feature(player_row, 17, norm_integer(q.maximum));
                        entities.set_feature(player_row, 18, norm_integer(code(q.destination)));
                        entities.set_feature(player_row, 19, q.optional ? one : 0.);
                        entities.set_feature(player_row, 20, q.reveal ? one : 0.);
                        entities.set_feature(player_row, 21, q.tapped ? one : 0.);
                        if (q.look_count) {
                            entities.set_feature(player_row, 22, norm_integer(q.look_count));
                            entities.set_feature(player_row, 23, norm_integer(code(q.remaining_destination)));
                            entities.set_feature(player_row, 24, q.remaining_bottom_random ? one : 0.);
                        }
                    }
                    if (effect_move && !sacrifice) entities.set_feature(player_row, 6, norm_integer(f[program_counter]));
                }
                if (effect_move && (f[failed_draw_players] & (1 << seat))) entities.set_feature(player_row, 7, one);
            }
            // Card subtype columns are unused for player entities.
            if (model.encode_history && history) {
                constexpr auto history_column = std::tuple_size_v<PooledEncoder::Node>;
                constexpr auto opponent_column = history_column + public_history_width;
                static_assert(opponent_column + 12 <= entity_base_width);
                const auto& counts = history->player[seat];
                std::size_t column = history_column;
                for (const auto count : counts)
                    entities.set_feature(player_row, column++, norm_integer(count));
                if (relative == 1 && model.opponent_features) {
                    // Counts describe observed actions, not the opponent's legal options.
                    const double main_actions = double(counts[0]) + counts[1] + counts[2];
                    const double combat_actions = double(counts[3]) + counts[4];
                    const double open_mana_passes = double(counts[6]) + counts[7] + counts[8] + counts[9];
                    const std::array profile{
                        counts[0] / (main_actions + 4), counts[1] / (main_actions + 4),
                        counts[2] / (main_actions + 4), main_actions / (main_actions + 8),
                        counts[3] / (combat_actions + 4), combat_actions / (combat_actions + 8),
                        counts[6] / (open_mana_passes + 4), counts[7] / (open_mana_passes + 4),
                        counts[8] / (open_mana_passes + 4), counts[9] / (open_mana_passes + 4),
                        open_mana_passes / (open_mana_passes + 8), counts[5] / (double(counts[5]) + 8),
                    };
                    for (std::size_t i = 0; i < profile.size(); ++i)
                        entities.set_feature(player_row, opponent_column + i, profile[i]);
                }
            }
        }
        }
        { P57_SCOPE(board_links);
        for (std::size_t order = 0; order < ordered_count; ++order) {
            const int slot = ordered_slots[order];
            if (const int from = entity(slot); from >= 0) {
                relation(0, from, entity(f[p.layout.attached + slot] - 1));
                if (boundary != Decision::blockers) relation(1, from, entity(f[p.layout.blocking + slot] - 1));
                if (boundary != Decision::attackers && p.has_bit(p.layout.attackers, slot)) {
                    relation(2, from, entity(first_player_target + 1 - f[active]));
                }
            }
        }
        }
        { P57_SCOPE(board_stack);
        for (int i = 0; i < f[stack_size]; ++i) {
            const int packed = f[p.layout.stack + i], source = p.stack_card(i);
            const auto kind = stack_kind(packed);
            const int origin=kind==StackKind::spell ? 0 : p.stack_source_kind(i);
            const int definition=origin ? origin : p.definition_id(source);
            int bundle = unknown_semantics;
            const EntityActionTemplate* spell_recipe = nullptr;
            if (definition && (kind!=StackKind::spell || entity(source)>=0)) {
                if (kind == StackKind::spell) {
                    spell_recipe = &spell_entities[model.schema - 2][definition];
                    if (!spell_recipe->supported && p.layout.stores_sources()) {
                        const int key = f[p.layout.stack_sources + i];
                        if (const auto* choice = authored_choice(model.schema, definition, key)) {
                            spell_recipe = &choice->recipe;
                            // Existing chosen-X numeric card feature (node column 16).
                            if (choice->variable) entities.set_feature(entity(source), 16,
                                norm_integer(cards::payment_x(key)));
                        }
                    }
                    bundle = spell_recipe->stack_semantics;
                } else if (kind == StackKind::activated) {
                    if (const auto* recipe=activation_recipe(model.schema,definition,stack_ability(packed)))
                        bundle=recipe->stack_semantics;
                }
                else {
                    const auto& entry = card_entities[model.schema - 2][definition];
                    const auto ability = stack_ability(packed);
                    if (ability < static_cast<int>(entry.triggered_stack.size())) bundle = entry.triggered_stack[ability];
                    else if (cards::granted_ability(ability)) bundle = entry.granted_stack;
#ifdef CARDS_PROWESS_STACK_BUNDLE
                    else if (const auto* keyword = cards::keyword_ability(ability);
                             keyword && keyword->keyword == cards::prowess) bundle = CARDS_PROWESS_STACK_BUNDLE;
#endif
                }
            }
            const int from = static_cast<int>(entities.owner.size());
            entities.append(p.stack_controller(packed) == viewer ? 2 : 7, -1, -1, card_bundle(model, definition, bundle ? bundle : unknown_semantics));
            entities.set_feature(from, entity_base_width - 3, one);
            entities.set_feature(from, entity_base_width - 2, norm_integer(i));
            entities.set_feature(from, entity_base_width - 1, i + 1 == f[stack_size] ? one : 0.);
            // A reused token slot represents a new object, not the source
            // of the older activated ability. Keep the captured bundle but
            // do not attach its stack entity to the replacement permanent.
            const bool stale_token = kind != StackKind::spell && source >= p.layout.roster
                && p.layout.stores_sources() && f[p.layout.stack_sources + i] != f[p.layout.revisions + source];
            if (kind==StackKind::triggered && stack_ability(packed)==cards::delayed_batch_ability) {
                const auto d=p.delayed_batch(event_subject(f[p.layout.stack_events+i]));
                entities.set_feature(from,d.action==DelayedAction::sacrifice ? 60 : 61,one);
                entities.set_feature(from,64,one);
                for(Word n=0;n<d.count;++n) {
                    const Word member=event_subject(d.members[n]);
                    if(p.in_zone(member,Zone::battlefield) && f[p.layout.revisions+member]==event_revision(d.members[n])
                            && entity(member)>=0) relation(stack_target_column,from,entity(member),n);
                }
            } else if (!stale_token) relation(stack_source_column, from, entity(source), i);
            if (model.stack_context == StackContext::arguments && kind == StackKind::spell && entity(source) >= 0) {
                stack_spell_indices[source] = i;
            }
            const int second = p.layout.stores_second_targets() ? (f[p.layout.stack_second + i] & target_mask) - 1 : -1;
            const std::array targets{unpack_target(packed), second};
            const auto order = spell_recipe ? spell_recipe->stack_targets
                : kind == StackKind::spell && definition ? spell_entities[model.schema - 2][definition].stack_targets
                                                        : std::array{0, 1};
            int ordinal = 0;
            for (const int selector : order) {
                if (selector >= 0 && entity(targets[selector]) >= 0) relation(stack_target_column, from, entity(targets[selector]), ordinal++);
            }
        }
        }
        { P57_SCOPE(board_profiles);
        if (model.schema >= 3) encode_profiles(globals, reuse_decks);
        }
        P57_SCOPE(board_finalize);
        { P57_SCOPE(finalize_materialize);
        if (entities.track_sparse && !entities.sparse_first) {
            const auto stride = entities.mask_stride();
            for (std::size_t r = 0; r < entities.owner.size(); ++r) {
                auto& features = entities.sparse_rows[r];
                features.clear();
                for (std::size_t w = 0; w < stride; ++w) {
                    auto bits = entities.nonzero_masks[r * stride + w];
                    while (bits) {
                        const auto c = w * 64 + std::countr_zero(bits);
                        features.push_back({static_cast<std::uint16_t>(c),
                                            entities.values[r * entities.width + c]});
                        bits &= bits - 1;
                    }
                }
            }
        }
        }
        { P57_SCOPE(finalize_sparse_audit);
        const char* audit_mode = p65f2c_cards_entity_sparse_audit();
        if (audit_mode && std::strcmp(audit_mode, "1") == 0) {
            if (entities.sparse_rows.size() < entities.owner.size()) std::abort();
            for (std::size_t r = 0; r < entities.owner.size(); ++r) {
                const auto& features = entities.sparse_rows[r];
                std::size_t next = 0;
                for (std::size_t c = 0; c < entities.width; ++c) {
                    const double dense = entities.values[r * entities.width + c];
                    if (dense == 0.) continue;
                    if (next == features.size() || features[next].column != c ||
                        features[next].value != dense) std::abort();
                    ++next;
                }
                if (next != features.size()) std::abort();
            }
        }
        }
        { P57_SCOPE(finalize_mask_audit);
        const char* mask_mode = p65f2c_cards_entity_mask_mode();
        if (mask_mode && std::strcmp(mask_mode, "2") == 0) {
            const auto stride = entities.mask_stride();
            if (entities.nonzero_masks.size() != entities.owner.size() * stride)
                std::abort();
            for (std::size_t r = 0; r < entities.owner.size(); ++r) {
                for (std::size_t c = 0; c < entities.width; ++c) {
                    const bool marked = (entities.nonzero_masks[r * stride + c / 64]
                                         & (std::uint64_t{1} << (c % 64))) != 0;
                    if (marked != (entities.values[r * entities.width + c] != 0.)) {
                        std::abort();
                    }
                }
            }
        }
        }
        return true;
    }

    void insert_live(int slot, int zone, bool granted) {
        const int kind = p.definition_id(slot), controller = p.controller_of(slot);
        const auto& profile = (model.schema == 4 ? profiles_4 : profiles_3)[kind][granted];
        card_indices[slot] = static_cast<int>(visible.size());
        auto& card = visible.emplace_back(LiveCard{slot, entity(slot), controller, zone, &profile, profile.roles});
        if ((profile.types & (1U << live_creature_type)) && view.node(slot)[11] > 0) ++card.roles[role_threat];
        const auto* deck = deck_for(controller);
        if (!deck) return;
        for (const auto& entry : deck->cards) {
            if (entry.kind != kind) continue;
            for (const auto& [printed, role] : entry.additions) {
                for (int i = profile.abilities.begin; i < profile.abilities.end; ++i) {
                    if (!(live_abilities[i].printed & (std::uint64_t{1} << printed))) continue;
                    ++card.roles[role];
                    const auto bit = std::uint64_t{1} << (i - profile.abilities.begin);
                    if (role == role_enabler) card.enablers |= bit;
                    if (role == role_payoff) card.payoffs |= bit;
                }
            }
            break;
        }
    }

    /*!
     * @brief Encode deck-conditioned features and derive tactical links used by action scoring.
     */
    void encode_profiles(std::span<double> globals, bool reuse_decks) {
        const bool tactical = model.schema == 4;
        const auto encode_link = [&](int source, int target, int event, int status, int requirements) {
            relations.append(0, source, target);
            if (event >= 0 && event < mechanic_width) relations.set_relation_feature(8 + event, one);
            if (status >= 0) relations.set_relation_feature(8 + mechanic_width + status, one);
            relations.set_relation_feature(18, norm_integer(requirements));
        };
        { P57_SCOPE(profiles_decks);
        deck_relation_offset = relations.owner.size();
        for (int seat : {viewer, 1-viewer}) {
            const auto* deck = deck_for(seat);
            if (!deck) continue;
            const int relative = seat == viewer ? 0 : 1;
            auto destination = globals.subspan(42 + 15 * relative, 15);
            if (reuse_decks && model.dynamic_decks) {
                auto& encoded = cached_decks[relative];
                encoded = cached_deck(model, p.deck_profiles->decks[seat]);
                std::ranges::copy(encoded->globals, destination.begin());
            } else {
                std::ranges::copy(append_deck_rows(model, *deck, 10 + relative, entities, relations), destination.begin());
            }
        }
        }
        if (!model.live_features) return;
        FeatureGraphEntry* selected = nullptr;
        if (feature_mode == 1 || feature_mode == 2 || feature_mode == 4) {
            P57_SCOPE(profiles_graph_lookup);
            ++feature_stats[feature_graph_queries];
            auto& c = *feature_cache;
            auto& key = c.scratch;
            key.viewer = viewer;
            for (int seat=0; seat<2; ++seat) key.resources[seat] = p.fields[life + seat];
            for (int i=0; i<2*color_count; ++i) key.resources[2+i] = p.fields[mana+i];
            key.cards.clear();
            for (const auto& card : visible) {
                const auto& node = view.node(card.slot);
                key.cards.push_back({card,node[5],node[9]});
            }
            for (auto& entry : c.graphs) {
                if (entry.age && entry.key == key) { selected = &entry; break; }
            }
            if (selected) {
                graph_hit = true;
                ++feature_stats[feature_graph_hits];
                selected->age = ++c.age;
                selected->visible.swap(visible);
                selected->links.swap(links);
                selected->checks.swap(checks);
                selected->requirements.rows.swap(relation_requirements.rows);
                selected->requirements.features.swap(relation_requirements.features);
                held_graph = selected;
                held_checks = checks.size();
                feature_stats[feature_requirements_reused] += relation_requirements.rows.size();
                feature_stats[feature_links_reused] += links.size();
                for (const auto& link : links) {
                    encode_link(visible[link.source].entity, visible[link.target].entity,
                                link.event, link.status, link.requirements);
                }
            } else {
                // Topology does not read player resources; requirement
                // assessments do. Reuse final link structure/roles only,
                // re-evaluate every check and sparse row with fresh resources.
                if (feature_mode == 4) {
                    const FeatureGraphEntry* topology = nullptr;
                    for (const auto& entry : c.graphs) {
                        if (entry.age && entry.key.viewer == key.viewer && entry.key.cards == key.cards
                                && (!topology || entry.age > topology->age)) topology = &entry;
                    }
                    if (topology) {
                        topology_hit = true;
                        ++feature_stats[feature_topology_hits];
                        visible = topology->visible;
                        links = topology->links;
                        feature_stats[feature_links_reused] += links.size();
                        for (auto& link : links) {
                            link.check = -1;
                            encode_link(visible[link.source].entity, visible[link.target].entity,
                                        link.event, link.status, link.requirements);
                        }
                    }
                }
                selected = &*std::min_element(c.graphs.begin(),c.graphs.end(),
                    [](const auto& a,const auto& b){ return a.age < b.age; });
            }
        }
        if (!graph_hit) {
            if (!topology_hit) build_live_topology(encode_link,tactical);
            if (tactical) add_opportunities();
            if (selected) {
                if (selected->age) ++feature_stats[feature_graph_evictions];
                selected->age = ++feature_cache->age;
                std::swap(selected->key, feature_cache->scratch);
                held_graph = selected;
                held_checks = checks.size();
            }
        }
        P57_SCOPE(profiles_writeback);
        for (const auto& card : visible) {
            entities.set_feature(card.entity, entity_base_width, one);
            for (std::size_t role = 0; role < card.roles.size(); ++role)
                entities.set_feature(card.entity, entity_base_width + 2 + role, norm_integer(card.roles[role]));
            entities.set_feature(card.entity, entity_base_width + 15, norm_integer(card.profile->unknowns));
            entities.set_feature(card.entity, entity_base_width + 16, norm_integer(card.missing));
        }
    }

    // Structural inputs only. All resource-dependent checks stay in
    // add_opportunities(), so a topology hit can safely reassess them.
    void build_live_topology(const auto& encode_link, bool tactical) {
        P57_SCOPE(profiles_topology);
        P58B_ALLOC_SCOPE(live_topology);
        auto& producers = workspace.producers;
        for (auto& bucket : producers) bucket.clear();
        for (int card = 0; card < static_cast<int>(visible.size()); ++card) {
            const auto range = visible[card].profile->abilities;
            if (detailed_work) detailed_work->graph_abilities += range.end - range.begin;
            for (int ability = range.begin; ability < range.end; ++ability) {
                const auto signals = live_abilities[ability].produces;
                for (int signal = signals.begin; signal < signals.end; ++signal) {
                    producers[mechanic_signals[signal].event].push_back({card, ability, signal});
                }
            }
        }
        for (int dst = 0; dst < static_cast<int>(visible.size()); ++dst) {
            auto& receiver = visible[dst];
            for (int d = receiver.profile->abilities.begin; d < receiver.profile->abilities.end; ++d) {
                const auto& target_ability = live_abilities[d];
                for (int r = target_ability.reacts.begin; r < target_ability.reacts.end; ++r) {
                    const auto& required = mechanic_signals[r];
                    bool found = false;
                    for (const auto [src, s, q] : producers[required.event]) {
                        auto& producer = visible[src];
                        const auto& source_ability = live_abilities[s];
                        const auto& signal = mechanic_signals[q];
                        if (producer.controller != receiver.controller
                                && (required.subject == controlled_subject || required.subject == another_controlled_subject)
                                && (signal.subject == source_subject || signal.subject == created_subject
                                    || signal.subject == controller_subject)) continue;
                        if (!compatible(signal, required, src == dst, tactical)) continue;
                        const bool source_on = source_ability.zones & (1 << producer.zone);
                        const bool target_on = target_ability.zones & (1 << receiver.zone);
                        const bool preparable = (source_on || producer.zone == code(Zone::hand))
                            && (target_on || receiver.zone == code(Zone::hand));
                        const int status = source_on && target_on ? 0 : preparable ? 1 : 2;
                        const auto& node = view.node(producer.slot);
                        const int requirements = std::popcount(source_ability.requirements | target_ability.requirements | must_match_event)
                            + (node[5] != 0) + (node[9] != 0)
                            + (signal.subject == target_subject || signal.subject == unspecified_subject)
                            + (producer.controller != viewer || receiver.controller != viewer);
                        const LiveLink link{src, dst, s, d, signal.event, status, requirements};
                        if (std::find(links.begin(), links.end(), link) == links.end()) {
                            links.push_back(link);
                            encode_link(producer.entity, receiver.entity, signal.event, status, requirements);
                        }
                        if (status != 2) {
                            found = true;
                            const auto enable = std::uint64_t{1} << (s - producer.profile->abilities.begin);
                            const auto payoff = std::uint64_t{1} << (d - receiver.profile->abilities.begin);
                            producer.roles[role_enabler] += !(producer.enablers & enable);
                            receiver.roles[role_payoff] += !(receiver.payoffs & payoff);
                            producer.enablers |= enable;
                            receiver.payoffs |= payoff;
                        }
                    }
                    receiver.missing += !found;
                }
            }
        }
    }

    const LiveCard* live(int slot) const {
        return slot >= 0 && slot < cards_capacity && card_indices[slot] >= 0 ? &visible[card_indices[slot]] : nullptr;
    }

    int pool(int who, int color) const {
        return color >= 0 ? p.fields[mana + 2 * color + who] : 0;
    }

    int pool_total(int who) const {
        int total = 0;
        for (int color = 0; color < color_count; ++color) total += pool(who, color);
        return total;
    }

    Assessment conjunction(const Check& node) const {
        bool undecided = false;
        for (const auto child : node.children) {
            if (checks[child].status == unsatisfied) return unsatisfied;
            undecided |= checks[child].status == unknown;
        }
        return undecided ? unknown : satisfied;
    }

    void account(Check& node) const {
        const int kind = req_templates[node.recipe].kind;
        if (node.status != satisfied || (kind != req_all_of && kind != req_sequence)) return;
        std::array<unsigned char, first_player_target + 2> spent{};
        std::vector<std::pair<int, unsigned>> extra_spent;
        const auto spend = [&](int subject, unsigned flag) {
            if (subject < static_cast<int>(spent.size())) {
                const unsigned previous = spent[subject];
                spent[subject] |= flag;
                return previous;
            }
            for (auto& [reference, flags] : extra_spent) {
                if (reference != subject) continue;
                const unsigned previous = flags;
                flags |= flag;
                return previous;
            }
            extra_spent.emplace_back(subject, flag);
            return 0u;
        };
        std::array<double, 2> life_paid{};
        std::array<double, 2> life_available{std::numeric_limits<double>::infinity(), std::numeric_limits<double>::infinity()};
        int mana_pools = 0;
        bool alternatives = false, order_dependent = false, collision = false;
        const auto visit = [&](auto&& self, const Check& child) -> void {
            const auto& recipe = req_templates[child.recipe];
            if (recipe.kind == req_any_of) {
                int viable = 0, selected = 0;
                bool optional_payment = false;
                for (const int child_id : child.children) {
                    if (checks[child_id].status == unsatisfied) continue;
                    selected = child_id;
                    ++viable;
                    optional_payment |= req_templates[checks[child_id].recipe].phase == phase_cost;
                }
                if (viable == 1) self(self, checks[selected]);
                else if (optional_payment) alternatives = true;
                return;
            }
            if (recipe.kind == req_mana) {
                mana_pools += !recipe.committed;
                return;
            }
            if (recipe.phase == phase_cost && (recipe.kind == req_tap || recipe.kind == req_sacrifice)) {
                for (const int subject : child.subjects) {
                    if (subject < 0) continue;
                    const unsigned flag = recipe.kind == req_tap ? 1u : 2u;
                    const auto previous = spend(subject, flag);
                    collision |= (previous & flag) != 0;
                    if (previous & (flag ^ 3u)) {
                        if (kind == req_all_of) order_dependent = true;
                        else if (recipe.kind == req_tap) collision = true;
                    }
                }
            } else if (recipe.phase == phase_cost && recipe.kind == req_life && recipe.has_amount) {
                for (const int seat : child.subjects) {
                    if (!player_target(seat)) continue;
                    const int index = seat - first_player_target;
                    life_paid[index] += recipe.amount;
                    if (child.has_available) life_available[index] = child.available;
                }
            }
            for (const auto child_id : child.children) self(self, checks[child_id]);
        };
        for (const auto child : node.children) visit(visit, checks[child]);
        if (alternatives) node.status = unknown;
        else if (collision || life_paid[0] > life_available[0] || life_paid[1] > life_available[1]) node.status = unsatisfied;
        else if (order_dependent || mana_pools > 1) node.status = unknown;
    }

    int assess(int id, int source, int controller, std::array<int, 3> targets = {-1, -1, -1}, int paid_amount = -1) {
        P58B_ALLOC_SCOPE(requirement_assessment);
        const auto& recipe = req_templates[id];
        Check check{id};
        if (recipe.subject == requirement_controller) check.subjects[0] = first_player_target + controller;
        else if (recipe.subject == requirement_target) check.subjects = targets;
        else check.subjects[0] = source;
        check.amount = paid_amount;
        for (int index = recipe.children.begin; index < recipe.children.end; ++index) {
            check.children.push_back(assess(req_children[index], source, controller, targets));
        }
        switch (recipe.kind) {
        case req_all_of: case req_sequence: case req_slot:
            check.status = conjunction(check);
            break;
        case req_any_of: {
            bool pending = check.children.empty();
            for (const int child : check.children) {
                if (checks[child].status == satisfied) check.status = satisfied;
                pending |= checks[child].status == unknown;
            }
            if (check.status != satisfied && !pending) check.status = unsatisfied;
            break;
        }
        case req_zone:
            if (const auto* card = live(source)) check.status = card->zone == recipe.zone ? satisfied : unsatisfied;
            break;
        case req_tap: case req_sacrifice: {
            bool known = true, allowed = true;
            int count = 0;
            for (const int subject : check.subjects) {
                if (subject < 0) continue;
                ++count;
                const auto* card = live(subject);
                if (!card) { known = false; continue; }
                const auto& node = view.node(subject);
                allowed &= card->zone == code(Zone::battlefield)
                    && (recipe.kind == req_tap ? !node[5] && !node[9] : card->controller == controller);
            }
            if (count && known) {
                check.status = allowed ? satisfied : unsatisfied;
                check.has_available = recipe.kind == req_sacrifice;
                check.available = count;
            }
            break;
        }
        case req_life:
            check.available = p.fields[life + controller];
            check.has_available = true;
            check.status = check.available >= recipe.amount ? satisfied : unsatisfied;
            break;
        case req_mana_unit:
            check.available = recipe.resource == 1 ? pool_total(controller) : pool(controller, recipe.color);
            check.has_available = true;
            if (recipe.committed || (recipe.has_amount && recipe.resource
                    && check.available >= (paid_amount < 0 ? recipe.amount : paid_amount))) check.status = satisfied;
            break;
        case req_mana: {
            std::array<double, color_count> required{};
            double generic = 0, sum = 0;
            bool fixed = true;
            for (const int child : check.children) {
                const auto& unit = req_templates[checks[child].recipe];
                if (!unit.has_amount) fixed = false;
                else if (unit.resource == 1) generic += unit.amount;
                else if (unit.resource == 2 && unit.color >= 0) required[unit.color] += unit.amount;
                else fixed = false;
            }
            for (int color = 0; color < color_count; ++color) {
                sum += required[color];
                fixed &= pool(controller, color) >= required[color];
            }
            if (recipe.committed || (fixed && pool_total(controller) >= generic + sum)) check.status = satisfied;
            break;
        }
        case req_color: check.status = satisfied; break;
        }
        account(check);
        const int result = static_cast<int>(checks.size());
        checks.push_back(std::move(check));
        return result;
    }

    static void context_features(const auto& write, int kind, int event, int status) {
        write(kind, one);
        if (event >= 0 && event < tactical_event_width) write(context_kind_width + event, one);
        if (status >= 0) write(context_kind_width + tactical_event_width + status, one);
    }

    static void context(std::span<double> row, int kind, int event = -1, int status = -1) {
        context_features([row](int column, double value) { row[column] = value; }, kind, event, status);
    }

    static std::array<SparseFeature, 8> requirement_overrides(const Check& check, int parent, int depth, int index) {
        return {{{req_kind_width + (parent < 0 ? req_kind_width - 1 : parent), one},
                 {req_status_index + check.status, one},
                 {check.amount >= 0 ? req_fact_index : -1, check.amount >= 0 ? norm_integer(check.amount) : 0.},
                 {requirement_width - 5, norm_integer(depth)},
                 {requirement_width - 4, parent == req_sequence ? norm_integer(index) : 0.},
                 {requirement_width - 3, norm(static_cast<double>(check.children.size()))},
                 {requirement_width - 2, check.has_available ? norm_integer(check.available) : 0.},
                 {requirement_width - 1, check.has_available ? one : 0.}}};
    }

    static void requirement_features(const auto& write, const Check& check, int parent, int depth, int index) {
        const auto& recipe = req_templates[check.recipe];
        for (int i = recipe.features.begin; i < recipe.features.end; ++i) {
            write(tactical_prefix + req_features[i].index, req_features[i].value);
        }
        for (const auto feature : requirement_overrides(check, parent, depth, index)) {
            if (feature.index >= 0) write(tactical_prefix + feature.index, feature.value);
        }
    }

    static void ordered_requirement_features(const auto& write, const Check& check, int parent, int depth, int index) {
        const auto& recipe = req_templates[check.recipe];
        int i = recipe.features.begin;
        const auto emit = [&](SparseFeature feature) { write(tactical_prefix + feature.index, feature.value); };
        for (const auto feature : requirement_overrides(check, parent, depth, index)) {
            if (feature.index < 0) continue;
            while (i < recipe.features.end && req_features[i].index < feature.index) emit(req_features[i++]);
            // Runtime assessment can replace a printed feature with zero.
            if (i < recipe.features.end && req_features[i].index == feature.index) ++i;
            emit(feature);
        }
        while (i < recipe.features.end) emit(req_features[i++]);
    }

    struct RequirementContext {
        int source, target, event, status;
        int role = 0; // +1 producer, -1 consumer, zero for the original pair tree.
        std::array<int, 3> compatible{};
    };

    void relation_tree(const RequirementContext& context, int id, int parent = -1, int depth = 0, int index = 0) {
        const auto& check = checks[id];
        if (detailed_work) {
            static_assert(live_event_count <= 32);
            ++detailed_work->requirement_rows_by_mechanic[context.event];
            detailed_work->graph_unsatisfied_rows += check.status == unsatisfied;
            detailed_work->graph_inactive_rows += context.status == 2;
        }
        constexpr int prefix = 20;
        static_assert(prefix + tactical_prefix + requirement_width <= std::numeric_limits<std::uint16_t>::max());
        const auto write_context = [&](const auto& write) {
            if (context.role) {
                write(0, context.role * one);
                if (!depth) {
                    for (int i = 0; i < 3; ++i) write(1 + i, norm_integer(context.compatible[i]));
                }
            }
            context_features([&](int column, double value) { write(prefix + column, value); },
                             context_opportunity, context.event, context.status);
        };
        if (dense_requirements) {
            relations.append(0, context.source, context.target);
            write_context([&](int column, double value) { relations.set_relation_feature(column, value); });
            requirement_features([&](int column, double value) { relations.set_relation_feature(prefix + column, value); }, check, parent, depth, index);
            ++dense_requirement_count;
        } else {
            const auto offset = relation_requirements.features.size();
            const auto write = [&](int column, double value) {
                relation_requirements.append_feature(static_cast<std::uint16_t>(column), value);
            };
            write_context(write);
            ordered_requirement_features([&](int column, double value) { write(prefix + column, value); },
                                         check, parent, depth, index);
            relation_requirements.finish_row(offset, context.source, context.target);
        }
        int order = 0;
        for (const int child : check.children) relation_tree(context, child, req_templates[check.recipe].kind, depth + 1, order++);
    }

    /*!
     * @brief Emit relations for the tactical opportunities found on the current board.
     *
     * Encode tactical links and their requirement results as relations between visible entities.
     */
    void add_opportunities() {
        P57_SCOPE(profiles_opportunities);
        P58B_ALLOC_SCOPE(bound_requirements);
        // A per-card list keeps the assessment cache local and reuses a
        // single vector instead of allocating a hash node per recipe.
        std::array<int, cards_capacity> heads;
        heads.fill(-1);
        auto& assessments = workspace.assessments;
        auto& bindings = workspace.bound_links;
        assessments.clear();
        bindings.clear();
        std::size_t row_count = 0;
        const auto assess_once = [&](int recipe, const LiveCard& card) {
            for (int i = heads[card.slot]; i >= 0; i = assessments[i].next)
                if (assessments[i].recipe == recipe) return assessments[i].check;
            const int check = assess(recipe, card.slot, card.controller);
            const int index = static_cast<int>(assessments.size());
            assessments.push_back({recipe, check, heads[card.slot]});
            heads[card.slot] = index;
            return check;
        };
        for (auto& link : links) {
            const auto& producer = visible[link.source];
            const auto& receiver = visible[link.target];
            const auto& ability = live_abilities[link.source_ability];
            int recipe = ability.rule;
            for (int i = ability.guards.begin; i < ability.guards.end; ++i) {
                if (event_guards[i].event == link.event) { recipe = event_guards[i].requirement; break; }
            }
            const int src = assess_once(recipe, producer);
            const int payoff = live_abilities[link.target_ability].rule;
            const int dst = assess_once(payoff, receiver);
            Check combined{combined_requirement};
            combined.subjects = checks[src].subjects;
            combined.children.push_back(src);
            combined.children.push_back(dst);
            combined.status = checks[src].status == unsatisfied || checks[dst].status == unsatisfied ? unsatisfied : unknown;
            link.check = static_cast<int>(checks.size());
            checks.push_back(std::move(combined));
            if (model.factorized_requirements) {
                bindings.push_back({{link.source, link.source_ability, recipe, link.event, 1},
                                    link.target, link.status, src});
                bindings.push_back({{link.target, link.target_ability, payoff, link.event, -1},
                                    link.source, link.status, dst});
            } else {
                row_count += 1 + requirement_tree_sizes[recipe] + requirement_tree_sizes[payoff];
            }
        }
        // Preserve the old ordered-map emission order. Within a counterpart
        // group the best status sorts first.
        std::ranges::sort(bindings, {}, [](const auto& entry) {
            return std::tie(entry.key, entry.counterpart, entry.status);
        });
        for (std::size_t i = 0; i < bindings.size(); ++i)
            if (i == 0 || bindings[i-1].key != bindings[i].key)
                row_count += requirement_tree_sizes[std::get<2>(bindings[i].key)];
        if (!dense_requirements) relation_requirements.reserve(row_count);
        if (detailed_work) {
            std::set<std::pair<int, int>> pairs;
            for (const auto& link : links) {
                pairs.emplace(link.source, link.target);
                detailed_work->graph_inactive_links += link.status == 2;
            }
            detailed_work->graph_visible_cards += visible.size();
            detailed_work->graph_links += links.size();
            detailed_work->graph_entity_pairs += pairs.size();
            detailed_work->graph_unique_assessments += assessments.size();
        }
        if (model.factorized_requirements) {
            for (std::size_t i = 0; i < bindings.size();) {
                const auto& first = bindings[i];
                const auto [card, ability, recipe, event, role] = first.key;
                const auto& binding = visible[card];
                const bool ability_active = (live_abilities[ability].zones & (1 << binding.zone)) != 0;
                const int status = ability_active ? 0 : binding.zone == code(Zone::hand) ? 1 : 2;
                RequirementContext context{binding.entity, binding.entity, event, status, role};
                do {
                    ++context.compatible[bindings[i].status];
                    const int counterpart = bindings[i].counterpart;
                    do { ++i; } while (i < bindings.size() && bindings[i].key == first.key
                                       && bindings[i].counterpart == counterpart);
                } while (i < bindings.size() && bindings[i].key == first.key);
                relation_tree(context, first.check);
            }
        } else {
            for (const auto& link : links) {
                relation_tree({visible[link.source].entity, visible[link.target].entity, link.event, link.status}, link.check);
            }
        }
    }

    // Both destinations receive the same column-ordered features. Dense rows
    // remain the training export, sparse rows go directly to native inference.
    void emit_argument(int owner, int from, int to, int bundle, int parent, const auto& fill) {
        if (model.identity_semantics) bundle = 0; // Typed binding geometry remains; static argument semantics do not.
        if (sparse_arguments) {
            arguments.append_references(owner, from, to, bundle, parent);
            fill([&](int column, double value) {
                if (value != 0.) workspace.argument_features.push_back({static_cast<std::uint16_t>(column), value});
            });
            workspace.argument_ends.push_back(workspace.argument_features.size());
        } else {
            auto row = arguments.append(owner, from, to, bundle, parent);
            fill([row](int column, double value) { row[column] = value; });
        }
    }

    void argument(int owner, int kind, int role, int group, int order, int to = -1, int bundle = 0, int value = 0) {
        emit_argument(owner, -1, to, bundle, -1, [&](const auto& write) {
            write(kind, one);
            write(4 + role, one);
            write(7, norm_integer(group));
            write(8, norm_integer(order));
            write(9, one);
            if (value) write(10, norm_integer(value));
        });
    }

    void argument_context(int owner, int from, int to, int kind, int event = -1, int status = -1) {
        emit_argument(owner, from, to, 0, -1, [&](const auto& write) {
            context_features([&](int column, double value) { write(11 + column, value); }, kind, event, status);
        });
    }

    void stack_target_arguments(int owner, int slot, const ArgumentTemplate& binding, int parent) {
        if (model.stack_context != StackContext::arguments || !p.valid_card(slot)) return;
        const auto i = stack_spell_indices[slot];
        if (i < 0) return;
        const auto& fields = p.fields;
        const auto packed = fields[p.layout.stack + i];
        const auto second = p.layout.stores_second_targets() ? fields[p.layout.stack_second + i] : 0;
        const auto emit = [&](int target, int revision, int ordinal) {
            const auto to = entity(target);
            // A re-entered or no longer visible permanent is a different object.
            if (to < 0 || (p.valid_card(target) && fields[p.layout.revisions + target] != revision)) return;
            emit_argument(owner, entity(slot), to, 0, parent, [&](const auto& write) {
                write(7, norm_integer(binding.group));
                write(8, norm_integer(ordinal));
                context_features([&](int column, double value) { write(11 + column, value); }, context_affects_source, -1, -1);
            });
        };
        emit(unpack_target(packed), fields[p.layout.stack_revisions + i], 0);
        emit(event_subject(second), event_revision(second), 1);
        if (p.layout.extra_bindings) {
            const auto payment = p.layout.stores_sources() ? fields[p.layout.stack_sources + i] : 0;
            const auto count = p.definition(slot).spell_binding_count(payment);
            for (int ordinal = 2; ordinal < count; ++ordinal) {
                const int target = fields[p.layout.bindings(i) + ordinal - 2];
                emit(event_subject(target), event_revision(target), ordinal);
            }
        }
    }

    void argument_tree(int owner, int id, int ancestor, int source, int target,
                       int parent = -1, int depth = 0, int index = 0) {
        const auto& check = checks[id];
        int bound = entity(source);
        for (const int subject : check.subjects) {
            if (entity(subject) >= 0) { bound = entity(subject); break; }
        }
        const int current = static_cast<int>(arguments.owner.size());
        const auto& recipe = req_templates[check.recipe];
        emit_argument(owner, bound, entity(target), recipe.semantics, ancestor, [&](const auto& write) {
            const auto shifted = [&](int column, double value) { write(11 + column, value); };
            context_features(shifted, context_requirement, -1, -1);
            if (sparse_arguments) ordered_requirement_features(shifted, check, parent, depth, index);
            else requirement_features(shifted, check, parent, depth, index);
        });
        int order = 0;
        for (const int child : check.children) {
            argument_tree(owner, child, current, source, target, recipe.kind, depth + 1, order++);
        }
    }

    BoundEffect bind_effect(const TacticalEffect& recipe, PriorityAction move) const {
        BoundEffect bound{&recipe, move.card};
        if (recipe.recipient == source_subject) bound.targets[0] = move.card;
        else if (recipe.recipient == controller_subject) bound.targets[0] = first_player_target + viewer;
        else {
            const std::array slots{move.target, move.second_target, move.cost_card};
            int count = 0;
            for (auto flags = recipe.bindings; flags; flags &= flags - 1) {
                const int slot = slots[std::countr_zero(flags)];
                if (entity(slot) >= 0 && std::find(bound.targets.begin(), bound.targets.end(), slot) == bound.targets.end()) {
                    bound.targets[count++] = slot;
                }
            }
        }
        return bound;
    }

    bool produces_event(const BoundEffect& effect, const LiveLink& link) const {
        const auto& target = visible[link.target];
        const auto& trigger = live_abilities[link.target_ability].trigger;
        if (trigger.flags & 8) return false;  // Combat events are not spell effects.
        const bool has_targets = effect.targets[0] >= 0;
        for (int index = effect.recipe->signals.begin; index < effect.recipe->signals.end; ++index) {
            const auto& signal = mechanic_signals[index];
            if (signal.event != link.event) continue;
            for (const int ref : effect.targets) {
                if (ref < 0 && has_targets) continue;
                const auto* affected = live(ref);
                const int source = signal.event == event_card_moved || signal.event == event_card_tapped
                    ? ref : visible[link.source].slot;
                if ((trigger.flags & 1) && source >= 0 && source != target.slot) continue;
                if ((trigger.flags & 2) && source == target.slot) continue;
                const bool to_player = player_target(ref);
                const int controller = to_player && signal.event == event_life_gained ? ref - first_player_target
                    : affected ? affected->controller : viewer;
                if ((trigger.flags & 4) && controller != target.controller) continue;
                if ((trigger.flags & 16) && !to_player) continue;
                if (trigger.origin >= 0 && affected && affected->zone != trigger.origin) continue;
                if (trigger.destination >= 0 && signal.destination != trigger.destination) continue;
                if (trigger.counter >= 0 && signal.counter != trigger.counter) continue;
                if (trigger.type >= 0 && affected && !(affected->profile->types & (1U << trigger.type))) continue;
                if (trigger.max_power >= 0 && signal.event != event_card_moved && affected
                        && view.node(ref)[12] && view.node(ref)[11] > trigger.max_power) continue;
                return true;
            }
        }
        return false;
    }

    /*!
     * @brief Attach prospective tactical effects and requirements to the encoded action.
     */
    const EntityActionTemplate* consumable_mana_recipe(int source, int ability) const {
        const auto& def = p.definition(source);
        if (ability < 0 || static_cast<std::size_t>(ability) >= def.activations.size()) return nullptr;
        if (!def.activations[ability].mana || !def.activations[ability].requires_sacrifice()) return nullptr;
        return &mana_entities[model.schema-2][p.definition_id(source)][def.mana_recipe_index(ability)];
    }

    void action_tactics(int owner, PriorityAction move, const EntityActionTemplate* recipe,
                        std::span<const double> numeric = {}, std::span<const int> mana_sources = {},
                        std::span<const int> mana_abilities = {}) {
        const int source = recipe || move.kind == code(ActionKind::play_land) ? move.card : -1;
        auto& effects = workspace.bound_effects;
        effects.clear();
        Check costs{sequence_requirement};
        costs.subjects[0] = source;
        for (std::size_t slot=0; slot<mana_sources.size(); ++slot) {
            const int mana_source=mana_sources[slot];
            const std::array refs{mana_source, -1, -1};
            costs.children.push_back(assess(mana_tap.requirement, mana_source, viewer, refs));
            if (slot < mana_abilities.size()) {
                if (const auto* consumed=consumable_mana_recipe(mana_source,mana_abilities[slot])) {
                    for (int i=consumed->effects.begin; i<consumed->effects.end; ++i) {
                        const auto& effect=tactical_effects[i];
                        if (effect.role==phase_cost && effect.kind==sacrifice_effect)
                            costs.children.push_back(assess(effect.requirement,mana_source,viewer,refs));
                    }
                }
            }
        }
        if (recipe && recipe->has_mana) {
            Check payment{paid_requirement};
            payment.status = satisfied;
            payment.subjects[0] = source;
            for (const int color : {2, 1, 4, 3, 0}) {
                if (const auto amount = static_cast<int>(numeric[24 + color])) {
                    payment.children.push_back(assess(paid_units[color], source, viewer, {}, amount));
                }
            }
            costs.children.push_back(static_cast<int>(checks.size()));
            checks.push_back(std::move(payment));
        }
        if (recipe) {
            for (int i = recipe->effects.begin; i < recipe->effects.end; ++i) {
                const auto& action = tactical_effects[i];
                const auto& effect = effects.emplace_back(bind_effect(action, move));
                if (action.role == phase_cost) costs.children.push_back(assess(action.requirement, source, viewer, effect.targets));
            }
        }
        for (std::size_t slot=0; slot<mana_sources.size(); ++slot) {
            const int mana_source=mana_sources[slot];
            effects.push_back({&mana_tap,mana_source,{mana_source,-1,-1}});
            if (slot>=mana_abilities.size()) continue;
            if (const auto* consumed=consumable_mana_recipe(mana_source,mana_abilities[slot])) {
                for (int i=consumed->effects.begin; i<consumed->effects.end; ++i) {
                    const auto& effect=tactical_effects[i];
                    if (effect.role==phase_cost && effect.kind==sacrifice_effect)
                        effects.push_back({&effect,mana_source,{mana_source,-1,-1}});
                }
            }
        }
        costs.status = conjunction(costs);
        account(costs);
        const int costs_id = static_cast<int>(checks.size());
        checks.push_back(std::move(costs));
        const int root = static_cast<int>(arguments.owner.size());
        argument_context(owner, entity(source), -1, context_costs);
        argument_tree(owner, costs_id, root, source, -1);

        if (effects.empty() || links.empty()) return;
        const auto removed = [](const TacticalEffect& effect) {
            return effect.role == phase_cost && (effect.kind == sacrifice_effect || (effect.kind == move_effect
                && (effect.destination == code(Zone::graveyard) || effect.destination == code(Zone::exile))));
        };
        std::array<bool, cards_capacity> spent{};
        const auto* played = live(source);
        bool develops = false;
        for (const auto& effect : effects) {
            for (const int target : effect.targets) {
                if (target >= 0 && target < cards_capacity && removed(*effect.recipe)) spent[target] = true;
            }
            develops |= played && played->zone == code(Zone::hand) && (played->profile->types & live_permanent_types)
                && effect.recipe->kind == move_effect && (effect.recipe->destination == code(Zone::stack)
                    || effect.recipe->destination == code(Zone::battlefield))
                && std::find(effect.targets.begin(), effect.targets.end(), source) != effect.targets.end();
        }
        using ActionLink = EntityWorkspace::ActionLink;
        auto& emitted = workspace.action_links;
        emitted.clear();
        for (const auto& link : links) {
            const auto& producer = visible[link.source];
            const auto& receiver = visible[link.target];
            const auto emit = [&](int kind, int from, int to, int status) {
                const ActionLink row{kind, from, to, link.event, status, link.check};
                if (std::find(emitted.begin(), emitted.end(), row) != emitted.end()) return;
                emitted.push_back(row);
                const int index = static_cast<int>(arguments.owner.size());
                argument_context(owner, entity(from), entity(to), kind, link.event, status);
                argument_tree(owner, link.check, index, from, to);
            };
            const auto zones = live_abilities[link.target_ability].zones;
            const bool loses_receiver = spent[receiver.slot] && (zones & (1 << code(Zone::battlefield)))
                && !(zones & ((1 << code(Zone::graveyard)) | (1 << code(Zone::exile))));
            for (const auto& effect : effects) {
                if (effect.source == producer.slot && (!loses_receiver || effect.recipe->role == phase_cost)
                        && produces_event(effect, link)) {
                    emit(context_produces_event, producer.slot, receiver.slot, link.status);
                    break;
                }
            }
            if (develops && (source == producer.slot || source == receiver.slot) && link.status != 2) {
                emit(context_develops_source, producer.slot, receiver.slot, 1);
            }
            for (const auto& effect : effects) {
                const auto& info = *effect.recipe;
                for (const int ref : effect.targets) {
                    if (ref != producer.slot && ref != receiver.slot) continue;
                    const auto& ability = live_abilities[ref == producer.slot ? link.source_ability : link.target_ability];
                    if (removed(info) || (info.role == phase_cost && info.kind == tap_effect && ability.tap)) {
                        emit(context_spends_source, ref, ref == producer.slot ? receiver.slot : producer.slot, link.status);
                    }
                    if (info.role != phase_effect) continue;
                    if (info.kind == damage_effect || info.kind == destroy_effect || info.kind == counter_effect) {
                        emit(context_affects_source, source, ref, link.status);
                    }
                    if (info.kind == modify_effect && info.protection) emit(context_protects_source, source, ref, link.status);
                }
            }
        }
    }

    /*!
     * @brief Append one supported action and its argument rows.
     *
     * Append the action and its argument rows with references to the shared board.
     */
    bool action(PriorityAction move) {
        P57_SCOPE(action);
        const int owner = static_cast<int>(actions.owner.size());
        const auto kind = static_cast<ActionKind>(move.kind);
        if (model.pregame_features && p.fields[phase] == code(Phase::pregame)) {
            if (kind == ActionKind::choose_starter && p.current_decision() == Decision::starter) {
                if (entity(move.target) < 0) return false;
                auto row = actions.append();
                row[11] = row[33] = one;
                row[32] = move.target == first_player_target + viewer ? one : 0.;
                argument(owner, 0, 2, 0, 0, entity(move.target));
                return true;
            }
            if ((kind == ActionKind::keep || kind == ActionKind::mulligan)
                    && p.current_decision() == Decision::mulligan) {
                auto row = actions.append();
                row[7] = row[35] = one;
                row[34] = kind == ActionKind::mulligan ? one : 0.;
                return true;
            }
            if (kind == ActionKind::put_on_bottom && p.current_decision() == Decision::bottom) {
                if (entity(move.card) < 0) return false;
                actions.append()[8] = one;
                argument(owner, 0, 2, 0, 0, entity(move.card));
                argument(owner, 3, 2, 0, 0, entity(move.card));
                return true;
            }
            return false;
        }
        if (kind == ActionKind::attack || kind == ActionKind::block || kind == ActionKind::skip_combat_card) {
            actions.append(0, model.extended_entities ? entity(move.card) : -1)[20] = one;
            if (kind != ActionKind::skip_combat_card) argument(owner, 0, 2, 0, 0, entity(move.target));
            if (model.schema == 4 && model.live_features) action_tactics(owner, move, nullptr);
            return true;
        }
        if (model.extended_entities && kind == ActionKind::assign_damage) {
            auto row = actions.append(0, entity(p.fields[damage_source] - 1));
            row[10] = one;
            row[32] = norm_integer(move.target);
            row[33] = norm(p.fields[decision_remaining]);
            argument(owner, 0, 2, 0, 0, entity(move.card));
            return true;
        }
        if (model.extended_entities && kind == ActionKind::order_trigger) {
            const auto trigger = p.pending_trigger(move.target);
            auto row = actions.append(0, entity(trigger.card));
            row[11] = one;
            row[32] = norm_integer(trigger.ability + 1);
            if (trigger.ability==cards::delayed_batch_ability) {
                const auto d=p.delayed_batch(trigger.event_subject);
                row[31]=one;row[34]=norm_integer(d.count);
                for(Word n=0;n<d.count;++n) {
                    const Word member=event_subject(d.members[n]);
                    if(p.in_zone(member,Zone::battlefield) && p.fields[p.layout.revisions+member]==event_revision(d.members[n]))
                        argument(owner,0,2,0,n,entity(member));
                }
            } else argument(owner, 0, 2, 0, 0, entity(trigger.event_subject));
            return true;
        }
        if (model.extended_entities && kind == ActionKind::target_trigger) {
            actions.append(0, entity(move.card))[12] = one;
            argument(owner, 0, 2, 0, 0, entity(move.target));
            return true;
        }
        if (kind == ActionKind::accept_effect || kind == ActionKind::decline_effect) {
            const auto* choice = p.current_counter_choice();
            const Word source = p.fields[resolving_card] - 1;
            int bundle = 0;
            if (choice) {
                const int saved = p.fields[resolving_facts];
                const int definition = saved ? saved : p.definition_id(source);
                const auto& entry = card_entities[model.schema - 2][definition];
                const int ability = p.fields[program_counter] - 1;
                const int semantic = ability >= 0 && ability < static_cast<int>(entry.triggered_stack.size())
                    ? entry.triggered_stack[ability] : unknown_semantics;
                bundle = card_bundle(model, definition, semantic ? semantic : unknown_semantics);
            }
            auto row = actions.append(0, choice ? entity(source) : -1, -1, bundle);
            row[13] = row[33] = one;
            row[32] = kind == ActionKind::accept_effect ? one : 0.;
            if (choice) {
                row[31] = one;  // A mandatory two-branch choice, not a may-effect.
                row[34] = norm_integer(choice->amount);
            }
            if (model.schema == 4 && model.live_features) action_tactics(owner, move, nullptr);
            return true;
        }
        if (kind == ActionKind::scry_keep || kind == ActionKind::scry_bottom || kind == ActionKind::scry_order
                || kind == ActionKind::surveil_keep || kind == ActionKind::surveil_graveyard || kind == ActionKind::surveil_order) {
            actions.append()[15] = one;
            const int count = p.fields[decision_remaining];
            const int top = kind == ActionKind::scry_keep || kind == ActionKind::surveil_keep ? 1 :
                kind == ActionKind::scry_bottom || kind == ActionKind::surveil_graveyard ? 0 : move.target % (count + 1);
            for (int i = 0; i < top; ++i) argument(owner, 3, 2, 1, i);
            for (int i = 0; i < count - top; ++i) argument(owner, 3, 2, 2, i);
            if (model.schema == 4 && model.live_features) action_tactics(owner, move, nullptr);
            return true;
        }
        if (model.compound_move_features && p.current_decision() == Decision::library_search
                && (kind == ActionKind::search_select || kind == ActionKind::search_finish || kind == ActionKind::search_decline)) {
            if (viewer != p.actor() || (kind == ActionKind::search_select && entity(move.card) < 0)) return false;
            auto row = actions.append(0, entity(p.fields[resolving_card] - 1));
            row[9] = one;
            row[32] = norm(p.fields[decision_remaining]);
            row[33] = kind != ActionKind::search_select ? one : 0.;
            row[34] = kind == ActionKind::search_decline ? one : 0.;
            if (kind == ActionKind::search_select) argument(owner, 0, 2, 0, 0, entity(move.card));
            return true;
        }
        if (model.compound_move_features && kind == ActionKind::choose_legend && p.current_decision() == Decision::legend_keep) {
            // A replayed choice can refer to a newly produced token that is not
            // present in the pre-action snapshot. Fail closed rather than invent features.
            if (entity(move.card) < 0) return false;
            auto row = actions.append();
            row[9] = one;
            argument(owner, 0, 2, 0, 0, entity(move.card));
            argument(owner, 3, 2, 0, 0, entity(move.card));
            return true;
        }
        if (model.compound_move_features && p.current_decision() == Decision::choose_move
                && (kind == ActionKind::discard || kind == ActionKind::sacrifice)) {
            const bool sacrifice = !p.fields[program_counter];
            if (sacrifice != (kind == ActionKind::sacrifice) || entity(move.card) < 0) return false;
            auto row = actions.append(0, entity(p.fields[resolving_card] - 1));
            row[9] = one;  // Card selection; typed request context distinguishes the operation.
            row[32] = norm(p.fields[decision_remaining]);
            row[33] = sacrifice ? one : 0.;
            argument(owner, 0, 2, 0, 0, entity(move.card));
            argument(owner, 3, 2, 0, 0, entity(move.card));
            if (model.schema == 4 && model.live_features) action_tactics(owner, move, nullptr);
            return true;
        }
        if (kind == ActionKind::discard && p.current_decision() == Decision::discard) {
            actions.append()[9] = one;
            argument(owner, 0, 2, 0, 0, entity(move.card));
            argument(owner, 3, 2, 0, 0, entity(move.card));
            if (model.schema == 4 && model.live_features) action_tactics(owner, move, nullptr);
            return true;
        }
        if (kind == ActionKind::pass || kind == ActionKind::concede) {
            actions.append()[kind == ActionKind::pass ? 3 : 4] = one;
            argument(owner, 0, 2, 0, 0, entity(first_player_target + viewer));
            if (model.schema == 4 && model.live_features) action_tactics(owner, move, nullptr);
            return true;
        }
        if (kind == ActionKind::play_land) {
            actions.append(0, entity(move.card))[2] = one;
            if (model.schema == 4 && model.live_features) action_tactics(owner, move, nullptr);
            return true;
        }
        if (kind != ActionKind::cast && kind != ActionKind::activate && kind != ActionKind::tap_mana) return false;
        const int schema_index = model.schema - 2;
        const int card_kind = p.definition_id(move.card);
        const bool mana_move = kind == ActionKind::tap_mana || (kind == ActionKind::activate
            && p.definition(move.card).activations[cards::activation_index(move.ability)].mana);
        const int mana_index = kind == ActionKind::tap_mana ? 0 : mana_move ? p.definition(move.card).mana_recipe_index(cards::activation_index(move.ability)) : -1;
        if (mana_move && (mana_index < 0 || mana_index >= color_count)) return false;
        const auto* selected = mana_move ? &mana_entities[schema_index][card_kind][mana_index]
            : kind==ActionKind::cast ? &spell_entities[schema_index][card_kind]
            : activation_recipe(model.schema,card_kind,cards::activation_index(move.ability));
        if (!selected) return false;
        int chosen_x = 0;
        unsigned x_roles = 0;
        const bool same_paid_recipe = selected->supported && (kind == ActionKind::cast
            ? p.definition(move.card).fixed_payment_recipe(move.ability)
            : !mana_move && p.definition(move.card).activations[cards::activation_index(move.ability)].fixed_payment_recipe(move.ability));
        if (!selected->supported || (!mana_move && move.ability != 0 && !same_paid_recipe)) {
            if (kind != ActionKind::cast || model.identity_semantics
                    || !p.definition(move.card).accepts_cast(move.ability)) return false;
            const auto* choice = authored_choice(model.schema, card_kind, move.ability);
            if (!choice || !choice->recipe.supported) return false;
            selected = &choice->recipe;
            if (choice->variable) {
                chosen_x = cards::payment_x(move.ability);
                x_roles = choice->x_roles;
            }
        }
        const auto& recipe = *selected;
        auto row = actions.append(0, entity(move.card), -1, card_bundle(model, card_kind, recipe.semantics));
        row[mana_move ? 1 : 0] = 1.;
        row[21] = mana_move ? 0. : 1.;
        std::array<int, cards_capacity> sources, source_abilities;
        if (!mana_move && !view.payment(move, row.data(), nullptr, sources.data(),source_abilities.data())) return false;
        const std::array targets{move.target, move.second_target, move.cost_card};
        for (int i = recipe.bindings.begin; i < recipe.bindings.end; ++i) {
            const auto& ref = argument_templates[i];
            if (const int target = entity(targets[ref.selector]); target >= 0) {
                const auto parent = static_cast<int>(arguments.owner.size());
                argument(owner, 0, ref.role, ref.group, ref.order, target, ref.semantics);
                stack_target_arguments(owner, targets[ref.selector], ref, parent);
            }
        }
        for (int i = 0; i < static_cast<int>(row[23]); ++i) {
            const auto* consumed=consumable_mana_recipe(sources[i],source_abilities[i]);
            argument(owner,1,0,0,i,entity(sources[i]),consumed ? consumed->semantics : 0);
        }
        for (int role = 0; role < 2; ++role) {
            for (int i = 0; i < recipe.x_counts[role]; ++i) argument(owner, 2, role, i, 0, -1, 0, x_roles & (1u << role) ? chosen_x : 0);
        }
        if (model.schema == 4 && model.live_features) action_tactics(owner, move, &recipe, row,
            std::span(sources).first(static_cast<std::size_t>(row[23])),
            std::span(source_abilities).first(static_cast<std::size_t>(row[23])));
        std::transform(row.begin(), row.end(), row.begin(), norm);
        return true;
    }

    PolicyValueBatch dense_batch() const {
        const auto bundles = legacy_bundle_count + (model.dynamic_decks ? std::size(ability_semantic_bundles) : 0)
            + (model.identity_semantics ? identity_count : 0);
        return {state.view(), actions.view(), {}, entities.view(), relations.view(),
                arguments.view(), groups, bundles};
    }

    PolicyValueBatch batch() const {
        workspace.prediction.entity_masks = entities.nonzero_masks;
        workspace.prediction.entity_mask_values = entities.values.data();
        const char* direct_mode = p65f2c2_cards_entity_direct_sparse();
        workspace.prediction.entity_sparse_rows = direct_mode && std::strcmp(direct_mode, "1") == 0
            ? std::span<const std::vector<SparseRelationFeature>>(entities.sparse_rows).first(entities.owner.size())
            : std::span<const std::vector<SparseRelationFeature>>{};

        workspace.prediction.relation_sparse_rows = relations.track_sparse
            ? std::span<const std::vector<SparseRelationFeature>>(relations.sparse_rows).first(relations.owner.size())
            : std::span<const std::vector<SparseRelationFeature>>{};
        workspace.prediction.relation_sparse_values = relations.values.data();
        const auto bundles = legacy_bundle_count + (model.dynamic_decks ? std::size(ability_semantic_bundles) : 0)
            + (model.identity_semantics ? identity_count : 0);
        auto entity_view = entities.view();
        const char* sparse_only = p65f2c2_cards_entity_sparse_only_input();
        if (sparse_only && std::strcmp(sparse_only, "1") == 0) {
            if (!direct_mode || std::strcmp(direct_mode, "1") != 0)
                throw std::invalid_argument("sparse-only input requires direct sparse rows");
            entity_view.values = nullptr;
            workspace.prediction.entity_mask_values = nullptr;
        }
        auto relation_view = relations.view();
        if (relations.sparse_first) {
            relation_view.values = nullptr;
            workspace.prediction.relation_sparse_values = nullptr;
        }
        return {state.view(), actions.view(), {}, entity_view, relation_view,
                arguments.view(), groups, bundles};
    }
};

/*!
 * @brief Run inference in action chunks to bound temporary argument rows.
 * Reuse the encoded board and its tactical assessments for every chunk.
 *
 * Reuses the board for every chunk of the menu. Chunking bounds argument storage
 * while output offsets preserve the original order of the logits.
 */
bool PooledInference::predict_export_board(const PooledModel& model, const PriorityPosition& position,
                                             const SearchKnowledge& knowledge, const PublicHistorySummary* history) {
    if (cards_native_model_schema(&model) != 5) return false;
    if (!entity_workspace) entity_workspace = std::make_unique<EntityWorkspace>();
    // Same construction as cards_visit_entity_features_with_history, before
    // serialization/quantization. Use the same weights and pooling as search.
    EntityEncoder encoder(model, position, position.actor(), knowledge, *entity_workspace);
    if (!encoder.board(history)) return false;
    encoder.relation_requirements.append_dense(encoder.relations);
    entity_workspace->failure = LeafInferenceStatus::forward_rejected;
    const bool ok = predict_embedded(model.weights, encoder.batch(), model.semantic_embeddings, nullptr, &value,
        entity_workspace->prediction, {}, 0, {}, false, nullptr, 0, {}, {}, model.relation_pooling,
        model.mean_entity_groups, model.stack_context);
    if (ok) entity_workspace->failure = LeafInferenceStatus::ok;
    return ok;
}

static bool predict_entities_impl(const PooledModel& model, const PriorityPosition& position, int viewer,
        const SearchKnowledge& knowledge, std::span<const PriorityAction> menu, std::vector<double>& logits,
        double& value, const PublicHistorySummary* history, std::unique_ptr<EntityWorkspace>& workspace,
        bool dense, RequirementPredictionProfile* profile, bool track_growth, CandidateSearchWork* search_work = nullptr,
        NeuralForwardWork* forward_work = nullptr, int forward_options = neural_default_forward,
        InformationInferenceCache* information_cache = nullptr,
        InformationInferenceCache::Key information_key = {},
        std::span<const std::int32_t> canonical_actions = {}) {
    cards::detail::arena_sparse::Scope arena_scope(&model);
    P57_SCOPE(policy_inference);
    using Clock = std::chrono::steady_clock;
    const bool measure = model.incremental_measure && !profile && !model.external_forward && !model.sparse_forward;
    const auto record = [&](std::size_t counter, std::uint64_t amount) {
        if (amount) model.incremental_stats[counter].fetch_add(amount,std::memory_order_relaxed);
    };
    auto started = profile || search_work || measure ? Clock::now() : Clock::time_point{};
    const auto finish = [&]() {
        if (!profile && !search_work && !measure) return std::uint64_t{0};
        const auto now = Clock::now();
        const auto elapsed = std::chrono::duration_cast<std::chrono::nanoseconds>(now - started).count();
        started = now;
        return static_cast<std::uint64_t>(elapsed);
    };
    { P57_SCOPE(policy_workspace);
      if (!workspace) workspace = std::make_unique<EntityWorkspace>(); }
    if (model.external_forward && !profile) {
        // Start with the export representation, not a second feature schema.
        // Keep chunking to bound memory without dropping any legal action.
        EntityEncoder encoder(model, position, viewer, knowledge, *workspace);
        if (!encoder.board(history)) return false;
        encoder.relation_requirements.append_dense(encoder.relations);
        workspace->failure = LeafInferenceStatus::forward_rejected;
        if (search_work) search_work->state_encoding_ns += finish();
        logits.resize(menu.size());
        workspace->prediction.states.resize(model.weights.hidden);
        workspace->prediction.group_counts.clear();
        workspace->prediction.relation_counts.clear();
        const auto count = model.semantic_embeddings.size() / model.weights.hidden;
        const auto checks = encoder.checks.size();
        constexpr std::size_t chunk = 32;
        for (std::size_t start = 0; start < std::max(std::size_t{1}, menu.size()); start += chunk) {
            encoder.actions.clear();
            workspace->clear_arguments();
            encoder.checks.resize(checks);
            for (const auto& action : menu.subspan(start, std::min(chunk, menu.size() - start))) {
                if (!encoder.action(action)) return false;
                if (search_work) ++search_work->encoded_actions;
            }
            if (search_work) search_work->action_encoding_ns += finish();
            const auto batch = encoder.batch();
            auto* scores = menu.empty() ? nullptr : logits.data() + start;
            if (!model.external_forward(model.external_context, &model, &model.weights, &batch,
                    model.semantic_embeddings.data(), count, static_cast<int>(model.relation_pooling),
                    model.mean_entity_groups, static_cast<int>(model.stack_context),
                    scores, &value, workspace->prediction.states.data())) return false;
            if (search_work) search_work->forward_ns += finish();
            if (!std::isfinite(value) || std::abs(value) > 1. ||
                !std::all_of(workspace->prediction.states.begin(), workspace->prediction.states.end(),
                    [](double x) { return std::isfinite(x); }) ||
                (scores && !std::all_of(scores, scores + batch.actions.count,
                    [](double x) { return std::isfinite(x); }))) return false;
        }
        workspace->failure = LeafInferenceStatus::ok;
        return true;
    }
    // Schema 4 uses the measured workspace path. Raw batches and older models keep their original arithmetic.
    const int projection_options = model.schema == 4 ? forward_options : 0;
    const int cache_mode = !dense && !profile && !forward_work && !model.external_forward
        && !model.sparse_forward && !model.replay_visitor && cards_native_model_schema(&model) == 5
        ? model.feature_cache_mode : 0;
    auto encoder = [&]() {
        P57_SCOPE(policy_encoder_setup);
        return EntityEncoder(model, position, viewer, knowledge, *workspace, dense, track_growth ? profile : nullptr,
                          (projection_options & neural_sparse_arguments) != 0,
                          (forward_options & neural_detailed_profile) ? forward_work : nullptr, cache_mode);
    }();
    const char* relation_first = p65f2c2_cards_relation_sparse_first();
    if (relation_first && std::strcmp(relation_first,"1")==0 && !dense
        && !model.external_forward && !model.sparse_forward && !model.replay_visitor && !cache_mode) {
        encoder.relations.sparse_first = true;
        encoder.relations.track_sparse = true;
    }
    if (!encoder.board(history, true)) return false;
    if (encoder.relations.sparse_first && !encoder.relations.values.empty()) std::abort();
    const char* coverage_mode = p65f2c_cards_relation_coverage_audit();
    const bool coverage_audit = coverage_mode && std::strcmp(coverage_mode,"1")==0;
    if (coverage_audit) {
        if (!encoder.relations.sparse_first || !encoder.relations.values.empty()) {
            std::fprintf(stderr,"P64d3 FAIL sparse-first coverage\n");
            std::abort();
        }
        std::fprintf(stderr,"P64d3 PASS sparse-first rows=%zu\n",encoder.relations.owner.size());
    }
    const char* relation_audit = p65f2c_cards_relation_key_audit();
    if (!encoder.relations.sparse_first && encoder.relations.track_sparse && relation_audit && std::strcmp(relation_audit, "1") == 0) {
        const auto& rows = encoder.relations;
        for (std::size_t r = 0; r < rows.owner.size(); ++r) {
            const auto& features = rows.sparse_rows[r];
            std::size_t j = 0;
            for (std::size_t c = 0; c < rows.width; ++c) {
                const double value = rows.values[r * rows.width + c];
                if (value == 0.) continue;
                if (j >= features.size() || features[j].column != c ||
                    std::bit_cast<std::uint64_t>(features[j].value) != std::bit_cast<std::uint64_t>(value)) {
                    std::fprintf(stderr, "P64b1 FAIL relation row\n");
                    std::abort();
                }
                ++j;
            }
            if (j != features.size()) std::abort();
        }
        std::fprintf(stderr, "P64b1 PASS board rows=%zu\n", rows.owner.size());
    }
    const char* parity_mode = p65f2c_cards_entity_sparse_first_parity();
    const char* inference_parity_mode = p65f2c_cards_entity_inference_parity();
    const bool inference_parity = encoder.entities.sparse_first && inference_parity_mode
        && std::strcmp(inference_parity_mode,"1")==0;
    std::unique_ptr<EntityWorkspace> parity_workspace;
    std::unique_ptr<EntityEncoder> parity_encoder;
    if (encoder.entities.sparse_first && parity_mode && std::strcmp(parity_mode,"1")==0) {
        if (!workspace->feature_reference) workspace->feature_reference = std::make_unique<EntityWorkspace>();
        EntityEncoder ref(model,position,viewer,knowledge,*workspace->feature_reference,
                          dense,nullptr,(projection_options & neural_sparse_arguments)!=0);
        ref.entities.sparse_first=false;
        ref.entities.track_sparse=false;
        ref.entities.track_nonzero=false;
        if (!ref.board(history,true) || !encoder.state.exact(ref.state)
            || !encoder.entities.exact(ref.entities) || !encoder.relations.exact(ref.relations)
            || !encoder.relation_requirements.exact(ref.relation_requirements)
            || encoder.visible!=ref.visible || encoder.links!=ref.links || encoder.checks!=ref.checks
            || encoder.deck_relation_offset!=ref.deck_relation_offset || encoder.cached_decks!=ref.cached_decks)
            std::abort();
    }
    if (inference_parity) {
        parity_workspace = std::make_unique<EntityWorkspace>();
        parity_encoder = std::make_unique<EntityEncoder>(model,position,viewer,knowledge,*parity_workspace,
                          dense,nullptr,(projection_options & neural_sparse_arguments)!=0);
        auto& ref = *parity_encoder;
        ref.entities.sparse_first = false;
        ref.entities.track_sparse = false;
        ref.entities.track_nonzero = false;
        if (!ref.board(history,true) || !encoder.entities.exact(ref.entities) || !encoder.relations.exact(ref.relations)) {
            std::fprintf(stderr,"P63c5b FAIL board\n"); std::abort();
        }
        information_cache = nullptr;
    }
    workspace->failure = LeafInferenceStatus::forward_rejected;
    if (search_work || measure) {
        const auto elapsed=finish();
        if (search_work) search_work->state_encoding_ns += elapsed;
        if (measure) record(inc_state_ns,elapsed);
    }
    // Counters on cache path only; verify on actual reusable inputs, rather
    // than spending the audit budget on cold misses.
    const auto feature_record = [&](std::size_t field, std::uint64_t amount=1) {
        if (amount) model.feature_cache_stats[field].fetch_add(amount,std::memory_order_relaxed);
    };
    const bool measure_features = model.feature_cache_measure || model.board_reuse_measure;
    if (cache_mode && measure_features) {
        for (std::size_t i=0; i<feature_verified_boards; ++i) {
            if (encoder.feature_stats[i]) feature_record(i,encoder.feature_stats[i]);
        }
    }
    std::unique_ptr<EntityEncoder> feature_ref;
    if (cache_mode && measure_features && (encoder.graph_hit || encoder.topology_hit ||
                       (cache_mode == 3 && encoder.feature_stats[feature_node_hits]))) {
        // The rare topology-only hits need their own audit quota. Otherwise
        // opening positions can consume the whole budget on full graph hits.
        auto& quota = encoder.topology_hit ? model.feature_verify_topology_remaining
                                           : model.feature_verify_remaining;
        auto remaining = quota.load(std::memory_order_relaxed);
        while (remaining && !quota.compare_exchange_weak(
                   remaining,remaining-1,std::memory_order_relaxed)) {}
        if (remaining) {
            if (!workspace->feature_reference) workspace->feature_reference = std::make_unique<EntityWorkspace>();
            feature_ref=std::make_unique<EntityEncoder>(model,position,viewer,knowledge,*workspace->feature_reference,
                                false,nullptr,(projection_options & neural_sparse_arguments) != 0);
            auto& ref=*feature_ref;
            const bool exact=ref.board(history,true) && encoder.state.exact(ref.state)
                && encoder.entities.exact(ref.entities) && encoder.relations.exact(ref.relations)
                && encoder.relation_requirements.exact(ref.relation_requirements)
                && encoder.visible == ref.visible && encoder.links == ref.links && encoder.checks == ref.checks
                && encoder.deck_relation_offset == ref.deck_relation_offset
                && encoder.cached_decks == ref.cached_decks;
            if (!exact) { feature_record(feature_verify_failures); return false; }
            feature_record(feature_verified_boards);
            if (encoder.topology_hit) feature_record(feature_verified_topology);
            finish();
        }
    }
    const std::array decks{encoder.cached_decks[0].get(), encoder.cached_decks[1].get()};
    const auto requirements = encoder.relation_requirements.view();
    if (profile) {
        profile->requirement_rows = dense ? encoder.dense_requirement_count : requirements.rows.size();
        profile->requirement_bytes = dense ? encoder.dense_requirement_count * encoder.relations.width * sizeof(double)
            : requirements.rows.size_bytes() + requirements.features.size_bytes();
    }
    logits.resize(menu.size());
    const auto argument_semantics = projection_options & neural_argument_semantics
        ? std::span<const double>(model.argument_semantic_projections) : std::span<const double>{};
    const auto forward = [&](PredictionWorkspace& prediction, double* scores, double& v,
                             bool reuse_state, int mode, NeuralForwardWork* work, bool incremental = false) {
        P57_SCOPE(forward);
        MixedProjectionScope precision(model.storage.data(), model.packed_weights.data(), mode);
        const auto batch = [&]() { P57_SCOPE(policy_batch_view); return encoder.batch(); }();
        prediction.relation_sparse_rows = workspace->prediction.relation_sparse_rows;
        prediction.relation_sparse_values = workspace->prediction.relation_sparse_values;
        return predict_embedded(model.weights, batch, model.semantic_embeddings, scores, &v,
                                prediction, decks, encoder.deck_relation_offset, requirements,
                                reuse_state, work, projection_options, argument_semantics,
                                {workspace->argument_ends, workspace->argument_features}, model.relation_pooling,
                                model.mean_entity_groups, model.stack_context,
                                incremental ? model.incremental_epoch : 0,
                                incremental ? model.incremental_mode : 0);
    };
    const bool offload = model.sparse_forward && !profile && !forward_work
        && menu.size() >= model.sparse_min_actions && menu.size() <= model.sparse_max_actions;
    const bool incremental = model.incremental_mode && !profile && !offload && !model.replay_visitor
        && !(forward_options & neural_detailed_profile);
    bool verify = false;
    if (incremental) {
        auto remaining = model.incremental_verify_remaining.load(std::memory_order_relaxed);
        while (remaining && !model.incremental_verify_remaining.compare_exchange_weak(
                   remaining,remaining-1,std::memory_order_relaxed)) {}
        verify = remaining != 0;
        if (verify && !workspace->incremental_reference)
            workspace->incremental_reference=std::make_unique<PredictionWorkspace>();
    }
    double reference_value=0.;
    const auto sample_view = [&](const PolicyValueBatch& batch) {
        ForwardReplaySample sample{};
        sample.weights = &model.weights;
        sample.batch = &batch;
        sample.semantics = model.semantic_embeddings.data();
        sample.semantic_count = model.semantic_embeddings.size() / model.weights.hidden;
        sample.pooling = static_cast<int>(model.relation_pooling);
        sample.mean_groups = model.mean_entity_groups;
        sample.stack_context = static_cast<int>(model.stack_context);
        for (int i = 0; i < 2; ++i) if (decks[i]) sample.decks[i] = {decks[i]->entities.data(),
            decks[i]->relations.data(), decks[i]->entity_count, decks[i]->relation_count};
        sample.requirements = requirements.rows.data();
        sample.requirement_count = requirements.rows.size();
        sample.requirement_features = requirements.features.data();
        sample.requirement_feature_count = requirements.features.size();
        sample.argument_ends = workspace->argument_ends.data();
        sample.argument_end_count = workspace->argument_ends.size();
        sample.argument_features = workspace->argument_features.data();
        sample.argument_feature_count = workspace->argument_features.size();
        sample.repeats = model.replay_repeats;
        sample.sequence = model.replay_seen;
        return sample;
    };
    const auto replay = [&]() {
        const auto batch = encoder.batch();
        auto sample = sample_view(batch);
        std::array<PredictionWorkspace, 3> workspaces;
        std::array<std::vector<double>, 3> logits;
        std::array<double, 3> values{};
        std::array<std::vector<double>, 3> timings;
        for (int mode = 0; mode < 3; ++mode) {
            logits[mode].resize(batch.actions.count);
            if (!forward(workspaces[mode], logits[mode].data(), values[mode], false, mode, nullptr)) return false;
        }
        // Rotate order to reduce systematic warm-cache bias. First forward above
        // warms allocations separately for each numerical implementation.
        for (std::size_t repeat = 0; repeat < sample.repeats; ++repeat) {
            for (int i = 0; i < 3; ++i) {
                const auto mode = static_cast<int>((repeat+i)%3);
                const auto start = Clock::now();
                if (!forward(workspaces[mode], logits[mode].data(), values[mode], false, mode, nullptr)) return false;
                timings[mode].push_back(static_cast<double>(
                    std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now()-start).count()));
            }
        }
        for (int mode = 0; mode < 3; ++mode) {
            auto& time = timings[mode];
            std::sort(time.begin(), time.end());
            sample.elapsed_ns[mode] = time[time.size()/2];
        }
        const auto max_error = [](const auto& a, const auto& b) {
            if (a.size() != b.size()) return std::numeric_limits<double>::infinity();
            double error = 0.;
            for (std::size_t i = 0; i < a.size(); ++i) {
                if (!std::isfinite(a[i]) || !std::isfinite(b[i])) return std::numeric_limits<double>::infinity();
                error = std::max(error, std::abs(a[i]-b[i]));
            }
            return error;
        };
        for (int mode = 1; mode < 3; ++mode) {
            sample.max_error[mode-1][0] = max_error(logits[0], logits[mode]);
            sample.max_error[mode-1][1] = max_error(std::array{values[0]}, std::array{values[mode]});
            sample.max_error[mode-1][2] = max_error(workspaces[0].states, workspaces[mode].states);
            const auto argmax = [](const auto& x) {
                return std::max_element(x.begin(), x.end()) - x.begin();
            };
            sample.top1_equal[mode-1] = argmax(logits[0]) == argmax(logits[mode]);
        }
        sample.logits = logits[0].data();
        sample.value = values[0];
        sample.embedding = workspaces[0].states.data();
        return model.replay_visitor(model.replay_context, &sample) != 0;
    };
    ExactInferenceInput exact_input;
    const InformationInferenceCache::Entry* information_hit = nullptr;
    const auto cache_record = [&](std::size_t field) {
        model.information_cache_stats[field].fetch_add(1,std::memory_order_relaxed);
    };
    const auto board_checks = encoder.checks.size();
    bool probe_existing = false;
    bool preflight_complete = false;
    int mismatch_section = -1;
    const InformationInferenceCache::Entry* information_entry = nullptr;
    if (information_cache) {
        P57_SCOPE(policy_cache_lookup);
        cache_record(0);
        const auto found = information_cache->entries.find(information_key);
        if (found != information_cache->entries.end()) information_entry = &found->second;
        probe_existing = information_entry != nullptr;
        if (information_cache->saturated && !probe_existing) {
            // Once admission fills, retain existing reusable nodes but avoid
            // encoding/serializing new entries that cannot be retained.
            cache_record(4);
            information_cache = nullptr;
        } else if (information_entry) {
            exact_input.compare(information_entry->input);
        } else {
            exact_input.capture(information_cache->scratch);
        }
    }
    const auto section = [&](int id) {
        if (mismatch_section < 0 && !exact_input.equal()) mismatch_section = id;
    };
    const auto input_rows = [&](const Rows& r) {
        exact_input.add(r.width);
        // Sparse argument rows intentionally have no dense value storage.
        exact_input.doubles(r.values);
        for (const auto* column : {&r.owner,&r.source,&r.target,&r.bundle,&r.parent})
            exact_input.column(*column);
    };
    const auto input_sparse = [&](std::span<const SparseRelationFeature> features) {
        exact_input.add(features.size());
        for (const auto& f : features) {
            if (!exact_input.equal()) break;
            exact_input.u16(f.column); exact_input.add(std::bit_cast<std::uint64_t>(f.value));
        }
    };
    const auto append_action_input = [&] {
        P57_SCOPE(policy_cache_action_input);
        input_rows(encoder.actions); input_rows(encoder.arguments);
        exact_input.add(workspace->argument_ends.size());
        for (auto end : workspace->argument_ends) exact_input.add(end);
        input_sparse(workspace->argument_features);
        section(6);
    };
    if (information_cache) {
        P57_SCOPE(policy_cache_input);
        auto& input = exact_input;
        input.add(viewer);
        section(7);
        input.add(canonical_actions.size());
        for (auto k : canonical_actions) input.i32(k);
        section(0);
        const auto batch = encoder.batch();
        input.add(batch.groups); input.add(batch.bundles);
        section(7);
        input_rows(encoder.state); section(1);
        input_rows(encoder.entities); section(2);
        input_rows(encoder.relations); section(3);
        input.add(encoder.deck_relation_offset);
        section(7);
        // cached_decks are immutable model-owned projections. Entry-owned
        // shared_ptrs pin them, so pointer identity implies exact contents and
        // cannot alias a freed/reallocated deck. Avoid copying them per node.
        if (mismatch_section < 0 && information_entry && information_entry->decks != encoder.cached_decks)
            mismatch_section = 4;
        input.add(requirements.rows.size());
        for (const auto& r : requirements.rows) {
            input.add(r.offset); input.i32(r.source); input.i32(r.target); input.u16(r.count);
        }
        input_sparse(requirements.features);
        section(5);
        input.add(menu.size());
        section(0);
        for (std::size_t start=0; probe_existing && mismatch_section < 0 && start<menu.size(); start+=32) {
            encoder.actions.clear(); workspace->clear_arguments(); encoder.checks.resize(board_checks);
            for (const auto move : menu.subspan(start,std::min<std::size_t>(32,menu.size()-start)))
                if (!encoder.action(move)) return false;
            append_action_input();
            // Even a differing action input has been fully encoded and can
            // feed a single-chunk fallback without a second encoder pass.
            preflight_complete = start+32>=menu.size();
        }
        if (information_entry) {
            if (mismatch_section < 0 && !input.complete()) mismatch_section = 7;
            if (mismatch_section < 0) {
                information_hit = information_entry;
                cache_record(1);
                if (!model.information_cache_verify) {
                    P57_SCOPE(policy_cache_hit);
                    logits = information_hit->logits;
                    value = information_hit->value;
                    workspace->prediction.states.clear(); // no stale borrowed embedding
                    workspace->failure = LeafInferenceStatus::ok;
                    return true;
                }
            } else {
                cache_record(2);
                model.information_cache_mismatches[mismatch_section].fetch_add(1,std::memory_order_relaxed);
            }
        }
    }
    const auto predict_chunk = [&](double* scores, bool reuse_state) {
        P57_SCOPE(policy_chunk);
        const auto encoding = finish();
        if (profile) profile->feature_ns += encoding;
        if (search_work) search_work->action_encoding_ns += encoding;
        if (measure) record(inc_action_ns,encoding);
        if (model.replay_visitor && !reuse_state && !profile &&
                model.replay_seen++ % model.replay_stride == 0 && !replay()) return false;
        bool ok = false;
        if (offload) {
            const auto batch = encoder.batch();
            const auto sample = sample_view(batch);
            auto& prediction = workspace->prediction;
            prediction.states.resize(model.weights.hidden);
            prediction.group_counts.clear();
            prediction.relation_counts.clear();
            ok = model.sparse_forward(model.sparse_context, &sample, scores, &value,
                                      prediction.states.data()) != 0;
            ok = ok && std::isfinite(value) && std::abs(value) <= 1.
                && std::all_of(prediction.states.begin(), prediction.states.end(), [](double x) { return std::isfinite(x); })
                && (!scores || std::all_of(scores, scores+batch.actions.count, [](double x) { return std::isfinite(x); }));
        } else {
            ok = forward(workspace->prediction, scores, value, reuse_state,
                         model.mixed_projection, forward_work, incremental);
        }
        const auto elapsed = finish();
        if (profile) profile->forward_ns += elapsed;
        if (search_work) search_work->forward_ns += elapsed;
        if (measure) {
            record(inc_calls,1); record(inc_forward_ns,elapsed);
            if (!reuse_state) {
                record(inc_boards,1);
                if (incremental) {
                    const auto& stats=workspace->prediction.incremental.last;
                    for (std::size_t i=inc_entity_queries;i<=inc_evictions;++i) record(i,stats[i]);
                }
            }
        }
        if (inference_parity) {
            if (!ok || offload) { std::fprintf(stderr,"P63c5b FAIL production\n"); std::abort(); }
            auto batch = encoder.batch();
            batch.entities = parity_encoder->entities.view();
            batch.relations = parity_encoder->relations.view();
            auto& ref = parity_workspace->prediction;
            std::vector<double> reference_scores(batch.actions.count);
            double reference_v = reuse_state ? value : 0.;
            MixedProjectionScope precision(model.storage.data(),model.packed_weights.data(),model.mixed_projection);
            const bool ref_ok = predict_embedded(model.weights,batch,model.semantic_embeddings,
                scores ? reference_scores.data() : nullptr,&reference_v,ref,decks,
                encoder.deck_relation_offset,requirements,reuse_state,nullptr,projection_options,
                argument_semantics,{workspace->argument_ends,workspace->argument_features},
                model.relation_pooling,model.mean_entity_groups,model.stack_context,0,0);
            const auto& actual = workspace->prediction.states;
            if (!ref_ok || std::memcmp(&reference_v,&value,sizeof(double))
                || ref.states.size()!=actual.size()
                || (!actual.empty() && std::memcmp(ref.states.data(),actual.data(),actual.size()*sizeof(double)))
                || (scores && !reference_scores.empty() && std::memcmp(scores,reference_scores.data(),reference_scores.size()*sizeof(double)))) {
                std::fprintf(stderr,"P63c5b FAIL inference reuse=%d ref_ok=%d value=%.17g reference=%.17g states_equal=%d logits_equal=%d\n",
                    int(reuse_state), int(ref_ok), value, reference_v,
                    int(ref.states.size()==actual.size() && (actual.empty() || !std::memcmp(ref.states.data(),actual.data(),actual.size()*sizeof(double)))),
                    int(!scores || reference_scores.empty() || !std::memcmp(scores,reference_scores.data(),reference_scores.size()*sizeof(double))));
                std::abort();
            }
            std::fprintf(stderr,"P63c5b PASS %s\n",reuse_state ? "chunk" : "board");
            finish();
        }
        // Verify all chunks of a sampled board against the same encoded input,
        // with precisely the same arithmetic and order of aggregation.
        if (ok && verify) {
            auto& ref=*workspace->incremental_reference;
            auto& ref_logits=workspace->incremental_reference_logits;
            ref_logits.resize(encoder.batch().actions.count);
            if (!forward(ref,ref_logits.data(),reference_value,reuse_state,
                         model.mixed_projection,nullptr,false)) return false;
            const auto same=[](const auto& a,const auto& b) {
                return a.size()==b.size() && (a.empty() || !std::memcmp(a.data(),b.data(),a.size()*sizeof(double)));
            };
            const auto n=ref_logits.size();
            const bool exact=!std::memcmp(&reference_value,&value,sizeof(double))
                && same(ref.states,workspace->prediction.states)
                && (!n || (scores && !std::memcmp(scores,ref_logits.data(),n*sizeof(double))));
            record(inc_verified_chunks,1);
            if (!reuse_state) record(inc_verified_boards,1);
            if (!exact) { record(inc_verify_failures,1); return false; }
            finish(); // verification time is not included in the forward counter
        }
        return ok;
    };
    if (menu.empty()) {
        if (feature_ref) feature_record(feature_verified_chunks);
        const bool ok = predict_chunk(nullptr, false);
        if (ok) workspace->failure = LeafInferenceStatus::ok;
        return ok;
    }
    // Bound argument rows while sharing the board projection and value across action chunks.
    const std::size_t action_chunk = offload ? model.sparse_max_actions : (coverage_audit ? 1 : 32);
    for (std::size_t start = 0; start < menu.size(); start += action_chunk) {
        // The preflight already encoded this entire menu when it fits one chunk.
        if (!information_cache || !preflight_complete || menu.size()>action_chunk) {
            { P57_SCOPE(policy_action_reset);
              encoder.actions.clear();
              workspace->clear_arguments();
              encoder.checks.resize(board_checks); }
            for (const auto move : menu.subspan(start, std::min(action_chunk, menu.size() - start))) {
                if (!encoder.action(move)) return false;
                if (search_work) ++search_work->encoded_actions;
            }
        }
        // Cold entries capture the normal encoding, with no second action pass.
        if (information_cache && !probe_existing) append_action_input();
        if (feature_ref) {
            const auto encoding = finish();
            if (search_work) search_work->action_encoding_ns += encoding;
            if (measure) record(inc_action_ns,encoding);
            auto& ref=*feature_ref;
            ref.actions.clear();
            ref.workspace.clear_arguments();
            ref.checks.resize(board_checks);
            for (const auto move : menu.subspan(start,std::min(action_chunk,menu.size()-start))) {
                if (!ref.action(move)) { feature_record(feature_verify_failures); return false; }
            }
            const auto& a=workspace->argument_features;
            const auto& b=ref.workspace.argument_features;
            bool sparse_exact=a.size()==b.size() && workspace->argument_ends==ref.workspace.argument_ends;
            for (std::size_t i=0; sparse_exact && i<a.size(); ++i)
                sparse_exact=a[i].column==b[i].column && !std::memcmp(&a[i].value,&b[i].value,sizeof(double));
            if (!ref.actions.exact(encoder.actions) || !ref.arguments.exact(encoder.arguments) || !sparse_exact) {
                feature_record(feature_verify_failures); return false;
            }
            feature_record(feature_verified_chunks);
            finish();
        }
        if (!predict_chunk(logits.data() + start, start != 0 && !(forward_options & neural_repeat_board))) return false;
    }
    if (information_cache) {
        P57_SCOPE(policy_cache_store);
        if (information_hit) {
            cache_record(5);
            if (logits.size()!=information_hit->logits.size()
                    || std::memcmp(&value,&information_hit->value,sizeof(double))
                    || std::memcmp(logits.data(),information_hit->logits.data(),logits.size()*sizeof(double))) {
                cache_record(6);
                return false;
            }
        } else if (!information_entry) {
            const auto captured = exact_input.captured();
            const auto bytes = captured.size()
                + logits.size()*sizeof(double) + sizeof(InformationInferenceCache::Entry) + 128;
            if (bytes <= InformationInferenceCache::byte_limit-information_cache->bytes) {
                if (!std::isfinite(value) || std::abs(value)>1.
                        || !std::ranges::all_of(logits,[](double x) { return std::isfinite(x); })) return false;
                information_cache->entries.emplace(information_key,
                    InformationInferenceCache::Entry{{captured.begin(),captured.end()},
                        logits,value,encoder.cached_decks});
                information_cache->bytes += bytes;
                cache_record(3);
                model.information_cache_stats[7].fetch_add(bytes,std::memory_order_relaxed);
            } else {
                cache_record(4);
                information_cache->saturated = true;
            }
        }
    }
    workspace->failure = LeafInferenceStatus::ok;
    return true;
}

bool predict_entities(const PooledModel& model, const PriorityPosition& position, int viewer,
                      const SearchKnowledge& knowledge, std::span<const PriorityAction> menu,
                      std::vector<double>& logits, double& value, const PublicHistorySummary* history,
                      std::unique_ptr<EntityWorkspace>& workspace, CandidateSearchWork* search_work,
                      NeuralForwardWork* forward_work, int forward_options) {
    return predict_entities_impl(model, position, viewer, knowledge, menu, logits, value, history, workspace,
                                 false, nullptr, false, search_work, forward_work, forward_options);
}

bool PooledInference::predict_information(const PooledModel& model, const PriorityPosition& position,
        int viewer, const SearchKnowledge& knowledge, std::span<const PriorityAction> menu,
        const PublicHistorySummary* history, InformationInferenceCache& cache,
        InformationInferenceCache::Key key, std::span<const std::int32_t> canonical_actions) {
    if (!model.information_cache || model.expansion_leaf_mode<3 || menu.empty()
            || cards_native_model_schema(&model)!=5 || model.external_forward || model.sparse_forward
            || model.replay_visitor || model.incremental_measure || model.feature_cache_measure) return false;
    // Lightweight entries are local to this search and contain only the exact
    // viewer/action prefix. Full verification always uses the original path.
    const char* light = p65f2c_cards_information_cache_light();
    if (light && std::strcmp(light, "1") == 0 && !model.information_cache_verify) {
        P57_SCOPE(policy_light_cache);
        const auto record = [&](std::size_t field) {
            model.information_cache_stats[field].fetch_add(1, std::memory_order_relaxed);
        };
        record(0);
        const auto found = [&]{ P57_SCOPE(policy_cache_lookup); return cache.entries.find(key); }();
        const bool existing = found != cache.entries.end();
        if (existing && entity_workspace) {
            const auto& entry = found->second;
            ExactInferenceInput prefix;
            { P57_SCOPE(policy_light_prefix);
              prefix.compare(entry.input);
              prefix.add(viewer);
              prefix.add(canonical_actions.size());
              for (auto k : canonical_actions) prefix.i32(k); }
            if (prefix.complete() && entry.logits.size() == menu.size()) {
                P57_SCOPE(policy_cache_hit);
                logits = entry.logits;
                value = entry.value;
                entity_workspace->prediction.states.clear();
                entity_workspace->failure = LeafInferenceStatus::ok;
                record(1);
                return true;
            }
            record(2);
            model.information_cache_mismatches[0].fetch_add(1, std::memory_order_relaxed);
        }
        if (!predict_entities_impl(model,position,viewer,knowledge,menu,logits,value,history,entity_workspace,
                false,nullptr,false,nullptr,nullptr,neural_default_forward)) return false;
        P57_SCOPE(policy_cache_store);
        if (existing) return true;
        if (cache.saturated) { record(4); return true; }
        if (!std::isfinite(value) || std::abs(value)>1.
                || !std::ranges::all_of(logits,[](double x) { return std::isfinite(x); })) return false;
        ExactInferenceInput prefix;
        prefix.capture(cache.scratch);
        prefix.add(viewer);
        prefix.add(canonical_actions.size());
        for (auto k : canonical_actions) prefix.i32(k);
        const auto captured = prefix.captured();
        const auto bytes = captured.size() + logits.size()*sizeof(double)
            + sizeof(InformationInferenceCache::Entry) + 128;
        if (bytes <= InformationInferenceCache::byte_limit-cache.bytes) {
            cache.entries.emplace(key, InformationInferenceCache::Entry{
                {captured.begin(),captured.end()},logits,value,{}});
            cache.bytes += bytes;
            record(3);
            model.information_cache_stats[7].fetch_add(bytes,std::memory_order_relaxed);
        } else {
            cache.saturated = true;
            record(4);
        }
        return true;
    }
    // Experimental: exact verification remains the default and overrides fast hits.
    const char* fast = p65f2c_cards_information_cache_fast();
    if (fast && std::strcmp(fast, "1") == 0 && !model.information_cache_verify
            && entity_workspace) {
        const auto found = [&]{ P57_SCOPE(cache_lookup); return cache.entries.find(key); }();
        if (found != cache.entries.end()) {
            const auto& entry = found->second;
            // Compare the exact serialized prefix: viewer and ordered action keys.
            // Do not require complete(): the remaining bytes encode the board.
            ExactInferenceInput prefix;
            prefix.compare(entry.input);
            prefix.add(viewer);
            prefix.add(canonical_actions.size());
            for (auto k : canonical_actions) prefix.i32(k);
            if (prefix.equal() && entry.logits.size() == menu.size()) {
                logits = entry.logits;
                value = entry.value;
                entity_workspace->prediction.states.clear();
                entity_workspace->failure = LeafInferenceStatus::ok;
                model.information_cache_stats[0].fetch_add(1, std::memory_order_relaxed);
                model.information_cache_stats[1].fetch_add(1, std::memory_order_relaxed);
                return true;
            }
        }
    }
    return predict_entities_impl(model,position,viewer,knowledge,menu,logits,value,history,entity_workspace,
        false,nullptr,false,nullptr,nullptr,neural_default_forward,&cache,key,canonical_actions);
}
}

int cards_predict_neural_menu(const PooledModel* model, const PriorityPosition* position, int viewer,
        const SearchKnowledge* knowledge, const PublicHistorySummary* history, const PriorityAction* actions,
        std::size_t count, int forward_options, double* logits, double* value) noexcept {
    if (!model || model->schema != 4 || !position || viewer < 0 || viewer > 1 || !value
            || (count && (!actions || !logits || viewer != position->actor()))
            || (forward_options & ~(neural_repeat_board | neural_default_forward | neural_cache_argument_subtrees))) return 0;
    try {
        std::unique_ptr<cards::detail::EntityWorkspace> workspace;
        const auto visible = knowledge ? *knowledge : SearchKnowledge{};
        std::vector<double> scores;
        for (std::size_t i = 0; i < count; ++i) if (!position->legal(actions[i])) return 0;
        if (!cards::detail::predict_entities(*model, *position, viewer, visible, {actions, count}, scores,
                                             *value, history, workspace, nullptr, nullptr, forward_options)) return 0;
        if (count) std::copy(scores.begin(), scores.end(), logits);
        return 1;
    } catch (...) {
        return 0;
    }
}

int cards_profile_requirement_relations(const PooledModel* model, const PriorityPosition* position,
        const SearchKnowledge* knowledge, const PublicHistorySummary* history, const PriorityAction* actions,
        std::size_t count, std::size_t repeats, int dense, RequirementPredictionProfile* profile) noexcept {
    if (!model || model->schema != 4 || !position || (!actions && count) || !repeats || repeats > 4096
            || (dense != 0 && dense != 1) || !profile) return 0;
    try {
        using namespace cards::detail;
        std::unique_ptr<EntityWorkspace> workspace;
        std::vector<double> logits;
        double value = 0;
        RequirementPredictionProfile sample{};
        const auto visible = knowledge ? *knowledge : SearchKnowledge{};
        const auto evaluate = [&](bool track_growth) {
            return predict_entities_impl(*model, *position, position->actor(), visible, {actions, count}, logits, value,
                                         history, workspace, dense != 0, &sample, track_growth);
        };
        for (std::size_t i = 0; i < count; ++i) if (!position->legal(actions[i])) return 0;
        if (!evaluate(true)) return 0;
        sample.feature_ns = sample.forward_ns = 0;
        for (std::size_t i = 0; i < repeats; ++i) if (!evaluate(false)) return 0;
        *profile = sample;
        return 1;
    } catch (...) {
        return 0;
    }
}

/*!
 * @brief Build and lend the action and board features for the duration of a visitor call.
 */
int cards_native_model_set_mixed_projection(PooledModel* model, int mode) noexcept {
    if (!model || mode < 0 || mode > 2) return 0;
    if (!mode) { model->mixed_projection = 0; return 1; }
    if (cards_native_model_schema(model) != 5 || model->weights.hidden != 32 ||
            !cards::detail::mixed_projection_available()) return 0;
    try {
        if (model->packed_weights.empty()) {
            std::vector<float> packed(model->storage.begin(), model->storage.end());
            if (!std::all_of(packed.begin(), packed.end(), [](float x) { return std::isfinite(x); })) return 0;
            model->packed_weights = std::move(packed);
        }
        model->mixed_projection = mode;
        return 1;
    } catch (...) { return 0; }
}
int cards_native_model_set_incremental(PooledModel* model, int mode, std::uint64_t verify_boards,
        int measure) noexcept {
    if (!model || mode < 0 || mode > 3 || (measure != 0 && measure != 1)
            || (verify_boards && !mode) || cards_native_model_schema(model) != 5
            || model->external_forward || model->sparse_forward || model->replay_visitor) return 0;
    static std::atomic<std::uint64_t> epochs{1};
    model->incremental_mode=mode;
    model->incremental_measure=measure != 0;
    model->incremental_epoch=mode ? epochs.fetch_add(1,std::memory_order_relaxed) : 0;
    model->incremental_verify_remaining.store(verify_boards,std::memory_order_relaxed);
    for (auto& counter:model->incremental_stats) counter.store(0,std::memory_order_relaxed);
    return 1;
}
int cards_native_model_incremental_stats(const PooledModel* model, std::uint64_t* out, std::size_t count) noexcept {
    if (!model || !out || count != cards::detail::inc_count) return 0;
    for (std::size_t i=0;i<count;++i) out[i]=model->incremental_stats[i].load(std::memory_order_relaxed);
    return 1;
}
int cards_native_model_set_feature_cache(PooledModel* model, int mode, std::uint64_t verify_boards) noexcept {
    if (!model || mode < 0 || mode > 4 || (!mode && verify_boards)
            || cards_native_model_schema(model) != 5 || model->external_forward
            || model->sparse_forward || model->replay_visitor) return 0;
    static std::atomic<std::uint64_t> epochs{1};
    model->feature_cache_mode=mode;
    model->feature_cache_measure=mode != 0;
    model->board_reuse_measure=false;
    model->feature_cache_epoch=epochs.fetch_add(1,std::memory_order_relaxed);
    const auto topology_quota = mode == 4 && verify_boards
        ? std::max<std::uint64_t>(1,verify_boards/4) : 0;
    model->feature_verify_remaining.store(verify_boards-topology_quota,std::memory_order_relaxed);
    model->feature_verify_topology_remaining.store(topology_quota,std::memory_order_relaxed);
    for (auto& counter:model->feature_cache_stats) counter.store(0,std::memory_order_relaxed);
    return 1;
}
int cards_native_model_configure_board_reuse(PooledModel* model, int mode, int measure,
        std::uint64_t verify_boards) noexcept {
    if ((measure != 0 && measure != 1) || (verify_boards && !measure)
        || !cards_native_model_set_feature_cache(model, mode, verify_boards)) return 0;
    // The existing feature measurement mode is used by external diagnostic
    // workflows. This counter/audit path also supports strict Frontier.
    model->feature_cache_measure = false;
    model->board_reuse_measure = mode && measure;
    return 1;
}
int cards_native_model_feature_cache_stats(const PooledModel* model, std::uint64_t* out, std::size_t count) noexcept {
    if (!model || !out || count != feature_count) return 0;
    for (std::size_t i=0;i<count;++i) out[i]=model->feature_cache_stats[i].load(std::memory_order_relaxed);
    return 1;
}
int cards_native_model_configure_reuse(PooledModel* model, int level, int measure,
        std::uint64_t verify_boards) noexcept {
    // All rejection conditions precede either mutation.
    if (!model || level < 0 || level > 2 || (measure != 0 && measure != 1)
            || (verify_boards && (!level || !measure))
            || cards_native_model_schema(model) != 5 || model->external_forward
            || model->sparse_forward || model->replay_visitor) return 0;
    if (!cards_native_model_set_incremental(model,level ? 2 : 0,verify_boards,measure)) return 0;
    if (!cards_native_model_set_feature_cache(model,level == 2 ? 2 : 0,
            level == 2 ? verify_boards : 0)) return 0;
    model->feature_cache_measure=level == 2 && measure;
    return 1;
}
int cards_native_model_inference_config(const PooledModel* model, int* out, std::size_t count) noexcept {
    if (!model || !out || count != 5) return 0;
    out[0]=model->mixed_projection;
    out[1]=model->incremental_mode;
    out[2]=model->feature_cache_mode;
    out[3]=model->incremental_measure;
    out[4]=model->feature_cache_measure;
    return 1;
}
int cards_native_model_set_search_scope(PooledModel* model, int depth, int width, int memo, int verify) noexcept {
    if (!model || cards_native_model_schema(model) != 5 || depth < -1 || depth > 64
            || (width && (width < 2 || width > 64))
            || memo < 0 || memo > 2 || (verify != 0 && verify != 1) || (verify && !memo)
            || (model->expansion_leaf_mode && (depth != -1 || width || memo == 2))
            || model->external_forward || model->sparse_forward || model->replay_visitor) return 0;
    model->policy_depth=depth;
    model->internal_policy_width=width;
    model->value_memo_mode=memo;
    model->value_memo_verify=verify != 0;
    for (auto& counter:model->value_memo_stats) counter.store(0,std::memory_order_relaxed);
    return 1;
}
int cards_native_model_value_memo_stats(const PooledModel* model, std::uint64_t* out, std::size_t count) noexcept {
    if (!model || !out || count != model->value_memo_stats.size()) return 0;
    for (std::size_t i=0;i<count;++i) out[i]=model->value_memo_stats[i].load(std::memory_order_relaxed);
    return 1;
}
int cards_native_model_set_expansion_leaf(PooledModel* model, int mode) noexcept {
    if (!model || cards_native_model_schema(model) != 5 || mode < 0 || mode > 4
            || ((model->information_cache || model->information_frontier_steps) && mode < 3)
            || (mode && (model->policy_depth != -1 || model->internal_policy_width
                || model->value_memo_mode == 2 || model->external_forward || model->sparse_forward
                || model->replay_visitor || model->incremental_measure || model->feature_cache_measure))) return 0;
    model->expansion_leaf_mode=mode;
    for (auto& counter:model->expansion_leaf_stats) counter.store(0,std::memory_order_relaxed);
    for (auto& counter:model->information_expansion_stats) counter.store(0,std::memory_order_relaxed);
    return 1;
}
int cards_native_model_expansion_leaf_stats(const PooledModel* model, std::uint64_t* out, std::size_t count) noexcept {
    if (!model || !out || count != model->expansion_leaf_stats.size()) return 0;
    for (std::size_t i=0;i<count;++i) out[i]=model->expansion_leaf_stats[i].load(std::memory_order_relaxed);
    return 1;
}
int cards_native_model_information_expansion_stats(const PooledModel* model, std::uint64_t* out, std::size_t count) noexcept {
    if (!model || !out || count != model->information_expansion_stats.size()) return 0;
    for (std::size_t i=0;i<count;++i) out[i]=model->information_expansion_stats[i].load(std::memory_order_relaxed);
    return 1;
}
int cards_native_model_set_information_frontier(PooledModel* model, int max_steps) noexcept {
    if (!model || cards_native_model_schema(model)!=5 || max_steps<0 || max_steps>1024
            || (max_steps && (model->expansion_leaf_mode<3 || model->external_forward || model->sparse_forward
                || model->replay_visitor || model->incremental_measure || model->feature_cache_measure))) return 0;
    model->information_frontier_steps=max_steps;
    for (auto& counter:model->information_frontier_stats) counter.store(0,std::memory_order_relaxed);
    return 1;
}
int cards_native_model_information_frontier_limit(const PooledModel* model) noexcept {
    return model ? model->information_frontier_steps : -1;
}
int cards_native_model_information_frontier_stats(const PooledModel* model, std::uint64_t* out, std::size_t count) noexcept {
    if (!model || !out || count!=model->information_frontier_stats.size()) return 0;
    for (std::size_t i=0;i<count;++i) out[i]=model->information_frontier_stats[i].load(std::memory_order_relaxed);
    return 1;
}
int cards_native_model_set_information_cache(PooledModel* model, int enabled, int verify) noexcept {
    if (!model || cards_native_model_schema(model)!=5 || (enabled!=0 && enabled!=1)
            || (verify!=0 && verify!=1) || (verify && !enabled)
            || (enabled && (model->expansion_leaf_mode<3 || model->external_forward || model->sparse_forward
                || model->replay_visitor || model->incremental_measure || model->feature_cache_measure))) return 0;
    model->information_cache=enabled!=0;
    model->information_cache_verify=verify!=0;
    for (auto& counter:model->information_cache_stats) counter.store(0,std::memory_order_relaxed);
    for (auto& counter:model->information_cache_mismatches) counter.store(0,std::memory_order_relaxed);
    return 1;
}
int cards_native_model_information_cache_stats(const PooledModel* model, std::uint64_t* out, std::size_t count) noexcept {
    if (!model || !out || count!=model->information_cache_stats.size()) return 0;
    for (std::size_t i=0;i<count;++i) out[i]=model->information_cache_stats[i].load(std::memory_order_relaxed);
    return 1;
}
int cards_native_model_information_cache_mismatches(const PooledModel* model, std::uint64_t* out, std::size_t count) noexcept {
    if (!model || !out || count!=model->information_cache_mismatches.size()) return 0;
    for (std::size_t i=0;i<count;++i) out[i]=model->information_cache_mismatches[i].load(std::memory_order_relaxed);
    return 1;
}
int cards_native_model_set_search_accounting(PooledModel* model, int enabled) noexcept {
    if (!model || cards_native_model_schema(model) != 5 || (enabled != 0 && enabled != 1)) return 0;
    model->account_search_work = enabled != 0;
    for (auto& counter:model->search_work_totals) counter.store(0,std::memory_order_relaxed);
    return 1;
}
int cards_native_model_search_work_totals(const PooledModel* model, std::uint64_t* out, std::size_t count) noexcept {
    if (!model || !out || count != model->search_work_totals.size()) return 0;
    for (std::size_t i=0;i<count;++i) out[i]=model->search_work_totals[i].load(std::memory_order_relaxed);
    return 1;
}
int cards_native_model_set_forward_replay(PooledModel* model, ForwardReplayVisitor visitor,
        void* context, std::size_t repeats, std::size_t stride) noexcept {
    if (!model) return 0;
    if (visitor) {
        if (model->external_forward || model->sparse_forward || model->incremental_mode || model->feature_cache_mode || !repeats || repeats > 31 || !stride || stride > 32) return 0;
        const auto original = model->mixed_projection;
        if (!cards_native_model_set_mixed_projection(model, 1)) return 0;
        model->mixed_projection = original;
    }
    model->replay_visitor = visitor;
    model->replay_context = context;
    model->replay_repeats = repeats;
    model->replay_stride = stride ? stride : 1;
    model->replay_seen = 0;
    return 1;
}
int cards_native_model_set_sparse_forward(PooledModel* model, SparseForwardVisitor visitor,
        void* context, std::size_t min_actions, std::size_t max_actions) noexcept {
    if (!model || (visitor && (cards_native_model_schema(model) != 5 || model->weights.hidden != 32
            || model->external_forward || model->replay_visitor || model->incremental_mode || model->feature_cache_mode || min_actions > max_actions
            || !max_actions || max_actions > 256))) return 0;
    model->sparse_forward = visitor;
    model->sparse_context = context;
    model->sparse_min_actions = min_actions;
    model->sparse_max_actions = max_actions;
    return 1;
}

int cards_native_model_set_external_forward(PooledModel* model, ExternalForward callback,
                                            void* context) noexcept {
    if (!model || (callback && (cards_native_model_schema(model) != 5 || model->sparse_forward || model->replay_visitor || model->incremental_mode || model->feature_cache_mode))) return 0;
    model->external_context = context;
    model->external_forward = callback;
    return 1;
}

int cards_native_model_external_reference(const PooledModel* model, const PolicyValueBatch* batch,
                                          double* logits, double* values, double* embeddings) noexcept {
    if (!model || !batch || !values || !embeddings || batch->states.count != 1
        || (batch->actions.count && !logits) || cards_native_model_schema(model) != 5
        || batch->semantics.count || batch->bundles != model->semantic_embeddings.size() / model->weights.hidden)
        return 0;
    try {
        cards::detail::PredictionWorkspace workspace;
        if (!cards::detail::predict_embedded(model->weights, *batch, model->semantic_embeddings,
                logits, values, workspace, {}, 0, {}, false, nullptr, 0, {}, {},
                model->relation_pooling, model->mean_entity_groups, model->stack_context)) return 0;
        std::copy(workspace.states.begin(), workspace.states.end(), embeddings);
        return 1;
    } catch (...) { return 0; }
}

int cards_visit_entity_features(const PooledModel* model, const PriorityPosition* position,
    const SearchKnowledge* knowledge, const PriorityAction* actions, std::size_t count,
    EntityFeatureVisitor visit, void* context) noexcept {
    return cards_visit_entity_features_with_history(model, position, knowledge, nullptr, actions, count, visit, context);
}

int cards_visit_entity_features_with_history(const PooledModel* model, const PriorityPosition* position,
    const SearchKnowledge* knowledge, const PublicHistorySummary* history, const PriorityAction* actions,
    std::size_t count, EntityFeatureVisitor visit, void* context) noexcept {
    if (!cards_catalog_legacy_projection_available() || !model || model->schema < 2 || !position || (!actions && count) || !visit) return 0;
    try {
        using namespace cards::detail;
        EntityWorkspace workspace;
        EntityEncoder encoder(*model, *position, position->actor(), knowledge ? *knowledge : SearchKnowledge{}, workspace);
        // The public visitor borrows dense row matrices. Inference-only sparse
        // settings must not change its ABI or expose null numeric buffers.
        encoder.entities.sparse_first = false;
        // Retain explicit sparse/mask audits. Dense materialization of sparse
        // rows needs the same nonzero tracking as the usual dense path.
        if (encoder.entities.track_sparse && !encoder.entities.track_nonzero)
            encoder.entities.enable_nonzero_tracking();
        encoder.relations.sparse_first = false;
        if (!encoder.board(history)) return 0;
        for (std::size_t i = 0; i < count; ++i) {
            if (!position->legal(actions[i]) || !encoder.action(actions[i])) return 0;
        }
        encoder.relation_requirements.append_dense(encoder.relations);
        const auto batch = encoder.dense_batch();
        visit(context, &batch, model->semantic_embeddings.data(), model->weights.hidden);
        return 1;
    } catch (...) {
        return 0;
    }
}

int cards_entity_semantic_bundle(std::size_t bundle, double* output, std::size_t rows, std::size_t* count) noexcept {
    using namespace cards::detail;
    if (!cards_catalog_legacy_projection_available() || !count || bundle >= legacy_bundle_count + std::size(ability_semantic_bundles)) return 0;
    const bool ability = bundle >= legacy_bundle_count;
    const auto range = ability ? ability_semantic_bundles[bundle - legacy_bundle_count] : semantic_bundles[bundle];
    const auto* members = ability ? ability_semantic_members : semantic_members;
    const auto* descriptions = ability ? ability_semantic_rows : semantic_rows;
    const auto* entries = ability ? ability_semantic_entries : semantic_entries;
    *count = range.end - range.begin;
    if (!output) return 1;
    if (rows < *count) return 0;
    for (int i = range.begin; i < range.end; ++i) {
        auto* row = output + (i - range.begin) * entity_semantic_width;
        std::fill_n(row, entity_semantic_width, 0.0);
        const auto features = descriptions[members[i]];
        for (int j = features.begin; j < features.end; ++j) {
            const auto feature = entries[j];
            row[feature.index] = feature.value;
        }
    }
    return 1;
}

std::size_t cards_entity_identity_count() noexcept { return cards::detail::identity_count; }
int cards_entity_identity_supported() noexcept { return cards_catalog_legacy_projection_available() && cards::detail::identity_supported ? 1 : 0; }

#ifdef _WIN32
#define P65E_EXPORT __declspec(dllexport)
#else
#define P65E_EXPORT __attribute__((visibility("default")))
#endif
extern "C" P65E_EXPORT void cards_p65e_candidate(const void* model) {
    cards::detail::arena_sparse::candidate = model;
    cards::detail::arena_sparse::candidate_calls = 0;
    cards::detail::arena_sparse::control_calls = 0;
}
extern "C" P65E_EXPORT unsigned long long cards_p65e_calls(int candidate) {
    return candidate ? cards::detail::arena_sparse::candidate_calls : cards::detail::arena_sparse::control_calls;
}
