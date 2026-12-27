#include "../engine/priority_state.hpp"
#include <cstdlib>
#include <iostream>
#include <memory>
#include <vector>

struct GroupFilterRegressionAccess {
    static void resolve(PriorityPosition& position, int source, const cards::Command& command) {
        position.resolve_creature_group(source, no_target, command, 0);
    }
    static bool valid(const PriorityPosition& position, cards::TargetSpec spec, int card, int actor) {
        return position.valid_target(spec, card, actor);
    }
    static std::vector<int> targets(const PriorityPosition& position, cards::TargetSpec spec, int actor) {
        std::vector<int> result;
        position.for_each_target(spec, actor, [&](int card) { result.push_back(card); });
        return result;
    }
    static void spell(PriorityPosition& position, int source, int target, cards::Command command) {
        position.resolve_spell_command(source, target, command, 0);
    }
    static int keywords(const PriorityPosition& p, int card) { return p.keywords(card); }
    static bool tapped(const PriorityPosition& p, int card) { return p.has_bit(p.layout.tapped, card); }
    static Zone zone(const PriorityPosition& p, int card) { return p.zone_of(card); }
    static int counters(const PriorityPosition& p, int card) { return p.fields[p.layout.counters + card]; }
    static void cleanup(PriorityPosition& p) { p.finish_cleanup(); }
    static int power(const PriorityPosition& position, int card) { return position.power(card); }
    static int toughness(const PriorityPosition& position, int card) { return position.toughness(card); }
    static bool can_pay(const PriorityPosition& position, cards::ManaCost cost, int reserved = no_target) {
        return position.mana_available(0, cost, reserved);
    }
    static int lands(const PriorityPosition& position, Color color) { return position.land_count(0, color); }
};

namespace {
void require(bool ok, const char* message) {
    if (!ok) { std::cerr << message << '\n'; std::exit(EXIT_FAILURE); }
}
}

namespace {
void entry_land_regression() {
    using namespace cards;
    using namespace cards::detail;
    const auto kind = [](std::string_view name) {
        for (int id = 1; valid_definition(id); ++id) if (names[id - 1] == name) return id;
        return 0;
    };
    const int crossing = kind("Fixture C34 Crossing"), garden = kind("Fixture C34 Garden"),
              entrant = kind("Fixture C34 Entrant");
    if (!crossing && !garden && !entrant) {
        std::cout << "C34 entry fixtures not staged; skipping fixture-only runtime cases\n";
        return;
    }
    require(crossing && garden && entrant, "complete C34 fixtures");
    auto image = std::make_unique<PositionImage>();
    image->life[0] = image->life[1] = 20;
    image->main_phase = 1;
    image->phase = code(Phase::precombat_main);
    image->turn = 2;
    image->menu_flags = MenuFlag::offer_mana;
    image->library_top[0] = image->library_top[1] = no_target;
    image->card_count = 3;
    image->cards[0] = {crossing, 0, code(Zone::hand), 0, 0, 0, no_target, no_target};
    image->cards[1] = {garden, 0, code(Zone::hand), 0, 0, 0, no_target, no_target};
    image->cards[2] = {entrant, 0, code(Zone::graveyard), 0, 0, 0, no_target, no_target};
    auto p = std::make_unique<PriorityPosition>(*image);
    const auto mark = p->changes.size();
    const auto initial = p->key;
    const PriorityAction play{code(ActionKind::play_land), 0, no_target};
    require(p->legal(play), "land special action available");
    p->apply_legal(play);
    require(GroupFilterRegressionAccess::zone(*p, 0) == Zone::battlefield &&
            GroupFilterRegressionAccess::tapped(*p, 0), "land enters tapped");
    require(!p->legal({code(ActionKind::tap_mana), 0, no_target}) &&
            !p->legal({code(ActionKind::activate), 0, no_target, 0}), "tapped explicit land cannot produce mana");
    require(p->apply_zone_move(2, Zone::battlefield), "direct entry from graveyard");
    require(GroupFilterRegressionAccess::tapped(*p, 2), "nonland replacement applies on reentry");
    require(p->key == p->recompute(), "entry hash");
    p->undo(mark);
    require(p->key == initial, "entry undo restores state");
    // A competing ordinary entry transformation uses the same replacement choice.
    ZoneReplacement external{};
    external.requested = Zone::battlefield;
    external.destination = Zone::absent;
    external.controller = -1;
    external.uses = 1;
    external.priority = 4;
    external.source_zone = no_target;
    external.transform = ZoneMoveTransform::add_entry_counters;
    external.amount = 2;
    require(p->install_zone_replacement(external), "install external entry provider");
    require(p->apply_zone_move(2, Zone::battlefield), "suspend entry with two replacement providers");
    require(p->current_decision() == Decision::replacement, "replacement ordering choice");
    const PriorityAction choose{code(ActionKind::choose_replacement), 2, intrinsic_entry_replacement};
    require(p->legal(choose), "choose intrinsic replacement");
    auto pending = std::make_unique<PositionImage>();
    p->export_image(*pending);
    auto resumed = std::make_unique<PriorityPosition>(*pending);
    require(resumed->legal(choose), "intrinsic choice survives snapshot");
    resumed->apply_legal(choose);
    require(GroupFilterRegressionAccess::tapped(*resumed, 2) &&
            GroupFilterRegressionAccess::counters(*resumed, 2) == 2, "both replacement transforms applied");
    require(resumed->key == resumed->recompute(), "replacement replay hash");
    // Untapped land produces only its explicit mana, not the native default color.
    auto garden_pos = std::make_unique<PriorityPosition>(*image);
    const PriorityAction play_garden{code(ActionKind::play_land), 1, no_target};
    require(garden_pos->legal(play_garden), "second fixture land legal");
    garden_pos->apply_legal(play_garden);
    require(!GroupFilterRegressionAccess::tapped(*garden_pos, 1), "untapped land stays untapped");
    for (int i = 0; i < 2; ++i) {
        const PriorityAction pass{code(ActionKind::pass), no_target, no_target};
        require(garden_pos->legal(pass), "entry trigger response pass");
        garden_pos->apply_legal(pass);
    }
    auto after = std::make_unique<PositionImage>();
    garden_pos->export_image(*after);
    require(after->life[0] == 22, "entry life gain resolves through trigger stack");
    require(!garden_pos->legal({code(ActionKind::tap_mana), 1, no_target}), "no legacy mana on explicit land");
    const PriorityAction green{code(ActionKind::activate), 1, no_target, 0};
    require(garden_pos->legal(green), "explicit land mana ability");
    garden_pos->apply_legal(green);
    garden_pos->export_image(*after);
    require(after->mana[static_cast<int>(Color::green)][0] == 1
            && after->mana[static_cast<int>(Color::white)][0] == 0, "produce only chosen color");
    // A single untapped two-color land can pay either color, but not both.
    image->cards[0].zone = code(Zone::battlefield);
    image->cards[0].revision = 1;
    auto dual = std::make_unique<PriorityPosition>(*image);
    require(GroupFilterRegressionAccess::lands(*dual, Color::count) == 1
            && GroupFilterRegressionAccess::lands(*dual, Color::white) == 0, "untyped land counts as land, not basic land");
    require(GroupFilterRegressionAccess::can_pay(*dual, {Color::blue, 1, 0})
            && GroupFilterRegressionAccess::can_pay(*dual, {Color::red, 1, 0}), "either color payable");
    require(!GroupFilterRegressionAccess::can_pay(*dual, {Color::blue, 1, 1})
            && !GroupFilterRegressionAccess::can_pay(*dual, {Color::red, 1, 0}, 0), "one source cannot pay twice or pay its reserved tap");
    for (int ordinal = 0; ordinal < 2; ++ordinal) {
        const auto dual_mark = dual->changes.size();
        const PriorityAction use{code(ActionKind::activate), 0, no_target, ordinal};
        require(dual->legal(use), "explicit mana ordinal");
        dual->apply_legal(use);
        dual->export_image(*after);
        const auto chosen = ordinal ? Color::red : Color::blue;
        const auto other = ordinal ? Color::blue : Color::red;
        require(after->mana[static_cast<int>(chosen)][0] == 1
                && after->mana[static_cast<int>(other)][0] == 0 && after->cards[0].tapped,
                "only selected color produced");
        dual->undo(dual_mark);
    }
    std::cout << "C34 land special action, entry, trigger, replacement replay, mana and undo passed\n";
}
}

extern "C" CARDS_API int cards_group_filter_regression_test() {
    entry_land_regression();
    using namespace cards;
    // Use existing neutral creatures as test subjects without allocating catalog IDs.
    // The effect under test is an independent, directly authored instruction.
    int subject = 0, filler = 0, grant_source = 0;
    for (int id = 1; valid_definition(id); ++id) {
        const auto& d = definition(id);
        if (!filler && d.land()) filler = id;
        if (!grant_source && !d.token && d.can_grant_keywords()) grant_source = id;
        if (!subject && d.effect == Effect::creature && !d.token && d.keywords == flying
                && d.continuous.empty() && d.triggers.empty() && d.toughness > 0 && d.subtype != Subtype::none) subject = id;
    }
    require(subject && filler && grant_source, "group fixture inputs");
    auto image = std::make_unique<PositionImage>();
    image->life[0] = image->life[1] = 20;
    image->main_phase = 1;
    image->phase = static_cast<int>(Phase::precombat_main);
    image->turn = 2;
    image->library_top[0] = image->library_top[1] = no_target;
    image->card_count = 36;
    for (int i = 0; i < image->card_count; ++i)
        image->cards[i] = {filler, 0, static_cast<int>(Zone::battlefield), 0, 1, 0, no_target, no_target};
    const int base_power = definition(subject).power;
    const int base_toughness = definition(subject).toughness;
    const auto set_subject = [&](int slot, int owner, int power, int counters = 0) {
        image->cards[slot] = {subject, owner, static_cast<int>(Zone::battlefield), 0, 1, 0, no_target, no_target};
        image->cards[slot].plus_counters = counters;
        image->cards[slot].temporary_power = power - base_power - counters;
    };
    set_subject(0, 0, 2);
    set_subject(1, 0, 1);
    set_subject(2, 0, 4);
    set_subject(3, 0, 5);
    set_subject(4, 0, 3, 1);
    image->cards[4].tapped = 1;
    set_subject(5, 1, -1);
    set_subject(6, 1, 0);
    set_subject(33, 1, 3);
    set_subject(34, 1, 2);
    // A definition capable of granting keywords reserves the reversible modifier slab.
    image->cards[35] = {grant_source, 0, static_cast<int>(Zone::hand), 0, 0, 0, no_target, no_target};
    auto position = std::make_unique<PriorityPosition>(*image);
    require(GroupFilterRegressionAccess::power(*position, 0) == 2 && GroupFilterRegressionAccess::power(*position, 4) == 3, "live power");
    require(GroupFilterRegressionAccess::toughness(*position, 4) == base_toughness + 1, "live toughness");
    CreatureFilter filter{.required_keywords = flying, .minimum_power = 2, .maximum_power = 4,
                          .minimum_toughness = base_toughness, .maximum_toughness = base_toughness};
    const TargetSpec spec{Target::creature, Relation::opposing, -1, false, Zone::battlefield, &filter};
    const TargetSpec own{Target::creature, Relation::own, -1, false, Zone::battlefield, &filter};
    const auto targets = [&](TargetSpec target) {
        return GroupFilterRegressionAccess::targets(*position, target, 0);
    };
    const auto valid = [&](TargetSpec target, int card) {
        return GroupFilterRegressionAccess::valid(*position, target, card, 0);
    };
    require(targets(spec) == std::vector<int>({33, 34}), "filtered opposing target menu");
    require(targets(own) == std::vector<int>({0, 2}), "filtered own target menu");
    for (int i = 0; i < image->card_count; ++i)
        require(valid(spec, i) == (i == 33 || i == 34), "menu and legality agree");
    require(!valid(spec, first_player_target) && !valid(spec, no_target), "invalid target kinds rejected");
    CreatureFilter same_subtype{.subtype = definition(subject).subtype, .minimum_power = -1, .maximum_power = 0};
    const TargetSpec subt{Target::creature, Relation::opposing, -1, false, Zone::battlefield, &same_subtype};
    require(targets(subt) == std::vector<int>({5, 6}), "literal subtype with zero and negative power bounds");
    same_subtype.subtype = definition(subject).has_subtype(Subtype::elf) ? Subtype::dragon : Subtype::elf;
    require(!definition(subject).has_subtype(same_subtype.subtype), "fixture mismatch subtype");
    require(targets(subt).empty(), "nonmatching subtype excluded");
    CreatureFilter wrong_keyword{.required_keywords = reach};
    require(targets(TargetSpec{Target::creature, Relation::any, -1, false, Zone::battlefield, &wrong_keyword}).empty(),
            "target keyword exclusion");
    CreatureFilter forbidden{.excluded_keywords = flying};
    require(targets(TargetSpec{Target::creature, Relation::any, -1, false, Zone::battlefield, &forbidden}).empty(),
            "target excludes forbidden keyword");
    const auto initial = position->key;
    const auto mark = position->changes.size();
    Command command{.op = Op::modify_group, .amount = 2,
                    .group = {.player = PlayerSelector::both, .members = filter, .exclude_source = true}};
    GroupFilterRegressionAccess::resolve(*position, 34, command);
    require(GroupFilterRegressionAccess::power(*position, 0) == 4 && GroupFilterRegressionAccess::power(*position, 2) == 6 && GroupFilterRegressionAccess::power(*position, 33) == 5,
            "inclusive bounds select both controllers and blocks");
    require(GroupFilterRegressionAccess::power(*position, 1) == 1 && GroupFilterRegressionAccess::power(*position, 3) == 5 && GroupFilterRegressionAccess::power(*position, 4) == 3
            && GroupFilterRegressionAccess::power(*position, 34) == 2, "excluded members unchanged");
    // A selected target is checked against the live state again at resolution.
    require(!valid(spec, 33) && valid(spec, 34), "target revalidated after power changes");
    require(targets(spec) == std::vector<int>({34}), "updated filtered target menu");
    require(targets(own) == std::vector<int>({0}), "upper power bound enforced");
    require(position->key == position->recompute(), "group hash");
    position->undo(mark);
    require(position->key == initial && GroupFilterRegressionAccess::power(*position, 0) == 2 && GroupFilterRegressionAccess::power(*position, 33) == 3, "group undo");
    require(valid(spec, 33) && targets(spec) == std::vector<int>({33, 34}), "target eligibility restored by undo");
    command.group.members.required_keywords = reach;
    GroupFilterRegressionAccess::resolve(*position, 34, command);
    require(position->key == initial, "missing required keyword");
    command.group.members.required_keywords = 0;
    command.group.members.excluded_keywords = flying;
    GroupFilterRegressionAccess::resolve(*position, 34, command);
    require(position->key == initial, "excluded keyword");
    CreatureFilter zero{.minimum_power = -1, .maximum_power = 0};
    require(zero.matches_power(-1) && zero.matches_power(0) && !zero.matches_power(1), "zero and negative bounds");
    // Independent synthetic transient effect: one controller and frozen membership.
    Command grant{.op = Op::modify_group, .group = {.player = PlayerSelector::controller,
                  .members = {.minimum_power = 2, .maximum_power = 4}, .exclude_source = true},
                  .granted_keywords = haste | lifelink};
    GroupFilterRegressionAccess::resolve(*position, 0, grant);
    require((GroupFilterRegressionAccess::keywords(*position, 2) & (haste | lifelink)) == (haste | lifelink),
            "group grants both keywords");
    require(!(GroupFilterRegressionAccess::keywords(*position, 0) & haste)
            && !(GroupFilterRegressionAccess::keywords(*position, 33) & haste), "group excludes source and opponent");
    GroupFilterRegressionAccess::spell(*position, 35, 33, {.op = Op::modify_target, .granted_keywords = reach});
    require(GroupFilterRegressionAccess::keywords(*position, 33) & reach, "target keyword grant");
    require(position->key == position->recompute(), "keyword grant hash");
    GroupFilterRegressionAccess::cleanup(*position);
    require(!(GroupFilterRegressionAccess::keywords(*position, 2) & (haste | lifelink))
            && !(GroupFilterRegressionAccess::keywords(*position, 33) & reach)
            && (GroupFilterRegressionAccess::keywords(*position, 2) & flying), "cleanup retains printed abilities only");
    position->undo(mark);
    require(position->key == initial, "keyword and cleanup undo");

    // Target counters are permanent and must not untap or change the source.
    const int prior = GroupFilterRegressionAccess::counters(*position, 4);
    GroupFilterRegressionAccess::spell(*position, 35, 4, {Op::plus_counter_target, 2});
    require(GroupFilterRegressionAccess::counters(*position, 4) == prior + 2
            && GroupFilterRegressionAccess::counters(*position, 0) == 0
            && GroupFilterRegressionAccess::tapped(*position, 4), "target counters only, no untap");
    require(position->key == position->recompute(), "target counter hash");
    GroupFilterRegressionAccess::spell(*position, 35, 4, {.op = Op::move_target, .destination = Zone::hand});
    require(GroupFilterRegressionAccess::zone(*position, 4) == Zone::hand && GroupFilterRegressionAccess::counters(*position, 4) == 0,
            "return to hand clears battlefield counters");
    position->undo(mark);
    require(position->key == initial && GroupFilterRegressionAccess::zone(*position, 4) == Zone::battlefield, "counter and return undo");
    std::cout << "group/target filters, keyword cleanup, counters, return and undo passed\n";
    return EXIT_SUCCESS;
}
