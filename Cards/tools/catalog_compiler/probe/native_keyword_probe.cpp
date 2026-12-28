#include "rules/card_rules.hpp"
#include <algorithm>
#include <cstdlib>
#include <iostream>
#include <memory>
#include <vector>

namespace {
using Handle = std::unique_ptr<PriorityPosition, decltype(&cards_priority_destroy)>;
void require(bool ok, const char* message) {
    if (!ok) {
        std::cerr << "C40 keyword probe: " << message << '\n';
        std::exit(EXIT_FAILURE);
    }
}
int kind(CardKind k) { return static_cast<int>(k); }
auto menu(PriorityPosition* p) {
    std::vector<PriorityAction> rows(cards_priority_actions(p, nullptr, 0));
    cards_priority_actions(p, rows.data(), rows.size());
    return rows;
}
void act(PriorityPosition* p, ActionKind k, int card = no_target, int target = no_target) {
    auto moves = menu(p);
    auto selected = std::find_if(moves.begin(), moves.end(), [&](const auto& action) {
        return action.kind == static_cast<int>(k) && (card == no_target || action.card == card)
            && (target == no_target || action.target == target);
    });
    require(selected != moves.end() && cards_priority_apply(p, *selected), "legal action applies");
    require(cards_priority_hash(p) == cards_priority_recompute_hash(p), "journal hash");
}
void resolve(PriorityPosition* p) { act(p, ActionKind::pass); act(p, ActionKind::pass); }
auto read(PriorityPosition* p) {
    auto image = std::make_unique<PositionImage>();
    cards_priority_image(p, image.get());
    return image;
}
Handle load(const PositionImage& image) {
    Handle p(cards_priority_create(&image), cards_priority_destroy);
    require(bool(p), "snapshot imports");
    return p;
}
void verify_snapshot(PriorityPosition* p) {
    auto image = read(p);
    auto copy = load(*image);
    require(cards_priority_hash(copy.get()) == cards_priority_hash(p), "snapshot roundtrip hash");
}
auto fixture(int source, int flash) {
    auto image = std::make_unique<PositionImage>();
    image->life[0] = image->life[1] = 20;
    image->turn = 2;
    image->phase = static_cast<int>(Phase::precombat_main);
    image->main_phase = 1;
    image->menu_flags = MenuFlag::offer_mana;
    image->card_count = 11;
    for (int c = 0; c < color_count; ++c) image->mana[c][0] = image->mana[c][1] = 12;
    auto card = [&](int slot, int id, int owner, Zone zone, int next = no_target) {
        image->cards[slot] = {id,owner,static_cast<int>(zone),0,1,0,no_target,next};
        if (zone == Zone::battlefield) image->cards[slot].controlled_since = 1;
    };
    card(0,source,0,Zone::battlefield);
    card(1,kind(CardKind::sworn_guardian),0,Zone::battlefield);
    card(2,kind(CardKind::shock),0,Zone::hand);
    card(3,kind(CardKind::shock),1,Zone::hand);
    card(4,kind(CardKind::sworn_guardian),0,Zone::hand);
    card(5,kind(CardKind::mountain),0,Zone::hand);
    card(6,kind(CardKind::counterspell),1,Zone::hand);
    card(7,flash,0,Zone::hand);
    card(8,kind(CardKind::ornithopter),0,Zone::hand);
    card(9,kind(CardKind::island),0,Zone::library);
    card(10,kind(CardKind::island),1,Zone::library);
    image->library_top[0] = 9;
    image->library_top[1] = 10;
    return image;
}
void layer(PositionImage& image, int slot, CharacteristicLayer type, int grant = 0, int remove = 0) {
    auto& row = image.layer_changes[image.layer_change_count++];
    row.target = slot + 1;
    row.revision = image.cards[slot].revision;
    row.until_cleanup = 1;
    row.change.layer = type;
    row.change.grant = grant;
    row.change.remove = remove;
}
void order(PriorityPosition* p) {
    while (read(p)->decision == static_cast<int>(Decision::trigger_order))
        act(p, ActionKind::order_trigger);
}
void cast_shock(PriorityPosition* p) {
    act(p,ActionKind::cast,2,first_player_target+1);
    order(p);
}
void test_basic(int source, int flash) {
    auto image = fixture(source,flash);
    auto p = load(*image);
    auto mark = cards_priority_mark(p.get());
    auto hash = cards_priority_hash(p.get());
    cast_shock(p.get());
    auto after = read(p.get());
    require(after->stack_size == 2 && after->stack[1].ability == cards::first_keyword_ability
        && after->stack[1].kind == static_cast<int>(StackKind::triggered), "cast creates ordinary Prowess stack trigger");
    require(after->cards[0].temporary_power == 0,"not resolved at cast time");
    verify_snapshot(p.get());
    resolve(p.get());
    after = read(p.get());
    require(after->stack_size == 1 && after->cards[0].temporary_power == 1
        && after->cards[0].temporary_toughness == 1,"+1/+1 on resolution");
    resolve(p.get());
    verify_snapshot(p.get());
    require(cards_priority_undo(p.get(),mark) && cards_priority_hash(p.get()) == hash,"undo cast and both resolutions");
}
void test_non_events(int source, int flash) {
    auto image = fixture(source,flash);
    for (int slot : {4,8}) {
        auto p = load(*image);
        act(p.get(), ActionKind::cast,slot);
        require(read(p.get())->stack_size == 1,"creature spell, including artifact creature, is not a Prowess event");
    }
    {
        auto p = load(*image);
        act(p.get(),ActionKind::play_land,5);
        require(read(p.get())->stack_size == 0,"land is not a spell");
    }
    image->priority = 1;
    auto p = load(*image);
    act(p.get(),ActionKind::cast,3,first_player_target);
    require(read(p.get())->stack_size == 1,"opponent cast does not trigger Prowess");
}
void test_layer_instances(int source, int flash) {
    auto image = fixture(source,flash);
    layer(*image,0,CharacteristicLayer::keyword,cards::prowess);
    layer(*image,1,CharacteristicLayer::keyword,cards::prowess);
    layer(*image,1,CharacteristicLayer::keyword,cards::prowess);
    auto p = load(*image);
    auto mark = cards_priority_mark(p.get()); auto hash = cards_priority_hash(p.get());
    cast_shock(p.get());
    require(read(p.get())->stack_size == 5,"two independent instances on each creature");
    verify_snapshot(p.get());
    for (int n=0;n<4;++n) resolve(p.get());
    auto after = read(p.get());
    require(after->cards[0].temporary_power == 2 && after->cards[0].temporary_toughness == 2
        && after->cards[1].temporary_power == 2 && after->cards[1].temporary_toughness == 2,"all instances resolve separately");
    resolve(p.get());
    after = read(p.get());
    after->phase = static_cast<int>(Phase::end_step);
    after->main_phase = 0;
    after->priority = after->active;
    auto cleanup = load(*after);
    resolve(cleanup.get());
    auto cleaned = read(cleanup.get());
    require(!cleaned->layer_change_count && !cleaned->cards[0].temporary_power && !cleaned->cards[1].temporary_toughness,
        "cleanup expires bonuses and granted instances");
    require(cards_priority_undo(p.get(),mark) && cards_priority_hash(p.get()) == hash,"undo repeated triggers");
    auto removed = fixture(source,flash);
    layer(*removed,0,CharacteristicLayer::keyword,0,cards::prowess);
    auto q = load(*removed);
    cast_shock(q.get());
    require(read(q.get())->stack_size == 1,"keyword removal stops future triggers");
    auto suppressed=fixture(source,flash);
    layer(*suppressed,0,CharacteristicLayer::suppress_abilities);
    auto r=load(*suppressed);
    cast_shock(r.get());
    require(read(r.get())->stack_size == 1,"suppression stops future triggers");
    layer(*suppressed,0,CharacteristicLayer::keyword,cards::prowess);
    r=load(*suppressed);
    cast_shock(r.get());
    require(read(r.get())->stack_size == 2,"grant after suppression gives a fresh instance");
}
void test_independence(int source, int flash) {
    auto image = fixture(source,flash);
    auto p = load(*image);
    cast_shock(p.get());
    auto pending = read(p.get());
    layer(*pending,0,CharacteristicLayer::keyword,0,cards::prowess);
    auto removed = load(*pending);
    resolve(removed.get());
    require(read(removed.get())->cards[0].temporary_power == 1,"removing ability does not erase existing trigger");
    auto countered = load(*image);
    cast_shock(countered.get());
    act(countered.get(),ActionKind::pass);
    act(countered.get(),ActionKind::cast,6,2);
    resolve(countered.get());
    require(read(countered.get())->stack_size == 1,"countering original spell leaves trigger");
    resolve(countered.get());
    require(read(countered.get())->cards[0].temporary_power == 1,"Prowess survives countered spell");
    require(cards_priority_move_card(p.get(),0,Zone::hand),"source leaves while trigger waits");
    require(cards_priority_move_card(p.get(),0,Zone::battlefield),"source returns in new incarnation");
    verify_snapshot(p.get());
    resolve(p.get());
    require(read(p.get())->cards[0].temporary_power == 0,"trigger does not modify new incarnation");
}
void test_flash(int source,int flash) {
    auto image = fixture(source,flash);
    image->active = 1; image->priority = 0;
    auto p = load(*image);
    auto moves = menu(p.get());
    auto castable = [&](int card) { return std::any_of(moves.begin(),moves.end(),[&](const auto& a) {
        return a.card == card && a.kind == static_cast<int>(ActionKind::cast);
    }); };
    require(castable(7) && !castable(4),"flash allows off-turn cast, ordinary creature does not");
    act(p.get(),ActionKind::cast,7);
    require(read(p.get())->stack_size == 1,"flash creature itself does not trigger Prowess");
}
}

int main() {
    int source=0, flash=0;
    for (int id=1; cards::valid_definition(id); ++id) {
        const auto& d=cards::definition(id);
        if (d.effect!=cards::Effect::creature || d.token) continue;
        if ((d.keywords&cards::prowess) && d.triggers.empty() && d.continuous.empty()) source=id;
        if (d.instant && d.triggers.empty()) flash=id;
    }
    require(source && flash,"staged set must contain the Prowess and Flash witnesses");
    test_basic(source,flash);
    test_non_events(source,flash);
    test_layer_instances(source,flash);
    test_independence(source,flash);
    test_flash(source,flash);
    std::cout << "C40 Prowess, flash, duplicate grants, removal, suppression, snapshots, cleanup and undo passed\n";
}
