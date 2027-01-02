#include "engine/priority_state.hpp"
#include <algorithm>
#include <cstdlib>
#include <iostream>
#include <memory>
#include <vector>

namespace {
void require(bool ok, const char* text) {
    if (!ok) { std::cerr << "R1: " << text << '\n'; std::exit(EXIT_FAILURE); }
}
using Handle = std::unique_ptr<PriorityPosition, decltype(&cards_priority_destroy)>;
auto image(PriorityPosition* p) {
    auto output = std::make_unique<PositionImage>();
    cards_priority_image(p, output.get());
    return output;
}
auto load(const PositionImage& x) {
    Handle h(cards_priority_create(&x), cards_priority_destroy);
    require(bool(h), "valid snapshot"); return h;
}
void verify(PriorityPosition* p) {
    auto copy = load(*image(p));
    require(cards_priority_hash(p) == cards_priority_recompute_hash(p)
             && cards_priority_hash(copy.get()) == cards_priority_hash(p), "snapshot/hash roundtrip");
}
void act(PriorityPosition* p, ActionKind kind, int card=no_target, int target=no_target) {
    std::vector<PriorityAction> actions(cards_priority_actions(p, nullptr, 0));
    cards_priority_actions(p, actions.data(), actions.size());
    const auto it = std::find_if(actions.begin(), actions.end(), [&](const auto& a) {
        return a.kind == static_cast<int>(kind) && (card == no_target || a.card == card) && (target == no_target || a.target == target);
    });
    require(it != actions.end() && cards_priority_apply(p, *it), "public legal action");
}
void resolve(PriorityPosition* p) { act(p,ActionKind::pass); act(p,ActionKind::pass); }

auto board(CardKind spell) {
    auto x = std::make_unique<PositionImage>();
    x->turn = 2; x->main_phase = 1; x->phase = static_cast<int>(Phase::precombat_main);
    x->life[0] = x->life[1] = 20;
    auto card = [&](int slot, CardKind kind, int owner, Zone zone, int next=no_target) {
        x->cards[slot] = {static_cast<int>(kind), owner, static_cast<int>(zone), 0, 1, 0, no_target, next};
        if (zone == Zone::battlefield) x->cards[slot].controlled_since=1;
    };
    x->card_count=11;
    card(0, spell, 0, Zone::hand);
    card(1, CardKind::misthollow_griffin, 0, Zone::battlefield);
    card(2, CardKind::leonin_warleader, 0, Zone::battlefield);
    x->cards[2].temporary_power=-3; // 1-power Cat enters the OR filter via subtype.
    card(3, CardKind::boros_recruit, 0, Zone::battlefield);
    card(4, CardKind::moltensteel_dragon, 1, Zone::battlefield);
    card(5, CardKind::mountain, 0, Zone::battlefield);
    card(6, CardKind::mountain, 0, Zone::library, 7);
    card(7, CardKind::mountain, 0, Zone::library);
    card(8, CardKind::mountain, 1, Zone::library, 9);
    card(9, CardKind::mountain, 1, Zone::library, 10);
    card(10, CardKind::mountain, 1, Zone::library);
    x->library_top[0]=6; x->library_top[1]=8;
    return x;
}

void sequence() {
    auto x=board(CardKind::r1_probe_sequence);
    // Previous events can exceed the old packed two-cast limit.
    x->history.spells_cast[0]=5;
    x->history.cards_drawn[0]=2;
    auto p=load(*x);
    const auto mark=cards_priority_mark(p.get()), hash=cards_priority_hash(p.get());
    act(p.get(),ActionKind::cast,0);
    require(image(p.get())->history.spells_cast[0]==6, "exact cast occurrence above two");
    require(image(p.get())->life[0]==20, "effects do not run at cast");
    resolve(p.get());
    auto y=image(p.get());
    require(y->life[0]==26 && y->life[1]==17, "count, subtype OR, sum, local capture, live conditional, post-draw amount");
    require(y->history.life_gained[0]==6 && y->history.life_lost[1]==3
            && y->history.cards_drawn[0]==3, "journaled counts and life amounts");
    require(y->cards[6].zone==static_cast<int>(Zone::hand)
            && y->cards[8].zone==static_cast<int>(Zone::graveyard)
            && y->cards[9].zone==static_cast<int>(Zone::graveyard)
            && y->library_top[1]==10, "normal draw and mill primitives");
    require(y->stack_size==0 && y->cards[0].zone==static_cast<int>(Zone::graveyard), "normal spell settlement");
    verify(p.get());
    require(cards_priority_undo(p.get(), mark) && cards_priority_hash(p.get())==hash, "program undo");
    verify(p.get());
}

void entry(bool remove_source) {
    auto p=load(*board(CardKind::r1_probe_entry));
    const auto mark=cards_priority_mark(p.get()), hash=cards_priority_hash(p.get());
    act(p.get(),ActionKind::cast,0); resolve(p.get());
    require(image(p.get())->stack_size==1 && image(p.get())->life[0]==20, "entry uses actual trigger stack");
    if (remove_source) require(cards_priority_move_card(p.get(),0,Zone::graveyard), "source leaves");
    resolve(p.get());
    require(image(p.get())->life[0]==(remove_source?23:24), "query binding and source incarnation");
    verify(p.get());
    require(cards_priority_undo(p.get(),mark) && cards_priority_hash(p.get())==hash, "trigger undo");
}

void replacement_replay(bool accept) {
    auto p=load(*board(CardKind::r1_probe_sequence));
    PlayerEventReplacement skip{};
    skip.transform=PlayerEventTransform::skip_draw;
    skip.player=0; skip.uses=1; skip.budget=-1; skip.optional=1;
    require(cards_priority_install_player_replacement(p.get(), &skip), "optional draw replacement installed");
    const auto mark=cards_priority_mark(p.get()), hash=cards_priority_hash(p.get());
    act(p.get(),ActionKind::cast,0); resolve(p.get());
    auto waiting=image(p.get());
    require(waiting->decision==static_cast<int>(Decision::replacement_acceptance)
            || waiting->replacement.decision==static_cast<int>(Decision::replacement_acceptance),
            "ordinary draw replacement choice opened");
    require(waiting->life[0]==20 && waiting->life[1]==20 && waiting->library_top[1]==8,
            "suspended resolution restored its prefix");
    verify(p.get());
    act(p.get(),accept?ActionKind::accept_replacement:ActionKind::decline_replacement);
    auto after=image(p.get());
    require(after->life[0]==(accept?23:24) && after->life[1]==17
            && after->history.cards_drawn[0]==(accept?0:1) && after->library_top[1]==10,
            "replayed prefix exactly once, post-draw live read");
    verify(p.get());
    require(cards_priority_undo(p.get(),mark) && cards_priority_hash(p.get())==hash, "replacement replay undo");
}

void targeted(bool invalidate) {
    auto p=load(*board(CardKind::r1_probe_targeted));
    const auto mark=cards_priority_mark(p.get()), hash=cards_priority_hash(p.get());
    std::vector<PriorityAction> menu(cards_priority_actions(p.get(),nullptr,0));
    cards_priority_actions(p.get(),menu.data(),menu.size());
    require(std::none_of(menu.begin(),menu.end(),[](auto a){return a.kind==static_cast<int>(ActionKind::cast)&&a.card==0&&a.target==5;}), "land is not a creature target");
    act(p.get(),ActionKind::cast,0,1);
    if (invalidate) {
        require(cards_priority_move_card(p.get(),1,Zone::exile),"target leaves");
        require(cards_priority_move_card(p.get(),1,Zone::battlefield),"target returns with new incarnation");
    }
    resolve(p.get());
    auto y=image(p.get());
    if (invalidate) {
        require(y->life[0]==20 && y->cards[1].zone==static_cast<int>(Zone::battlefield) && !y->cards[1].tapped,
                "illegal incarnation causes entire required-target spell to fail");
    } else {
        require(y->life[0]==27 && y->cards[1].zone==static_cast<int>(Zone::exile),
                "live power before/after counter; stale reference cannot follow move to exile");
    }
    verify(p.get()); require(cards_priority_undo(p.get(),mark)&&cards_priority_hash(p.get())==hash,"target undo");
}
void object_replacement(bool accept) {
    auto p=load(*board(CardKind::r1_probe_targeted));
    ZoneReplacement redirect{};
    redirect.requested=Zone::exile; redirect.destination=Zone::hand;
    redirect.controller=0; redirect.uses=1; redirect.optional=1;
    require(cards_priority_install_zone_replacement(p.get(), &redirect), "optional zone replacement installed");
    const auto mark=cards_priority_mark(p.get()), hash=cards_priority_hash(p.get());
    act(p.get(),ActionKind::cast,0,1); resolve(p.get());
    auto waiting=image(p.get());
    require(waiting->decision==static_cast<int>(Decision::replacement_acceptance) || waiting->replacement.decision==static_cast<int>(Decision::replacement_acceptance), "zone replacement suspended semantic program");
    require(waiting->life[0]==20 && waiting->cards[1].plus_counters==0 && !waiting->cards[1].tapped,"zone replay restored prefix");
    verify(p.get());
    act(p.get(),accept?ActionKind::accept_replacement:ActionKind::decline_replacement);
    auto y=image(p.get());
    require(y->life[0]==27 && y->cards[1].zone==static_cast<int>(accept?Zone::hand:Zone::exile), "zone replay uses captured reference and applies prefix once");
    verify(p.get()); require(cards_priority_undo(p.get(),mark)&&cards_priority_hash(p.get())==hash,"zone replacement undo");
}
void batch() {
    auto p=load(*board(CardKind::r1_probe_batch));
    const auto mark=cards_priority_mark(p.get()), hash=cards_priority_hash(p.get());
    act(p.get(),ActionKind::cast,0); resolve(p.get());
    auto y=image(p.get());
    require(y->card_count==13 && y->cards[4].zone==static_cast<int>(Zone::graveyard) && y->life[0]==21,
            "token creation, batch destruction and death history");
    for (int i : {1,2,3,11,12}) {
        require(y->cards[i].plus_counters==4 && y->cards[i].temporary_toughness==2 && y->cards[i].tapped,
                "snapshot group membership, counters, modifier, tap");
    }
    require((y->cards[3].temporary_keywords & cards::flying) != 0, "keyword grant and live keyword filter");
    require(!y->cards[5].tapped && y->cards[5].plus_counters==0,"filter excludes land");
    verify(p.get()); require(cards_priority_undo(p.get(),mark)&&cards_priority_hash(p.get())==hash,"batch/token undo");
}
void player_target() {
    auto p=load(*board(CardKind::r1_probe_player));
    act(p.get(),ActionKind::cast,0,first_player_target+1); resolve(p.get());
    auto y=image(p.get()); require(y->life[0]==21 && y->life[1]==17,"explicit player target"); verify(p.get());
}
void target_source_departure(bool activation) {
    auto x=board(activation?CardKind::r1_probe_targeted_activation:CardKind::r1_probe_targeted_trigger);
    if (activation) { x->cards[0].zone=static_cast<int>(Zone::battlefield); x->cards[0].controlled_since=1; x->cards[1].tapped=1; }
    auto p=load(*x);
    const auto mark=cards_priority_mark(p.get()), hash=cards_priority_hash(p.get());
    if (activation) act(p.get(),ActionKind::activate,0,1);
    else { act(p.get(),ActionKind::cast,0); resolve(p.get()); act(p.get(),ActionKind::target_trigger,no_target,1); }
    require(cards_priority_move_card(p.get(),0,Zone::graveyard),"source leaves before resolution");
    resolve(p.get());
    auto y=image(p.get()); require(y->life[0]==22 && y->cards[1].tapped==!activation,"targeted trigger/activation use captured source incarnation");
    verify(p.get()); require(cards_priority_undo(p.get(),mark)&&cards_priority_hash(p.get())==hash,"targeted ability undo");
}
void choices(bool replace) {
    auto p=load(*board(CardKind::r1_probe_choices));
    if (replace) {
        PlayerEventReplacement skip{};
        skip.transform=PlayerEventTransform::skip_draw;
        skip.player=0; skip.uses=1; skip.budget=-1; skip.optional=1;
        require(cards_priority_install_player_replacement(p.get(), &skip), "choice replacement installed");
    }
    const auto mark=cards_priority_mark(p.get()), hash=cards_priority_hash(p.get());
    act(p.get(),ActionKind::cast,0); resolve(p.get());
    auto y=image(p.get());
    require(y->semantic.definition==static_cast<int>(CardKind::r1_probe_choices) && y->semantic.locals[0]==20
            && y->decision==static_cast<int>(Decision::scry) && y->life[0]==22
            && y->cards[0].zone==static_cast<int>(Zone::stack), "prefix committed and scalar retained at scry");
    verify(p.get());
    auto reloaded=load(*y);
    if (!replace) {
        act(reloaded.get(),ActionKind::scry_keep,6);
        require(image(reloaded.get())->decision==static_cast<int>(Decision::choose_move), "reloaded frame executes next instruction");
        verify(reloaded.get());
    }
    auto damaged=*y; damaged.semantic.pc=0;
    Handle bad(cards_priority_create(&damaged),cards_priority_destroy);
    require(!bad,"reject invalid continuation PC");
    const auto wait_mark=cards_priority_mark(p.get()), wait_hash=cards_priority_hash(p.get());
    act(p.get(),ActionKind::scry_keep,6);
    if (replace) {
        y=image(p.get());
        require(y->replacement.decision && y->life[0]==22 && y->semantic.locals[0]==20,"replacement rolls back to choice boundary only");
        verify(p.get());
        act(p.get(),ActionKind::decline_replacement);
    }
    y=image(p.get());
    require(y->decision==static_cast<int>(Decision::choose_move) && y->cards[6].zone==static_cast<int>(Zone::hand)
            && y->life[0]==22 && y->semantic.locals[0]==20, "resume into native discard");
    verify(p.get());
    act(p.get(),ActionKind::discard,6);
    y=image(p.get());
    require(y->decision==static_cast<int>(Decision::surveil) && y->cards[6].zone==static_cast<int>(Zone::graveyard)
            && y->life[0]==22 && y->semantic.locals[0]==20, "resume into second library choice");
    verify(p.get());
    act(p.get(),ActionKind::surveil_graveyard,7);
    y=image(p.get());
    require(!y->semantic.definition && y->life[0]==23 && y->cards[0].zone==static_cast<int>(Zone::graveyard)
            && y->cards[7].zone==static_cast<int>(Zone::graveyard),"program completed exactly once");
    verify(p.get());
    require(cards_priority_undo(p.get(),wait_mark)&&cards_priority_hash(p.get())==wait_hash,"undo to intermediate choice");
    verify(p.get());
    require(cards_priority_undo(p.get(),mark)&&cards_priority_hash(p.get())==hash,"undo entire resumable program");
}
void ability_choice(bool activation) {
    auto x=board(activation?CardKind::r1_probe_choice_activation:CardKind::r1_probe_choice_trigger);
    if (activation) { x->cards[0].zone=static_cast<int>(Zone::battlefield); x->cards[0].controlled_since=1; }
    auto p=load(*x);
    if (activation) act(p.get(),ActionKind::activate,0);
    else { act(p.get(),ActionKind::cast,0); resolve(p.get()); }
    require(cards_priority_move_card(p.get(),0,Zone::graveyard),"ability source leaves");
    resolve(p.get());
    auto y=image(p.get());
    require(y->semantic.actor==0 && y->semantic.chooser==(activation?1:0)
            && y->decision==static_cast<int>(activation?Decision::surveil:Decision::scry),"ability owner and chooser captured");
    verify(p.get());
    if (activation) {
        SampledSearchConfig config{}; config.seed=1234; config.worlds=2; config.iterations=4; config.depth=2;
        InformationSearchResult result{};
        require(cards_priority_information_search(p.get(),&config,&result),"information-set search at opponent surveil");
    }
    act(p.get(),activation?ActionKind::surveil_keep:ActionKind::scry_keep,activation?8:6);
    require(image(p.get())->life[0]==(activation?23:25) && !image(p.get())->semantic.definition,"departed source ability resumed");
    verify(p.get());
}
void library_search() {
    auto x=board(CardKind::r1_probe_search);
    x->cards[7].kind=static_cast<int>(CardKind::island);
    x->cards[9].kind=static_cast<int>(CardKind::forest);
    x->cards[10].kind=static_cast<int>(CardKind::swamp);
    auto p=load(*x);
    const auto mark=cards_priority_mark(p.get()), hash=cards_priority_hash(p.get());
    act(p.get(),ActionKind::cast,0); resolve(p.get());
    require(image(p.get())->decision==static_cast<int>(Decision::library_search),"full library selection");
    verify(p.get());
    act(p.get(),ActionKind::search_select,6);
    auto y=image(p.get());
    require(y->semantic.chooser==0 && y->decision_remaining==1 && y->cards[6].discard_selected && y->life[0]==22,"draft retained");
    verify(p.get());
    act(p.get(),ActionKind::search_select,7);
    y=image(p.get());
    require(y->decision==static_cast<int>(Decision::library_search) && y->semantic.chooser==1
            && y->cards[6].zone==static_cast<int>(Zone::hand) && y->cards[7].zone==static_cast<int>(Zone::hand)
            && y->life[0]==22,"full selection followed by opponent private prefix");
    verify(p.get());
    SampledSearchConfig config{}; config.seed=1234; config.worlds=2; config.iterations=4; config.depth=2;
    InformationSearchResult result{};
    require(cards_priority_information_search(p.get(),&config,&result),"information-set search on suspended private selection");
    require(cards_priority_hash(p.get())==cards_priority_recompute_hash(p.get()),"search leaves position intact");
    act(p.get(),ActionKind::search_select,9);
    y=image(p.get());
    require(y->cards[8].zone==static_cast<int>(Zone::graveyard) && y->cards[9].zone==static_cast<int>(Zone::hand)
            && y->library_top[1]==10 && y->life[0]==25 && !y->semantic.definition,"prefix remainder and final settlement");
    verify(p.get());
    require(cards_priority_undo(p.get(),mark)&&cards_priority_hash(p.get())==hash,"library choice program undo");
}
void pending_trigger_and_empty_choice() {
    auto x=board(CardKind::r1_probe_choices);
    x->cards[3].kind=static_cast<int>(CardKind::hallowed_priest);
    auto p=load(*x);
    act(p.get(),ActionKind::cast,0); resolve(p.get());
    auto y=image(p.get());
    require(y->pending_size==1 && y->stack_size==0 && y->semantic.definition,"prefix trigger deferred across choice");
    verify(p.get());
    act(p.get(),ActionKind::scry_keep,6);
    act(p.get(),ActionKind::discard,6);
    act(p.get(),ActionKind::surveil_keep,7);
    y=image(p.get());
    require(!y->semantic.definition && y->pending_size==2 && y->decision==static_cast<int>(Decision::trigger_order),
        "triggers only offered once body settles");
    verify(p.get());

    auto empty=board(CardKind::r1_probe_choices);
    empty->library_top[0]=no_target;
    empty->cards[6].zone=empty->cards[7].zone=static_cast<int>(Zone::graveyard);
    empty->cards[6].next_in_library=no_target;
    auto q=load(*empty);
    act(q.get(),ActionKind::cast,0); resolve(q.get());
    y=image(q.get());
    require(!y->semantic.definition && y->life[0]==23 && y->lost_players==1,"empty choices skipped, failed draw settles after body");
    verify(q.get());
}

void damage_recipient(bool player, bool prevented) {
    auto x=board(CardKind::r1_probe_damage);
    auto p=load(*x);
    if (prevented) {
        PlayerEventReplacement rule{};
        rule.transform=PlayerEventTransform::prevent_damage;
        rule.player=1; rule.amount=2; rule.uses=1; rule.budget=-1; rule.optional=1;
        if (!player) { rule.creature=5; rule.creature_revision=x->cards[4].revision; }
        require(cards_priority_install_player_replacement(p.get(),&rule),"install damage prevention");
    }
    const auto mark=cards_priority_mark(p.get()), hash=cards_priority_hash(p.get());
    act(p.get(),ActionKind::cast,0,player?first_player_target+1:4);
    resolve(p.get());
    if (prevented) {
        require(image(p.get())->replacement.decision,"damage replacement choice");
        verify(p.get());
        act(p.get(),ActionKind::accept_replacement);
    }
    auto y=image(p.get());
    require(player ? y->life[1]==(prevented?19:17) : y->cards[4].damage==(prevented?1:3),"union recipient and prevention");
    verify(p.get());
    require(cards_priority_undo(p.get(),mark)&&cards_priority_hash(p.get())==hash,"damage undo");
}
void damage_batch() {
    auto x=board(CardKind::r1_probe_damage_batch);
    x->cards[1].owner=1;
    auto p=load(*x);
    PlayerEventReplacement rule{};
    rule.transform=PlayerEventTransform::prevent_damage;
    rule.player=1; rule.amount=4; rule.uses=-1; rule.budget=4; rule.damage_targets=DamageTargets::creatures;
    require(cards_priority_install_player_replacement(p.get(),&rule),"install shared damage prevention");
    const auto mark=cards_priority_mark(p.get()), hash=cards_priority_hash(p.get());
    act(p.get(),ActionKind::cast,0);resolve(p.get());
    require(image(p.get())->replacement.decision==static_cast<int>(Decision::damage_order),"shared group damage ordering");
    verify(p.get());
    act(p.get(),ActionKind::order_damage_packet,1);
    auto y=image(p.get());
    require(y->cards[1].zone==static_cast<int>(Zone::battlefield)&&y->cards[1].damage==0
        &&y->cards[4].zone==static_cast<int>(Zone::graveyard),"shared budget consumed once");
    verify(p.get());require(cards_priority_undo(p.get(),mark)&&cards_priority_hash(p.get())==hash,"batch damage undo");
}
void counter_spell() {
    auto x=board(CardKind::r1_probe_counter);
    x->cards[1].kind=static_cast<int>(CardKind::r1_probe_sequence);
    x->cards[1].zone=static_cast<int>(Zone::hand);x->cards[1].controlled_since=0;
    auto p=load(*x);
    const auto mark=cards_priority_mark(p.get()), hash=cards_priority_hash(p.get());
    act(p.get(),ActionKind::cast,1);act(p.get(),ActionKind::cast,0,1);resolve(p.get());
    auto y=image(p.get());
    require(y->stack_size==0&&y->cards[1].zone==static_cast<int>(Zone::graveyard)&&y->life[0]==20,"counter removes stack spell without resolving");
    verify(p.get());require(cards_priority_undo(p.get(),mark)&&cards_priority_hash(p.get())==hash,"counter undo");
}
void event_object(bool stale) {
    auto x=board(CardKind::r1_probe_targeted);
    x->cards[0].kind=static_cast<int>(CardKind::r1_probe_event_object);x->cards[0].zone=static_cast<int>(Zone::battlefield);x->cards[0].controlled_since=1;
    x->cards[1].zone=static_cast<int>(Zone::hand);x->cards[1].controlled_since=0;
    auto p=load(*x);
    require(cards_priority_move_card(p.get(),1,Zone::battlefield),"event creature enters");
    require(image(p.get())->stack_size==1,"event captured");
    if (stale) {
        require(cards_priority_move_card(p.get(),1,Zone::exile),"event subject leaves");
        // Do not reenter: a second real entry would create an additional trigger.
    }
    resolve(p.get());
    auto y=image(p.get());
    require(stale ? y->cards[1].zone==static_cast<int>(Zone::exile)&&!y->cards[1].temporary_power
        : y->cards[1].temporary_power==2&&(y->cards[1].temporary_keywords&cards::haste),"event subject revision and modifier");
    verify(p.get());
}
void lki(bool activation) {
    auto x=board(activation?CardKind::r1_probe_damage_activation:CardKind::r1_probe_lki);
    if (activation) { x->cards[0].zone=static_cast<int>(Zone::battlefield);x->cards[0].controlled_since=1; }
    auto p=load(*x);
    if (activation) act(p.get(),ActionKind::activate,0,4);
    else { act(p.get(),ActionKind::cast,0);resolve(p.get()); }
    auto waiting=image(p.get());
    require(waiting->stack_size==1&&waiting->stack[0].source_facts.controller==1,"source captured on stack");
    // Import a changed live characteristic, then remove the source; the latest
    // facts (not event-time facts) must be used. Change control before departure.
    waiting->cards[0].plus_counters=2;
    p=load(*waiting);
    const auto mark=cards_priority_mark(p.get()), hash=cards_priority_hash(p.get());
    require(cards_priority_change_control(p.get(),0,1),"source changes controller");
    require(cards_priority_move_card(p.get(),0,Zone::graveyard),"semantic source leaves");
    waiting=image(p.get());
    require(waiting->stack[0].source_facts.power==(activation?4:3)&&waiting->stack[0].source_facts.controller==2,"departure-time LKI");
    verify(p.get());
    resolve(p.get());
    auto y=image(p.get());
    require(activation ? y->cards[4].zone==static_cast<int>(Zone::graveyard)&&y->life[1]==24 : y->life[1]==20,
        "stale source uses captured amount and lifelink controller");
    verify(p.get());
    require(cards_priority_undo(p.get(),mark)&&cards_priority_hash(p.get())==hash,"LKI undo");
}
void event_player() {
    auto x=board(CardKind::r1_probe_event_player);
    x->cards[0].zone=static_cast<int>(Zone::battlefield);x->cards[0].controlled_since=1;
    for(int i=1;i<=3;++i) {
        x->cards[i].zone=static_cast<int>(Zone::graveyard);x->cards[i].controlled_since=0;x->cards[i].temporary_power=0;
    }
    auto p=load(*x);
    resolve(p.get());resolve(p.get());
    act(p.get(),ActionKind::attack,0);
    require(image(p.get())->stack_size==1,"attack event subject");
    resolve(p.get());
    auto y=image(p.get());
    require(y->life[0]==21&&y->life[1]==19,"event player damage and lifelink");
    verify(p.get());
}
void fight() {
    auto p=load(*board(CardKind::r1_probe_fight));
    act(p.get(),ActionKind::cast,0);resolve(p.get());
    act(p.get(),ActionKind::target_trigger,0,4);
    resolve(p.get());
    auto y=image(p.get());
    require(y->cards[0].zone==static_cast<int>(Zone::graveyard)&&y->cards[4].zone==static_cast<int>(Zone::graveyard),"simultaneous fight");
    verify(p.get());
}

void binary_choice(bool accept, bool stale) {
    auto p=load(*board(CardKind::r1_probe_binary));
    const auto mark=cards_priority_mark(p.get()),hash=cards_priority_hash(p.get());
    act(p.get(),ActionKind::cast,0);resolve(p.get());
    if (stale) require(cards_priority_move_card(p.get(),0,Zone::graveyard),"source leaves before decision");
    resolve(p.get());
    auto y=image(p.get());
    require(y->life[0]==22,"binary prefix once");
    if (!stale) {
        require(y->semantic.definition && y->decision==static_cast<int>(Decision::optional_effect),"binary menu");
        verify(p.get());
        auto bad=image(p.get()); bad->semantic.subject=first_player_target+1;
        Handle invalid(cards_priority_create(bad.get()),cards_priority_destroy);
        require(!invalid,"reject spurious event in choice snapshot");
        SampledSearchConfig config{};config.seed=382;config.worlds=2;config.iterations=4;config.depth=2;
        InformationSearchResult result{};
        const auto choice_hash=cards_priority_hash(p.get());
        require(cards_priority_information_search(p.get(),&config,&result)&&cards_priority_hash(p.get())==choice_hash,"information search retains choice snapshot");
        act(p.get(),accept?ActionKind::accept_effect:ActionKind::decline_effect);
    }
    y=image(p.get());
    require(!y->semantic.definition&&y->life[0]==22,"binary completion");
    require(accept&&!stale ? y->cards[0].plus_counters==2 : y->card_count==12,"binary outcome");
    verify(p.get());
    require(cards_priority_undo(p.get(),mark)&&cards_priority_hash(p.get())==hash,"binary undo");
}
void attack_program(bool sacrifice) {
    auto x=board(sacrifice?CardKind::r1_probe_sacrifice:CardKind::r1_probe_delayed);
    x->cards[0].zone=static_cast<int>(Zone::battlefield);x->cards[0].controlled_since=1;
    for(int i=1;i<=3;++i) {
        x->cards[i].zone=static_cast<int>(Zone::graveyard);x->cards[i].controlled_since=0;x->cards[i].temporary_power=0;
    }
    auto p=load(*x);
    const auto mark=cards_priority_mark(p.get()),hash=cards_priority_hash(p.get());
    resolve(p.get());resolve(p.get());act(p.get(),ActionKind::attack,0);resolve(p.get());
    auto y=image(p.get());
    if(sacrifice) {
        require(y->semantic.definition&&y->semantic.chooser==1&&y->semantic.subject==first_player_target+1,"sacrifice choice retains event");
        verify(p.get());
        act(p.get(),ActionKind::sacrifice,4);
        y=image(p.get());
        require(y->semantic.definition&&y->semantic.chooser==0&&y->semantic.subject==first_player_target+1,"second choice retains event");
        verify(p.get());
        act(p.get(),ActionKind::sacrifice,0);
        y=image(p.get());
        require(!y->semantic.definition&&y->cards[4].zone==static_cast<int>(Zone::graveyard)&&y->life[1]==18,"sacrifice and LKI suffix");
    } else {
        require(y->card_count==13&&y->cards[11].tapped&&y->cards[12].tapped&&(y->cards[11].combat_flags&CombatFlag::attacking)&&(y->cards[12].combat_flags&CombatFlag::attacking),"attacking tokens");
        require(y->delayed_batches[0].state==1&&y->delayed_batches[0].action==DelayedAction::sacrifice,"delayed batch scheduled");
        verify(p.get());
        require(cards_priority_move_card(p.get(),0,Zone::graveyard),"creator leaves before delay");
        require(cards_priority_move_card(p.get(),4,Zone::graveyard),"remove blocker");
        for(int i=0;i<40&&image(p.get())->phase!=static_cast<int>(Phase::end_step);++i) {
            require(image(p.get())->decision==static_cast<int>(Decision::priority),"unexpected decision advancing to end step");
            act(p.get(),ActionKind::pass);
        }
        y=image(p.get());
        require(y->phase==static_cast<int>(Phase::end_step)&&y->delayed_batches[0].state==2&&y->stack_size==1,"ordinary delayed trigger");
        verify(p.get());
        resolve(p.get());
        y=image(p.get());
        require(!y->delayed_batches[0].state&&y->cards[11].zone==static_cast<int>(Zone::absent)&&y->cards[12].zone==static_cast<int>(Zone::absent),"scheduled batch resolves after source departure");
    }
    verify(p.get());
    require(cards_priority_undo(p.get(),mark)&&cards_priority_hash(p.get())==hash,"attack program undo");
}
void move_programs() {
    auto x=board(CardKind::r1_probe_return);
    x->cards[0].zone=static_cast<int>(Zone::battlefield);x->cards[0].controlled_since=1;
    auto p=load(*x);
    require(cards_priority_move_card(p.get(),0,Zone::graveyard),"source death");
    resolve(p.get());
    require(image(p.get())->cards[0].zone==static_cast<int>(Zone::hand),"exact successor returns");
    verify(p.get());
    p=load(*x);
    require(cards_priority_move_card(p.get(),0,Zone::graveyard),"second source death");
    require(cards_priority_move_card(p.get(),0,Zone::exile),"successor leaves graveyard");
    require(cards_priority_move_card(p.get(),0,Zone::graveyard),"same slot returns with new revision");
    resolve(p.get());
    require(image(p.get())->cards[0].zone==static_cast<int>(Zone::graveyard),"stale successor does not follow");
    verify(p.get());
    x=board(CardKind::r1_probe_reanimate);
    x->cards[5].zone=static_cast<int>(Zone::graveyard);x->cards[5].controlled_since=0;
    p=load(*x);
    act(p.get(),ActionKind::cast,0);resolve(p.get());
    auto y=image(p.get());
    require(y->cards[5].zone==static_cast<int>(Zone::battlefield)&&y->cards[5].tapped,"land returns tapped");
    require(y->cards[4].tapped&&y->cards[4].skip_untap,"skip next untap");
    verify(p.get());
}
// Exercise only choices admitted by the real public menu.
void cast_exact(PriorityPosition* p, int target, int second, int key=0) {
    std::vector<PriorityAction> actions(cards_priority_actions(p,nullptr,0));
    cards_priority_actions(p,actions.data(),actions.size());
    const auto it=std::find_if(actions.begin(),actions.end(),[&](const auto& a) {
        return a.kind==static_cast<int>(ActionKind::cast)&&a.card==0&&a.target==target
            &&a.second_target==second&&a.ability==key;
    });
    require(it!=actions.end()&&cards_priority_apply(p,*it),"exact public cast");
}
TriggerFacts permanent(PriorityPosition* p,int slot) {
    TriggerFacts out{};
    require(cards_priority_permanent_facts(p,slot,&out),"permanent facts");
    return out;
}
void optional_target(int scenario) {
    auto p=load(*board(CardKind::r1_probe_optional));
    const auto mark=cards_priority_mark(p.get()),hash=cards_priority_hash(p.get());
    cast_exact(p.get(),scenario?4:no_target,no_target);
    if(scenario==2) require(cards_priority_move_card(p.get(),4,Zone::graveyard),"optional target leaves");
    resolve(p.get());
    auto y=image(p.get());
    require(y->life[0]==(scenario==2?20:22),"optional no target resolves; all invalid fizzles");
    if(scenario==1) require(y->cards[4].tapped,"optional target tapped");
    verify(p.get());
    require(cards_priority_undo(p.get(),mark)&&cards_priority_hash(p.get())==hash,"optional undo");
}
void paired_targets(int scenario) {
    auto p=load(*board(CardKind::r1_probe_pair));
    const auto mark=cards_priority_mark(p.get()),hash=cards_priority_hash(p.get());
    const auto power=permanent(p.get(),1).power;
    cast_exact(p.get(),1,4);
    if(scenario==1||scenario==3) require(cards_priority_move_card(p.get(),1,Zone::graveyard),"first target leaves");
    if(scenario==2||scenario==3) require(cards_priority_move_card(p.get(),4,Zone::graveyard),"second target leaves");
    resolve(p.get());
    auto y=image(p.get());
    require(y->life[0]==(scenario==3?20:21),"partial pair resolves, all invalid fizzles");
    if(scenario==0) require(permanent(p.get(),4).damage==power,"damage attributed to first creature");
    if(scenario==1) require(permanent(p.get(),4).damage==0,"missing damage source not replaced with spell");
    verify(p.get());
    require(cards_priority_undo(p.get(),mark)&&cards_priority_hash(p.get())==hash,"pair undo");
}
void target_range(int scenario) {
    auto p=load(*board(CardKind::r1_probe_range));
    const auto mark=cards_priority_mark(p.get()),hash=cards_priority_hash(p.get());
    const auto power1=permanent(p.get(),1).power,power2=permanent(p.get(),2).power,power3=permanent(p.get(),3).power;
    cast_exact(p.get(),no_target,no_target,cards::cast_key(scenario?4:1,0));
    if(scenario) {
        act(p.get(),ActionKind::bind_spell_target,no_target,1);
        act(p.get(),ActionKind::bind_spell_target,no_target,2);
        act(p.get(),ActionKind::bind_spell_target,no_target,3);
        if(scenario>=2) require(cards_priority_move_card(p.get(),2,Zone::graveyard),"one selected target leaves");
        if(scenario==3) {
            require(cards_priority_move_card(p.get(),1,Zone::graveyard),"second selected target leaves");
            require(cards_priority_move_card(p.get(),3,Zone::graveyard),"third selected target leaves");
        }
    }
    resolve(p.get());
    auto y=image(p.get());
    require(y->life[0]==(scenario==3?20:22),"range prefix once, zero choice vs invalid");
    if(scenario!=3) {
        require(permanent(p.get(),1).power==power1+(scenario?2:0),"first range target");
        require(permanent(p.get(),3).power==power3+(scenario?2:0),"third range target");
        if(scenario<2) require(permanent(p.get(),2).power==power2+(scenario?2:0),"second range target");
    }
    verify(p.get());
    require(cards_priority_undo(p.get(),mark)&&cards_priority_hash(p.get())==hash,"range undo");
}
void layer_programs() {
    auto p=load(*board(CardKind::r1_probe_layers));
    const auto mark=cards_priority_mark(p.get()),hash=cards_priority_hash(p.get());
    cast_exact(p.get(),1,no_target);resolve(p.get());
    auto f=permanent(p.get(),1);
    require(f.power==7&&f.toughness==7&&(f.keywords&cards::lifelink)&&!(f.keywords&cards::flying),"ordered characteristic layers");
    verify(p.get());
    require(cards_priority_undo(p.get(),mark)&&cards_priority_hash(p.get())==hash,"layer undo");
    p=load(*board(CardKind::r1_probe_dynamic));
    cast_exact(p.get(),no_target,no_target);resolve(p.get());
    require(cards_priority_permanent_types(p.get(),5)==(land_type|artifact_type),"dynamic type layer current object");
    require(cards_priority_move_card(p.get(),6,Zone::battlefield),"new permanent enters");
    require(cards_priority_permanent_types(p.get(),6)==(land_type|artifact_type),"dynamic layer applies to new object");
    verify(p.get());
}
void payment_value(bool accept) {
    auto x=board(CardKind::r1_probe_payment);
    x->mana[static_cast<int>(Color::red)][0]=3;
    auto p=load(*x);
    const auto mark=cards_priority_mark(p.get()),hash=cards_priority_hash(p.get());
    const auto key=cards::payment_key(0,2);
    cast_exact(p.get(),first_player_target+1,no_target,key);
    resolve(p.get());
    auto y=image(p.get());
    require(y->life[0]==22&&y->semantic.definition&&y->semantic.payment==key,"actual X in suspended program");
    verify(p.get());
    auto invalid=image(p.get());invalid->semantic.payment=cards::payment_key(31,2);
    Handle bad(cards_priority_create(invalid.get()),cards_priority_destroy);
    require(!bad,"reject invalid payment form in snapshot");
    act(p.get(),accept?ActionKind::accept_effect:ActionKind::decline_effect);
    y=image(p.get());
    require(y->life[0]==22&&y->life[1]==(accept?18:20)&&!y->semantic.definition,"X survives choice");
    verify(p.get());
    require(cards_priority_undo(p.get(),mark)&&cards_priority_hash(p.get())==hash,"payment undo");
}
void bonus_and_lands() {
    for(int form=0;form<2;++form) {
        auto x=board(CardKind::r1_probe_bonus);
        x->mana[static_cast<int>(Color::red)][0]=1;
        auto p=load(*x);
        cast_exact(p.get(),first_player_target+1,no_target,cards::payment_key(form,0));
        resolve(p.get());
        require(image(p.get())->life[1]==(form?16:19),"payment form bonus exactly once");
        verify(p.get());
    }
    auto x=board(CardKind::r1_probe_lands);
    x->mana[static_cast<int>(Color::red)][0]=1;
    auto p=load(*x);
    cast_exact(p.get(),no_target,no_target);
    resolve(p.get());
    require(image(p.get())->life[0]==21,"legacy land count reuses native source color query");
    verify(p.get());
}
void distinct_values() {
    auto p=load(*board(CardKind::r1_probe_distinct));
    cast_exact(p.get(),no_target,no_target);resolve(p.get());
    require(image(p.get())->life[0]==23,"distinct mana values, not number of creatures");
    verify(p.get());
}
void invalid_history() {
    auto x=board(CardKind::r1_probe_sequence);
    x->history.cards_drawn[0]=-1;
    Handle bad(cards_priority_create(x.get()), cards_priority_destroy);
    require(!bad,"reject negative history");
}
}
int main() {
    require(cards_priority_abi_version()==40, "continuation state ABI version");
    for(int i=0;i<3;++i) optional_target(i);
    for(int i=0;i<4;++i) {paired_targets(i);target_range(i);}
    layer_programs();payment_value(true);payment_value(false);distinct_values();bonus_and_lands();
    damage_recipient(true,false); damage_recipient(false,false); damage_recipient(true,true); damage_recipient(false,true);
    damage_batch(); counter_spell(); event_object(false); event_object(true); lki(false); lki(true); event_player(); fight();
    binary_choice(true,false);binary_choice(false,false);binary_choice(false,true);attack_program(true);attack_program(false);move_programs();
    choices(false); choices(true); ability_choice(false); ability_choice(true); library_search(); pending_trigger_and_empty_choice();
    sequence(); entry(false); entry(true); replacement_replay(false); replacement_replay(true); invalid_history();
    targeted(false); targeted(true); object_replacement(false); object_replacement(true); batch(); player_target(); target_source_departure(false); target_source_departure(true);
    std::cout << "R1: compiled spell and trigger, OR filters/subtypes, aggregate folds, lexical captures, live branches, exact history, draw/mill, source removal, replacement replay, snapshot, undo, typed targets, token batches, group mutation, resumable scry/surveil/discard library selection, damage, fight, counter, event subjects, departure-time LKI, binary choices, sacrifice continuations, delayed tokens, exact successors, optional/pair/range target resolution, native layers, paid X and distinct aggregation passed\n";
}
