#define main c45_regression_main
#include "native_event_probe.cpp"
#undef main

namespace {
void surveil_one() {
    auto p=load(*fixture(CardKind::c48_probe_surveil_one));
    require(cards_priority_move_card(p.get(),0,Zone::battlefield),"enter surveil source");
    resolve(p.get());
    require(read(p.get())->decision==static_cast<int>(Decision::surveil),"surveil decision");
    verify(p.get());
    auto mark=cards_priority_mark(p.get());auto hash=cards_priority_hash(p.get());
    act(p.get(),ActionKind::surveil_graveyard,2);
    require(read(p.get())->cards[2].zone==zone(Zone::graveyard)&&read(p.get())->library_top[0]==3,"surveil rejects to graveyard");
    verify(p.get());
    require(cards_priority_undo(p.get(),mark)&&cards_priority_hash(p.get())==hash,"surveil decision undo");
    act(p.get(),ActionKind::surveil_keep,2);
    require(read(p.get())->library_top[0]==2,"surveil keep preserves top");
    verify(p.get());
}
void surveil_two() {
    auto p=load(*fixture(CardKind::c48_probe_surveil_two));
    auto mark=cards_priority_mark(p.get());auto hash=cards_priority_hash(p.get());
    act(p.get(),ActionKind::cast,0);resolve(p.get());
    require(read(p.get())->decision_remaining==2,"surveil two looked cards");
    verify(p.get());
    act(p.get(),ActionKind::surveil_order,2,1); // keep first, reject second
    auto a=read(p.get());
    require(a->cards[2].zone==zone(Zone::hand)&&a->cards[3].zone==zone(Zone::graveyard)&&a->library_top[0]==4,"surveil partition and draw continuation");
    verify(p.get());
    require(cards_priority_undo(p.get(),mark)&&cards_priority_hash(p.get())==hash,"partition and continuation undo");
    act(p.get(),ActionKind::cast,0);resolve(p.get());
    act(p.get(),ActionKind::surveil_order,2,0); // reject both
    a=read(p.get());
    require(a->cards[2].zone==zone(Zone::graveyard)&&a->cards[3].zone==zone(Zone::graveyard)&&a->cards[4].zone==zone(Zone::hand),"batch graveyard move before drawing");
    verify(p.get());
}
void discard_choice() {
    auto img=fixture(CardKind::c48_probe_loot);
    auto p=load(*img);
    auto mark=cards_priority_mark(p.get());auto hash=cards_priority_hash(p.get());
    act(p.get(),ActionKind::cast,0);resolve(p.get());
    require(read(p.get())->decision==static_cast<int>(Decision::choose_move)&&read(p.get())->resolving_target==first_player_target+1,"controller discards");
    verify(p.get());
    act(p.get(),ActionKind::discard,2);
    require(read(p.get())->cards[2].zone==zone(Zone::graveyard)&&read(p.get())->cards[0].zone==zone(Zone::graveyard),"controller discard resumes spell");
    verify(p.get());
    require(cards_priority_undo(p.get(),mark)&&cards_priority_hash(p.get())==hash,"loot undo");
    auto opp=fixture(CardKind::c48_probe_discard);
    opp->cards[6].zone=zone(Zone::hand);opp->cards[6].next_in_library=no_target;
    opp->cards[7].zone=zone(Zone::hand);opp->cards[7].next_in_library=no_target;opp->library_top[1]=8;
    auto q=load(*opp);act(q.get(),ActionKind::cast,0);resolve(q.get());
    require(read(q.get())->resolving_target==first_player_target+2&&read(q.get())->decision_remaining==2,"opponent discards twice");
    verify(q.get());
    act(q.get(),ActionKind::discard,6);
    verify(q.get());
    act(q.get(),ActionKind::discard,7);
    require(read(q.get())->cards[6].zone==zone(Zone::graveyard)&&read(q.get())->cards[7].zone==zone(Zone::graveyard),"two choices complete");
    verify(q.get());
}
void shuffle() {
    auto p=load(*fixture(CardKind::c48_probe_shuffle));
    auto mark=cards_priority_mark(p.get());auto hash=cards_priority_hash(p.get());
    const auto cursor=read(p.get())->random_cursor;
    act(p.get(),ActionKind::cast,0);resolve(p.get());
    require(read(p.get())->random_cursor!=cursor,"shuffle uses journaled randomness");
    for(int i=2;i<6;++i)require(read(p.get())->cards[i].zone==zone(Zone::library),"shuffle preserves membership");
    verify(p.get());
    require(cards_priority_undo(p.get(),mark)&&cards_priority_hash(p.get())==hash,"shuffle undo");
}
}
int main() {
    surveil_one();surveil_two();discard_choice();shuffle();
    std::cout<<"C48 surveil partition, simultaneous library moves, discard player decisions, continuations, shuffle and undo passed\n";
}
