// Reuse public action, snapshot, and undo checks from the preceding probe.
#define main c45_regression_main
#include "native_event_probe.cpp"
#undef main

namespace {
void count_trigger() {
    auto img=fixture(CardKind::c46_probe_count,true,CardKind::c45_probe_cat);
    auto p=load(*img);
    auto mark=cards_priority_mark(p.get()); auto hash=cards_priority_hash(p.get());
    resolve(p.get());
    require(read(p.get())->stack_size==1,"matching other creature captures conditional trigger");
    resolve(p.get());
    require(read(p.get())->cards[0].plus_counters==1,"true predicate resolves");
    verify(p.get());
    require(cards_priority_undo(p.get(),mark) && cards_priority_hash(p.get())==hash,"predicate hash undo");
    resolve(p.get());
    require(read(p.get())->stack_size==1,"conditional trigger queued again");
    require(cards_priority_move_card(p.get(),1,Zone::graveyard),"move other creature while trigger waits");
    resolve(p.get());
    require(read(p.get())->cards[0].plus_counters==0,"intervening if rechecked");
    verify(p.get());
    auto no=fixture(CardKind::c46_probe_count,true,CardKind::sworn_guardian);
    auto q=load(*no);resolve(q.get());
    require(read(q.get())->stack_size==0,"source excluded; false condition does not queue");
}
void graveyard_count() {
    auto img=fixture(CardKind::c46_probe_graveyard);
    img->cards[2].zone=zone(Zone::graveyard);img->cards[2].next_in_library=no_target;
    img->cards[3].zone=zone(Zone::graveyard);img->cards[3].next_in_library=no_target;
    img->library_top[0]=4;
    auto p=load(*img);act(p.get(),ActionKind::cast,0);resolve(p.get());
    require(read(p.get())->cards[4].zone==zone(Zone::hand),"graveyard query sees matching own cards");
    verify(p.get());
    auto no=fixture(CardKind::c46_probe_graveyard);
    auto q=load(*no);act(q.get(),ActionKind::cast,0);resolve(q.get());
    require(read(q.get())->cards[2].zone==zone(Zone::library),"false command predicate skips draw");
    verify(q.get());
}
void turn_and_life_loss() {
    auto img=fixture(CardKind::c46_probe_turn_loss);
    img->cards[2]={kind(CardKind::c45_probe_direct_damage),0,zone(Zone::hand),0,1,0,no_target,no_target};
    img->library_top[0]=3;
    auto p=load(*img);act(p.get(),ActionKind::cast,2);resolve(p.get());
    require(read(p.get())->life[1]==17,"damage recorded as life loss");
    act(p.get(),ActionKind::cast,0);resolve(p.get());
    require(read(p.get())->life[0]==22,"compound turn and life-loss predicate");
    verify(p.get());
}
}
int main() {
    count_trigger();graveyard_count();turn_and_life_loss();
    std::cout<<"C46 count, source exclusion, intervening-if, conditional commands, life-loss history and undo passed\n";
}
