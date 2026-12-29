#define main c45_regression_main
#include "native_event_probe.cpp"
#undef main

namespace {
bool can(PriorityPosition* p,ActionKind k,int card,int target) {
    auto menu=actions(p);
    return std::any_of(menu.begin(),menu.end(),[&](auto a){
        return a.kind==static_cast<int>(k)&&a.card==card&&a.target==target;
    });
}
void nonland_filter() {
    auto img=fixture(CardKind::c47_probe_nonland);
    img->cards[1].owner=1;
    img->cards[2].zone=zone(Zone::battlefield);img->cards[2].next_in_library=no_target;
    img->library_top[0]=3;
    auto p=load(*img);
    require(!can(p.get(),ActionKind::cast,0,2)&&can(p.get(),ActionKind::cast,0,1),"nonland target menu");
    auto mark=cards_priority_mark(p.get());auto hash=cards_priority_hash(p.get());
    act(p.get(),ActionKind::cast,0,1);resolve(p.get());
    require(read(p.get())->cards[1].zone==zone(Zone::hand)&&read(p.get())->cards[1].owner==1,"bounce to owner's hand");
    verify(p.get());require(cards_priority_undo(p.get(),mark)&&cards_priority_hash(p.get())==hash,"bounce undo");
}
void graveyard_filter() {
    auto img=fixture(CardKind::c47_probe_grave_return);
    img->cards[1].zone=zone(Zone::graveyard);
    img->cards[2].zone=zone(Zone::graveyard);img->cards[2].next_in_library=no_target;
    img->cards[6]={kind(CardKind::sworn_guardian),1,zone(Zone::graveyard),0,1,0,no_target,no_target};
    img->library_top[0]=3;img->library_top[1]=7;
    auto p=load(*img);
    require(can(p.get(),ActionKind::cast,0,1)&&!can(p.get(),ActionKind::cast,0,2)&&!can(p.get(),ActionKind::cast,0,6),"graveyard owner and kind menu");
    act(p.get(),ActionKind::cast,0,1);resolve(p.get());
    require(read(p.get())->cards[1].zone==zone(Zone::hand),"return selected graveyard card");
    verify(p.get());
}
void tap_and_untap() {
    auto img=fixture(CardKind::c47_probe_tap,false,CardKind::ornithopter);
    img->cards[2]={kind(CardKind::sworn_guardian),0,zone(Zone::battlefield),0,1,0,no_target,no_target};
    img->library_top[0]=3;
    auto p=load(*img);
    require(can(p.get(),ActionKind::cast,0,1)&&!can(p.get(),ActionKind::cast,0,2),"artifact-or-enchantment mask");
    act(p.get(),ActionKind::cast,0,1);resolve(p.get());
    require(read(p.get())->cards[1].tapped,"generic tap");
    verify(p.get());
    auto self=fixture(CardKind::c47_probe_self,true);
    self->cards[0].tapped=1;
    auto q=load(*self);resolve(q.get());resolve(q.get());
    require(!read(q.get())->cards[0].tapped,"source untap");
    verify(q.get());
}
void group_counters() {
    auto img=fixture(CardKind::c47_probe_group);
    img->cards[1].tapped=1;
    img->cards[2]={kind(CardKind::sworn_guardian),1,zone(Zone::battlefield),1,1,0,no_target,no_target};
    img->library_top[0]=3;
    auto p=load(*img);auto mark=cards_priority_mark(p.get());auto hash=cards_priority_hash(p.get());
    act(p.get(),ActionKind::cast,0);resolve(p.get());
    auto state=read(p.get());
    require(state->cards[1].plus_counters==2&&!state->cards[1].tapped,"own group counters and untap");
    require(state->cards[2].plus_counters==0&&state->cards[2].tapped,"opposing creature unaffected");
    verify(p.get());require(cards_priority_undo(p.get(),mark)&&cards_priority_hash(p.get())==hash,"counter group undo");
}
void counter_filter() {
    auto img=fixture(CardKind::c47_probe_counter);
    img->cards[2]={kind(CardKind::sworn_guardian),1,zone(Zone::hand),0,1,0,no_target,no_target};
    img->cards[6]={kind(CardKind::shock),1,zone(Zone::hand),0,1,0,no_target,no_target};
    img->library_top[0]=3;img->library_top[1]=7;
    img->active=1;img->priority=1;
    auto p=load(*img);act(p.get(),ActionKind::cast,2);act(p.get(),ActionKind::pass);
    require(!can(p.get(),ActionKind::cast,0,2),"creature spell excluded from counter target menu");
    act(p.get(),ActionKind::pass); // resolve creature
    act(p.get(),ActionKind::cast,6,1);act(p.get(),ActionKind::pass);
    require(can(p.get(),ActionKind::cast,0,6),"noncreature spell included");
    act(p.get(),ActionKind::cast,0,6);resolve(p.get());
    require(read(p.get())->cards[6].zone==zone(Zone::graveyard)&&read(p.get())->stack_size==0,"filtered counter resolves");
    verify(p.get());
}
}
int main() {
    nonland_filter();graveyard_filter();tap_and_untap();group_counters();counter_filter();
    std::cout<<"C47 target kind masks, owner/zone filtering, counterspells, taps, group counters and undo passed\n";
}
