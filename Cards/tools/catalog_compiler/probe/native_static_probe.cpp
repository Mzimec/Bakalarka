#define main c45_regression_main
#include "native_event_probe.cpp"
#undef main

namespace {
TriggerFacts facts(PriorityPosition* p, int card) {
    TriggerFacts f{};
    require(cards_priority_permanent_facts(p,card,&f),"static evaluated facts");
    return f;
}
void subtype_union() {
    auto img=fixture(CardKind::c49_probe_union,true,CardKind::c45_probe_cat);
    img->cards[6]={kind(CardKind::c45_probe_cat),1,zone(Zone::battlefield),0,1,0,no_target,no_target};
    img->library_top[1]=7;
    auto p=load(*img);
    require(facts(p.get(),0).power==3&&facts(p.get(),0).toughness==3,"source with two subtype matches benefits exactly once");
    require(facts(p.get(),1).power==3&&facts(p.get(),6).power==2,"only friendly matching creature");
    auto mark=cards_priority_mark(p.get());auto hash=cards_priority_hash(p.get());
    require(cards_priority_move_card(p.get(),0,Zone::graveyard),"static source leaves battlefield");
    require(facts(p.get(),1).power==2,"modifier disappears with source");
    verify(p.get());
    require(cards_priority_undo(p.get(),mark)&&cards_priority_hash(p.get())==hash,"static source undo");
    require(facts(p.get(),1).power==3,"restored modifier");
}
void opposing_condition() {
    auto img=fixture(CardKind::c49_probe_cross,true,CardKind::c45_probe_cat);
    img->cards[6]={kind(CardKind::c45_probe_cat),1,zone(Zone::battlefield),0,1,0,no_target,no_target};
    img->library_top[1]=7;
    auto p=load(*img);
    require(facts(p.get(),6).power==2,"condition false");
    auto mark=cards_priority_mark(p.get());auto hash=cards_priority_hash(p.get());
    require(cards_priority_move_card(p.get(),2,Zone::graveyard),"own graveyard count changes");
    require(facts(p.get(),6).power==1&&facts(p.get(),6).toughness==1&&facts(p.get(),1).power==2,"condition enables opposing modifier only");
    verify(p.get());
    require(cards_priority_undo(p.get(),mark)&&cards_priority_hash(p.get())==hash&&facts(p.get(),6).power==2,"condition updates after undo");
    require(cards_priority_move_card(p.get(),3,Zone::graveyard),"condition restores");
    require(cards_priority_move_card(p.get(),3,Zone::exile),"graveyard emptied");
    require(facts(p.get(),6).power==2,"condition turns off");
}
void self_and_all() {
    auto img=fixture(CardKind::c49_probe_self,true,CardKind::c45_probe_cat);
    auto p=load(*img);
    require(facts(p.get(),0).power==4&&facts(p.get(),0).toughness==3,"self modifier on controller turn");
    img->active=1;img->priority=1;
    auto q=load(*img);
    require(facts(q.get(),0).power==2&&facts(q.get(),0).toughness==2,"self modifier on opposing turn");
    auto other=fixture(CardKind::c49_probe_all_other,true,CardKind::c45_probe_cat);
    other->cards[6]={kind(CardKind::c45_probe_cat),1,zone(Zone::battlefield),0,1,0,no_target,no_target};
    other->library_top[1]=7;
    auto r=load(*other);
    require(facts(r.get(),0).power==2&&facts(r.get(),1).power==3&&facts(r.get(),6).power==3,"all other creatures spans controllers without source");
    verify(r.get());
}
}
int main() {
    subtype_union();opposing_condition();self_and_all();
    std::cout<<"C49 static recipient, subtype union, live controller condition, source removal, snapshot and undo passed\n";
}
