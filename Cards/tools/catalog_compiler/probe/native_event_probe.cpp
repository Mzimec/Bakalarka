#include "rules/card_rules.hpp"
#include <algorithm>
#include <cstdlib>
#include <iostream>
#include <memory>
#include <vector>

namespace {
using Handle=std::unique_ptr<PriorityPosition,decltype(&cards_priority_destroy)>;
void require(bool ok,const char* message) {
    if(!ok) {std::cerr<<"C45: "<<message<<'\n';std::exit(EXIT_FAILURE);}
}
int kind(CardKind k) {return static_cast<int>(k);}
int zone(Zone z) {return static_cast<int>(z);}
auto read(PriorityPosition* p) {
    auto image=std::make_unique<PositionImage>();
    cards_priority_image(p,image.get());return image;
}
Handle load(const PositionImage& image) {
    Handle h(cards_priority_create(&image),cards_priority_destroy);
    require(bool(h),"snapshot imports");return h;
}
void verify(PriorityPosition* p) {
    auto q=load(*read(p));
    require(cards_priority_hash(p)==cards_priority_recompute_hash(p)
        && cards_priority_hash(q.get())==cards_priority_hash(p),"hash and snapshot");
}
auto actions(PriorityPosition* p) {
    std::vector<PriorityAction> acts(cards_priority_actions(p,nullptr,0));
    cards_priority_actions(p,acts.data(),acts.size());return acts;
}
void act(PriorityPosition* p,ActionKind k,int card=no_target,int target=no_target) {
    auto acts=actions(p);
    auto a=std::find_if(acts.begin(),acts.end(),[&](auto a){
        return a.kind==static_cast<int>(k) && (card==no_target || a.card==card)
            && (target==no_target || a.target==target);
    });
    require(a!=acts.end() && cards_priority_apply(p,*a),"legal action applies");
}
void resolve(PriorityPosition* p) {act(p,ActionKind::pass);act(p,ActionKind::pass);}
auto fixture(CardKind source, bool in_play=false, CardKind second=CardKind::sworn_guardian) {
    auto image=std::make_unique<PositionImage>();
    image->turn=2;image->main_phase=1;image->phase=static_cast<int>(Phase::precombat_main);
    image->life[0]=image->life[1]=20;
    image->card_count=10;
    for(int c=0;c<color_count;++c)image->mana[c][0]=image->mana[c][1]=12;
    image->cards[0]={kind(source),0,zone(in_play?Zone::battlefield:Zone::hand),0,1,0,no_target,no_target};
    image->cards[1]={kind(second),0,zone(Zone::battlefield),0,1,0,no_target,no_target};
    for(int i=2;i<10;++i)
        image->cards[i]={kind(CardKind::mountain),i<6?0:1,zone(Zone::library),0,1,0,no_target,
            (i==5 || i==9)?no_target:i+1};
    image->library_top[0]=2;image->library_top[1]=6;
    return image;
}

void filtered_cast_damage() {
    auto img=fixture(CardKind::guttersnipe,true);
    img->cards[2]={kind(CardKind::shock),0,zone(Zone::hand),0,1,0,no_target,no_target};
    img->cards[3]={kind(CardKind::sworn_guardian),0,zone(Zone::hand),0,1,0,no_target,no_target};
    img->library_top[0]=4;
    auto p=load(*img);
    auto mark=cards_priority_mark(p.get());auto hash=cards_priority_hash(p.get());
    act(p.get(),ActionKind::cast,3);require(read(p.get())->stack_size==1,"creature spell excluded");
    resolve(p.get());
    act(p.get(),ActionKind::cast,2,1);
    require(read(p.get())->stack_size==2,"instant cast enqueues ordinary trigger");
    resolve(p.get());require(read(p.get())->life[1]==18,"damage trigger hits non-targeted opponent");
    resolve(p.get());verify(p.get());
    require(cards_priority_undo(p.get(),mark) && cards_priority_hash(p.get())==hash,"undo cast subscriptions");

    PlayerEventReplacement prevent{};
    prevent.transform=PlayerEventTransform::prevent_damage;
    prevent.player=1;prevent.amount=2;prevent.uses=1;prevent.budget=2;
    require(cards_priority_install_player_replacement(p.get(),&prevent),"damage prevention installed");
    act(p.get(),ActionKind::cast,2,1);resolve(p.get());
    require(read(p.get())->life[1]==20,"direct damage uses damage prevention, not life loss");
    resolve(p.get());verify(p.get());
}
void opposing_cast() {
    auto img=fixture(CardKind::c45_probe_opposing_cast,true);
    img->active=1;img->priority=1;
    img->cards[6]={kind(CardKind::shock),1,zone(Zone::hand),0,1,0,no_target,no_target};
    img->library_top[1]=7;
    auto p=load(*img);
    act(p.get(),ActionKind::cast,6,1);
    require(read(p.get())->stack_size==2,"opposing cast subscription");
    resolve(p.get());require(read(p.get())->cards[0].plus_counters==1,"opponent event updates observer");
    resolve(p.get());verify(p.get());
}
void object_entry() {
    auto img=fixture(CardKind::c45_probe_foreign_entry,true);
    img->cards[2]={kind(CardKind::c45_probe_cat),0,zone(Zone::hand),0,1,0,no_target,no_target};
    img->cards[3]={kind(CardKind::c45_probe_cat),1,zone(Zone::hand),0,1,0,no_target,no_target};
    img->cards[6]={kind(CardKind::sworn_guardian),1,zone(Zone::hand),0,1,0,no_target,no_target};
    img->library_top[0]=4;img->library_top[1]=7;
    auto p=load(*img);
    auto mark=cards_priority_mark(p.get());auto hash=cards_priority_hash(p.get());
    require(cards_priority_move_card(p.get(),2,Zone::battlefield),"own matching creature entry");
    require(read(p.get())->stack_size==0,"own object excluded");
    require(cards_priority_move_card(p.get(),6,Zone::battlefield),"opponent nonmatching creature entry");
    require(read(p.get())->stack_size==0,"wrong subtype/power excluded");
    require(cards_priority_move_card(p.get(),3,Zone::battlefield),"opponent matching creature entry");
    require(read(p.get())->stack_size==1,"foreign creature subscription");
    resolve(p.get());require(read(p.get())->life[0]==22,"filtered entry resolves");
    verify(p.get());require(cards_priority_undo(p.get(),mark) && cards_priority_hash(p.get())==hash,"undo entry");
}
void land_entry() {
    auto img=fixture(CardKind::c45_probe_gate_watcher,true);
    img->cards[2]={kind(CardKind::mountain),0,zone(Zone::hand),0,1,0,no_target,no_target};
    img->cards[3]={kind(CardKind::azorius_guildgate),0,zone(Zone::hand),0,1,0,no_target,no_target};
    img->library_top[0]=4;
    auto p=load(*img);
    require(cards_priority_move_card(p.get(),2,Zone::battlefield),"ordinary land entry");
    require(read(p.get())->stack_size==0,"wrong land subtype excluded");
    act(p.get(),ActionKind::play_land,3);
    require(read(p.get())->stack_size==1 && read(p.get())->cards[3].tapped,"gate entry subscription after entry");
    resolve(p.get());require(read(p.get())->life[0]==22,"land enters resolves");
    verify(p.get());
}
void optional_combat_start() {
    auto p=load(*fixture(CardKind::battle_rattle_shaman,true));
    auto mark=cards_priority_mark(p.get());auto hash=cards_priority_hash(p.get());
    resolve(p.get()); // leave precombat main to enter beginning of combat
    require(read(p.get())->phase==static_cast<int>(Phase::begin_combat)
        && read(p.get())->decision==static_cast<int>(Decision::trigger_target),"combat starts with target decision");
    act(p.get(),ActionKind::target_trigger,0,1);
    resolve(p.get());
    require(read(p.get())->decision==static_cast<int>(Decision::optional_effect),"optional effect is a resolution decision");
    verify(p.get());
    auto choice=cards_priority_mark(p.get());auto old=cards_priority_hash(p.get());
    act(p.get(),ActionKind::decline_effect);
    require(read(p.get())->cards[1].temporary_power==0,"decline does not modify");
    require(cards_priority_undo(p.get(),choice) && cards_priority_hash(p.get())==old,"undo decline");
    act(p.get(),ActionKind::accept_effect);
    require(read(p.get())->cards[1].temporary_power==2,"accept modifies selected object");
    verify(p.get());
    require(cards_priority_undo(p.get(),mark) && cards_priority_hash(p.get())==hash,"undo combat transition");
}
void direct_damage_spell() {
    auto p=load(*fixture(CardKind::c45_probe_direct_damage,false));
    act(p.get(),ActionKind::cast,0);resolve(p.get());
    require(read(p.get())->life[1]==17 && read(p.get())->life[0]==20,"non-targeted spell damage");
    verify(p.get());
}
}
int main() {
    filtered_cast_damage();opposing_cast();object_entry();land_entry();optional_combat_start();direct_damage_spell();
    std::cout<<"C45 event filters, opponent cast, land entry, optional targeted combat trigger, damage prevention and undo passed\n";
    return 0;
}
