#include "rules/card_rules.hpp"
#include <algorithm>
#include <cstdlib>
#include <iostream>
#include <memory>
#include <vector>

namespace {
using Handle=std::unique_ptr<PriorityPosition,decltype(&cards_priority_destroy)>;
void require(bool valid, const char* message) {
    if (!valid) { std::cerr << "C42: " << message << '\n'; std::exit(EXIT_FAILURE); }
}
int kind(CardKind k) { return static_cast<int>(k); }
auto menu(PriorityPosition* p) {
    std::vector<PriorityAction> acts(cards_priority_actions(p,nullptr,0));
    cards_priority_actions(p,acts.data(),acts.size());
    return acts;
}
auto read(PriorityPosition* p) {
    auto image=std::make_unique<PositionImage>();
    cards_priority_image(p,image.get());
    return image;
}
Handle load(const PositionImage& image) {
    Handle h(cards_priority_create(&image),cards_priority_destroy);
    require(bool(h),"snapshot imports");
    return h;
}
void verify(PriorityPosition* p) {
    require(cards_priority_hash(p)==cards_priority_recompute_hash(p),"incremental hash");
    auto clone=load(*read(p));
    require(cards_priority_hash(clone.get())==cards_priority_hash(p),"snapshot round-trip");
}
void act(PriorityPosition* p, ActionKind k, int card=no_target, int target=no_target) {
    auto moves=menu(p);
    auto a=std::find_if(moves.begin(),moves.end(),[&](const auto& a){
        return a.kind==static_cast<int>(k) && (card==no_target || a.card==card)
            && (target==no_target || a.target==target);
    });
    require(a!=moves.end() && cards_priority_apply(p,*a),"legal action applies");
}
void resolve(PriorityPosition* p) { act(p,ActionKind::pass); act(p,ActionKind::pass); }
auto fixture(CardKind source, bool on_battlefield=false) {
    auto image=std::make_unique<PositionImage>();
    image->life[0]=image->life[1]=20;
    image->turn=2; image->main_phase=1;
    image->phase=static_cast<int>(Phase::precombat_main);
    image->menu_flags=MenuFlag::offer_mana;
    image->card_count=12;
    for (int c=0;c<color_count;++c) image->mana[c][0]=image->mana[c][1]=12;
    auto card=[&](int i, CardKind id, int owner, Zone zone, int next=no_target){
        image->cards[i]={kind(id),owner,static_cast<int>(zone),0,1,0,no_target,next};
        if (zone==Zone::battlefield) image->cards[i].controlled_since=1;
    };
    card(0,source,0,on_battlefield?Zone::battlefield:Zone::hand);
    card(1,CardKind::sworn_guardian,0,Zone::battlefield);
    card(2,CardKind::sworn_guardian,1,Zone::battlefield);
    card(3,CardKind::mountain,1,Zone::battlefield);
    for(int i=4;i<=8;++i) card(i,CardKind::island,0,Zone::library,i==8?no_target:i+1);
    card(9,CardKind::island,1,Zone::library);
    card(10,CardKind::shock,0,Zone::hand);
    card(11,CardKind::sworn_guardian,0,Zone::hand);
    image->library_top[0]=4; image->library_top[1]=9;
    return image;
}
void targeted_entry() {
    auto p=load(*fixture(CardKind::humbling_elder));
    auto mark=cards_priority_mark(p.get()); auto hash=cards_priority_hash(p.get());
    act(p.get(),ActionKind::cast,0);
    resolve(p.get());
    auto after=read(p.get());
    require(after->decision==static_cast<int>(Decision::trigger_target),"entry asks for target");
    require(after->cards[2].temporary_power==0,"target not modified during placement");
    auto moves=menu(p.get());
    int choices=0;
    for(auto a:moves) if(a.kind==static_cast<int>(ActionKind::target_trigger)) {
        require(a.target==2,"only opposing creature, not own creature or opposing land");
        ++choices;
    }
    require(choices==1,"one eligible target");
    verify(p.get());
    act(p.get(),ActionKind::target_trigger,0,2);
    verify(p.get());
    resolve(p.get());
    after=read(p.get());
    require(after->cards[2].temporary_power==-2 && after->cards[1].temporary_power==0,
            "effect applied to chosen target only");
    verify(p.get());
    require(cards_priority_undo(p.get(),mark) && cards_priority_hash(p.get())==hash,"undo targeted entry");
}
void self_mill() {
    auto p=load(*fixture(CardKind::crow_of_dark_tidings));
    auto mark=cards_priority_mark(p.get()); auto hash=cards_priority_hash(p.get());
    act(p.get(),ActionKind::cast,0); resolve(p.get());
    require(read(p.get())->stack_size==1,"mill is a separate entry trigger");
    resolve(p.get());
    auto image=read(p.get());
    require(image->library_top[0]==6 && image->library_top[1]==9,"mill affects own library");
    for (int i=4;i<6;++i) require(image->cards[i].zone==static_cast<int>(Zone::graveyard),"mill moves to graveyard");
    verify(p.get());
    require(cards_priority_move_card(p.get(),0,Zone::graveyard),"creature dies");
    require(read(p.get())->stack_size==1,"death trigger on stack");
    resolve(p.get());
    image=read(p.get());
    require(image->library_top[0]==8 && image->library_top[1]==9,"second mill");
    for (int i=4;i<8;++i) require(image->cards[i].zone==static_cast<int>(Zone::graveyard),"both mills move to graveyard");
    verify(p.get());
    require(cards_priority_undo(p.get(),mark) && cards_priority_hash(p.get())==hash,"undo both mills");
}
void cast_event() {
    auto p=load(*fixture(CardKind::crackling_cyclops,true));
    auto mark=cards_priority_mark(p.get()); auto hash=cards_priority_hash(p.get());
    act(p.get(),ActionKind::cast,11);
    require(read(p.get())->stack_size==1,"creature spell not noncreature event");
    resolve(p.get());
    act(p.get(),ActionKind::cast,10,first_player_target+1);
    require(read(p.get())->stack_size==2,"noncreature cast creates trigger");
    resolve(p.get());
    require(read(p.get())->cards[0].temporary_power==3,"trigger power modifier");
    resolve(p.get());
    verify(p.get());
    require(cards_priority_undo(p.get(),mark) && cards_priority_hash(p.get())==hash,"undo cast event");
}
}
int main() {
    targeted_entry();
    self_mill();
    cast_event();
    std::cout << "C42 targeted entry, self-entry/death mill, spell-cast trigger, snapshots and undo passed\n";
}
