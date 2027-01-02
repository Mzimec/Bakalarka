#include "rules/card_rules.hpp"
#include <algorithm>
#include <cstdlib>
#include <iostream>
#include <memory>
#include <vector>

namespace {
using Handle=std::unique_ptr<PriorityPosition,decltype(&cards_priority_destroy)>;
void require(bool ok,const char* message) {
    if(!ok) {std::cerr<<"C54: "<<message<<'\n';std::exit(EXIT_FAILURE);}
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

void drain_orders(PriorityPosition* p) {
    for (int i=0;i<16 && read(p)->decision==static_cast<int>(Decision::trigger_order);++i)
        act(p,ActionKind::order_trigger);
}
void target_frequency() {
    auto img=fixture(CardKind::c54_probe_target,true);
    img->cards[2]={kind(CardKind::c54_probe_aim),0,zone(Zone::hand),0,1,0,no_target,no_target};
    img->cards[3]={kind(CardKind::c54_probe_aim),0,zone(Zone::hand),0,1,0,no_target,no_target};
    img->library_top[0]=4;
    auto p=load(*img);
    auto mark=cards_priority_mark(p.get());auto hash=cards_priority_hash(p.get());
    act(p.get(),ActionKind::cast,2,0);
    require(read(p.get())->cards[0].triggered_this_turn==3,"two printed trigger limits are independent");
    verify(p.get());drain_orders(p.get());
    require(read(p.get())->stack_size==3,"two trigger rows and spell");
    resolve(p.get());resolve(p.get());resolve(p.get());
    require(read(p.get())->cards[0].plus_counters==3,"both triggers resolved");
    act(p.get(),ActionKind::cast,3,0);
    require(read(p.get())->stack_size==1,"repeat same turn does not re-trigger");
    resolve(p.get());verify(p.get());
    require(cards_priority_move_card(p.get(),0,Zone::hand),"leave incarnation");
    require(cards_priority_move_card(p.get(),0,Zone::battlefield),"new incarnation");
    require(read(p.get())->cards[0].triggered_this_turn==0,"new incarnation resets frequency");
    require(cards_priority_undo(p.get(),mark) && cards_priority_hash(p.get())==hash,"undo limit and event");
    img->active=img->priority=1;
    img->cards[2].owner=1;auto q=load(*img);
    act(q.get(),ActionKind::cast,2,0);
    require(read(q.get())->stack_size==1 && !read(q.get())->cards[0].triggered_this_turn,"opposing target excluded");
    img->cards[0].kind=kind(CardKind::c54_probe_any_target);q=load(*img);
    act(q.get(),ActionKind::cast,2,0);
    require(read(q.get())->trigger_player==0 && read(q.get())->priority==1,"opponent orders triggers during caster's priority");
    verify(q.get());drain_orders(q.get());
    require(read(q.get())->priority==1 && read(q.get())->stack_size==3,"caster resumes after opponent triggers are placed");
    verify(q.get());
    img=fixture(CardKind::c54_probe_target,true,CardKind::c52_probe_activate);q=load(*img);
    act(q.get(),ActionKind::activate,1,0);drain_orders(q.get());
    require(read(q.get())->stack_size==3,"activated ability captures distinct target subscriptions");
    resolve(q.get());resolve(q.get());resolve(q.get());verify(q.get());
}
void deferred_target() {
    auto img=fixture(CardKind::c54_probe_entry_target,false,CardKind::c54_probe_target);
    auto p=load(*img);
    require(cards_priority_move_card(p.get(),0,Zone::battlefield),"entry queues target triggers");
    drain_orders(p.get());
    act(p.get(),ActionKind::target_trigger,no_target,1);
    auto state=read(p.get());
    require(state->decision==static_cast<int>(Decision::trigger_target),"original second trigger chooses first");
    require(state->pending_size==2,"two new target triggers wait until the old batch completes");
    verify(p.get());
    act(p.get(),ActionKind::target_trigger,no_target,1);
    drain_orders(p.get());
    require(read(p.get())->stack_size==4,"deferred target triggers on top");
    for(int i=0;i<4;++i)resolve(p.get());
    require(read(p.get())->cards[1].plus_counters==6,"deferred and original abilities resolved");
    verify(p.get());
}
void life_and_grave() {
    auto img=fixture(CardKind::c54_probe_life,true,CardKind::c54_probe_grave);
    img->cards[2]={kind(CardKind::c54_probe_gain),0,zone(Zone::hand),0,1,0,no_target,no_target};
    img->cards[3]={kind(CardKind::mountain),0,zone(Zone::graveyard),0,1,0,no_target,no_target};
    img->library_top[0]=4;auto p=load(*img);
    act(p.get(),ActionKind::cast,2);resolve(p.get());
    require(read(p.get())->life[0]==22 && read(p.get())->stack_size==1,"life change captured");
    resolve(p.get());require(read(p.get())->stack_size==1,"positive counter event captured");
    resolve(p.get());require(read(p.get())->cards[4].zone==zone(Zone::hand),"counter event draws");verify(p.get());
    require(cards_priority_move_card(p.get(),3,Zone::hand),"leave graveyard");
    require(read(p.get())->stack_size==1,"grave departure captured");
    resolve(p.get());require(read(p.get())->cards[1].plus_counters==1,"grave trigger resolved");verify(p.get());
    const int turn=read(p.get())->turn;
    for(int i=0;i<100 && read(p.get())->turn==turn;++i) {
        auto moves=actions(p.get());auto m=std::find_if(moves.begin(),moves.end(),[](auto a){
            return a.kind==static_cast<int>(ActionKind::pass) || a.kind==static_cast<int>(ActionKind::skip_combat_card);
        });
        require(m!=moves.end() && cards_priority_apply(p.get(),*m),"advance to next turn");
    }
    require(read(p.get())->turn>turn && !read(p.get())->cards[0].triggered_this_turn && !read(p.get())->cards[1].triggered_this_turn,"turn reset clears all occurrence masks");verify(p.get());
    img=fixture(CardKind::c54_probe_life,true);
    img->active=img->priority=1;
    img->cards[6]={kind(CardKind::shock),1,zone(Zone::hand),0,1,0,no_target,no_target};
    img->library_top[1]=7;p=load(*img);
    act(p.get(),ActionKind::cast,6,first_player_target);resolve(p.get());
    require(read(p.get())->life[0]==18 && read(p.get())->stack_size==1,"life loss also publishes life change");
    resolve(p.get());resolve(p.get());verify(p.get());
}
void choices_and_bounce() {
    auto img=fixture(CardKind::c54_probe_loot);
    auto p=load(*img);auto mark=cards_priority_mark(p.get());auto hash=cards_priority_hash(p.get());
    require(cards_priority_move_card(p.get(),0,Zone::battlefield),"loot enters");
    resolve(p.get());require(read(p.get())->decision==static_cast<int>(Decision::choose_move),"draw then discard opens genuine choice");
    require(read(p.get())->cards[2].zone==zone(Zone::hand) && read(p.get())->cards[3].zone==zone(Zone::hand),"both cards drawn before discard");
    verify(p.get());act(p.get(),ActionKind::discard,2);
    require(read(p.get())->cards[2].zone==zone(Zone::graveyard) && read(p.get())->cards[3].zone==zone(Zone::hand),"chosen card discarded once");
    verify(p.get());require(cards_priority_undo(p.get(),mark) && cards_priority_hash(p.get())==hash,"undo terminal choice");
    img=fixture(CardKind::c54_probe_surveil,true);p=load(*img);
    act(p.get(),ActionKind::activate,0);resolve(p.get());
    require(read(p.get())->decision==static_cast<int>(Decision::surveil),"activation opens surveil");
    verify(p.get());act(p.get(),ActionKind::surveil_graveyard,2);
    require(read(p.get())->cards[2].zone==zone(Zone::graveyard),"surveil moves chosen library card");verify(p.get());
    img=fixture(CardKind::c54_probe_bounce);p=load(*img);
    require(cards_priority_move_card(p.get(),0,Zone::battlefield),"bounce enters");
    resolve(p.get());require(read(p.get())->cards[0].zone==zone(Zone::hand),"self returns to owner's hand");verify(p.get());
}
}
int main(){target_frequency();deferred_target();life_and_grave();choices_and_bounce();
    std::cout<<"C54 frequency, targeting, deferred APNAP, life/counters/graveyard, terminal choices, bounce and undo passed\n";
}
