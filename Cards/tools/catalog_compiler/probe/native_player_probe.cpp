#include "rules/card_rules.hpp"
#include <algorithm>
#include <cstdlib>
#include <iostream>
#include <memory>
#include <vector>

namespace {
using Handle=std::unique_ptr<PriorityPosition,decltype(&cards_priority_destroy)>;
void require(bool ok,const char* message) {
    if(!ok) {std::cerr<<"C44: "<<message<<'\n';std::exit(EXIT_FAILURE);}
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
void spell_sequence() {
    auto p=load(*fixture(CardKind::c44_probe_player_spell));
    auto mark=cards_priority_mark(p.get());auto hash=cards_priority_hash(p.get());
    bool allowed=false;
    for(auto a:actions(p.get())) if(a.kind==static_cast<int>(ActionKind::cast) && a.card==0) {
        require(a.target==first_player_target+1,"opponent only");allowed=true;
    }
    require(allowed,"opponent target available");
    act(p.get(),ActionKind::cast,0,first_player_target+1);
    require(read(p.get())->life[1]==20,"none of the effects happen before resolution");
    resolve(p.get());
    auto after=read(p.get());
    require(after->life[0]==22 && after->life[1]==18,"gain and loss independently routed");
    require(after->cards[2].zone==zone(Zone::hand) && after->cards[3].zone==zone(Zone::hand)
        && after->cards[6].zone==zone(Zone::graveyard) && after->cards[7].zone==zone(Zone::hand),
        "controller draw, target mill, both draw");
    require(after->library_top[0]==4 && after->library_top[1]==8,"library order");
    verify(p.get());
    require(cards_priority_undo(p.get(),mark) && cards_priority_hash(p.get())==hash,"undo player program");
}
void targeted_entry() {
    auto p=load(*fixture(CardKind::c44_probe_target_entry));
    auto mark=cards_priority_mark(p.get());auto hash=cards_priority_hash(p.get());
    act(p.get(),ActionKind::cast,0);resolve(p.get());
    require(read(p.get())->decision==static_cast<int>(Decision::trigger_target),"entry asks for player");
    int n=0;
    for(auto a:actions(p.get())) if(a.kind==static_cast<int>(ActionKind::target_trigger)) {
        require(a.target==first_player_target || a.target==first_player_target+1,"player only");++n;
    }
    require(n==2,"either player can be selected");
    act(p.get(),ActionKind::target_trigger,0,first_player_target+1);
    resolve(p.get());
    auto after=read(p.get());
    require(after->life[0]==20 && after->life[1]==23,"targeted gain through trigger resolution");
    verify(p.get());
    require(cards_priority_undo(p.get(),mark) && cards_priority_hash(p.get())==hash,"undo entry target");
}
void activated_mill() {
    auto p=load(*fixture(CardKind::c44_probe_mill_activation,true));
    auto mark=cards_priority_mark(p.get());auto hash=cards_priority_hash(p.get());
    act(p.get(),ActionKind::activate,0,first_player_target+1);
    require(read(p.get())->cards[0].tapped,"activation cost paid");
    resolve(p.get());
    auto after=read(p.get());
    require(after->library_top[0]==2 && after->library_top[1]==8
        && after->cards[6].zone==zone(Zone::graveyard) && after->cards[7].zone==zone(Zone::graveyard),
        "targeted mill through activation");
    verify(p.get());
    require(cards_priority_undo(p.get(),mark) && cards_priority_hash(p.get())==hash,"undo activation");
}
void target_and_token() {
    auto p=load(*fixture(CardKind::c44_probe_target_token));
    auto mark=cards_priority_mark(p.get());auto hash=cards_priority_hash(p.get());
    act(p.get(),ActionKind::cast,0,1);resolve(p.get());
    auto after=read(p.get());
    require(after->cards[1].zone==zone(Zone::battlefield) && after->card_count==11
        && after->cards[10].kind==kind(CardKind::goblin_token) && after->cards[10].owner==0,
        "controller token beside a targeted damage command");
    verify(p.get());
    require(cards_priority_undo(p.get(),mark) && cards_priority_hash(p.get())==hash,"undo damage and token");
    act(p.get(),ActionKind::cast,0,1);
    require(cards_priority_move_card(p.get(),1,Zone::graveyard),"remove target");
    resolve(p.get());
    after=read(p.get());
    require(after->card_count==10,"spell with sole illegal target does not create token");
    verify(p.get());
}
void active_player() {
    auto image=fixture(CardKind::c44_probe_active_player);
    image->active=1;image->priority=0;
    auto p=load(*image);
    act(p.get(),ActionKind::cast,0);resolve(p.get());
    auto after=read(p.get());
    require(after->life[0]==20 && after->life[1]==19,"active player distinct from controller");
    verify(p.get());
}
void life_trigger_chain() {
    auto p=load(*fixture(CardKind::vampire_spawn,false,CardKind::marauding_blight_priest));
    auto mark=cards_priority_mark(p.get());auto hash=cards_priority_hash(p.get());
    act(p.get(),ActionKind::cast,0);resolve(p.get());resolve(p.get());
    auto after=read(p.get());
    require(after->life[0]==22 && after->life[1]==18 && after->stack_size==1,
        "life gain queues ordinary life-gain trigger, no immediate nested execution");
    resolve(p.get());after=read(p.get());
    require(after->life[0]==22 && after->life[1]==17,"separate life-loss trigger resolves");
    verify(p.get());
    require(cards_priority_undo(p.get(),mark) && cards_priority_hash(p.get())==hash,"undo life gain trigger chain");
}
}
int main() {
    spell_sequence();targeted_entry();activated_mill();target_and_token();active_player();life_trigger_chain();
    std::cout<<"C44 player selectors: spells, triggers, activations, token adjunct, fizzle, life trigger chain and undo passed\n";
}
