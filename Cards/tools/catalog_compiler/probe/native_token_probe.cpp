#include "rules/card_rules.hpp"
#include <algorithm>
#include <cstdlib>
#include <iostream>
#include <memory>
#include <vector>

namespace {
void require(bool ok,const char* message) {
    if(!ok) {std::cerr<<"C43: "<<message<<'\n';std::exit(EXIT_FAILURE);}
}
using Handle=std::unique_ptr<PriorityPosition,decltype(&cards_priority_destroy)>;
auto read(PriorityPosition* p) {
    auto image=std::make_unique<PositionImage>();
    cards_priority_image(p,image.get());
    return image;
}
auto load(const PositionImage& image) {
    Handle h(cards_priority_create(&image),cards_priority_destroy);
    require(bool(h),"snapshot imports");
    return h;
}
void verify(PriorityPosition* p) {
    auto copy=load(*read(p));
    require(cards_priority_hash(p)==cards_priority_recompute_hash(p)
        && cards_priority_hash(copy.get())==cards_priority_hash(p),"hash and snapshot roundtrip");
}
void act(PriorityPosition* p,ActionKind k,int card=no_target) {
    std::vector<PriorityAction> acts(cards_priority_actions(p,nullptr,0));
    cards_priority_actions(p,acts.data(),acts.size());
    auto chosen=std::find_if(acts.begin(),acts.end(),[&](auto a){
        return a.kind==static_cast<int>(k) && (card==no_target || a.card==card);
    });
    require(chosen!=acts.end() && cards_priority_apply(p,*chosen),"legal action applies");
}
void resolve(PriorityPosition* p) {act(p,ActionKind::pass);act(p,ActionKind::pass);}
auto fixture(CardKind creator) {
    auto image=std::make_unique<PositionImage>();
    image->turn=2;image->main_phase=1;image->phase=static_cast<int>(Phase::precombat_main);
    image->life[0]=image->life[1]=20;
    image->card_count=4;
    for(int c=0;c<color_count;++c)image->mana[c][0]=12;
    image->cards[0]={static_cast<int>(creator),0,static_cast<int>(Zone::hand),0,1,0,no_target,no_target};
    for(int i=1;i<4;++i)
        image->cards[i]={static_cast<int>(CardKind::mountain),i==3?1:0,static_cast<int>(Zone::library),0,1,0,no_target,i==1?2:no_target};
    image->library_top[0]=1;image->library_top[1]=3;
    return image;
}
void test(CardKind creator,bool entry,CardKind token,int count) {
    auto p=load(*fixture(creator));
    auto mark=cards_priority_mark(p.get());auto hash=cards_priority_hash(p.get());
    act(p.get(),ActionKind::cast,0);
    require(read(p.get())->card_count==4,"tokens do not materialize before resolution");
    resolve(p.get());
    if(entry) {
        require(read(p.get())->stack_size==1 && read(p.get())->card_count==4,
                "entry produces an ordinary stack trigger before tokens");
        resolve(p.get());
    }
    auto after=read(p.get());
    require(after->card_count==4+count,"correct number of new token slots");
    const auto& d=cards::definition(static_cast<int>(token));
    require(d.token && d.power>0 && d.toughness>0,"real token definition");
    for(int i=4;i<4+count;++i)
        require(after->cards[i].kind==static_cast<int>(token) && after->cards[i].owner==0
                && after->cards[i].zone==static_cast<int>(Zone::battlefield)
                && !after->cards[i].tapped && after->cards[i].controlled_since==after->turn,"token characteristics and entry");
    verify(p.get());
    if(count>1) {
        require(cards_priority_move_card(p.get(),4,Zone::graveyard),"token leaves battlefield");
        after=read(p.get());
        require(after->cards[4].zone==static_cast<int>(Zone::absent),"token ceases to exist");
        verify(p.get());
    }
    require(cards_priority_undo(p.get(),mark) && cards_priority_hash(p.get())==hash,"undo token allocation and removal");
}
}
int main() {
    const auto cat=CardKind::token_white_cat_1_1;
    require(!(cards::definition(static_cast<int>(cat)).keywords&cards::lifelink),"plain Cat not lifelink");
    test(CardKind::prideful_parent,true,cat,1);
    test(CardKind::dragon_trainer,true,CardKind::token_red_dragon_4_4_flying,1);
    test(CardKind::release_the_dogs,false,CardKind::token_white_dog_1_1,4);
    std::cout<<"C43 named token references: separate trigger, allocation, return to absent slot, snapshot and undo passed\n";
    return EXIT_SUCCESS;
}
