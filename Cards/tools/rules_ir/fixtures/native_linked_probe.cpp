#include "rules/card_rules.hpp"
#include <algorithm>
#include <cstdlib>
#include <iostream>
#include <memory>
#include <sstream>
#include <tuple>
#include <vector>

// The same source is compiled twice, once against the unchanged typed
// reference wrappers and once with the R1 overlay enabled. Only public legal
// actions and observable game outcomes are compared, not internal frame layout.
namespace {
using Handle=std::unique_ptr<PriorityPosition,decltype(&cards_priority_destroy)>;
auto image(PriorityPosition* p) {
    auto x=std::make_unique<PositionImage>();
    cards_priority_image(p,x.get());
    return x;
}
auto load(const PositionImage& x) {
    return Handle(cards_priority_create(&x),cards_priority_destroy);
}
auto key(const PriorityAction& a) {
    return std::tuple(a.kind,a.card,a.ability,a.target,a.second_target,a.cost_card);
}
std::vector<PriorityAction> menu(PriorityPosition* p) {
    std::vector<PriorityAction> out(cards_priority_actions(p,nullptr,0));
    cards_priority_actions(p,out.data(),out.size());
    std::sort(out.begin(),out.end(),[](auto a,auto b){return key(a)<key(b);});
    return out;
}
auto board(int id,Zone zone,bool orphan_token=false) {
    auto x=std::make_unique<PositionImage>();
    x->turn=2;x->main_phase=1;x->phase=static_cast<int>(Phase::precombat_main);
    x->life[0]=x->life[1]=20;
    x->menu_flags=MenuFlag::offer_mana;
    x->random_seed=12345;
    for(int c=0;c<color_count;++c)x->mana[c][0]=6;
    int slot=0;
    auto card=[&](int kind,int owner,Zone where,int next=no_target) {
        auto& row=x->cards[slot++];
        row={kind,owner,static_cast<int>(where),0,1,0,no_target,next};
        if(where==Zone::battlefield)row.controlled_since=1;
    };
    auto add=[&](CardKind kind,int owner,Zone where,int next=no_target) {
        card(static_cast<int>(kind),owner,where,next);
    };
    card(id,0,zone);
    add(CardKind::sworn_guardian,0,Zone::battlefield);
    add(CardKind::serra_angel,0,Zone::battlefield);
    add(CardKind::sworn_guardian,1,Zone::battlefield);
    add(CardKind::sentinel_spider,1,Zone::battlefield);
    add(CardKind::mountain,0,Zone::battlefield);
    add(CardKind::plains,1,Zone::battlefield);
    add(CardKind::sworn_guardian,0,Zone::graveyard);
    add(CardKind::mountain,0,Zone::graveyard);
    add(CardKind::sworn_guardian,1,Zone::graveyard);
    add(CardKind::shock,0,Zone::hand);
    add(CardKind::mountain,0,Zone::hand);
    add(CardKind::shock,1,Zone::hand);
    add(CardKind::goblin_gang_leader,0,Zone::battlefield);
    add(CardKind::moltensteel_dragon,1,Zone::battlefield);
    add(CardKind::colossal_majesty,1,Zone::battlefield);
    for(int who=0;who<2;++who) {
        x->library_top[who]=slot;
        for(int i=0;i<12;++i)
            add(i%3==0?CardKind::mountain:i%3==1?CardKind::sworn_guardian:CardKind::shock,
                who,Zone::library,i==11?no_target:slot+1);
    }
    // A reachable token state includes the source capable of producing it in
    // the physical roster. An artificial orphan token can be tested separately.
    bool producer_added=false;
    if(cards::definition(id).token&&!orphan_token) {
        for(int candidate=1;candidate<static_cast<int>(CardKind::count);++candidate) {
            const auto& d=cards::definition(candidate);
            if(d.token)continue;
            if(d.any_command([&](cards::Command cmd){
                bool creates=false;
                cmd.for_each_created_token([&](int kind){creates|=kind==id;});
                return creates;
            })) {
                card(candidate,0,Zone::graveyard);
                producer_added=true;
                break;
            }
        }
    }
    x->card_count=slot;
    if(zone==Zone::battlefield) {
        for(const auto& e:cards::definition(id).entry_rules)
            if(!e.condition)x->cards[0].plus_counters+=e.plus_counters;
        if(cards::definition(id).effect==cards::Effect::aura)x->cards[0].attached_to=1;
    }
    // Tokens must occupy the reusable suffix, not a physical-deck slot.
    if(cards::definition(id).token) {
        const int last=x->card_count-1;
        std::swap(x->cards[0],x->cards[last]);
        if(!producer_added) x->cards[last-1].next_in_library=0;
    }
    return x;
}
bool snapshot_ok(PriorityPosition* p) {
    const auto h=cards_priority_hash(p);
    if(h!=cards_priority_recompute_hash(p)){std::cerr<<"incremental_hash_failed\n";return false;}
    auto x=image(p);
    auto copy=load(*x);
    if(!copy)std::cerr<<"reimport_failed: card_count="<<x->card_count<<" stack="<<x->stack_size<<" decision="<<x->decision<<'\n';
    else if(cards_priority_hash(copy.get())!=h)std::cerr<<"reimport_hash_failed: card_count="<<x->card_count<<" stack="<<x->stack_size<<" decision="<<x->decision<<'\n';
    return copy&&cards_priority_hash(copy.get())==h;
}
std::string outcome(PriorityPosition* p) {
    const auto x=image(p);
    std::ostringstream s;
    s<<x->life[0]<<':'<<x->life[1]<<':'<<x->closed<<':'<<x->card_count<<':'<<x->stack_size;
    for(int color=0;color<color_count;++color)for(int who=0;who<2;++who)s<<':'<<x->mana[color][who];
    s<<':'<<x->library_top[0]<<':'<<x->library_top[1]<<':'<<x->random_cursor;
    for(int i=0;i<x->card_count;++i) {
        const auto& c=x->cards[i];
        s<<'/'<<c.kind<<':'<<c.owner<<':'<<c.zone<<':'<<c.tapped<<':'<<c.damage<<':'<<c.attached_to
            <<':'<<c.next_in_library<<':'<<c.plus_counters<<':'<<c.skip_untap<<':'<<c.control_changed<<':'<<c.copied_kind;
        if(c.zone==static_cast<int>(Zone::battlefield)) {
            TriggerFacts f{};
            if(!cards_priority_permanent_facts(p,i,&f)) return "invalid_permanent";
            s<<':'<<f.power<<':'<<f.toughness<<':'<<f.keywords<<':'<<f.types;
        }
    }
    // Compare delayed game rules as well as current board characteristics.
    for(const auto& d:x->delayed_batches)if(d.state)s<<"/delay:"<<d.state<<':'<<static_cast<int>(d.action)<<':'<<d.count;
    return s.str();
}
std::string drain(PriorityPosition* p,int& steps) {
    for(;steps<120;++steps) {
        if(!snapshot_ok(p)) return "snapshot_or_hash";
        auto x=image(p);
        if(x->closed!=static_cast<int>(Stop::running))return "ok";
        if(x->decision==static_cast<int>(Decision::priority)&&!x->stack_size&&!x->pending_size
            &&!x->semantic.definition&&!x->resolving_card)return "ok";
        auto actions=menu(p);
        if(actions.empty())return "empty_menu";
        auto a=actions.begin();
        if(x->decision==static_cast<int>(Decision::priority))
            a=std::find_if(actions.begin(),actions.end(),[](auto row){return row.kind==static_cast<int>(ActionKind::pass);});
        if(a==actions.end()||!cards_priority_apply(p,*a))return "apply_failed";
    }
    return "step_limit";
}
void scenario(const PositionImage& start,int id,Zone zone,const PriorityAction& action,bool death=false) {
    auto p=load(start);
    std::cout<<id<<','<<static_cast<int>(zone)<<','<<(death?-1:action.kind)<<','<<action.ability<<','<<action.target<<','
             <<action.second_target<<','<<action.cost_card<<','<<std::flush;
    if(!p) {std::cout<<"import_failed,0,\n";return;}
    auto hash=cards_priority_hash(p.get()),mark=cards_priority_mark(p.get());
    bool ok=death?cards_priority_move_card(p.get(),cards::definition(id).token?start.card_count-1:0,Zone::graveyard):cards_priority_apply(p.get(),action);
    int steps=0;
    auto status=ok?drain(p.get(),steps):"initial_apply_failed";
    auto result=status=="ok"?outcome(p.get()):"";
    if(!cards_priority_undo(p.get(),mark)||cards_priority_hash(p.get())!=hash||!snapshot_ok(p.get()))status="undo_failed";
    std::cout<<status<<','<<steps<<','<<result<<'\n'<<std::flush;
}
void scan(int id,Zone zone,bool orphan_token=false) {
    auto x=board(id,zone,orphan_token);
    auto p=load(*x);
    if(!p){std::cout<<id<<','<<static_cast<int>(zone)<<",-2,0,-1,-1,-1,import_failed,0,\n";return;}
    auto actions=menu(p.get());
    const int source=cards::definition(id).token?x->card_count-1:0;
    int cases=0,per_form=0,prev_kind=-1,prev_ability=-1;
    for(auto a:actions) {
        if(a.card!=source || (a.kind!=static_cast<int>(ActionKind::cast)
            &&a.kind!=static_cast<int>(ActionKind::play_land)
            &&a.kind!=static_cast<int>(ActionKind::activate)
            &&a.kind!=static_cast<int>(ActionKind::tap_mana)))continue;
        if(a.kind!=prev_kind||a.ability!=prev_ability) {
            per_form=0;prev_kind=a.kind;prev_ability=a.ability;
        }
        // Two representative bindings for each mode/payment, bounded across
        // variable X/range cases. Deterministic across both builds.
        if(per_form++>=2)continue;
        scenario(*x,id,zone,a);
        if(++cases==16)break;
    }
    if(!cases&&zone==Zone::hand&&cards::definition(id).target.type==cards::Target::spell) {
        // The printed target filter may require a creature or a noncreature
        // spell. Try both, each cast using the actual legal action menu.
        for(int variant=0;variant<2&&!cases;++variant) {
            auto setup=board(id,zone);
            setup->active=setup->priority=1;
            for(int c=0;c<color_count;++c)setup->mana[c][1]=4;
            setup->cards[12].kind=static_cast<int>(variant?CardKind::sworn_guardian:CardKind::shock);
            auto opponent=load(*setup);
            if(!opponent)continue;
            auto choices=menu(opponent.get());
            auto cast=std::find_if(choices.begin(),choices.end(),[](auto a){return a.card==12&&a.kind==static_cast<int>(ActionKind::cast);});
            if(cast==choices.end()||!cards_priority_apply(opponent.get(),*cast))continue;
            auto after=menu(opponent.get());
            if(cards_priority_actor(opponent.get())==1) {
                auto pass=std::find_if(after.begin(),after.end(),[](auto a){return a.kind==static_cast<int>(ActionKind::pass);});
                if(pass==after.end()||!cards_priority_apply(opponent.get(),*pass))continue;
            }
            auto reply=menu(opponent.get());
            for(auto a:reply)if(a.card==0&&a.kind==static_cast<int>(ActionKind::cast)) {
                scenario(*image(opponent.get()),id,zone,a);
                if(++cases==2)break;
            }
        }
    }
    if(!cases)std::cout<<id<<','<<static_cast<int>(zone)<<",-2,0,-1,-1,-1,no_source_action,0,\n";
}
}
int main(int argc,char** argv) {
    const bool orphan=argc>3&&std::string_view(argv[3])=="orphan";
    const int first=argc>1?std::atoi(argv[1]):1;
    const int last=argc>2?std::atoi(argv[2]):static_cast<int>(CardKind::count)-1;
    int linked=0;
    for(const auto& def:cards::catalog)def.any_command([&](cards::Command c){linked+=c.semantic!=nullptr;return false;});
    std::cerr<<"semantic_bodies="<<linked<<" definitions="<<cards::catalog.size()<<'\n';
#ifdef CARDS_R1_LINKED_CATALOG
    if(!linked)return 2;
#else
    if(linked)return 2;
#endif
    std::cout<<"id,zone,action,payment,target,second,cost,status,steps,outcome\n";
    for(int id=first;id<=last&&cards::valid_definition(id);++id) {
        const auto& d=cards::definition(id);
        if(!d.token)scan(id,Zone::hand);
        if(!d.activations.empty()) {
            if(d.land()||d.effect==cards::Effect::creature||d.artifact||d.enchantment())scan(id,Zone::battlefield,orphan);
            if(std::any_of(d.activations.begin(),d.activations.end(),[](auto a){return a.zones&cards::zone_bit(Zone::graveyard);}))
                scan(id,Zone::graveyard);
        }
        if(d.effect==cards::Effect::creature&&std::any_of(d.triggers.begin(),d.triggers.end(),[](auto t){return t.event==cards::Event::self_dies;}))
            scenario(*board(id,Zone::battlefield),id,Zone::battlefield,{},true);
    }
}
