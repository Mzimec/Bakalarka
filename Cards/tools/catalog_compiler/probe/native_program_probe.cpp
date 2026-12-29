#include "rules/card_rules.hpp"
#include <algorithm>
#include <cstdlib>
#include <iostream>
#include <memory>
#include <vector>

namespace {
void require(bool valid, int id, const char* message) {
    if (!valid) {
        std::cerr << "C38 definition " << id << ": " << message << '\n';
        std::exit(EXIT_FAILURE);
    }
}
using Handle=std::unique_ptr<PriorityPosition,decltype(&cards_priority_destroy)>;
auto snapshot(int id, bool battlefield) {
    auto image=std::make_unique<PositionImage>();
    image->life[0]=image->life[1]=20;
    image->turn=2;
    image->main_phase=1;
    image->phase=static_cast<int>(Phase::precombat_main);
    image->menu_flags=MenuFlag::offer_mana;
    image->card_count=9;
    for (int c=0;c<color_count;++c) image->mana[c][0]=12;
    image->cards[0]={id,0,static_cast<int>(battlefield?Zone::battlefield:Zone::hand),0,1,0,no_target,no_target};
    image->cards[0].controlled_since=battlefield?1:0;
    image->cards[1]={static_cast<int>(CardKind::sworn_guardian),0,static_cast<int>(Zone::battlefield),0,1,0,no_target,no_target};
    image->cards[1].controlled_since=1;
    image->library_top[0]=2;
    image->library_top[1]=8;
    for (int i=2;i<9;++i) {
        image->cards[i]={static_cast<int>(CardKind::mountain),i==8?1:0,static_cast<int>(Zone::library),0,1,0,no_target,(i==7||i==8)?no_target:i+1};
    }
    return image;
}
auto menu(PriorityPosition* position) {
    std::vector<PriorityAction> acts(cards_priority_actions(position,nullptr,0));
    cards_priority_actions(position,acts.data(),acts.size());
    return acts;
}
auto import(const PositionImage& image, int id) {
    Handle h(cards_priority_create(&image),cards_priority_destroy);
    require(h!=nullptr,id,"snapshot import");
    return h;
}
void verify_hash(PriorityPosition* p, int id) {
    require(cards_priority_hash(p)==cards_priority_recompute_hash(p),id,"incremental hash");
}

void act(PriorityPosition* p, int id, ActionKind kind, int card=no_target, int target=no_target) {
    auto actions=menu(p);
    auto a=std::find_if(actions.begin(),actions.end(),[&](const auto& action) {
        return action.kind==static_cast<int>(kind) && (card==no_target || action.card==card)
            && (target==no_target || action.target==target);
    });
    require(a!=actions.end() && cards_priority_apply(p,*a),id,"legal action applies");
}
void resolve(PriorityPosition* p,int id) {
    act(p,id,ActionKind::pass);
    act(p,id,ActionKind::pass);
}
bool simple(const cards::Command& c) {
    return !c.condition && !c.layers && c.source_amount==cards::SourceCharacteristic::none
        && (c.op==cards::Op::draw || c.op==cards::Op::gain_life || c.op==cards::Op::modify_target
           || c.op==cards::Op::plus_counter_target);
}
struct Expected {
    int draws=0, life=0, power=0, toughness=0, counters=0, keywords=0;
    void add(const cards::Command& c) {
        if (c.op==cards::Op::draw) draws+=c.amount;
        if (c.op==cards::Op::gain_life) life+=c.amount;
        if (c.op==cards::Op::modify_target) { power+=c.amount; toughness+=c.toughness_delta; keywords|=c.granted_keywords; }
        if (c.op==cards::Op::plus_counter_target) counters+=c.amount;
    }
};
void verify(PriorityPosition* p, PositionImage* image, int id, const Expected& expected) {
    cards_priority_image(p,image);
    require(image->stack_size==0,id,"program resolved");
    require(image->life[0]==20+expected.life && image->life[1]==20,id,"life goes to controller");
    for (int n=0;n<6;++n)
        require(image->cards[n+2].zone==static_cast<int>(n<expected.draws?Zone::hand:Zone::library),id,"controller draw amount");
    require(image->library_top[0]==2+expected.draws,id,"correct library top");
    require(image->library_top[1]==8,id,"opponent library unchanged");
    require(image->cards[1].temporary_power==expected.power && image->cards[1].temporary_toughness==expected.toughness,id,"target stat changes");
    require(image->cards[1].plus_counters==expected.counters,id,"target counters");
    require((image->cards[1].temporary_keywords & expected.keywords)==expected.keywords,id,"granted keywords");
    verify_hash(p,id);
}
void test_spell(int id,const Expected& expected) {
    auto image=snapshot(id,false);
    auto h=import(*image,id);
    auto hash=cards_priority_hash(h.get());
    auto mark=cards_priority_mark(h.get());
    act(h.get(),id,ActionKind::cast,0,1);
    cards_priority_image(h.get(),image.get());
    require(image->stack_size==1 && image->life[0]==20 && image->library_top[0]==2,id,"cast waits for stack resolution");
    resolve(h.get(),id);
    verify(h.get(),image.get(),id,expected);
    require(image->cards[0].zone==static_cast<int>(Zone::graveyard),id,"spell leaves stack");
    require(cards_priority_undo(h.get(),mark) && cards_priority_hash(h.get())==hash,id,"undo spell program");
}
void test_trigger(int id,const Expected& expected) {
    auto image=snapshot(id,false);
    auto h=import(*image,id);
    auto hash=cards_priority_hash(h.get());
    auto mark=cards_priority_mark(h.get());
    act(h.get(),id,ActionKind::cast,0);
    resolve(h.get(),id);
    cards_priority_image(h.get(),image.get());
    require(image->cards[0].zone==static_cast<int>(Zone::battlefield) && image->stack_size==1,id,"entry queues trigger");
    require(image->life[0]==20 && image->library_top[0]==2,id,"trigger waits for stack resolution");
    resolve(h.get(),id);
    verify(h.get(),image.get(),id,expected);
    require(cards_priority_undo(h.get(),mark) && cards_priority_hash(h.get())==hash,id,"undo creature and trigger program");
}
void test_activation(int id,const cards::Activation& activation) {
    auto image=snapshot(id,true);
    auto h=import(*image,id);
    auto mark=cards_priority_mark(h.get());
    auto hash=cards_priority_hash(h.get());
    act(h.get(),id,ActionKind::activate,0,activation.target.type==cards::Target::creature?1:no_target);
    cards_priority_image(h.get(),image.get());
    require(image->stack_size==1 && image->life[0]==20 && image->library_top[0]==2,id,"activation waits on stack");
    require(bool(image->cards[0].tapped)==activation.tap,id,"tap cost paid");
    resolve(h.get(),id);
    Expected expected;
    expected.add(activation.command);
    verify(h.get(),image.get(),id,expected);
    if (activation.command.op==cards::Op::modify_self) {
        require(image->cards[0].temporary_power==activation.command.amount &&
                image->cards[0].temporary_toughness==activation.command.toughness_delta,id,"self adjustment");
    }
    require(cards_priority_undo(h.get(),mark) && cards_priority_hash(h.get())==hash,id,"undo activated program");
}
bool test_static(int id,const cards::StaticRule& rule) {
    int target=0;
    for (int n=1;cards::valid_definition(n);++n) {
        const auto& d=cards::definition(n);
        if (d.effect==cards::Effect::creature && !d.token && d.continuous.empty()
                && (rule.required_subtype==cards::Subtype::none || d.has_subtype(rule.required_subtype))
                && (d.keywords&rule.required_keywords)==rule.required_keywords) { target=n;break; }
    }
    if (!target) return false;
    auto image=snapshot(id,false);
    image->cards[1].kind=target;
    auto inactive=import(*image,id);
    TriggerFacts before{},after{},opposing{};
    require(cards_priority_permanent_facts(inactive.get(),1,&before),id,"baseline characteristics");
    image->cards[0].zone=static_cast<int>(Zone::battlefield);
    image->cards[0].controlled_since=1;
    auto active=import(*image,id);
    require(cards_priority_permanent_facts(active.get(),1,&after),id,"continuous characteristics");
    require(after.power==before.power+rule.power_delta && after.toughness==before.toughness+rule.toughness_delta,id,"continuous stats");
    image->cards[1].owner=1;
    auto other=import(*image,id);
    require(cards_priority_permanent_facts(other.get(),1,&opposing) && opposing.power==before.power && opposing.toughness==before.toughness,id,"continuous controller filter");
    return true;
}

}
int main() {
    int spells=0,triggers=0,activations=0,continuous=0;
    for (int id=1;cards::valid_definition(id);++id) {
        const auto& d=cards::definition(id);
        if (d.effect==cards::Effect::creature && !d.token && d.activations.size()==1 && d.triggers.empty() && d.continuous.empty()) {
            const auto& a=d.activations[0];
            // This fixture puts the source on the battlefield and assumes
            // one instruction and no life payment; C52's capacity probe
            // separately exercises graveyard, life and compound abilities.
            if (!a.mana && !a.requires_sacrifice() && !a.add_x_to_command
                && a.zones==cards::battlefield_zone && !a.exile_self && a.continuation.empty()
                && std::ranges::none_of(a.payments,[](const auto& form){return form.life!=0;})
                && (a.target.type==cards::Target::none || (a.target.type==cards::Target::creature && a.target.relation!=cards::Relation::opposing && !a.target.creature_filter))
                && (simple(a.command) || a.command.op==cards::Op::modify_self)
                && a.command.amount<6 && a.command.toughness_delta>-3) {
                test_activation(id,a); ++activations;
            }
        }
        if (d.effect==cards::Effect::creature && d.continuous.size()==1) {
            const auto& rule=d.continuous[0];
            if (rule.recipient==cards::StaticRecipient::other_own_creatures && !rule.generic_discount
                    && !rule.minimum_life && rule.per_basic_land==Color::count && !rule.characteristic_defining
                    && test_static(id,rule)) ++continuous;
        }
        if (d.effect==cards::Effect::program && d.target.type==cards::Target::creature
            && d.target.relation!=cards::Relation::opposing && !d.target.creature_filter
            && !d.has_target_range() && d.spell_commands.size()>1
            && d.second_target.type==cards::Target::none
            && !d.discard_cost && std::ranges::all_of(d.spell_commands,simple)) {
            Expected expected;
            for (const auto& c:d.spell_commands) expected.add(c);
            if (expected.draws<6 && expected.toughness+expected.counters>-3) {
                test_spell(id,expected); ++spells;
            }
        }
        if (d.effect==cards::Effect::creature && !d.token && d.triggers.size()==1
                && d.triggers[0].event==cards::Event::self_enters && !d.triggers[0].optional
                && d.triggers[0].target.type==cards::Target::none && !d.triggers[0].continuation.empty()) {
            const auto& t=d.triggers[0];
            const auto plain=[](const cards::Command& c){return simple(c) && (c.op==cards::Op::draw || c.op==cards::Op::gain_life);};
            if (plain(t.command) && std::ranges::all_of(t.continuation,plain)) {
                Expected expected;expected.add(t.command);
                for (const auto& c:t.continuation) expected.add(c);
                if (expected.draws<6) { test_trigger(id,expected); ++triggers; }
            }
        }
    }
    require(spells>0 && triggers>0 && activations>0 && continuous>0,0,"expected staged compound programs");
    std::cout << "C38 native programs: " << spells << " compound targeted spells and " << triggers
              << " compound entry triggers, " << activations << " activated programs, " << continuous
              << " continuous modifiers passed (menu, ordered resolution, target/controller separation, hash, undo)\n";
}
