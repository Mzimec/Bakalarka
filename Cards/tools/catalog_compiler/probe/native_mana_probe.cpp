#include "rules/card_rules.hpp"
#include <algorithm>
#include <cstdlib>
#include <iostream>
#include <memory>
#include <vector>

namespace {
void require(bool valid, int id, const char* message) {
    if (!valid) {
        std::cerr << "C37 definition " << id << ": " << message << '\n';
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
    image->card_count=5;
    image->cards[0]={id,0,static_cast<int>(battlefield?Zone::battlefield:Zone::hand),0,1,0,no_target,no_target};
    image->cards[0].controlled_since=battlefield?1:0;
    image->library_top[0]=1;
    image->library_top[1]=4;
    for (int i=1;i<5;++i) {
        image->cards[i]={static_cast<int>(CardKind::mountain),i==4?1:0,static_cast<int>(Zone::library),0,1,0,no_target,(i==3||i==4)?no_target:i+1};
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
void test_mana(int id) {
    const auto& def=cards::definition(id);
    auto image=snapshot(id,true);
    auto h=import(*image,id);
    auto actions=menu(h.get());
    const auto baseline=cards_priority_hash(h.get());
    const auto mark=cards_priority_mark(h.get());
    for (std::size_t n=0;n<def.activations.size();++n) {
        const auto choice=std::find_if(actions.begin(),actions.end(),[&](auto action) {
            return action.card==0 && action.kind==static_cast<int>(ActionKind::activate)
                && cards::activation_index(action.ability)==static_cast<int>(n);
        });
        require(choice!=actions.end(),id,"every mana alternative is legal");
        require(cards_priority_apply(h.get(),*choice),id,"apply mana alternative");
        cards_priority_image(h.get(),image.get());
        require(image->cards[0].tapped && image->stack_size==0,id,"mana taps immediately, no stack");
        for (int c=0;c<color_count;++c)
            require(image->mana[c][0]==(c==static_cast<int>(def.activations[n].mana.color)),id,"one correct mana color");
        verify_hash(h.get(),id);
        require(cards_priority_undo(h.get(),mark) && cards_priority_hash(h.get())==baseline,id,"undo mana");
    }
}
void test_entry(int id) {
    const auto& def=cards::definition(id);
    auto image=snapshot(id,false);
    auto h=import(*image,id);
    const auto baseline=cards_priority_hash(h.get());
    const auto mark=cards_priority_mark(h.get());
    const auto actions=menu(h.get());
    const auto land=std::find_if(actions.begin(),actions.end(),[](auto action){
        return action.kind==static_cast<int>(ActionKind::play_land) && action.card==0;
    });
    require(land!=actions.end() && cards_priority_apply(h.get(),*land),id,"land special action");
    cards_priority_image(h.get(),image.get());
    require(image->cards[0].zone==static_cast<int>(Zone::battlefield),id,"played land enters battlefield");
    require(bool(image->cards[0].tapped)==def.enters_tapped,id,"entry replacement");
    require(image->life[0]==20,id,"entry trigger does not resolve immediately");
    if (def.enters_tapped) {
        for (auto action:menu(h.get()))
            require(action.card!=0 || action.kind!=static_cast<int>(ActionKind::activate),id,"tapped source unavailable");
    }
    if (!def.triggers.empty()) {
        require(image->stack_size==1 && image->stack[0].kind==static_cast<int>(StackKind::triggered),id,"one entry trigger on stack");
        for (int i=0;i<2;++i) {
            auto acts=menu(h.get());
            auto pass=std::find_if(acts.begin(),acts.end(),[](auto a){return a.kind==static_cast<int>(ActionKind::pass);});
            require(pass!=acts.end() && cards_priority_apply(h.get(),*pass),id,"pass to resolve");
        }
        cards_priority_image(h.get(),image.get());
        const auto cmd=def.triggers[0].command;
        require(cmd.op==cards::Op::scry || image->stack_size==0,id,"trigger resolved");
        if (cmd.op==cards::Op::scry) {
            require(image->decision==static_cast<int>(Decision::scry)
                    && image->library_top[0]==1,id,"scry waits for a decision without drawing");
            auto replay=import(*image,id);
            require(cards_priority_hash(replay.get())==cards_priority_hash(h.get()),id,"suspended scry snapshot");
            auto bottom=menu(h.get());
            auto choice=std::find_if(bottom.begin(),bottom.end(),[](auto action){
                return action.kind==static_cast<int>(ActionKind::scry_bottom);
            });
            require(choice!=bottom.end() && cards_priority_apply(h.get(),*choice),id,"scry bottom choice");
            require(cards_priority_apply(replay.get(),*choice) && cards_priority_hash(replay.get())==cards_priority_hash(h.get()),id,"scry replay");
            cards_priority_image(h.get(),image.get());
            require(image->library_top[0]==2 && image->cards[1].zone==static_cast<int>(Zone::library)
                    && image->decision==static_cast<int>(Decision::priority),id,"scry does not draw and changes top");
        }
        if (cmd.op==cards::Op::gain_life) require(image->life[0]==20+cmd.amount,id,"gain-life amount");
        if (cmd.op==cards::Op::draw) {
            for (int i=1;i<=cmd.amount;++i)
                require(image->cards[i].zone==static_cast<int>(Zone::hand),id,"entry draw amount");
            require(image->library_top[0]==cmd.amount+1,id,"draw leaves correct library top");
        }
    }
    verify_hash(h.get(),id);
    require(cards_priority_undo(h.get(),mark) && cards_priority_hash(h.get())==baseline,id,"undo land entry and trigger");
}
}

int main() {
    int lands=0, mana_creatures=0;
    for (int id=1;cards::valid_definition(id);++id) {
        const auto& d=cards::definition(id);
        if (d.activations.empty() || !std::ranges::all_of(d.activations,[](const auto& a){
            return a.mana && a.mana.amount==1 && !a.mana.power_threshold && a.tap;
        })) continue;
        if (d.land() && (d.triggers.empty() || (d.triggers.size()==1
                && d.triggers[0].continuation.empty() &&
                (d.triggers[0].command.op==cards::Op::gain_life ||
                 (d.triggers[0].command.op==cards::Op::draw && d.triggers[0].command.amount<=2) ||
                 (d.triggers[0].command.op==cards::Op::scry && d.triggers[0].command.amount==1))))) {
            test_entry(id);
            test_mana(id);
            ++lands;
        } else if (d.effect==cards::Effect::creature && !d.token && d.triggers.empty()) {
            test_mana(id);
            ++mana_creatures;
        }
    }
    require(lands>0 && mana_creatures>0,0,"expected staged mana fixtures");
    std::cout << "C37 native behavior: " << lands << " explicit lands and "
              << mana_creatures << " mana creatures passed (menu, entry, trigger, mana, hash, undo)\n";
}
