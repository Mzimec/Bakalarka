#include "model/encoder.hpp"
#include "rules/card_rules.hpp"
#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>
#include <iterator>
#include <vector>
#include <cstdlib>
namespace {
void require(bool ok,const char* why){if(!ok){std::cerr<<why<<"\n";std::exit(1);}}
constexpr std::uint32_t hidden = 8;
void write_model(const std::filesystem::path& path, std::uint32_t flags, bool contextual = false) {
    // CARDPV09, schema-5 semantic evaluator. Deliberately use nonzero,
    // deterministic synthetic weights: this tests inference, not strength.
    constexpr std::uint32_t schema = 5, pooling = 1;
    constexpr std::size_t widths[] = {72 + 13 * (hidden + 1),
        36 + 3 * hidden, 336, 139 + hidden, 305 + 2 * hidden, 296 + 3 * hidden};
    std::size_t size = 2 * hidden + 1 + hidden * hidden;
    for (auto width : widths) size += (width + 1) * hidden;
    std::ofstream out(path, std::ios::binary);
    out.write(contextual ? "CARDPV10" : "CARDPV09", 8);
    for (auto word : {hidden, flags, schema, pooling})
        out.write(reinterpret_cast<const char*>(&word), sizeof(word));
    if (contextual) {
        const std::uint32_t context = 2; // entity-mean stack context
        out.write(reinterpret_cast<const char*>(&context), sizeof(context));
    }
    for (std::size_t i = 0; i < size; ++i) {
        const double weight = (static_cast<int>(i % 23) - 11) * 0.001;
        out.write(reinterpret_cast<const char*>(&weight), sizeof(weight));
    }
    out.close();
    require(bool(out), "write synthetic model");
}
int checked=0, actions_checked=0, source_actions=0, new_checked=0, new_actions=0, new_source_actions=0;
int legacy_failures=0;
// The installed baseline contains rules-only choice definitions without
// a semantic action recipe. Do not mask an unexpected new failure.
constexpr int known_legacy_gaps[]{95,96,97,98,101,104,112,113};
void scan(PooledModel* model,int id,Zone zone){
    auto image=std::make_unique<PositionImage>();
    image->turn=2;image->main_phase=1;image->phase=static_cast<int>(Phase::precombat_main);
    image->life[0]=image->life[1]=20;image->menu_flags=MenuFlag::offer_mana;
    image->card_count=7;
    for(int c=0;c<color_count;++c)image->mana[c][0]=4;
    image->cards[0]={id,0,static_cast<int>(zone),0,1,0,no_target,no_target};
    // A printed 0/0 with intrinsic counters cannot be imported as a bare
    // battlefield object. Seed the unconditional entry counters in the
    // synthetic menu fixture; real entry is exercised by the behavior probes.
    if (zone==Zone::battlefield) {
        for (const auto& entry:cards::definition(id).entry_rules)
            if (!entry.condition) image->cards[0].plus_counters+=entry.plus_counters;
    }
    image->cards[1]={static_cast<int>(CardKind::sworn_guardian),0,static_cast<int>(Zone::battlefield),0,1,0,no_target,no_target};
    image->cards[2]={static_cast<int>(CardKind::sworn_guardian),1,static_cast<int>(Zone::battlefield),0,1,0,no_target,no_target};
    for(int i=3;i<7;++i)image->cards[i]={static_cast<int>(CardKind::mountain),i==6?1:0,static_cast<int>(Zone::library),0,1,0,no_target,(i==5||i==6)?no_target:i+1};
    image->library_top[0]=3;image->library_top[1]=6;
    std::unique_ptr<PriorityPosition,decltype(&cards_priority_destroy)> p(cards_priority_create(image.get()),cards_priority_destroy);
    if (!p) std::cerr<<"Unable to import definition "<<id<<" zone "<<static_cast<int>(zone)<<"\n";
    require(bool(p),"create position");
    std::vector<PriorityAction> acts(cards_priority_actions(p.get(),nullptr,0));
    require(!acts.empty(),"empty menu");
    cards_priority_actions(p.get(),acts.data(),acts.size());
    std::vector<double> logits(acts.size());double value=0;
    if(!(cards_native_predict(model,p.get(),nullptr,acts.data(),acts.size(),logits.data(),&value)
            &&std::isfinite(value)&&std::all_of(logits.begin(),logits.end(),[](double x){return std::isfinite(x);}))) {
        require(std::find(std::begin(known_legacy_gaps),std::end(known_legacy_gaps),id)!=std::end(known_legacy_gaps),"unexpected semantic menu failure");
        std::cout<<"Known legacy semantic recipe gap: ID "<<id<<" zone "<<static_cast<int>(zone)<<" actions "<<acts.size()<<"\n";
        ++legacy_failures;return;
    }
    ++checked;actions_checked+=acts.size();
    if(id>113){++new_checked;new_actions+=acts.size();}
    auto a=std::find_if(acts.begin(),acts.end(),[](auto action){return action.card==0&&(action.kind==static_cast<int>(ActionKind::cast)||action.kind==static_cast<int>(ActionKind::play_land)||action.kind==static_cast<int>(ActionKind::activate)||action.kind==static_cast<int>(ActionKind::tap_mana));});
    if(a!=acts.end()){
        auto mark=cards_priority_mark(p.get());auto hash=cards_priority_hash(p.get());
        require(cards_priority_apply(p.get(),*a),"legal source action applies");
        require(cards_priority_hash(p.get())==cards_priority_recompute_hash(p.get()),"incremental hash");
        require(cards_priority_undo(p.get(),mark)&&cards_priority_hash(p.get())==hash,"action undo");
        ++source_actions;
        if(id>113)++new_source_actions;
    }
}
}
int main(){
    write_model("c52_selected_smoke.bin",64|32|16,true);
    std::unique_ptr<PooledModel,decltype(&cards_pooled_model_destroy)> model(cards_pooled_model_load("c52_selected_smoke.bin"),cards_pooled_model_destroy);
    std::filesystem::remove("c52_selected_smoke.bin");require(bool(model),"model loads");
    int n=0;for(int id=1;cards::valid_definition(id);++id){
        const auto& d=cards::definition(id);
        if(d.token)continue;

        scan(model.get(),id,Zone::hand);++n;
        if(!d.activations.empty()||d.land()){
            scan(model.get(),id,Zone::battlefield);
        }
        if(std::any_of(d.activations.begin(),d.activations.end(),[](const auto& a){return a.zones&cards::zone_bit(Zone::graveyard);})){
            scan(model.get(),id,Zone::graveyard);
        }
    }
    require(n>110 && new_checked>0,"expected expanded real catalog");
    std::cout<<"New candidate menus: "<<new_checked<<"; actions scored: "<<new_actions<<"; source actions applied and undone: "<<new_source_actions<<"\n";
    std::cout<<"Known legacy inference failures: "<<legacy_failures<<" menu(s)\n";
    std::cout<<n<<" non-token definitions; "<<checked<<" menus; "<<actions_checked<<" actions scored; "<<source_actions<<" source actions applied and undone\n";
}
