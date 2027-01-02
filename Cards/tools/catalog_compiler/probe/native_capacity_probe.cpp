#include "model/encoder.hpp"
#include "engine/priority_state.hpp"
#include <cmath>
#include <filesystem>
#include <fstream>
#include <string_view>

// Reuse the same public-action, snapshot and undo assertions as C43.
#define main c43_token_probe_main
#include "native_token_probe.cpp"
#undef main

namespace {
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
struct Visit {
    std::size_t count;
    int high_cast = -1;
    bool called = false;
    bool counter_branch = false;
};
void visit(void* raw, const PolicyValueBatch* batch, const double* embeddings, std::size_t h) {
    auto& result = *static_cast<Visit*>(raw);
    require(h == hidden && embeddings && batch->groups == 12
            && batch->states.width == 72 && batch->actions.width == 36
            && batch->entities.width == 139 && batch->relations.width == 305
            && batch->arguments.width == 296 && batch->actions.count == result.count,
            "semantic feature ABI unchanged");
    bool has_semantics = false;
    for (std::size_t i = 0; i < batch->entities.count; ++i) {
        const auto bundle = batch->entities.bundle[i];
        if (bundle < 0) continue;
        require(static_cast<std::size_t>(bundle) < batch->bundles, "valid semantic bundle reference");
        std::size_t rows = 0;
        require(cards_entity_semantic_bundle(bundle, nullptr, 0, &rows), "raw bundle lookup");
        if (!rows) continue;
        std::vector<double> features(rows * 336);
        require(cards_entity_semantic_bundle(bundle, features.data(), rows, &rows), "raw semantic rows for training");
        has_semantics = has_semantics || std::any_of(features.begin(), features.end(), [](double v){return v != 0;});
    }
    require(has_semantics, "nonempty projected semantics in decision");
    if (result.high_cast >= 0) {
        const auto i = result.high_cast;
        const auto bundle = batch->actions.bundle[i];
        const auto source = batch->actions.source[i];
        require(bundle > 0 && static_cast<std::size_t>(bundle) < batch->bundles
                && source >= 0 && static_cast<std::size_t>(source) < batch->entities.count,
                "high-ID cast has semantic action and source entity");
        std::size_t rows = 0;
        require(cards_entity_semantic_bundle(bundle,nullptr,0,&rows) && rows,
                "high-ID cast has raw semantic rows");
        std::vector<double> raw(rows * 336);
        require(cards_entity_semantic_bundle(bundle,raw.data(),rows,&rows)
                && std::any_of(raw.begin(),raw.end(),[](double v){return v != 0;}),
                "high-ID cast semantic recipe not empty");
    }
    if (result.counter_branch) {
        require(batch->actions.count==2,"C64 two branch action rows");
        for (std::size_t i=0;i<batch->actions.count;++i)
            require(batch->actions.bundle[i]>0 && batch->actions.source[i]>=0,
                    "C64 branch links resolving source and trigger semantic bundle");
    }
    result.called = true;
}
void predict(PooledModel* model, PriorityPosition* position) {
    std::vector<PriorityAction> acts(cards_priority_actions(position,nullptr,0));
    require(!acts.empty(), "legal decision menu");
    cards_priority_actions(position,acts.data(),acts.size());
    Visit check{acts.size()};
    const auto image = read(position);
    check.counter_branch = image->decision==static_cast<int>(Decision::optional_effect)
        && image->resolving_card>0
        && image->cards[image->resolving_card-1].kind==static_cast<int>(CardKind::c64_probe_prefix);
    for (std::size_t i = 0; i < acts.size(); ++i)
        if (acts[i].kind == static_cast<int>(ActionKind::cast) && acts[i].card >= 0
                && image->cards[acts[i].card].kind > 336)
            check.high_cast = static_cast<int>(i);
    require(cards_visit_entity_features(model,position,nullptr,acts.data(),acts.size(),visit,&check)
            && check.called, "public feature extraction");
    std::vector<double> logits(acts.size());
    double value = 0;
    require(cards_native_predict(model,position,nullptr,acts.data(),acts.size(),logits.data(),&value)
            && std::isfinite(value) && std::all_of(logits.begin(),logits.end(),[](double v){return std::isfinite(v);}),
            "finite policy and value on high-ID position");
}
TriggerFacts facts(PriorityPosition* p, int card) {
    TriggerFacts f{};
    require(cards_priority_permanent_facts(p,card,&f),"C51 evaluated permanent");
    return f;
}
auto c51_fixture(CardKind source, bool in_play) {
    auto img=fixture(source);
    if(in_play) img->cards[0].zone=static_cast<int>(Zone::battlefield);
    img->cards[1]={static_cast<int>(CardKind::c45_probe_cat),0,static_cast<int>(Zone::battlefield),0,1,0,no_target,no_target};
    img->library_top[0]=2;
    img->card_count=5;
    img->cards[4]={static_cast<int>(CardKind::c45_probe_cat),1,static_cast<int>(Zone::battlefield),0,1,0,no_target,no_target};
    return img;
}
void c51_action(PriorityPosition* p, ActionKind k, int card, int target, int cost=no_target) {
    std::vector<PriorityAction> acts(cards_priority_actions(p,nullptr,0));
    cards_priority_actions(p,acts.data(),acts.size());
    auto chosen=std::find_if(acts.begin(),acts.end(),[&](auto a){
        return a.kind==static_cast<int>(k)&&a.card==card&&a.target==target&&a.cost_card==cost;
    });
    require(chosen!=acts.end()&&cards_priority_apply(p,*chosen),"C51 bound action");
}
void c51_primitives(PooledModel* semantic, PooledModel* contextual) {
    const auto battlefield=static_cast<int>(Zone::battlefield);
    const auto graveyard=static_cast<int>(Zone::graveyard);
    auto img=c51_fixture(CardKind::c51_probe_shared,false);
    auto p=load(*img);
    auto mark=cards_priority_mark(p.get());auto hash=cards_priority_hash(p.get());
    predict(semantic,p.get());predict(contextual,p.get());
    act(p.get(),ActionKind::cast,0);resolve(p.get());
    require(read(p.get())->cards[0].zone==battlefield,"C51 enchantment resolves");
    require(facts(p.get(),1).power==3&&(facts(p.get(),1).keywords&cards::trample)
        && facts(p.get(),4).power==2&&!(facts(p.get(),4).keywords&cards::trample),"C51 shared stat/keyword only on matching friendly recipients");
    predict(semantic,p.get());verify(p.get());
    require(cards_priority_move_card(p.get(),0,Zone::graveyard),"C51 remove shared grant source");
    require(facts(p.get(),1).power==2&&!(facts(p.get(),1).keywords&cards::trample),"C51 source removal withdraws grant");
    require(cards_priority_undo(p.get(),mark)&&cards_priority_hash(p.get())==hash,"C51 shared grant undo");

    img=c51_fixture(CardKind::c51_probe_counter,true);
    auto q=load(*img);
    require(!(facts(q.get(),0).keywords&cards::flying),"C51 threshold initially false");
    img->cards[0].plus_counters=2;
    q=load(*img);
    require((facts(q.get(),0).keywords&cards::flying)&&!(facts(q.get(),1).keywords&cards::flying),"C51 source threshold true only for source");
    verify(q.get());

    img=c51_fixture(CardKind::c51_probe_aura,false);
    p=load(*img);mark=cards_priority_mark(p.get());hash=cards_priority_hash(p.get());
    predict(semantic,p.get());predict(contextual,p.get());
    c51_action(p.get(),ActionKind::cast,0,1);resolve(p.get());
    require(read(p.get())->cards[0].attached_to==1&&read(p.get())->stack_size==1
        && facts(p.get(),1).power==4&&(facts(p.get(),1).keywords&cards::flying),"C51 aura attaches and triggers");
    require(!read(p.get())->cards[1].tapped,"C51 entry trigger not premature");
    resolve(p.get());require(read(p.get())->cards[1].tapped,"C51 attached recipient tapped on resolution");
    verify(p.get());predict(semantic,p.get());
    require(cards_priority_move_card(p.get(),0,Zone::graveyard),"C51 remove aura");
    require(facts(p.get(),1).power==2&&!(facts(p.get(),1).keywords&cards::flying),"C51 aura grant expires");
    require(cards_priority_undo(p.get(),mark)&&cards_priority_hash(p.get())==hash,"C51 aura undo");

    img=c51_fixture(CardKind::c51_probe_sacrifice,true);
    p=load(*img);mark=cards_priority_mark(p.get());hash=cards_priority_hash(p.get());
    predict(semantic,p.get());predict(contextual,p.get());
    c51_action(p.get(),ActionKind::activate,0,4,0);
    require(read(p.get())->cards[0].zone==graveyard&&read(p.get())->cards[4].zone==battlefield
        && read(p.get())->stack_size==1,"C51 sacrifice paid before resolution");
    predict(semantic,p.get());resolve(p.get());
    require(read(p.get())->cards[4].zone==graveyard,"C51 activation resolved targeted removal");
    verify(p.get());
    require(cards_priority_undo(p.get(),mark)&&cards_priority_hash(p.get())==hash,"C51 sacrifice undo");
    std::cout<<"C51: shared static grants, counter condition, aura attachment/trigger, sacrifice cost and semantic inference passed\n";
}

void c52_primitives(PooledModel* semantic, PooledModel* contextual) {
    auto img=fixture(CardKind::c52_probe_hybrid);
    // Only blue mana: the last printed hybrid form, never the default white form.
    for(auto& color:img->mana) color[0]=0;
    img->mana[static_cast<int>(Color::blue)][0]=2;
    auto p=load(*img);
    auto mark=cards_priority_mark(p.get());auto hash=cards_priority_hash(p.get());
    predict(semantic,p.get());predict(contextual,p.get());
    act(p.get(),ActionKind::cast,0);
    require(read(p.get())->mana[static_cast<int>(Color::blue)][0]==0,"C52 hybrid payment consumed");
    predict(semantic,p.get());resolve(p.get());
    require(read(p.get())->life[0]==22&&read(p.get())->cards[1].zone==static_cast<int>(Zone::hand),"C52 hybrid compound spell");
    verify(p.get());require(cards_priority_undo(p.get(),mark)&&cards_priority_hash(p.get())==hash,"C52 hybrid undo");

    img=fixture(CardKind::c52_probe_draw_two);
    img->card_count=6;
    img->cards[4]={static_cast<int>(CardKind::c52_probe_draw),0,static_cast<int>(Zone::battlefield),0,1,0,no_target,no_target};
    img->cards[5]={static_cast<int>(CardKind::c52_probe_history),0,static_cast<int>(Zone::battlefield),0,1,0,no_target,no_target};
    p=load(*img);mark=cards_priority_mark(p.get());hash=cards_priority_hash(p.get());
    require(facts(p.get(),5).power==2,"C52 history initially false");
    predict(semantic,p.get());act(p.get(),ActionKind::cast,0);resolve(p.get());
    require(read(p.get())->stack_size==1&&read(p.get())->life[0]==20,"C52 second draw exactly one trigger");
    verify(p.get());predict(contextual,p.get());resolve(p.get());
    require(read(p.get())->life[0]==23&&facts(p.get(),5).power==4,"C52 life history updates on resolution");
    require(read(p.get())->history.spells_cast[0] != 0,"C52 cast history recorded");
    require(cards_priority_move_card(p.get(),4,Zone::graveyard),"C52 move creature to graveyard");
    require(read(p.get())->history.creatures_died != 0,"C52 death recorded even without death observers");
    verify(p.get());require(cards_priority_undo(p.get(),mark)&&cards_priority_hash(p.get())==hash,"C52 history undo");

    img=fixture(CardKind::c52_probe_history);
    img->cards[0].zone=static_cast<int>(Zone::battlefield);
    p=load(*img);mark=cards_priority_mark(p.get());hash=cards_priority_hash(p.get());
    resolve(p.get());resolve(p.get());
    require(read(p.get())->decision==static_cast<int>(Decision::attackers),"C52 attacker declaration");
    act(p.get(),ActionKind::attack,0);
    require(read(p.get())->history.attack_groups[0] != 0,"C52 attack history recorded");
    verify(p.get());
    for(int n=0;n<32&&read(p.get())->turn==2;++n)act(p.get(),ActionKind::pass);
    require(read(p.get())->turn>2&&read(p.get())->history.attack_groups[0] == 0,"C52 history reset next turn");
    verify(p.get());require(cards_priority_undo(p.get(),mark)&&cards_priority_hash(p.get())==hash,"C52 turn history undo");

    img=c51_fixture(CardKind::c52_probe_activate,true);
    for(auto& color:img->mana) color[0]=0;
    img->mana[static_cast<int>(Color::blue)][0]=1;
    p=load(*img);mark=cards_priority_mark(p.get());hash=cards_priority_hash(p.get());
    predict(semantic,p.get());predict(contextual,p.get());
    c51_action(p.get(),ActionKind::activate,0,4);
    require(read(p.get())->life[0]==19&&read(p.get())->cards[0].tapped&&read(p.get())->cards[4].plus_counters==0,"C52 tap, hybrid and life costs up front");
    verify(p.get());predict(contextual,p.get());resolve(p.get());
    require(read(p.get())->cards[4].plus_counters==1&&read(p.get())->cards[4].tapped&&read(p.get())->life[0]==22,"C52 sequential activation");
    verify(p.get());require(cards_priority_undo(p.get(),mark)&&cards_priority_hash(p.get())==hash,"C52 activation undo");
    img->main_phase=0;img->phase=static_cast<int>(Phase::upkeep);
    p=load(*img);
    std::vector<PriorityAction> acts(cards_priority_actions(p.get(),nullptr,0));
    cards_priority_actions(p.get(),acts.data(),acts.size());
    require(std::none_of(acts.begin(),acts.end(),[](auto a){return a.kind==static_cast<int>(ActionKind::activate)&&a.card==0;}),"C52 sorcery timing enforced");

    img=c51_fixture(CardKind::c52_probe_exile,false);
    img->cards[0].zone=static_cast<int>(Zone::graveyard);
    p=load(*img);mark=cards_priority_mark(p.get());hash=cards_priority_hash(p.get());
    predict(semantic,p.get());act(p.get(),ActionKind::activate,0);
    require(read(p.get())->cards[0].zone==static_cast<int>(Zone::exile)&&read(p.get())->stack_size==1,"C52 graveyard exile payment");
    verify(p.get());predict(contextual,p.get());resolve(p.get());
    require(read(p.get())->life[0]==23,"C52 exiled source activation resolves");
    verify(p.get());require(cards_priority_undo(p.get(),mark)&&cards_priority_hash(p.get())==hash,"C52 graveyard undo");

    img=c51_fixture(CardKind::c52_probe_sacrifice,true);
    p=load(*img);mark=cards_priority_mark(p.get());hash=cards_priority_hash(p.get());
    predict(semantic,p.get());c51_action(p.get(),ActionKind::activate,0,no_target,0);
    require(read(p.get())->cards[0].zone==static_cast<int>(Zone::graveyard),"C52 tap and self sacrifice paid");
    resolve(p.get());require(read(p.get())->life[0]==22,"C52 sacrifice resolution");
    verify(p.get());require(cards_priority_undo(p.get(),mark)&&cards_priority_hash(p.get())==hash,"C52 sacrifice undo");
    std::cout<<"C52: hybrid payments, second draw, turn history, compound activation, timing, graveyard exile and tap/sacrifice passed\n";
}

}
void c53_primitives(PooledModel* semantic, PooledModel* contextual) {
    const auto battlefield=static_cast<int>(Zone::battlefield);
    const auto graveyard=static_cast<int>(Zone::graveyard);
    const auto exile=static_cast<int>(Zone::exile);
    const auto hand=static_cast<int>(Zone::hand);
    auto img=fixture(CardKind::c53_probe_discount);
    for(auto& color:img->mana) color[0]=0;
    img->mana[static_cast<int>(Color::blue)][0]=3; // {2}{U} after two discounts
    img->card_count=7;
    img->cards[4]={static_cast<int>(CardKind::c45_probe_cat),0,graveyard,0,1,0,no_target,no_target};
    img->cards[5]={static_cast<int>(CardKind::c45_probe_cat),0,exile,0,1,0,no_target,no_target};
    img->cards[6]={static_cast<int>(CardKind::c45_probe_cat),1,graveyard,0,1,0,no_target,no_target};
    auto p=load(*img);
    auto mark=cards_priority_mark(p.get());auto hash=cards_priority_hash(p.get());
    predict(semantic,p.get());predict(contextual,p.get());
    act(p.get(),ActionKind::cast,0);
    require(read(p.get())->mana[static_cast<int>(Color::blue)][0]==0,"C53 own graveyard and exile discounts, not opponent");
    resolve(p.get());verify(p.get());
    require(cards_priority_undo(p.get(),mark)&&cards_priority_hash(p.get())==hash,"C53 discount undo");
    img->cards[5].zone=hand;
    p=load(*img);
    std::vector<PriorityAction> acts(cards_priority_actions(p.get(),nullptr,0));
    cards_priority_actions(p.get(),acts.data(),acts.size());
    require(std::none_of(acts.begin(),acts.end(),[](auto a){return a.kind==static_cast<int>(ActionKind::cast)&&a.card==0;}),"C53 insufficient mana without both discounts");

    img=c51_fixture(CardKind::c53_probe_power_cost,false);
    for(auto& color:img->mana) color[0]=0;
    img->mana[static_cast<int>(Color::green)][0]=3; // friendly 2 power
    p=load(*img);mark=cards_priority_mark(p.get());hash=cards_priority_hash(p.get());
    act(p.get(),ActionKind::cast,0);
    require(read(p.get())->mana[static_cast<int>(Color::green)][0]==0,"C53 sum of own current creature power");
    resolve(p.get());verify(p.get());
    require(cards_priority_undo(p.get(),mark)&&cards_priority_hash(p.get())==hash,"C53 power discount undo");

    img=fixture(CardKind::c53_probe_entry);
    for(int condition=0;condition<2;++condition) {
        img->history.life_lost[1]=condition ? 1 : 0;
        p=load(*img);mark=cards_priority_mark(p.get());hash=cards_priority_hash(p.get());
        act(p.get(),ActionKind::cast,0);resolve(p.get());
        auto after=read(p.get());
        require(after->cards[0].plus_counters==(condition?2:0)&&after->stack_size==0
            && facts(p.get(),0).power==(condition?3:1),"C53 conditional counters installed before ETB and no separate trigger");
        verify(p.get());predict(semantic,p.get());
        require(cards_priority_undo(p.get(),mark)&&cards_priority_hash(p.get())==hash,"C53 entry undo");
    }
    img=fixture(CardKind::c53_probe_zero);p=load(*img);
    act(p.get(),ActionKind::cast,0);resolve(p.get());
    require(read(p.get())->cards[0].zone==battlefield&&facts(p.get(),0).toughness==3,"C53 0/0 enters with counters before state checks");
    verify(p.get());

    img=fixture(CardKind::c53_probe_land);
    for(int active=0;active<2;++active) {
        img->active=img->priority=active;p=load(*img);
        mark=cards_priority_mark(p.get());hash=cards_priority_hash(p.get());
        require(cards_priority_move_card(p.get(),0,Zone::battlefield),"C53 land entry");
        require(read(p.get())->cards[0].tapped==active,"C53 opponent turn conditional entry");
        verify(p.get());
        require(cards_priority_undo(p.get(),mark)&&cards_priority_hash(p.get())==hash,"C53 conditional land undo");
    }
    const auto token=CardKind::c53_probe_color_token;
    require(cards::definition(static_cast<int>(token)).colors()==((1u<<static_cast<int>(Color::blue))|(1u<<static_cast<int>(Color::red))),"C53 multicolor token characteristics");
    test(CardKind::c53_probe_token_spell,false,token,1);
    img=fixture(CardKind::c53_probe_token_spell);
    img->card_count=6;
    img->cards[4]={static_cast<int>(CardKind::c53_probe_color_lord),0,battlefield,0,1,0,no_target,no_target};
    img->cards[5]={static_cast<int>(CardKind::c53_probe_token_condition),0,battlefield,0,1,0,no_target,no_target};
    p=load(*img);
    require(facts(p.get(),5).power==2,"C53 no token predicate initially");
    act(p.get(),ActionKind::cast,0);resolve(p.get());
    require(facts(p.get(),6).power==4&&facts(p.get(),6).toughness==4&&facts(p.get(),5).power==4,"C53 shared color modifiers and token predicate");
    verify(p.get());predict(contextual,p.get());
    require(cards_priority_move_card(p.get(),6,Zone::graveyard),"C53 remove token");
    require(facts(p.get(),5).power==2,"C53 token predicate updates after removal");

    img=c51_fixture(CardKind::c53_probe_trigger,false);p=load(*img);
    mark=cards_priority_mark(p.get());hash=cards_priority_hash(p.get());
    act(p.get(),ActionKind::cast,0);resolve(p.get());
    require(read(p.get())->decision==static_cast<int>(Decision::trigger_target),"C53 targeted sequence asks for target");
    c51_action(p.get(),ActionKind::target_trigger,0,4);
    resolve(p.get());
    require(read(p.get())->cards[4].tapped&&read(p.get())->life[0]==22,"C53 targeted tap and independent life gain");
    verify(p.get());predict(semantic,p.get());
    require(cards_priority_undo(p.get(),mark)&&cards_priority_hash(p.get())==hash,"C53 trigger sequence undo");
    img=fixture(CardKind::c53_probe_token_spell);
    img->card_count=7;
    img->cards[4]={static_cast<int>(CardKind::c53_probe_second_spell),0,battlefield,0,1,0,no_target,no_target};
    img->cards[5]={static_cast<int>(CardKind::c53_probe_token_spell),0,hand,0,1,0,no_target,no_target};
    img->cards[6]={static_cast<int>(CardKind::c53_probe_token_spell),0,hand,0,1,0,no_target,no_target};
    p=load(*img);mark=cards_priority_mark(p.get());hash=cards_priority_hash(p.get());
    act(p.get(),ActionKind::cast,0);
    require(read(p.get())->stack_size==1,"C53 first cast does not trigger second-spell ability");
    resolve(p.get());verify(p.get());
    act(p.get(),ActionKind::cast,5);
    require(read(p.get())->stack_size==2,"C53 second cast triggers exactly once");
    verify(p.get());resolve(p.get());
    require(read(p.get())->life[0]==22,"C53 second spell trigger resolved");
    resolve(p.get());act(p.get(),ActionKind::cast,6);
    require(read(p.get())->stack_size==1,"C53 third cast does not trigger second-spell ability");
    resolve(p.get());verify(p.get());predict(contextual,p.get());
    require(cards_priority_undo(p.get(),mark)&&cards_priority_hash(p.get())==hash,"C53 second spell undo");
    std::cout<<"C53: cast cost queries, intrinsic entry, multicolor tokens, static filters and trigger sequences passed\n";
}

void c55_primitives(PooledModel* semantic, PooledModel* contextual) {
    const auto battlefield=static_cast<int>(Zone::battlefield);
    const auto graveyard=static_cast<int>(Zone::graveyard);
    const auto legend=CardKind::c55_probe_legend;
    auto img=fixture(legend); img->library_top[0]=2;
    img->cards[1]={static_cast<int>(legend),0,battlefield,0,1,0,no_target,no_target};
    auto p=load(*img);
    auto mark=cards_priority_mark(p.get());auto hash=cards_priority_hash(p.get());
    act(p.get(),ActionKind::cast,0);resolve(p.get());
    auto state=read(p.get());
    require(state->replacement.decision==static_cast<int>(Decision::legend_keep)
            && cards_priority_actor(p.get())==0,"C55 duplicate permanent gives its controller a choice");
    require(cards_priority_actions(p.get(),nullptr,0)==2,"C55 exactly two keep choices");
    verify(p.get());predict(semantic,p.get());predict(contextual,p.get());
    SampledSearchConfig search{};search.seed=55;search.worlds=2;search.iterations=16;search.depth=4;
    search.selection=SearchSelection::neural_puct;search.model=semantic;
    InformationSearchResult result{};
    const auto search_hash=cards_priority_hash(p.get());
    require(cards_priority_information_search(p.get(),&search,&result)
            && result.summary.search.choice.kind==static_cast<int>(ActionKind::choose_legend)
            && result.summary.root_actions==2 && cards_priority_hash(p.get())==search_hash,
            "C55 information search on legend menu");
    auto choice_mark=cards_priority_mark(p.get());auto choice_hash=cards_priority_hash(p.get());
    act(p.get(),ActionKind::choose_legend,0);
    state=read(p.get());
    require(state->cards[0].zone==battlefield && state->cards[1].zone==graveyard
            && state->stack_size==1,"C55 other indestructible legend dies without destruction");
    resolve(p.get());require(read(p.get())->life[0]==22,"C55 normal death trigger");
    verify(p.get());
    require(cards_priority_undo(p.get(),choice_mark)&&cards_priority_hash(p.get())==choice_hash,"C55 undo choice replay");
    act(p.get(),ActionKind::choose_legend,1);
    state=read(p.get());require(state->cards[1].zone==battlefield&&state->cards[0].zone==graveyard,"C55 alternative keep");
    require(cards_priority_undo(p.get(),mark)&&cards_priority_hash(p.get())==hash,"C55 undo complete cast and choice");

    img=fixture(legend); img->library_top[0]=2;
    img->cards[1]={static_cast<int>(legend),1,battlefield,0,1,0,no_target,no_target};
    p=load(*img);act(p.get(),ActionKind::cast,0);resolve(p.get());
    state=read(p.get());require(!state->replacement.decision&&state->cards[0].zone==battlefield
        &&state->cards[1].zone==battlefield,"C55 opposing controllers may keep identical legends");
    require(cards_priority_change_control(p.get(),1,0)&&read(p.get())->replacement.decision==static_cast<int>(Decision::legend_keep),
            "C55 control change invokes same rule");
    verify(p.get());act(p.get(),ActionKind::choose_legend,0);
    require(read(p.get())->cards[1].zone==graveyard,"C55 controlled legend goes to owner's graveyard");
    verify(p.get());

    img=fixture(CardKind::c55_probe_legend_artifact); img->library_top[0]=2;
    img->cards[1]={static_cast<int>(CardKind::c55_probe_legend_artifact),0,battlefield,0,1,0,no_target,no_target};
    p=load(*img);require(cards_priority_move_card(p.get(),0,Zone::battlefield),"C55 direct entry");
    verify(p.get());act(p.get(),ActionKind::choose_legend,1);
    require(read(p.get())->cards[0].zone==graveyard&&read(p.get())->cards[1].zone==battlefield,"C55 noncreature legend rule");
    verify(p.get());
    img=fixture(CardKind::sworn_guardian);img->library_top[0]=2;img->copy_entries=1;
    img->cards[1]={static_cast<int>(legend),0,battlefield,0,1,0,no_target,no_target};
    p=load(*img);
    BattlefieldEntry copied{};copied.copied_kind=static_cast<int>(legend);
    require(cards_priority_enter_battlefield(p.get(),0,&copied)
            && read(p.get())->replacement.decision==static_cast<int>(Decision::legend_keep),
            "C55 copied legendary characteristics participate in rule");
    verify(p.get());act(p.get(),ActionKind::choose_legend,0);
    require(read(p.get())->cards[0].copied_kind==static_cast<int>(legend)&&read(p.get())->cards[1].zone==graveyard,
            "C55 keep a copied legend, not the physical definition");
    verify(p.get());

    for (int active=0;active<2;++active) {
        img=fixture(CardKind::c55_probe_phase);
        img->cards[0].zone=battlefield;
        img->cards[1]={static_cast<int>(CardKind::c55_probe_ephemeral),0,battlefield,0,1,0,no_target,no_target};
        img->library_top[0]=2;img->active=img->priority=active;
        img->phase=static_cast<int>(Phase::postcombat_main);
        p=load(*img);mark=cards_priority_mark(p.get());hash=cards_priority_hash(p.get());
        resolve(p.get()); // advance to end step
        for (int i=0;i<8 && read(p.get())->decision==static_cast<int>(Decision::trigger_order);++i)
            act(p.get(),ActionKind::order_trigger);
        require(read(p.get())->stack_size==(active?3:2),"C55 own/opposing/any phase subscriptions");
        while(read(p.get())->stack_size)resolve(p.get());
        require(read(p.get())->life[0]==(active?23:22)&&read(p.get())->cards[1].zone==graveyard,
                "C55 source sacrifice bypasses indestructible at either end step");
        verify(p.get());require(cards_priority_undo(p.get(),mark)&&cards_priority_hash(p.get())==hash,"C55 phase events undo");
    }
    std::cout<<"C55: controller-specific legend choices, death events, noncreature permanents, phase subscriptions, self sacrifice, snapshots, undo and semantic inference passed\n";
}

void c56_primitives(PooledModel* semantic, PooledModel* contextual) {
    const auto battlefield=static_cast<int>(Zone::battlefield), graveyard=static_cast<int>(Zone::graveyard);
    auto menu=[](PriorityPosition* p,ActionKind kind,int card) {
        std::vector<PriorityAction> acts(cards_priority_actions(p,nullptr,0)), result;
        cards_priority_actions(p,acts.data(),acts.size());
        for(auto a:acts)if(a.kind==static_cast<int>(kind)&&a.card==card)result.push_back(a);
        return result;
    };
    auto img=fixture(CardKind::c56_probe_return);
    img->library_top[0]=no_target;
    img->cards[1]={static_cast<int>(CardKind::c56_probe_cat),0,graveyard,0,1,0,no_target,no_target};
    img->cards[2]={static_cast<int>(CardKind::sworn_guardian),0,graveyard,0,1,0,no_target,no_target};
    auto p=load(*img);
    auto mark=cards_priority_mark(p.get());auto hash=cards_priority_hash(p.get());
    auto choices=menu(p.get(),ActionKind::cast,0);
    require(choices.size()==1&&choices[0].target==1,"C56 type, subtype and printed hybrid mana value");
    predict(semantic,p.get());predict(contextual,p.get());
    require(cards_priority_apply(p.get(),choices[0]),"C56 creature return cast");
    resolve(p.get());
    require(read(p.get())->cards[1].zone==battlefield&&read(p.get())->cards[1].tapped
        &&read(p.get())->stack_size==1,"C56 graveyard return follows entry replacement and ETB event");
    resolve(p.get());require(read(p.get())->life[0]==22,"C56 returned creature's entry trigger");
    verify(p.get());require(cards_priority_undo(p.get(),mark)&&cards_priority_hash(p.get())==hash,"C56 return undo");

    img=fixture(CardKind::c56_probe_other);img->library_top[0]=2;
    img->cards[1]={static_cast<int>(CardKind::sworn_guardian),0,battlefield,0,1,0,no_target,no_target};
    p=load(*img);mark=cards_priority_mark(p.get());hash=cards_priority_hash(p.get());
    act(p.get(),ActionKind::cast,0);resolve(p.get());
    choices=menu(p.get(),ActionKind::target_trigger,0);
    require(choices.size()==1&&choices[0].target==1,"C56 excludes triggering source from own creature target");
    verify(p.get());predict(contextual,p.get());
    require(cards_priority_apply(p.get(),choices[0]),"C56 target trigger");
    resolve(p.get());require(facts(p.get(),1).power==2&&facts(p.get(),0).power==2,"C56 applies counter to other only");
    verify(p.get());require(cards_priority_undo(p.get(),mark)&&cards_priority_hash(p.get())==hash,"C56 target undo");

    img=fixture(CardKind::c56_probe_combat);img->library_top[0]=no_target;
    img->cards[1]={static_cast<int>(CardKind::sworn_guardian),0,battlefield,0,1,0,no_target,no_target};
    img->cards[2]={static_cast<int>(CardKind::plains),0,battlefield,0,1,0,no_target,no_target};
    p=load(*img);
    require(menu(p.get(),ActionKind::cast,0).empty(),"C56 combat target absent before combat");
    resolve(p.get());resolve(p.get());act(p.get(),ActionKind::attack,1);
    // The last eligible attacker completes the declaration automatically.
    require(read(p.get())->decision==static_cast<int>(Decision::priority),"C56 attack declaration completed");
    choices=menu(p.get(),ActionKind::cast,0);
    require(choices.size()==1&&choices[0].target==1,"C56 unblocked attacker is attacking, not merely blocked");
    verify(p.get());predict(semantic,p.get());

    for(int x: {1,2}) {
        img=fixture(CardKind::c56_probe_counter);img->library_top[0]=2;
        img->cards[1]={static_cast<int>(CardKind::blaze),1,static_cast<int>(Zone::hand),0,1,0,no_target,no_target};
        img->active=img->priority=1;
        for(int c=0;c<color_count;++c)img->mana[c][1]=12;
        p=load(*img);
        choices=menu(p.get(),ActionKind::cast,1);
        auto cast=std::find_if(choices.begin(),choices.end(),[&](auto a){return cards::payment_x(a.ability)==x;});
        require(cast!=choices.end()&&cards_priority_apply(p.get(),*cast),"C56 variable-cost spell cast");
        if(read(p.get())->priority!=0)act(p.get(),ActionKind::pass);
        choices=menu(p.get(),ActionKind::cast,0);
        require((x==1&&choices.size()==1&&choices[0].target==1)||(x==2&&choices.empty()),
            "C56 chosen X contributes to stack mana value");
        verify(p.get());
        if(x==1)predict(contextual,p.get());
    }
    std::cout<<"C56: composed target filters, source exclusion, combat, mana value including X, creature return, ETB, snapshot and undo passed\n";
}

void c57_primitives(PooledModel* semantic, PooledModel* contextual) {
    auto menu=[](PriorityPosition* p, ActionKind kind, int card) {
        std::vector<PriorityAction> acts(cards_priority_actions(p,nullptr,0));
        cards_priority_actions(p,acts.data(),acts.size());
        std::erase_if(acts,[&](auto a){return a.kind!=static_cast<int>(kind)||a.card!=card;});
        return acts;
    };
    const auto battlefield=static_cast<int>(Zone::battlefield);
    const auto graveyard=static_cast<int>(Zone::graveyard);
    for (int scenario=0;scenario<4;++scenario) {
        auto img=fixture(CardKind::c57_probe_entry);
        if(scenario!=0) {
            img->library_top[0]=2;
            img->cards[1]={static_cast<int>(CardKind::sworn_guardian),0,battlefield,0,1,0,no_target,no_target};
        }
        auto p=load(*img);
        const auto mark=cards_priority_mark(p.get());const auto hash=cards_priority_hash(p.get());
        act(p.get(),ActionKind::cast,0);resolve(p.get());
        auto choices=menu(p.get(),ActionKind::target_trigger,0);
        require(choices.size()==(scenario==0?1:2),"C57 optional trigger menu includes skip, even without legal objects");
        const auto target=scenario<2?no_target:1;
        auto choice=std::find_if(choices.begin(),choices.end(),[&](auto a){return a.target==target;});
        require(choice!=choices.end(),"C57 trigger target present");
        verify(p.get());predict(semantic,p.get());predict(contextual,p.get());
        require(cards_priority_apply(p.get(),*choice),"C57 choose optional trigger binding");
        require(read(p.get())->stack[0].target==(target==no_target?skipped_trigger_target:target),"C57 skipped and unresolved distinct");
        verify(p.get());predict(contextual,p.get());
        if(scenario==1) {
            SampledSearchConfig search{};search.seed=57;search.worlds=2;search.iterations=16;search.depth=4;
            search.selection=SearchSelection::neural_puct;search.model=semantic;
            InformationSearchResult result{};
            const auto before=cards_priority_hash(p.get());
            require(cards_priority_information_search(p.get(),&search,&result)
                && result.summary.root_actions>0 && cards_priority_hash(p.get())==before,
                "C57 information search with explicitly omitted trigger binding");
        }
        if(scenario==3)require(cards_priority_move_card(p.get(),1,Zone::graveyard),"C57 chosen target becomes illegal");
        resolve(p.get());
        require(read(p.get())->life[0]==(scenario==3?20:22),"C57 independent gain only if no target selected or target still legal");
        if(scenario==2)require(facts(p.get(),1).power==2,"C57 counter on chosen creature");
        require(facts(p.get(),0).power==2,"C57 source excluded");
        verify(p.get());
        require(cards_priority_undo(p.get(),mark)&&cards_priority_hash(p.get())==hash,"C57 trigger undo");
    }
    for (int scenario=0;scenario<3;++scenario) {
        auto img=fixture(CardKind::c57_probe_spell);
        if(scenario) {
            img->library_top[0]=2;
            img->cards[1]={static_cast<int>(CardKind::sworn_guardian),0,graveyard,0,1,0,no_target,no_target};
        }
        auto p=load(*img);
        auto choices=menu(p.get(),ActionKind::cast,0);
        require(choices.size()==(scenario?2:1),"C57 optional spell target menu");
        auto a=std::find_if(choices.begin(),choices.end(),[&](auto a){return a.target==(scenario?1:no_target);});
        require(a!=choices.end()&&cards_priority_apply(p.get(),*a),"C57 cast elective spell");
        verify(p.get());predict(contextual,p.get());
        if(scenario==2) require(cards_priority_move_card(p.get(),1,Zone::hand),"C57 move chosen graveyard card");
        auto top=read(p.get())->library_top[0];
        resolve(p.get());
        require(read(p.get())->cards[top].zone==static_cast<int>(scenario==2?Zone::library:Zone::hand),"C57 draw if resolution legal");
        if(scenario==1)require(read(p.get())->cards[1].zone==static_cast<int>(Zone::exile),"C57 selected card exiled");
        verify(p.get());
    }
    for (auto target:{no_target,1}) {
        auto img=fixture(CardKind::c57_probe_activate);
        img->cards[0].zone=battlefield;img->library_top[0]=2;
        img->cards[1]={static_cast<int>(CardKind::sworn_guardian),0,battlefield,0,1,0,no_target,no_target};
        auto p=load(*img);
        const auto choices=menu(p.get(),ActionKind::activate,0);
        require(choices.size()==3,"C57 activation skip and both creature targets");
        predict(semantic,p.get());predict(contextual,p.get());
        c51_action(p.get(),ActionKind::activate,0,target);
        verify(p.get());resolve(p.get());
        require(read(p.get())->life[0]==22&&facts(p.get(),1).power==(target==1?2:1),"C57 optional activation resolution");
        verify(p.get());
    }
    for (auto target:{no_target,first_player_target+1}) {
        auto p=load(*fixture(CardKind::c57_probe_player));
        auto choices=menu(p.get(),ActionKind::cast,0);
        require(choices.size()==3,"C57 player target optional");
        auto a=std::find_if(choices.begin(),choices.end(),[&](auto a){return a.target==target;});
        require(a!=choices.end()&&cards_priority_apply(p.get(),*a),"C57 optional player cast");
        verify(p.get());resolve(p.get());
        require(read(p.get())->life[0]==22&&read(p.get())->library_top[1]==(target==no_target?3:no_target),"C57 bound player mill and independent gain");
        verify(p.get());
    }
    {
        auto img=fixture(CardKind::c57_probe_pair);
        img->library_top[0]=2;img->library_top[1]=no_target;
        img->cards[1]={static_cast<int>(CardKind::c45_probe_cat),0,battlefield,0,1,0,no_target,no_target};
        img->cards[3]={static_cast<int>(CardKind::c45_probe_cat),1,battlefield,0,1,0,no_target,no_target};
        auto p=load(*img);
        auto choices=menu(p.get(),ActionKind::cast,0);
        require(choices.size()==1&&choices[0].target==1&&choices[0].second_target==3,"C57 pair binds own and opposing creatures in order");
        predict(semantic,p.get());predict(contextual,p.get());
        auto mark=cards_priority_mark(p.get());auto hash=cards_priority_hash(p.get());
        require(cards_priority_apply(p.get(),choices[0]),"C57 cast two-target spell");
        verify(p.get());predict(contextual,p.get());resolve(p.get());
        require(read(p.get())->cards[3].zone==graveyard&&read(p.get())->cards[1].zone==battlefield,"C57 creature-to-creature power damage");
        verify(p.get());require(cards_priority_undo(p.get(),mark)&&cards_priority_hash(p.get())==hash,"C57 pair undo");
    }
    std::cout<<"C57: optional spell, trigger and activation targets, omitted vs illegal binding, two-slot power damage, inference, snapshot and undo passed\n";
}

void c58_primitives(PooledModel* semantic, PooledModel* contextual) {
    const auto battlefield=static_cast<int>(Zone::battlefield), graveyard=static_cast<int>(Zone::graveyard);
    for (int scenario=0;scenario<4;++scenario) {
        auto img=fixture(CardKind::c58_probe_count);
        if(scenario==1||scenario==3) {
            img->library_top[0]=2;
            img->cards[1]={static_cast<int>(CardKind::sworn_guardian),0,battlefield,0,1,0,no_target,no_target};
        } else if(scenario==2) {
            img->library_top[0]=2;
            img->cards[1]={static_cast<int>(CardKind::sworn_guardian),1,battlefield,0,1,0,no_target,no_target};
        }
        auto p=load(*img);auto mark=cards_priority_mark(p.get());auto hash=cards_priority_hash(p.get());
        predict(semantic,p.get());predict(contextual,p.get());
        act(p.get(),ActionKind::cast,0);
        if(scenario==3) require(cards_priority_move_card(p.get(),1,Zone::graveyard),"C58 count changes before resolution");
        resolve(p.get());
        require(read(p.get())->life[0]==(scenario==1?22:20),"C58 count relation, multiplication and zero");
        verify(p.get());require(cards_priority_undo(p.get(),mark)&&cards_priority_hash(p.get())==hash,"C58 count undo");
    }
    {
        auto img=fixture(CardKind::c58_probe_distinct);img->library_top[0]=no_target;
        img->cards[1]={static_cast<int>(CardKind::sworn_guardian),0,battlefield,0,1,0,no_target,no_target};
        img->cards[2]=img->cards[1];
        img->cards[3]={static_cast<int>(CardKind::plains),0,battlefield,0,1,0,no_target,no_target};
        img->library_top[1]=no_target;
        auto p=load(*img);auto mark=cards_priority_mark(p.get());auto hash=cards_priority_hash(p.get());
        act(p.get(),ActionKind::cast,0);resolve(p.get());
        require(read(p.get())->life[0]==21,"C58 distinct mana value deduplicates and excludes lands");
        verify(p.get());require(cards_priority_undo(p.get(),mark)&&cards_priority_hash(p.get())==hash,"C58 distinct undo");
    }
    {
        auto p=load(*fixture(CardKind::c58_probe_counters));
        act(p.get(),ActionKind::cast,0);resolve(p.get());
        require(facts(p.get(),0).power==3,"C58 entry counters");
        auto mark=cards_priority_mark(p.get());auto hash=cards_priority_hash(p.get());
        predict(semantic,p.get());act(p.get(),ActionKind::activate,0);resolve(p.get());
        require(facts(p.get(),0).power==5,"C58 read current counters");
        verify(p.get());require(cards_priority_undo(p.get(),mark)&&cards_priority_hash(p.get())==hash,"C58 counter undo");
    }
    {
        auto p=load(*fixture(CardKind::heroes_bane));
        act(p.get(),ActionKind::cast,0);resolve(p.get());
        require(facts(p.get(),0).power==4,"C58 live power entry");
        act(p.get(),ActionKind::activate,0);resolve(p.get());
        require(facts(p.get(),0).power==8,"C58 read evaluated source power");
        verify(p.get());
    }
    {
        auto p=load(*fixture(CardKind::c58_probe_zero));
        act(p.get(),ActionKind::cast,0);resolve(p.get());
        act(p.get(),ActionKind::activate,0);resolve(p.get());
        require(facts(p.get(),0).power==1,"C58 zero counter no-op");
        verify(p.get());
    }
    for (int died=0;died<2;++died) {
        auto img=fixture(CardKind::c58_probe_stats);img->library_top[0]=2;
        img->history.creatures_died=died?1:0;
        img->cards[1]={static_cast<int>(CardKind::sworn_guardian),0,battlefield,0,1,0,no_target,no_target};
        auto p=load(*img);auto mark=cards_priority_mark(p.get());auto hash=cards_priority_hash(p.get());
        c51_action(p.get(),ActionKind::cast,0,1);resolve(p.get());
        require(facts(p.get(),1).power==2&&facts(p.get(),1).toughness==4+died,"C58 target power and both conditional branches");
        verify(p.get());require(cards_priority_undo(p.get(),mark)&&cards_priority_hash(p.get())==hash,"C58 stats undo");
    }
    {
        auto img=fixture(CardKind::c58_probe_attacking);img->library_top[0]=no_target;
        img->cards[1]={static_cast<int>(CardKind::sworn_guardian),0,battlefield,0,1,0,no_target,no_target};
        img->cards[2]=img->cards[1];
        img->card_count=5;
        img->cards[4]={static_cast<int>(CardKind::plains),0,battlefield,0,1,0,no_target,no_target};
        auto p=load(*img);
        resolve(p.get());resolve(p.get());act(p.get(),ActionKind::attack,1);
        // Keep only one attacker; finish its declaration.
        act(p.get(),ActionKind::skip_combat_card,2);
        auto mark=cards_priority_mark(p.get());auto hash=cards_priority_hash(p.get());
        act(p.get(),ActionKind::cast,0);resolve(p.get());
        require(facts(p.get(),1).power==2&&facts(p.get(),2).power==1,"C58 only current attackers receive counted boost");
        verify(p.get());require(cards_priority_undo(p.get(),mark)&&cards_priority_hash(p.get())==hash,"C58 attacking group undo");
    }
    std::cout<<"C58: dynamic count, distinct values, multiplication, live counters, target stats, conditional amount, attacking group, zero, inference and undo passed\n";
}

void c60_primitives(PooledModel* semantic, PooledModel* contextual) {
    auto menu=[](PriorityPosition* p,int card,int index) {
        std::vector<PriorityAction> acts(cards_priority_actions(p,nullptr,0));
        cards_priority_actions(p,acts.data(),acts.size());
        std::erase_if(acts,[&](auto a){return a.kind!=static_cast<int>(ActionKind::activate)
            ||a.card!=card||cards::activation_index(a.ability)!=index;});
        return acts;
    };
    for(auto kind:{CardKind::c60_probe_multi,CardKind::c60_probe_multi_artifact}) {
        auto p=load(*fixture(kind));
        act(p.get(),ActionKind::cast,0);resolve(p.get());
        auto mark=cards_priority_mark(p.get());auto hash=cards_priority_hash(p.get());
        predict(semantic,p.get());predict(contextual,p.get());
        auto first=menu(p.get(),0,0),second=menu(p.get(),0,1);
        require(first.size()==1&&second.size()==1,"C60 separate indices in legal menu");
        struct Bundles {int first=-1,second=-1;};
        Bundles ids;
        PriorityAction actions[]{first[0],second[0]};
        auto callback=[](void* context,const PolicyValueBatch* data,const double*,std::size_t) {
            auto& out=*static_cast<Bundles*>(context);
            if(data->actions.count==2) {out.first=data->actions.bundle[0];out.second=data->actions.bundle[1];}
        };
        require(cards_visit_entity_features(semantic,p.get(),nullptr,actions,2,callback,&ids)
            &&ids.first>0&&ids.second>0&&ids.first!=ids.second,"C60 indexed neural action semantics");
        require(cards_priority_apply(p.get(),second[0]),"C60 activate second index");
        predict(contextual,p.get());resolve(p.get());
        if(kind==CardKind::c60_probe_multi) {
            require(read(p.get())->cards[1].zone==static_cast<int>(Zone::hand)&&read(p.get())->life[0]==20,
                "C60 draw second ability, not first");
        } else {
            require(read(p.get())->life[0]==24,"C60 artifact second ability life");
        }
        verify(p.get());require(cards_priority_undo(p.get(),mark)&&cards_priority_hash(p.get())==hash,"C60 second ability undo");
        require(cards_priority_apply(p.get(),first[0]),"C60 first ability");
        resolve(p.get());
        if(kind==CardKind::c60_probe_multi) require(read(p.get())->life[0]==22,"C60 first life ability");
        else require(read(p.get())->cards[1].zone==static_cast<int>(Zone::hand),"C60 artifact first draw");
        verify(p.get());require(cards_priority_undo(p.get(),mark)&&cards_priority_hash(p.get())==hash,"C60 first ability undo");
    }
    {
        auto p=load(*fixture(CardKind::c60_probe_create_supply));
        auto mark=cards_priority_mark(p.get());auto hash=cards_priority_hash(p.get());
        act(p.get(),ActionKind::cast,0);resolve(p.get());
        auto before=read(p.get());
        require(before->card_count==5&&before->cards[4].kind==static_cast<int>(CardKind::c60_probe_supply)
            &&facts(p.get(),4).types==artifact_type
            &&cards::definition(before->cards[4].kind).colors()==0,"C60 colorless artifact token, not creature");
        auto choices=menu(p.get(),4,0);
        require(choices.size()==1&&choices[0].cost_card==4,"C60 artifact token tap and sacrifice cost");
        predict(semantic,p.get());predict(contextual,p.get());
        auto cost_mark=cards_priority_mark(p.get());auto cost_hash=cards_priority_hash(p.get());
        require(cards_priority_apply(p.get(),choices[0]),"C60 pay token activation");
        auto paid=read(p.get());
        require(paid->cards[4].zone==static_cast<int>(Zone::absent)&&paid->stack_size==1
            &&paid->life[0]==20,"C60 token absent before resolution");
        predict(contextual,p.get());verify(p.get());resolve(p.get());
        require(read(p.get())->life[0]==23,"C60 ability resolves after source token ceases to exist");
        verify(p.get());require(cards_priority_undo(p.get(),cost_mark)&&cards_priority_hash(p.get())==cost_hash,"C60 token cost undo");
        require(cards_priority_undo(p.get(),mark)&&cards_priority_hash(p.get())==hash,"C60 token creation undo");
    }
    {
        // Reuse a sacrificed token's slot for an unrelated creature token
        // while the first token's ability is still on the stack.
        auto img=fixture(CardKind::c60_probe_create_supply);
        img->cards[1]={static_cast<int>(CardKind::faebloom_trick),0,static_cast<int>(Zone::hand),0,1,0,no_target,no_target};
        img->library_top[0]=2;
        auto p=load(*img);
        auto mark=cards_priority_mark(p.get());auto hash=cards_priority_hash(p.get());
        act(p.get(),ActionKind::cast,0);resolve(p.get());
        auto choices=menu(p.get(),4,0);require(choices.size()==1,"C60 token available before slot reuse");
        require(cards_priority_apply(p.get(),choices[0]),"C60 sacrifice before responding");
        act(p.get(),ActionKind::cast,1);resolve(p.get());
        require(read(p.get())->cards[4].kind==static_cast<int>(CardKind::token_blue_faerie_1_1_flying)
            &&facts(p.get(),4).types==creature_type,"C60 old slot reused for correct creature classification");
        predict(contextual,p.get());verify(p.get());resolve(p.get());
        require(read(p.get())->life[0]==23&&read(p.get())->cards[4].zone==static_cast<int>(Zone::battlefield),
            "C60 captured token definition survives unrelated slot reuse");
        require(menu(p.get(),4,0).empty(),"C60 reused slot does not inherit activated ability");
        verify(p.get());require(cards_priority_undo(p.get(),mark)&&cards_priority_hash(p.get())==hash,"C60 slot reuse undo");
    }
    {
        // Exercise an actual authored set definition and its token dependency.
        auto p=load(*fixture(CardKind::cat_collector));
        auto mark=cards_priority_mark(p.get());auto hash=cards_priority_hash(p.get());
        act(p.get(),ActionKind::cast,0);resolve(p.get());resolve(p.get());
        require(read(p.get())->cards[4].kind==static_cast<int>(CardKind::food),"C60 authored entry creates Food");
        act(p.get(),ActionKind::activate,4);resolve(p.get());resolve(p.get());
        require(read(p.get())->life[0]==23&&read(p.get())->cards[4].kind==static_cast<int>(CardKind::token_white_cat_1_1),
            "C60 Food gain triggers authored creature token");
        verify(p.get());require(cards_priority_undo(p.get(),mark)&&cards_priority_hash(p.get())==hash,"C60 authored trigger and token undo");
    }
    std::cout<<"C60: multiple ordinary ability indices, distinct neural action bundles, artifact token creation, sacrifice, slot reuse, authored trigger and undo passed\n";
}

void c59_primitives(PooledModel* semantic, PooledModel* contextual) {
    auto menu=[](PriorityPosition* p,ActionKind kind,int card) {
        std::vector<PriorityAction> acts(cards_priority_actions(p,nullptr,0));
        cards_priority_actions(p,acts.data(),acts.size());
        std::erase_if(acts,[&](auto a){return a.kind!=static_cast<int>(kind)||a.card!=card;});
        return acts;
    };
    const auto battlefield=static_cast<int>(Zone::battlefield), graveyard=static_cast<int>(Zone::graveyard);
    {
        auto img=fixture(CardKind::c59_probe_snapshot);
        img->library_top[0]=no_target;
        img->cards[1]={static_cast<int>(CardKind::sworn_guardian),0,battlefield,0,1,0,no_target,no_target};
        img->cards[2]=img->cards[1];
        auto p=load(*img);auto mark=cards_priority_mark(p.get());auto hash=cards_priority_hash(p.get());
        predict(semantic,p.get());predict(contextual,p.get());
        act(p.get(),ActionKind::cast,0);resolve(p.get());
        auto after=read(p.get());
        require(after->life[0]==22&&after->cards[1].zone==graveyard&&after->cards[2].zone==graveyard,
                "C59 captured count survives group destruction; fresh count is zero");
        verify(p.get());require(cards_priority_undo(p.get(),mark)&&cards_priority_hash(p.get())==hash,"C59 spell undo");
    }
    {
        auto p=load(*fixture(CardKind::c59_probe_trigger));
        auto mark=cards_priority_mark(p.get());auto hash=cards_priority_hash(p.get());
        act(p.get(),ActionKind::cast,0);resolve(p.get());predict(contextual,p.get());resolve(p.get());
        require(facts(p.get(),0).power==2&&read(p.get())->life[0]==22,"C59 trigger shares captured scalar across operations");
        verify(p.get());require(cards_priority_undo(p.get(),mark)&&cards_priority_hash(p.get())==hash,"C59 trigger undo");
    }
    {
        auto p=load(*fixture(CardKind::c59_probe_activation));
        act(p.get(),ActionKind::cast,0);resolve(p.get());
        auto mark=cards_priority_mark(p.get());auto hash=cards_priority_hash(p.get());
        predict(semantic,p.get());predict(contextual,p.get());
        act(p.get(),ActionKind::activate,0);resolve(p.get());
        require(facts(p.get(),0).power==2&&read(p.get())->life[0]==21,"C59 activation capture");
        verify(p.get());require(cards_priority_undo(p.get(),mark)&&cards_priority_hash(p.get())==hash,"C59 activation undo");
    }
    {
        auto img=fixture(CardKind::c59_probe_pair);
        img->library_top[0]=2;img->library_top[1]=no_target;
        img->cards[1]={static_cast<int>(CardKind::c45_probe_cat),0,battlefield,0,1,0,no_target,no_target};
        img->cards[3]={static_cast<int>(CardKind::sworn_guardian),1,battlefield,0,1,0,no_target,no_target};
        auto p=load(*img);
        auto choices=menu(p.get(),ActionKind::cast,0);
        require(choices.size()==1,"C59 multiplier binding");
        auto mark=cards_priority_mark(p.get());auto hash=cards_priority_hash(p.get());
        predict(semantic,p.get());predict(contextual,p.get());
        require(cards_priority_apply(p.get(),choices[0]),"C59 cast multiplied power");
        resolve(p.get());
        require(read(p.get())->cards[3].zone==graveyard||read(p.get())->cards[3].damage==2,"C59 multiplied damage");
        verify(p.get());require(cards_priority_undo(p.get(),mark)&&cards_priority_hash(p.get())==hash,"C59 multiplier undo");
    }
    {
        auto img=fixture(CardKind::c59_probe_target);img->library_top[0]=2;
        img->cards[1]={static_cast<int>(CardKind::sworn_guardian),0,battlefield,0,1,0,no_target,no_target};
        auto p=load(*img);auto mark=cards_priority_mark(p.get());auto hash=cards_priority_hash(p.get());
        act(p.get(),ActionKind::cast,0);resolve(p.get());
        auto choices=menu(p.get(),ActionKind::target_trigger,0);
        require(choices.size()==1&&choices[0].target==1,"C59 selected target for captured result");
        predict(semantic,p.get());predict(contextual,p.get());
        require(cards_priority_apply(p.get(),choices[0]),"C59 place targeted capture");
        resolve(p.get());
        require(facts(p.get(),1).power==3&&facts(p.get(),0).power==1,"C59 targeted trigger uses captured count");
        verify(p.get());require(cards_priority_undo(p.get(),mark)&&cards_priority_hash(p.get())==hash,"C59 targeted trigger undo");
    }
    {
        auto img=fixture(CardKind::massacre_wurm);img->library_top[1]=no_target;
        img->cards[3]={static_cast<int>(CardKind::c45_probe_cat),1,battlefield,0,1,0,no_target,no_target};
        auto p=load(*img);auto mark=cards_priority_mark(p.get());auto hash=cards_priority_hash(p.get());
        act(p.get(),ActionKind::cast,0);resolve(p.get());resolve(p.get());resolve(p.get());
        require(read(p.get())->life[1]==18&&read(p.get())->cards[3].zone==graveyard,"C59 event receiver is opposing previous controller");
        verify(p.get());require(cards_priority_undo(p.get(),mark)&&cards_priority_hash(p.get())==hash,"C59 event receiver undo");
    }
    std::cout<<"C59: named scalar capture, read-after-mutation, trigger, activation, multiplied bound power, inference and undo passed\n";
}

void c62_primitives(PooledModel* semantic, PooledModel* contextual) {
    const auto kind=[](CardKind k){return static_cast<int>(k);};
    const auto zone=[](Zone z){return static_cast<int>(z);};
    auto fixture62=[&](CardKind source,bool in_play=false) {
        auto img=std::make_unique<PositionImage>();
        img->turn=2;img->main_phase=1;img->phase=static_cast<int>(Phase::precombat_main);
        img->life[0]=img->life[1]=20;img->card_count=10;
        for(int c=0;c<color_count;++c)img->mana[c][0]=img->mana[c][1]=12;
        img->cards[0]={kind(source),0,zone(in_play?Zone::battlefield:Zone::hand),0,1,0,no_target,no_target};
        img->cards[1]={kind(CardKind::sworn_guardian),0,zone(Zone::battlefield),0,1,0,no_target,no_target};
        for(int i=2;i<10;++i)img->cards[i]={kind(CardKind::mountain),i<6?0:1,zone(Zone::library),0,1,0,no_target,
            (i==5 || i==9)?no_target:i+1};
        img->library_top[0]=2;img->library_top[1]=6;
        return img;
    };
    auto has=[](PriorityPosition* p,ActionKind k,int card=no_target) {
        std::vector<PriorityAction> menu(cards_priority_actions(p,nullptr,0));
        cards_priority_actions(p,menu.data(),menu.size());
        return std::any_of(menu.begin(),menu.end(),[&](auto a) {
            return a.kind==static_cast<int>(k) && (card==no_target || a.card==card);
        });
    };
    {
        auto img=fixture62(CardKind::c62_probe_search_lands);
        img->cards[3].kind=kind(CardKind::island);
        img->cards[4].kind=kind(CardKind::shock);
        auto p=load(*img);
        act(p.get(),ActionKind::cast,0);resolve(p.get());
        require(read(p.get())->decision==static_cast<int>(Decision::library_search),"C62 search opens");
        require(has(p.get(),ActionKind::search_select,2)&&has(p.get(),ActionKind::search_select,3)
            &&!has(p.get(),ActionKind::search_select,4)&&!has(p.get(),ActionKind::search_select,5)
            &&!has(p.get(),ActionKind::search_select,6),"C62 filter, owner and equivalent copies");
        verify(p.get());predict(semantic,p.get());predict(contextual,p.get());
        SampledSearchConfig search{};search.seed=62;search.worlds=2;search.iterations=16;search.depth=4;
        search.selection=SearchSelection::neural_puct;search.model=semantic;
        InformationSearchResult result{};
        const auto before_search=cards_priority_hash(p.get());
        require(cards_priority_information_search(p.get(),&search,&result)
            && result.summary.root_actions==3 && cards_priority_hash(p.get())==before_search,
            "C62 information search preserves private menu and live state");
        const auto mark=cards_priority_mark(p.get());const auto hash=cards_priority_hash(p.get());
        act(p.get(),ActionKind::search_select,2);
        auto middle=read(p.get());
        require(middle->cards[2].discard_selected==1&&middle->cards[2].zone==zone(Zone::library)
            &&middle->decision_remaining==1&&has(p.get(),ActionKind::search_select,5),"C62 draft stays in library");
        verify(p.get());predict(semantic,p.get());predict(contextual,p.get());
        auto sample=read(p.get());
        SampledSearchConfig config{};config.seed=19;
        std::uint32_t cursor=0;
        require(cards::detail::sample_hidden_cards(*sample,0,config,cursor,{})
            &&sample->cards[2].kind==kind(CardKind::mountain)&&sample->cards[2].discard_selected,
            "C62 sampling preserves staged choice");
        load(*sample);
        act(p.get(),ActionKind::search_select,3);
        auto after=read(p.get());
        require(after->cards[2].zone==zone(Zone::battlefield)&&after->cards[3].zone==zone(Zone::battlefield)
            &&after->cards[2].tapped&&after->cards[3].tapped
            &&after->cards[0].zone==zone(Zone::graveyard),"C62 simultaneous tapped entry and spell completion");
        verify(p.get());
        require(cards_priority_undo(p.get(),mark)&&cards_priority_hash(p.get())==hash,"C62 undo multi selection");
        const auto before=read(p.get());
        act(p.get(),ActionKind::search_finish);
        require(read(p.get())->random_cursor!=before->random_cursor,"C62 zero finds still shuffle");
        verify(p.get());
    }
    {
        auto img=fixture62(CardKind::c62_probe_search_creature);
        img->cards[2].kind=kind(CardKind::sworn_guardian);
        img->cards[3].kind=kind(CardKind::serra_angel);
        auto p=load(*img);
        require(cards_priority_move_card(p.get(),0,Zone::battlefield),"C62 entry source");
        resolve(p.get());
        require(has(p.get(),ActionKind::search_select,2)&&!has(p.get(),ActionKind::search_select,3)
            &&has(p.get(),ActionKind::search_decline),"C62 type/MV and optional");
        verify(p.get());predict(semantic,p.get());
        const auto before=read(p.get());const auto mark=cards_priority_mark(p.get());const auto hash=cards_priority_hash(p.get());
        act(p.get(),ActionKind::search_decline);
        require(read(p.get())->random_cursor==before->random_cursor,"C62 decline does not shuffle");
        verify(p.get());
        require(cards_priority_undo(p.get(),mark)&&cards_priority_hash(p.get())==hash,"C62 undo decline");
        PriorityAction choice{static_cast<int>(ActionKind::search_select),2,no_target};
        require(cards_priority_apply(p.get(),choice),"C62 choose creature");
        auto after=read(p.get());
        SearchKnowledge known{};known.library_top[0]=1;known.library_bottom[0]=1;
        cards_priority_update_knowledge(&known,before.get(),choice,after.get());
        require(after->cards[2].zone==zone(Zone::hand)&&known.library_top[0]==0&&known.library_bottom[0]==0
            &&(known.public_hand[0]&(1u<<2)),"C62 reveal in hand and reset known ends");
        verify(p.get());
    }
    {
        auto img=fixture62(CardKind::c62_probe_search_activation,true);
        img->cards[2].kind=kind(CardKind::shock);
        auto p=load(*img);
        act(p.get(),ActionKind::activate,0);resolve(p.get());
        auto before=read(p.get());
        require(before->cards[0].zone==zone(Zone::graveyard)&&has(p.get(),ActionKind::search_select,2)
            &&!has(p.get(),ActionKind::search_finish),"C62 sacrificed source search and minimum");
        verify(p.get());predict(contextual,p.get());
        act(p.get(),ActionKind::search_select,2);
        require(read(p.get())->cards[2].zone==zone(Zone::hand),"C62 activated search");
        verify(p.get());
    }
    std::cout<<"C62 filtered library choices, optional/mandatory finish, private sampling, visibility, simultaneous entry, neural menus and undo passed\n";
}

void c63_primitives(PooledModel* semantic, PooledModel* contextual) {
    const auto kind=[](CardKind k){return static_cast<int>(k);};
    const auto zone=[](Zone z){return static_cast<int>(z);};
    auto fixture63=[&](CardKind source) {
        auto img=std::make_unique<PositionImage>();
        img->turn=2;img->main_phase=1;img->phase=static_cast<int>(Phase::precombat_main);
        img->life[0]=img->life[1]=20;img->card_count=8;
        img->cards[0]={kind(source),0,zone(Zone::hand),0,1,0,no_target,no_target};
        for(int i=1;i<8;++i)img->cards[i]={kind(CardKind::mountain),i<6?0:1,zone(Zone::library),0,1,0,no_target,
            (i==5 || i==7)?no_target:i+1};
        img->cards[1].kind=kind(CardKind::island);
        img->cards[2].kind=kind(CardKind::sworn_guardian);
        img->cards[3].kind=kind(CardKind::shock);
        img->cards[4].kind=kind(CardKind::serra_angel);
        img->library_top[0]=1;img->library_top[1]=6;
        return img;
    };
    auto has=[](PriorityPosition* p,ActionKind k,int card=no_target) {
        std::vector<PriorityAction> menu(cards_priority_actions(p,nullptr,0));
        cards_priority_actions(p,menu.data(),menu.size());
        return std::any_of(menu.begin(),menu.end(),[&](auto a) {
            return a.kind==static_cast<int>(k) && (card==no_target || a.card==card);
        });
    };
    {
        auto p=load(*fixture63(CardKind::c63_probe_take));
        act(p.get(),ActionKind::cast,0);resolve(p.get());
        require(has(p.get(),ActionKind::search_select,1)&&has(p.get(),ActionKind::search_select,2)
            &&has(p.get(),ActionKind::search_select,3)&&!has(p.get(),ActionKind::search_select,4)
            &&!has(p.get(),ActionKind::search_finish),"C63 fixed prefix and mandatory count");
        verify(p.get());predict(semantic,p.get());predict(contextual,p.get());
        SampledSearchConfig search{};search.seed=63;search.worlds=2;search.iterations=16;search.depth=4;
        search.selection=SearchSelection::neural_puct;search.model=semantic;
        InformationSearchResult result{};
        const auto mark=cards_priority_mark(p.get());const auto hash=cards_priority_hash(p.get());
        require(cards_priority_information_search(p.get(),&search,&result)
            &&result.summary.root_actions==3&&cards_priority_hash(p.get())==hash,"C63 private prefix search");
        act(p.get(),ActionKind::search_select,2);
        auto middle=read(p.get());
        require(middle->cards[2].discard_selected&&!has(p.get(),ActionKind::search_finish),"C63 draft not yet committed");
        verify(p.get());predict(semantic,p.get());
        auto sample=read(p.get());std::uint32_t cursor=0;
        require(cards::detail::sample_hidden_cards(*sample,0,search,cursor,{})
            &&sample->library_top[0]==1&&sample->cards[1].next_in_library==2
            &&sample->cards[2].next_in_library==3&&sample->cards[2].discard_selected,"C63 sampling keeps exact looked prefix");
        load(*sample);
        auto invalid=read(p.get());invalid->cards[2].discard_selected=0;invalid->cards[4].discard_selected=1;
        Handle rejected(cards_priority_create(invalid.get()),cards_priority_destroy);
        require(!rejected,"C63 snapshot rejects draft outside prefix");
        act(p.get(),ActionKind::search_select,3);
        auto after=read(p.get());
        require(after->cards[1].zone==zone(Zone::graveyard)&&after->cards[2].zone==zone(Zone::hand)
            &&after->cards[3].zone==zone(Zone::hand)&&after->cards[0].zone==zone(Zone::graveyard)
            &&after->library_top[0]==4&&after->cards[4].next_in_library==5
            &&after->random_cursor==middle->random_cursor,"C63 chosen and remainder move separately without shuffle");
        verify(p.get());
        require(cards_priority_undo(p.get(),mark)&&cards_priority_hash(p.get())==hash,"C63 undo");
    }
    {
        auto p=load(*fixture63(CardKind::c63_probe_keep));
        act(p.get(),ActionKind::cast,0);resolve(p.get());
        const auto before=read(p.get());PriorityAction move{static_cast<int>(ActionKind::search_select),3,no_target};
        require(cards_priority_apply(p.get(),move),"C63 retain one");
        const auto after=read(p.get());
        require(after->library_top[0]==3&&after->cards[3].next_in_library==4
            &&after->cards[1].zone==zone(Zone::graveyard)&&after->cards[2].zone==zone(Zone::graveyard),"C63 retained top");
        SearchKnowledge known{};cards_priority_update_knowledge(&known,before.get(),move,after.get());
        require(known.library_top[0]==1,"C63 retained top known");
        verify(p.get());
    }
    {
        auto p=load(*fixture63(CardKind::c63_probe_bottom));
        act(p.get(),ActionKind::cast,0);resolve(p.get());
        require(has(p.get(),ActionKind::search_select,2)&&!has(p.get(),ActionKind::search_select,1)
            &&!has(p.get(),ActionKind::search_select,4)&&has(p.get(),ActionKind::search_finish),"C63 prefix filter and optional zero");
        predict(contextual,p.get());verify(p.get());
        const auto before=read(p.get());const auto mark=cards_priority_mark(p.get());const auto hash=cards_priority_hash(p.get());
        PriorityAction move{static_cast<int>(ActionKind::search_select),2,no_target};
        require(cards_priority_apply(p.get(),move),"C63 select and reveal");
        auto after=read(p.get());const int first=after->cards[5].next_in_library;
        require(after->library_top[0]==4&&after->cards[4].next_in_library==5&&(first==1||first==3)
            &&after->cards[first].next_in_library==(first==1?3:1)&&after->cards[2].zone==zone(Zone::hand)
            &&after->random_cursor!=before->random_cursor,"C63 shuffle only looked remainder");
        SearchKnowledge known{};cards_priority_update_knowledge(&known,before.get(),move,after.get());
        require(known.public_hand[0]&(1u<<2),"C63 selected revealed");
        verify(p.get());
        require(cards_priority_undo(p.get(),mark)&&cards_priority_hash(p.get())==hash,"C63 random bottom undo");
        act(p.get(),ActionKind::search_finish);
        require(read(p.get())->library_top[0]==4,"C63 zero selected moves only prefix to bottom");
        verify(p.get());
    }
    {
        auto img=fixture63(CardKind::c63_probe_take);
        img->cards[1].next_in_library=no_target;
        for(int i=2;i<=5;++i){img->cards[i].zone=zone(Zone::graveyard);img->cards[i].next_in_library=no_target;}
        auto p=load(*img);
        act(p.get(),ActionKind::cast,0);resolve(p.get());
        act(p.get(),ActionKind::search_select,1);
        require(has(p.get(),ActionKind::search_finish),"C63 fewer available permits finish");
        act(p.get(),ActionKind::search_finish);
        require(read(p.get())->cards[1].zone==zone(Zone::hand),"C63 short library");
        verify(p.get());
    }
    std::cout<<"C63 bounded object-result selection, private prefix, short library, retained top, random remainder, reveal, inference and undo passed\n";
}





void c65_primitives(PooledModel* semantic, PooledModel* contextual) {
    constexpr int battlefield=static_cast<int>(Zone::battlefield), absent=static_cast<int>(Zone::absent);
    constexpr int endstep=static_cast<int>(Phase::end_step);
    const auto count=[](const PositionImage& img,int state) {
        return std::count_if(std::begin(img.delayed_batches),std::end(img.delayed_batches),
            [&](auto d){return d.state==state;});
    };
    const auto step_to_end=[&](PriorityPosition* p) {
        for(int i=0;i<40 && read(p)->phase!=endstep;++i) {
            require(read(p)->decision==static_cast<int>(Decision::priority),"C65 unexpected decision on empty combat");
            act(p,ActionKind::pass);
        }
        require(read(p)->phase==endstep,"C65 reaches next end step");
    };
    auto img=fixture(CardKind::c65_probe_attack);
    img->cards[0].zone=battlefield;
    img->cards[1].zone=static_cast<int>(Zone::hand);
    img->cards[1].kind=static_cast<int>(CardKind::c65_probe_make);
    img->cards[1].next_in_library=no_target;
    img->library_top[0]=2;
    auto p=load(*img);
    auto baseline_mark=cards_priority_mark(p.get());auto baseline_hash=cards_priority_hash(p.get());
    resolve(p.get());resolve(p.get());
    act(p.get(),ActionKind::attack,0);
    require(read(p.get())->stack_size==1,"C65 attack has normal trigger");
    resolve(p.get());
    auto middle=read(p.get());
    require(middle->card_count==6&&middle->cards[4].tapped&&middle->cards[5].tapped
        &&(middle->cards[4].combat_flags&CombatFlag::attacking)
        &&(middle->cards[5].combat_flags&CombatFlag::attacking)
        &&!(middle->cards[4].combat_flags&CombatFlag::declared_attacker)
        &&count(*middle,1)==1&&middle->delayed_batches[0].count==2,"C65 one delayed batch, tapped attacking tokens");
    verify(p.get());predict(semantic,p.get());predict(contextual,p.get());
    auto corrupt=read(p.get());corrupt->delayed_batches[0].members[0]=0;
    Handle bad(cards_priority_create(corrupt.get()),cards_priority_destroy);
    require(!bad,"C65 malformed delayed incarnation rejected");
    require(cards_priority_move_card(p.get(),0,Zone::graveyard),"C65 source leaves");
    require(cards_priority_move_card(p.get(),4,Zone::graveyard),"C65 token leaves");
    require(cards_priority_change_control(p.get(),5,1),"C65 second token changes controller");
    act(p.get(),ActionKind::cast,1);resolve(p.get());resolve(p.get());
    auto reused=read(p.get());
    require(reused->cards[4].zone==battlefield&&reused->cards[4].revision!=middle->cards[4].revision,
            "C65 unrelated token reuses old slot");
    step_to_end(p.get());
    auto waiting=read(p.get());
    require(waiting->stack_size==1&&waiting->stack[0].ability==cards::delayed_batch_ability
            &&count(*waiting,2)==1&&waiting->cards[4].zone==battlefield&&waiting->cards[5].zone==battlefield,
            "C65 one independent trigger on stack, not cleanup deletion");
    verify(p.get());predict(semantic,p.get());predict(contextual,p.get());
    SampledSearchConfig search{};search.seed=65;search.worlds=2;search.iterations=16;search.depth=4;
    search.selection=SearchSelection::neural_puct;search.model=semantic;
    InformationSearchResult result{};
    auto mark=cards_priority_mark(p.get());auto hash=cards_priority_hash(p.get());
    require(cards_priority_information_search(p.get(),&search,&result)&&cards_priority_hash(p.get())==hash,
            "C65 information search preserves scheduled state");
    resolve(p.get());
    auto end=read(p.get());
    require(count(*end,1)==0&&count(*end,2)==0&&end->cards[4].zone==battlefield&&end->cards[5].zone==battlefield,
            "C65 stale object and opposing-controlled token not sacrificed");
    verify(p.get());
    require(cards_priority_undo(p.get(),mark)&&cards_priority_hash(p.get())==hash,"C65 delayed resolution undo");
    require(cards_priority_undo(p.get(),baseline_mark)&&cards_priority_hash(p.get())==baseline_hash,"C65 full attack and delay undo");

    // Live members are sacrificed as one batch even if the creator is gone.
    img=fixture(CardKind::c65_probe_attack);img->cards[0].zone=battlefield;
    p=load(*img);resolve(p.get());resolve(p.get());act(p.get(),ActionKind::attack,0);resolve(p.get());
    require(cards_priority_move_card(p.get(),0,Zone::graveyard),"C65 source removal before delay");
    step_to_end(p.get());resolve(p.get());
    end=read(p.get());
    require(end->cards[4].zone==absent&&end->cards[5].zone==absent&&count(*end,2)==0,
            "C65 both live members sacrificed on trigger resolution");
    verify(p.get());

    // Two batches retain separate stack identities and are ordered normally.
    img=fixture(CardKind::c65_probe_attack);img->cards[0].zone=battlefield;
    img->cards[1].zone=battlefield;img->cards[1].kind=static_cast<int>(CardKind::c65_probe_attack);
    img->cards[1].next_in_library=no_target;img->library_top[0]=2;
    p=load(*img);resolve(p.get());resolve(p.get());act(p.get(),ActionKind::attack,0);act(p.get(),ActionKind::attack,1);
    require(read(p.get())->decision==static_cast<int>(Decision::trigger_order),"C65 order ordinary attack triggers");
    act(p.get(),ActionKind::order_trigger,0);resolve(p.get());resolve(p.get());
    require(count(*read(p.get()),1)==2&&read(p.get())->card_count==8,"C65 two independently scheduled batches");
    step_to_end(p.get());
    require(read(p.get())->decision==static_cast<int>(Decision::trigger_order)&&count(*read(p.get()),2)==2,
            "C65 delayed triggers enter ordinary ordering decision");
    verify(p.get());predict(semantic,p.get());predict(contextual,p.get());
    act(p.get(),ActionKind::order_trigger,0);
    require(read(p.get())->stack_size==2,"C65 both delayed triggers placed on stack");
    verify(p.get());resolve(p.get());
    require(count(*read(p.get()),2)==1,"C65 one stack item resolves only its own batch");
    resolve(p.get());require(count(*read(p.get()),2)==0,"C65 second batch resolves");
    verify(p.get());

    // Death partition covers the source and another friendly creature exactly once each.
    img=fixture(CardKind::c65_probe_death);img->cards[0].zone=battlefield;
    img->cards[1].zone=battlefield;img->cards[1].kind=static_cast<int>(CardKind::sworn_guardian);
    img->cards[1].next_in_library=no_target;img->library_top[0]=2;
    p=load(*img);
    require(cards_priority_move_card(p.get(),1,Zone::graveyard),"C65 other friendly death");
    resolve(p.get());require(read(p.get())->life[0]==21,"C65 other death once");
    require(cards_priority_move_card(p.get(),0,Zone::graveyard),"C65 source death");
    resolve(p.get());require(read(p.get())->life[0]==22,"C65 self death once");
    verify(p.get());

    // A delay created during the end step waits for the following end step.
    img=fixture(CardKind::c65_probe_exile);img->phase=endstep;img->main_phase=0;
    p=load(*img);act(p.get(),ActionKind::cast,0);resolve(p.get());resolve(p.get());
    require(read(p.get())->cards[4].zone==battlefield&&count(*read(p.get()),1)==1,
            "C65 delay created after beginning of end step waits");
    resolve(p.get());require(read(p.get())->turn==3&&read(p.get())->cards[4].zone==battlefield,
            "C65 token survives cleanup");
    // No attacker is declared in the opponent's next combat.
    for(int i=0;i<40&&read(p.get())->phase!=endstep;++i) {
        auto image=read(p.get());
        if(image->decision==static_cast<int>(Decision::attackers)||image->decision==static_cast<int>(Decision::blockers)) {
            std::vector<PriorityAction> acts(cards_priority_actions(p.get(),nullptr,0));
            cards_priority_actions(p.get(),acts.data(),acts.size());
            auto skip=std::find_if(acts.begin(),acts.end(),[](auto a){return a.kind==static_cast<int>(ActionKind::skip_combat_card);});
            require(skip!=acts.end()&&cards_priority_apply(p.get(),*skip),"C65 skip combat");
        } else act(p.get(),ActionKind::pass);
    }
    require(read(p.get())->phase==endstep&&count(*read(p.get()),2)==1,"C65 following end step queues exile");
    verify(p.get());resolve(p.get());
    require(read(p.get())->cards[4].zone==absent,"C65 exile branch resolves");
    verify(p.get());
    std::cout<<"C65 delayed batch creation, stack timing, source removal, slot reuse, control, next-step exile, search, inference and undo passed\n";
}

void c64_primitives(PooledModel* semantic, PooledModel* contextual) {
    constexpr auto battle = static_cast<int>(Zone::battlefield);
    constexpr auto grave = static_cast<int>(Zone::graveyard);
    auto p = load(*fixture(CardKind::c64_probe_prefix));
    act(p.get(),ActionKind::cast,0);resolve(p.get());
    require(read(p.get())->stack_size==1,"C64 normal ETB trigger");
    resolve(p.get());
    auto middle=read(p.get());
    require(middle->life[0]==22 && middle->decision==static_cast<int>(Decision::optional_effect)
            && middle->card_count==4 && middle->cards[0].plus_counters==0,
            "C64 prefix executed before a mandatory branch");
    verify(p.get());predict(semantic,p.get());predict(contextual,p.get());
    const auto mark=cards_priority_mark(p.get());const auto hash=cards_priority_hash(p.get());
    SampledSearchConfig search{};search.seed=64;search.worlds=2;search.iterations=16;search.depth=4;
    search.selection=SearchSelection::neural_puct;search.model=semantic;
    InformationSearchResult result{};
    require(cards_priority_information_search(p.get(),&search,&result)
            &&result.summary.root_actions==2&&cards_priority_hash(p.get())==hash,
            "C64 two branch search and unchanged position");
    act(p.get(),ActionKind::accept_effect);
    auto after=read(p.get());
    require(after->life[0]==22&&after->cards[0].plus_counters==1&&after->card_count==4,
            "C64 counter branch never repeats prefix");
    verify(p.get());
    require(cards_priority_undo(p.get(),mark)&&cards_priority_hash(p.get())==hash,"C64 counter undo");
    act(p.get(),ActionKind::decline_effect);
    after=read(p.get());
    require(after->life[0]==22&&after->cards[0].plus_counters==0&&after->card_count==5
            &&after->cards[4].zone==battle&&after->cards[4].kind==static_cast<int>(CardKind::c64_probe_token),
            "C64 declining counters creates one specified token, not nothing");
    verify(p.get());
    require(cards_priority_undo(p.get(),mark)&&cards_priority_hash(p.get())==hash,"C64 token undo");
    auto restored=load(*middle);
    act(restored.get(),ActionKind::decline_effect);
    verify(restored.get());
    require(read(restored.get())->card_count==5,"C64 snapshot restores branch");
    // A source that has left the battlefield cannot be chosen for counters.
    p=load(*fixture(CardKind::c64_probe_choice));
    act(p.get(),ActionKind::cast,0);resolve(p.get());
    require(cards_priority_move_card(p.get(),0,Zone::graveyard),"C64 source leaves before trigger resolves");
    resolve(p.get());
    after=read(p.get());
    require(after->cards[0].zone==grave&&after->cards[0].plus_counters==0&&after->card_count==5
            &&after->cards[4].zone==battle&&after->decision!=static_cast<int>(Decision::optional_effect),
            "C64 absent source automatically takes token branch");
    verify(p.get());
    // If the original physical card returns, it is still a new object.
    p=load(*fixture(CardKind::c64_probe_choice));
    act(p.get(),ActionKind::cast,0);resolve(p.get());
    require(cards_priority_move_card(p.get(),0,Zone::graveyard)
            &&cards_priority_move_card(p.get(),0,Zone::battlefield),"C64 source changes revision");
    // The test move API can generate a second entry trigger; use its event
    // stack in normal LIFO order instead of altering revision fields.
    for(int i=0;i<6 && (read(p.get())->stack_size || read(p.get())->decision==static_cast<int>(Decision::optional_effect));++i) {
        if(read(p.get())->decision==static_cast<int>(Decision::optional_effect))
            act(p.get(),ActionKind::accept_effect);
        else resolve(p.get());
    }
    after=read(p.get());
    require(after->stack_size==0&&after->decision!=static_cast<int>(Decision::optional_effect)
            &&after->card_count==5&&after->cards[0].plus_counters<=2&&after->cards[4].zone==battle,
            "C64 old trigger never counters a new revision");
    verify(p.get());
    std::cout<<"C64 mandatory counter-or-token branch, prefix, source revision, search, inference, snapshot and undo passed\n";
}

void c61_primitives(PooledModel* semantic, PooledModel* contextual) {
    constexpr int absent=static_cast<int>(Zone::absent), battlefield=static_cast<int>(Zone::battlefield);
    const auto menu=[](PriorityPosition* p) {
        std::vector<PriorityAction> acts(cards_priority_actions(p,nullptr,0));
        cards_priority_actions(p,acts.data(),acts.size());return acts;
    };
    auto img=fixture(CardKind::c61_probe_make_mana);
    img->cards[1].kind=static_cast<int>(CardKind::c61_probe_pay_mana);
    img->cards[1].zone=static_cast<int>(Zone::hand);
    img->library_top[0]=2;img->cards[1].next_in_library=no_target;
    img->menu_flags=MenuFlag::offer_mana;
    for(int c=0;c<color_count;++c)img->mana[c][0]=0;
    auto p=load(*img);
    act(p.get(),ActionKind::cast,0);resolve(p.get());
    auto created=read(p.get());
    require(created->card_count==6&&created->cards[4].zone==battlefield&&created->cards[5].zone==battlefield,
            "C61 creates two consumable sources");
    auto mark=cards_priority_mark(p.get());auto hash=cards_priority_hash(p.get());
    predict(semantic,p.get());predict(contextual,p.get());
    auto choices=menu(p.get());
    auto red=std::find_if(choices.begin(),choices.end(),[](auto a){
        return a.kind==static_cast<int>(ActionKind::activate)&&a.card==4&&cards::activation_index(a.ability)==1;});
    require(red!=choices.end()&&red->cost_card==4,"C61 explicit red option binds its own cost");
    require(cards_priority_apply(p.get(),*red),"C61 direct mana activation");
    auto paid=read(p.get());
    require(paid->cards[4].zone==absent&&paid->cards[5].zone==battlefield
        &&paid->mana[static_cast<int>(Color::red)][0]==1&&paid->stack_size==0,"C61 no stack, fixed output and consumed token");
    verify(p.get());predict(contextual,p.get());
    require(cards_priority_undo(p.get(),mark)&&cards_priority_hash(p.get())==hash,"C61 manual undo");
    act(p.get(),ActionKind::cast,1);
    paid=read(p.get());
    require(paid->cards[4].zone==absent&&paid->cards[5].zone==absent&&paid->stack_size==1
        &&paid->mana[static_cast<int>(Color::red)][0]==0&&paid->mana[static_cast<int>(Color::blue)][0]==0,
        "C61 automatic payment consumes two distinct sources");
    verify(p.get());predict(semantic,p.get());predict(contextual,p.get());
    resolve(p.get());require(read(p.get())->life[0]==22,"C61 paid spell resolves");
    require(cards_priority_undo(p.get(),mark)&&cards_priority_hash(p.get())==hash,"C61 automatic undo");
    // A real renewable source must be preferred to spending a second token.
    auto reuse=read(p.get());
    reuse->cards[2].zone=battlefield;reuse->library_top[0]=no_target;
    reuse->cards[2].next_in_library=no_target;
    p=load(*reuse);act(p.get(),ActionKind::cast,1);paid=read(p.get());
    require(paid->cards[2].zone==battlefield&&paid->cards[2].tapped
        &&((paid->cards[4].zone==absent)!=(paid->cards[5].zone==absent)),"C61 preserves renewable and unused consumable");
    verify(p.get());
    auto double_img=fixture(CardKind::c61_probe_double_mana);double_img->menu_flags=MenuFlag::offer_mana;
    for(int c=0;c<color_count;++c)double_img->mana[c][0]=0;
    p=load(*double_img);act(p.get(),ActionKind::cast,0);resolve(p.get());
    predict(semantic,p.get());predict(contextual,p.get());
    act(p.get(),ActionKind::activate,0);paid=read(p.get());
    require(paid->cards[0].zone==battlefield&&paid->cards[0].tapped
        &&paid->mana[static_cast<int>(Color::red)][0]==2&&paid->stack_size==0,"C61 fixed multiunit renewable mana");
    verify(p.get());
    std::cout<<"C61: explicit and automatic consumable mana, renewable preference, multiunit output, neural menus and undo passed\n";
}

int main() {
    const auto creator = CardKind::c50_probe_high_creature;
    const auto spell = CardKind::c50_probe_high_spell;
    const auto token = CardKind::c50_probe_high_token;
    require(cards_entity_identity_count() >= 512 && !cards_entity_identity_supported(),
            "catalog exceeds one-hot ablation width");
    for (auto name : {std::string_view("C50 High-ID Creature"), std::string_view("C50 High-ID Spell"),
                      std::string_view("C50 High-ID Token")})
        require(cards_definition_id(name.data(),name.size()) > 336,"high-ID name lookup");
    require(cards_definition_id("C50 High-ID Creature",sizeof("C50 High-ID Creature")-1) == static_cast<int>(creator), "exact native ID");
    auto p = load(*fixture(creator));
    const auto mark = cards_priority_mark(p.get());
    const auto hash = cards_priority_hash(p.get());
    const auto dir = std::filesystem::current_path();
    const auto semantic_path = dir / "c50_capacity_semantic.bin";
    const auto identity_path = dir / "c50_capacity_identity.bin";
    const auto contextual_path = dir / "c50_capacity_contextual.bin";
    write_model(semantic_path,64 | 32 | 16);
    write_model(contextual_path,64 | 32 | 16,true);
    write_model(identity_path,6 | 128);
    // Relative fixed ASCII filenames also work when the CTest directory has Unicode.
    std::unique_ptr<PooledModel, decltype(&cards_pooled_model_destroy)> semantic(
        cards_pooled_model_load("c50_capacity_semantic.bin"),cards_pooled_model_destroy);
    std::unique_ptr<PooledModel, decltype(&cards_pooled_model_destroy)> identity(
        cards_pooled_model_load("c50_capacity_identity.bin"),cards_pooled_model_destroy);
    std::unique_ptr<PooledModel, decltype(&cards_pooled_model_destroy)> contextual(
        cards_pooled_model_load("c50_capacity_contextual.bin"),cards_pooled_model_destroy);
    std::filesystem::remove(contextual_path);
    std::filesystem::remove(semantic_path);
    std::filesystem::remove(identity_path);
    require(semantic && contextual && cards_native_model_schema(semantic.get()) == 5
            && cards_native_model_schema(contextual.get()) == 5 && !identity,
            "semantic model loads; oversized identity-only model rejects");
    c51_primitives(semantic.get(),contextual.get());
    c52_primitives(semantic.get(),contextual.get());
    c53_primitives(semantic.get(),contextual.get());
    c55_primitives(semantic.get(),contextual.get());
    c56_primitives(semantic.get(),contextual.get());
    c57_primitives(semantic.get(),contextual.get());
    c58_primitives(semantic.get(),contextual.get());
    c59_primitives(semantic.get(),contextual.get());
    c60_primitives(semantic.get(),contextual.get());
    c61_primitives(semantic.get(),contextual.get());
    c62_primitives(semantic.get(),contextual.get());
    c63_primitives(semantic.get(),contextual.get());
    c64_primitives(semantic.get(),contextual.get());
    c65_primitives(semantic.get(),contextual.get());
    predict(semantic.get(),p.get());
    predict(contextual.get(),p.get());
    act(p.get(),ActionKind::cast,0);
    resolve(p.get());
    require(read(p.get())->stack_size == 1, "high-ID ETB trigger");
    resolve(p.get());
    auto after = read(p.get());
    require(after->life[0] == 24 && after->cards[0].kind == static_cast<int>(creator)
            && after->cards[0].zone == static_cast<int>(Zone::battlefield), "high-ID creature resolves");
    verify(p.get());
    predict(semantic.get(),p.get());
    predict(contextual.get(),p.get());
    require(cards_priority_undo(p.get(),mark) && cards_priority_hash(p.get()) == hash, "high-ID undo");
    test(spell,false,token,2);
    auto token_board = load(*fixture(spell));
    predict(semantic.get(),token_board.get());
    predict(contextual.get(),token_board.get());
    act(token_board.get(),ActionKind::cast,0);
    resolve(token_board.get());
    predict(semantic.get(),token_board.get());
    predict(contextual.get(),token_board.get());
    GameConfig game{};
    game.seed = 123; game.starting_player = 0; game.starting_life = 20;
    game.opening_hand_size = 1; game.minimum_deck_size = 2;
    game.deck_size[0] = game.deck_size[1] = 2;
    game.definitions[0] = static_cast<int>(creator);
    game.definitions[1] = static_cast<int>(spell);
    game.definitions[2] = game.definitions[3] = static_cast<int>(CardKind::mountain);
    Handle decks(cards_start_game(&game),cards_priority_destroy);
    require(bool(decks),"deck construction and profiling with high-ID cards");
    predict(semantic.get(),decks.get());
    predict(contextual.get(),decks.get());
    std::cout << "C50: " << cards_entity_identity_count()
              << " definitions, high-ID actions, token creation, snapshots, undo, deck profiles, "
              << "semantic feature extraction and finite CARDPV09/CARDPV10 schema-5 predictions passed; identity-only rejected\n";
}
