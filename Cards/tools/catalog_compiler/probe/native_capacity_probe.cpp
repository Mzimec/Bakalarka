#include "model/encoder.hpp"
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
    result.called = true;
}
void predict(PooledModel* model, PriorityPosition* position) {
    std::vector<PriorityAction> acts(cards_priority_actions(position,nullptr,0));
    require(!acts.empty(), "legal decision menu");
    cards_priority_actions(position,acts.data(),acts.size());
    Visit check{acts.size()};
    const auto image = read(position);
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
    require((read(p.get())->life_lost_this_turn&(1<<7))!=0,"C52 cast history recorded");
    require(cards_priority_move_card(p.get(),4,Zone::graveyard),"C52 move creature to graveyard");
    require((read(p.get())->life_lost_this_turn&(1<<6))!=0,"C52 death recorded even without death observers");
    verify(p.get());require(cards_priority_undo(p.get(),mark)&&cards_priority_hash(p.get())==hash,"C52 history undo");

    img=fixture(CardKind::c52_probe_history);
    img->cards[0].zone=static_cast<int>(Zone::battlefield);
    p=load(*img);mark=cards_priority_mark(p.get());hash=cards_priority_hash(p.get());
    resolve(p.get());resolve(p.get());
    require(read(p.get())->decision==static_cast<int>(Decision::attackers),"C52 attacker declaration");
    act(p.get(),ActionKind::attack,0);
    require((read(p.get())->life_lost_this_turn&(1<<4))!=0,"C52 attack history recorded");
    verify(p.get());
    for(int n=0;n<32&&read(p.get())->turn==2;++n)act(p.get(),ActionKind::pass);
    require(read(p.get())->turn>2&&(read(p.get())->life_lost_this_turn&(1<<4))==0,"C52 history reset next turn");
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
        img->life_lost_this_turn=condition ? 2 : 0;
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
