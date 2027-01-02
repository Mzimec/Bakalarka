// Reuse the public snapshot and menu helpers of the differential probe.
#define main r1_differential_main
#include "native_linked_probe.cpp"
#undef main
#include "model/encoder.hpp"

namespace {
void require(bool ok,const char* msg) {
    if(!ok){std::cerr<<"R1J failure: "<<msg<<'\n';std::exit(1);}
}
void apply(PriorityPosition* p,ActionKind kind,int card=-2,int ability=-2,int target=-2) {
    auto choices=menu(p);
    auto it=std::find_if(choices.begin(),choices.end(),[&](auto a){
        return a.kind==static_cast<int>(kind)&&(card==-2||a.card==card)
            &&(ability==-2||a.ability==ability)&&(target==-2||a.target==target);
    });
    require(it!=choices.end(),"action exists");
    require(cards_priority_apply(p,*it),"action applies");
    require(snapshot_ok(p),"snapshot and hash after action");
}
void settle(PriorityPosition* p) {
    int steps=0;
    require(drain(p,steps)=="ok","drain");
}
void restore(PriorityPosition* p,std::size_t mark,std::uint64_t hash) {
    require(cards_priority_undo(p,mark)&&cards_priority_hash(p)==hash&&snapshot_ok(p),"undo");
}
void death() {
    auto x=board(static_cast<int>(CardKind::midnight_reaper),Zone::battlefield);
    auto p=load(*x);require(bool(p),"death setup");
    const auto mark=cards_priority_mark(p.get()), hash=cards_priority_hash(p.get());
    require(cards_priority_move_card(p.get(),3,Zone::graveyard),"opponent death");
    settle(p.get());require(image(p.get())->life[0]==20,"opposing death excluded");
    require(cards_priority_move_card(p.get(),1,Zone::graveyard),"friendly death");
    settle(p.get());auto after=image(p.get());
    require(after->life[0]==19&&after->library_top[0]==x->library_top[0]+1,"friendly death damage and draw");
    require(cards_priority_move_card(p.get(),0,Zone::graveyard),"source death");
    settle(p.get());after=image(p.get());
    require(after->life[0]==18&&after->library_top[0]==x->library_top[0]+2,"self death damage and draw");
    restore(p.get(),mark,hash);
    x->cards[13].zone=static_cast<int>(Zone::hand);x->cards[13].controlled_since=0;
    p=load(*x);require(bool(p),"token producer setup");
    apply(p.get(),ActionKind::cast,13);settle(p.get());
    after=image(p.get());
    int token=-1;
    for(int i=0;i<after->card_count;++i)
        if(after->cards[i].zone==static_cast<int>(Zone::battlefield)
            &&cards::definition(after->cards[i].kind).token){token=i;break;}
    require(token>=0,"producer created token");
    require(cards_priority_move_card(p.get(),token,Zone::graveyard),"token death");
    settle(p.get());require(image(p.get())->life[0]==20,"token death excluded");
}
void damaged_death() {
    auto x=board(static_cast<int>(CardKind::predator_ooze),Zone::battlefield);
    x->phase=static_cast<int>(Phase::begin_combat);x->main_phase=0;
    auto p=load(*x);require(bool(p),"damage setup");
    const auto mark=cards_priority_mark(p.get()),hash=cards_priority_hash(p.get());
    apply(p.get(),ActionKind::pass);apply(p.get(),ActionKind::pass);
    for(int n=0;n<20&&image(p.get())->decision==static_cast<int>(Decision::attackers);++n) {
        int card=image(p.get())->decision_card-1;
        apply(p.get(),card==0?ActionKind::attack:ActionKind::skip_combat_card,card);
    }
    settle(p.get());
    require(image(p.get())->cards[0].plus_counters==1,"attack counter");
    apply(p.get(),ActionKind::pass);apply(p.get(),ActionKind::pass);
    for(int n=0;n<20&&image(p.get())->decision==static_cast<int>(Decision::blockers);++n) {
        int card=image(p.get())->decision_card-1;
        apply(p.get(),card==3?ActionKind::block:ActionKind::skip_combat_card,card,-2,card==3?0:-2);
    }
    settle(p.get());apply(p.get(),ActionKind::pass);apply(p.get(),ActionKind::pass);
    settle(p.get());
    require(image(p.get())->cards[3].damage>0,"source dealt actual combat damage");
    require(cards_priority_move_card(p.get(),4,Zone::graveyard),"unrelated death");
    settle(p.get());require(image(p.get())->cards[0].plus_counters==1,"undamaged victim excluded");
    require(cards_priority_move_card(p.get(),3,Zone::graveyard),"damaged victim death");
    settle(p.get());require(image(p.get())->cards[0].plus_counters==2,"damage history trigger");
    restore(p.get(),mark,hash);
}
void attack_group(int count) {
    auto x=board(static_cast<int>(CardKind::armasaur_guide),Zone::battlefield);
    x->phase=static_cast<int>(Phase::begin_combat);x->main_phase=0;
    x->cards[2].kind=static_cast<int>(CardKind::linden_the_steadfast_queen);
    auto p=load(*x);require(bool(p),"attack setup");
    const auto mark=cards_priority_mark(p.get()), hash=cards_priority_hash(p.get());
    apply(p.get(),ActionKind::pass);apply(p.get(),ActionKind::pass);
    for(int steps=0;steps<20&&image(p.get())->decision==static_cast<int>(Decision::attackers);++steps) {
        auto choices=menu(p.get());
        // Consume exactly the current candidate, including explicit skips.
        auto skip=std::find_if(choices.begin(),choices.end(),[](auto a){return a.kind==static_cast<int>(ActionKind::skip_combat_card);});
        require(skip!=choices.end(),"skip candidate");
        int card=skip->card;
        apply(p.get(),card<count?ActionKind::attack:ActionKind::skip_combat_card,card);
    }
    settle(p.get());
    auto after=image(p.get());
    require(after->life[0]==20+(count==3?2:1),"white attackers only");
    int counters=0;for(int i=0;i<after->card_count;++i)counters+=after->cards[i].plus_counters;
    require(counters==(count==3?1:0),"attack count threshold");
    restore(p.get(),mark,hash);
}
void tap() {
    auto x=board(static_cast<int>(CardKind::r1j_tap_witness),Zone::hand);
    x->cards[10].kind=static_cast<int>(CardKind::r1j_tap_spell);
    x->cards[11].kind=static_cast<int>(CardKind::r1j_tap_spell);
    auto p=load(*x);require(bool(p),"tap setup");
    auto mark=cards_priority_mark(p.get()), hash=cards_priority_hash(p.get());
    apply(p.get(),ActionKind::cast,0);settle(p.get());
    require(image(p.get())->cards[0].tapped&&image(p.get())->life[0]==20,"entry tapped is not a transition");
    apply(p.get(),ActionKind::cast,10,-2,0);settle(p.get());
    require(image(p.get())->life[0]==20,"already tapped is not a transition");
    apply(p.get(),ActionKind::activate,0,1);settle(p.get());
    require(!image(p.get())->cards[0].tapped,"untap activation");
    apply(p.get(),ActionKind::cast,11,-2,0);settle(p.get());
    require(image(p.get())->cards[0].tapped&&image(p.get())->life[0]==21,"targeted tap delivers trigger");
    restore(p.get(),mark,hash);
    // A mature creature can tap to pay an activation cost.
    x->cards[0].zone=static_cast<int>(Zone::battlefield);
    x->cards[0].controlled_since=1;
    p=load(*x);require(bool(p),"tap activation setup");
    mark=cards_priority_mark(p.get());hash=cards_priority_hash(p.get());
    apply(p.get(),ActionKind::activate,0,0);settle(p.get());
    require(image(p.get())->cards[0].tapped&&image(p.get())->life[0]==23,"tap cost and activated effect");
    restore(p.get(),mark,hash);
}
void mixed_abilities(CardKind kind, std::initializer_list<Color> colors) {
    auto x=board(static_cast<int>(kind),Zone::battlefield);
    const auto& d=cards::definition(static_cast<int>(kind));
    require(d.activations.size()==1+colors.size()&&!d.intrinsic_land_mana(),"mixed definition shape");
    require(d.mana_recipe_index(0)==-1,"ordinary ability is not mana recipe");
    auto p=load(*x);require(bool(p),"mixed ability setup");
    const auto mark=cards_priority_mark(p.get()),hash=cards_priority_hash(p.get());
    for(const auto& a:menu(p.get())) {
        require(a.card!=0||a.kind!=static_cast<int>(ActionKind::tap_mana),"no implicit colored land mana");
    }
    apply(p.get(),ActionKind::activate,0,0);settle(p.get());
    auto after=image(p.get());
    require(after->life[0]==22&&after->cards[0].tapped,"ordinary tap activation");
    for(int c=0;c<color_count;++c)require(after->mana[c][0]==x->mana[c][0],"ordinary cost did not create mana");
    restore(p.get(),mark,hash);
    int index=1;
    for(Color color:colors) {
        require(d.mana_recipe_index(index)==index-1,"compact mana recipe ordinal");
        apply(p.get(),ActionKind::activate,0,index);
        after=image(p.get());
        require(after->life[0]==20&&after->cards[0].tapped,"mana ability did not use ordinary command");
        for(int c=0;c<color_count;++c)
            require(after->mana[c][0]==x->mana[c][0]+(c==static_cast<int>(color)?1:0),"mana color and amount");
        restore(p.get(),mark,hash);
        ++index;
    }
}
#ifdef CARDS_RUNTIME_ONLY_CATALOG
void composable_target_filters() {
    auto has_cast=[](PriorityPosition* p,int target,int mode=0) {
        const auto actions=menu(p);
        return std::any_of(actions.begin(),actions.end(),[&](auto a) {
            return a.kind==static_cast<int>(ActionKind::cast) && a.card==0
                && a.target==target && cards::cast_mode(a.ability)==mode;
        });
    };
    for(auto kind : {CardKind::make_your_move,CardKind::broken_wings}) {
        auto x=board(static_cast<int>(kind),Zone::hand);
        x->cards[14].kind=static_cast<int>(CardKind::expedition_map); // noncreature artifact
        auto p=load(*x);require(bool(p),"alternative filter import");
        require(!has_cast(p.get(),1) && !has_cast(p.get(),5),"small nonflying creature and land excluded");
        require(has_cast(p.get(),2) && has_cast(p.get(),14) && has_cast(p.get(),15),"creature characteristic or artifact or enchantment");
        require(has_cast(p.get(),4)==(kind==CardKind::make_your_move),"high-power nonflying alternate");
        auto mark=cards_priority_mark(p.get()),hash=cards_priority_hash(p.get());
        apply(p.get(),ActionKind::cast,0,-2,15);
        settle(p.get());
        require(image(p.get())->cards[15].zone==static_cast<int>(Zone::graveyard),"enchantment branch resolves");
        restore(p.get(),mark,hash);
        apply(p.get(),ActionKind::cast,0,-2,2);
        // Original target incarnation is no longer legal at resolution.
        require(cards_priority_move_card(p.get(),2,Zone::graveyard),"remove target");
        require(cards_priority_move_card(p.get(),2,Zone::battlefield),"new target incarnation");
        settle(p.get());
        require(image(p.get())->cards[2].zone==static_cast<int>(Zone::battlefield),"do not destroy new incarnation");
        restore(p.get(),mark,hash);
    }
    {
        auto x=board(static_cast<int>(CardKind::valorous_stance),Zone::hand);
        auto p=load(*x);require(bool(p),"modal filter import");
        require(has_cast(p.get(),1,1)&&!has_cast(p.get(),1,2),"mode one and two have independent filters");
        require(has_cast(p.get(),2,1)&&has_cast(p.get(),2,2),"toughness permits both modes");
        auto mark=cards_priority_mark(p.get()),hash=cards_priority_hash(p.get());
        apply(p.get(),ActionKind::cast,0,cards::cast_key(2,0),2);
        settle(p.get());
        require(image(p.get())->cards[2].zone==static_cast<int>(Zone::graveyard),"filtered mode resolves");
        restore(p.get(),mark,hash);
    }
    for (auto opponent_spell : {CardKind::shock,CardKind::sentinel_spider,CardKind::sworn_guardian}) {
        auto x=board(static_cast<int>(CardKind::flashfreeze),Zone::hand);
        x->active=x->priority=1;
        for(int c=0;c<color_count;++c)x->mana[c][1]=6;
        x->cards[12].kind=static_cast<int>(opponent_spell);
        auto p=load(*x);require(bool(p),"spell color filter import");
        auto mark=cards_priority_mark(p.get()),hash=cards_priority_hash(p.get());
        apply(p.get(),ActionKind::cast,12);
        if(cards_priority_actor(p.get())==1)apply(p.get(),ActionKind::pass);
        const bool eligible=opponent_spell!=CardKind::sworn_guardian;
        require(has_cast(p.get(),12)==eligible,"spell color union is checked");
        if(eligible) {
            apply(p.get(),ActionKind::cast,0,-2,12);
            settle(p.get());
            require(image(p.get())->cards[12].zone==static_cast<int>(Zone::graveyard),"eligible spell countered");
        }
        restore(p.get(),mark,hash);
    }
    {
        auto x=board(static_cast<int>(CardKind::thrill_of_possibility),Zone::hand);
        auto p=load(*x);require(bool(p),"additional discard cost import");
        auto actions=menu(p.get());
        auto it=std::find_if(actions.begin(),actions.end(),[](auto a){
            return a.card==0&&a.kind==static_cast<int>(ActionKind::cast)&&a.cost_card==10;
        });
        require(it!=actions.end(),"additional discard choice exists");
        auto mark=cards_priority_mark(p.get()),hash=cards_priority_hash(p.get());
        require(cards_priority_apply(p.get(),*it),"cast with additional discard");
        require(image(p.get())->cards[10].zone==static_cast<int>(Zone::graveyard),"discard happens before resolution");
        settle(p.get());
        require(image(p.get())->library_top[0]==x->library_top[0]+2,"draw two on resolution");
        restore(p.get(),mark,hash);
    }
    {
        auto x=board(static_cast<int>(CardKind::wingspan_stride),Zone::hand);
        auto p=load(*x);require(bool(p),"aura activation import");
        auto mark=cards_priority_mark(p.get()),hash=cards_priority_hash(p.get());
        apply(p.get(),ActionKind::cast,0,-2,1);settle(p.get());
        require(image(p.get())->cards[0].zone==static_cast<int>(Zone::battlefield)
                && image(p.get())->cards[0].attached_to==1,"aura attached before ordinary ability");
        apply(p.get(),ActionKind::activate,0);settle(p.get());
        require(image(p.get())->cards[0].zone==static_cast<int>(Zone::hand)
                && image(p.get())->cards[0].attached_to==no_target,"aura return and detachment");
        restore(p.get(),mark,hash);
    }
    std::cout<<"R1U composable targets, modal filters, colored spell targets, discard cost, aura activation and undo passed\n";
}
void bound_pair_programs() {
    auto pick=[](PriorityPosition* p, int left,int right,int paid_x=0) {
        auto actions=menu(p);
        auto it=std::find_if(actions.begin(),actions.end(),[&](auto a) {
            return a.kind==static_cast<int>(ActionKind::cast)&&a.card==0&&a.target==left
                &&a.second_target==right&&cards::payment_x(a.ability)==paid_x;
        });
        require(it!=actions.end(),"fixed pair cast exists");
        require(cards_priority_apply(p,*it)&&snapshot_ok(p),"fixed pair cast applies");
    };
    for(int variant=0;variant<3;++variant) {
        auto x=board(static_cast<int>(CardKind::felling_blow),Zone::hand);
        auto p=load(*x);require(bool(p),"pair import");
        auto mark=cards_priority_mark(p.get()),hash=cards_priority_hash(p.get());
        pick(p.get(),2,4);
        if(variant==1) {
            require(cards_priority_move_card(p.get(),4,Zone::graveyard),"remove right");
            require(cards_priority_move_card(p.get(),4,Zone::battlefield),"new right incarnation");
        }
        if(variant==2)require(cards_priority_move_card(p.get(),2,Zone::graveyard),"remove left");
        settle(p.get());auto a=image(p.get());
        require(a->cards[2].plus_counters==(variant==2?0:1),"counter depends only on left");
        require(a->cards[4].zone==static_cast<int>(variant==0?Zone::graveyard:Zone::battlefield),
                "damage uses current power and both live bindings");
        require(a->cards[4].damage==0,"no damage to invalid or new object");
        restore(p.get(),mark,hash);
    }
    for(int variant=0;variant<3;++variant) {
        auto x=board(static_cast<int>(CardKind::mabels_mettle),Zone::hand);
        auto p=load(*x);require(bool(p),"optional pair import");
        auto actions=menu(p.get());
        require(std::none_of(actions.begin(),actions.end(),[](auto a) {
            return a.card==0&&a.kind==static_cast<int>(ActionKind::cast)&&a.target==a.second_target;
        }),"distinct targets enforced");
        auto mark=cards_priority_mark(p.get()),hash=cards_priority_hash(p.get());
        pick(p.get(),1,variant==0?no_target:2);
        if(variant==2)require(cards_priority_move_card(p.get(),1,Zone::graveyard),"remove primary");
        settle(p.get());auto a=image(p.get());
        require(a->cards[1].temporary_power==(variant==2?0:2),"first target adjustment");
        require(a->cards[2].temporary_power==(variant==0?0:1),"optional second target adjustment");
        restore(p.get(),mark,hash);
    }
    for(int amount:{0,3}) {
        auto x=board(static_cast<int>(CardKind::primal_might),Zone::hand);
        auto p=load(*x);require(bool(p),"X pair import");
        auto mark=cards_priority_mark(p.get()),hash=cards_priority_hash(p.get());
        pick(p.get(),2,no_target,amount);settle(p.get());
        require(image(p.get())->cards[2].temporary_power==amount&&image(p.get())->cards[2].temporary_toughness==amount,
                "same paid X available to both scalar operands");
        restore(p.get(),mark,hash);
        x=board(static_cast<int>(CardKind::exsanguinate),Zone::hand);
        p=load(*x);require(bool(p),"X result import");
        mark=cards_priority_mark(p.get());hash=cards_priority_hash(p.get());
        pick(p.get(),no_target,no_target,amount);settle(p.get());
        require(image(p.get())->life[0]==20+amount&&image(p.get())->life[1]==20-amount,"paid X and observed life-loss binding");
        restore(p.get(),mark,hash);
    }
    std::cout<<"R1V independent and optional target bindings, stale targets, paid X, observed results and undo passed\n";
}
void bound_results() {
    for (int skipped : {0,1,2}) {
        auto x=board(static_cast<int>(CardKind::r1t_draw_result),Zone::hand);
        auto p=load(*x);require(bool(p),"draw result setup");
        if (skipped) {
            PlayerEventReplacement rule{};
            rule.transform=PlayerEventTransform::skip_draw;
            rule.player=0;rule.uses=skipped;rule.budget=-1;
            require(cards_priority_install_player_replacement(p.get(),&rule),"skip draw replacement");
        }
        auto mark=cards_priority_mark(p.get()),hash=cards_priority_hash(p.get());
        apply(p.get(),ActionKind::cast,0);settle(p.get());
        auto after=image(p.get());
        require(after->life[0]==22-skipped&&after->library_top[0]==x->library_top[0]+2-skipped,"observed draw count, including replacements");
        restore(p.get(),mark,hash);
    }
    for (bool accept : {false,true}) {
        auto x=board(static_cast<int>(CardKind::r1t_draw_result),Zone::hand);
        auto p=load(*x);require(bool(p),"optional result replacement setup");
        PlayerEventReplacement rule{};
        rule.transform=PlayerEventTransform::skip_draw;
        rule.player=0;rule.uses=1;rule.budget=-1;rule.optional=1;
        require(cards_priority_install_player_replacement(p.get(),&rule),"optional skip replacement");
        auto mark=cards_priority_mark(p.get()),hash=cards_priority_hash(p.get());
        apply(p.get(),ActionKind::cast,0);
        auto waiting=[&] {
            auto state=image(p.get());
            return state->decision==static_cast<int>(Decision::replacement_acceptance)
                ||state->replacement.decision==static_cast<int>(Decision::replacement_acceptance);
        };
        for (int n=0;n<10&&!waiting()&&image(p.get())->decision==static_cast<int>(Decision::priority);++n)
            apply(p.get(),ActionKind::pass);
        require(waiting(),"draw replacement decision");
        apply(p.get(),accept?ActionKind::accept_replacement:ActionKind::decline_replacement);
        // A declined one-use replacement may still be offered for the second draw.
        if (waiting())
            apply(p.get(),ActionKind::decline_replacement);
        settle(p.get());
        require(image(p.get())->life[0]==22-(accept?1:0),"observed result survives replacement replay");
        restore(p.get(),mark,hash);
    }
    {
        auto x=board(static_cast<int>(CardKind::r1t_life_result),Zone::hand);
        auto p=load(*x);require(bool(p),"life result setup");
        auto mark=cards_priority_mark(p.get()),hash=cards_priority_hash(p.get());
        apply(p.get(),ActionKind::cast,0);settle(p.get());
        require(image(p.get())->life[0]==23&&image(p.get())->life[1]==17,"observed life loss");
        restore(p.get(),mark,hash);
    }
    for (bool counter : {false,true}) {
        auto x=board(static_cast<int>(CardKind::trade_route_envoy),Zone::hand);
        x->cards[1].plus_counters=counter?1:0;
        auto p=load(*x);require(bool(p),"conditional result setup");
        auto mark=cards_priority_mark(p.get()),hash=cards_priority_hash(p.get());
        apply(p.get(),ActionKind::cast,0);settle(p.get());
        auto after=image(p.get());
        require(after->library_top[0]==x->library_top[0]+(counter?1:0)&&after->cards[0].plus_counters==(counter?0:1),"guarded effect result and zero default");
        restore(p.get(),mark,hash);
    }
    for (bool high : {false,true}) {
        auto x=board(static_cast<int>(CardKind::fabled_passage),Zone::battlefield);
        if (high) for (int slot : {8,11}) {
            x->cards[slot].zone=static_cast<int>(Zone::battlefield);
            x->cards[slot].controlled_since=1;
        }
        auto p=load(*x);require(bool(p),"bound search setup");
        auto mark=cards_priority_mark(p.get()),hash=cards_priority_hash(p.get());
        apply(p.get(),ActionKind::activate,0,0);
        for (int n=0;n<10&&image(p.get())->decision==static_cast<int>(Decision::priority);++n)
            apply(p.get(),ActionKind::pass);
        require(image(p.get())->decision==static_cast<int>(Decision::library_search),"search selection");
        int selected=x->library_top[0];
        apply(p.get(),ActionKind::search_select,selected);settle(p.get());
        auto after=image(p.get());
        require(after->cards[0].zone==static_cast<int>(Zone::graveyard)&&after->cards[selected].zone==static_cast<int>(Zone::battlefield)
                    && bool(after->cards[selected].tapped)==!high,"only selected land untaps at post-search threshold");
        restore(p.get(),mark,hash);
    }
    std::cout<<"R1T bound draw/life results, zero on skipped effect, library selection and undo passed\n";
}
void runtime_only_predicates() {
    require(cards_catalog_legacy_projection_available()==0,"runtime-only catalog advertises no model projection");
    std::size_t rows=0;
    require(!cards_entity_semantic_bundle(0,nullptr,0,&rows) && !cards_entity_identity_supported(),"disabled legacy semantic export");
    for (int life:{10,11}) {
        auto x=board(static_cast<int>(CardKind::r1s_player_predicate),Zone::hand);
        x->life[1]=life;
        auto p=load(*x);require(bool(p),"player predicate import");
        // Even a legal state and adequate output cannot yield placeholder features.
        std::vector<double> state(pooled_state_width);
        require(!cards_encode_pooled_v1(p.get(),nullptr,-1,nullptr,0,state.data(),nullptr),"disabled model feature export");
        auto mark=cards_priority_mark(p.get()),hash=cards_priority_hash(p.get());
        apply(p.get(),ActionKind::cast,0,-2,first_player_target+1);
        settle(p.get());require(image(p.get())->life[1]==life-(life==10?2:0),"live target player life predicate");
        restore(p.get(),mark,hash);
    }
    {
        auto x=board(static_cast<int>(CardKind::r1s_player_predicate),Zone::hand);
        x->life[1]=12;
        auto p=load(*x);require(bool(p),"response predicate import");
        auto mark=cards_priority_mark(p.get()),hash=cards_priority_hash(p.get());
        apply(p.get(),ActionKind::cast,0,-2,first_player_target+1);
        // Respond with Shock after the conditional spell is on the stack.
        apply(p.get(),ActionKind::cast,10,-2,first_player_target+1);
        settle(p.get());
        require(image(p.get())->life[1]==8,"target player life re-evaluated after response");
        restore(p.get(),mark,hash);
    }
    {
        auto x=board(static_cast<int>(CardKind::r1s_gain_history),Zone::hand);
        auto p=load(*x);require(bool(p),"history predicate import");
        auto mark=cards_priority_mark(p.get()),hash=cards_priority_hash(p.get());
        apply(p.get(),ActionKind::cast,0);settle(p.get());
        auto after=image(p.get());
        require(after->life[0]==23&&after->history.life_gained[0]==3
                &&after->library_top[0]==x->library_top[0]+1,"numeric current-turn gain history");
        restore(p.get(),mark,hash);
    }
    for (int attacked:{0,1}) {
        auto x=board(static_cast<int>(CardKind::r1s_conditional_discard),Zone::hand);
        x->history.attack_groups[0]=attacked;
        auto hand=[](const PositionImage& x) {
            int n=0;for(int i=0;i<x.card_count;++i)if(x.cards[i].owner==0&&x.cards[i].zone==static_cast<int>(Zone::hand))++n;
            return n;
        };
        auto p=load(*x);require(bool(p),"discard predicate import");
        auto mark=cards_priority_mark(p.get()),hash=cards_priority_hash(p.get());
        apply(p.get(),ActionKind::cast,0);settle(p.get());
        auto after=image(p.get());
        require(after->library_top[0]==x->library_top[0]+1
                &&hand(*after)==hand(*x)-(attacked?0:1),"conditional discard continuation");
        restore(p.get(),mark,hash);
    }
    for(bool high:{false,true}) {
        auto x=board(static_cast<int>(CardKind::r1s_power_sum),Zone::hand);
        if(!high)for(int i=1;i<x->card_count;++i) {
            if(x->cards[i].owner==0&&x->cards[i].zone==static_cast<int>(Zone::battlefield)
                    &&cards::definition(x->cards[i].kind).effect==cards::Effect::creature) {
                x->cards[i].zone=static_cast<int>(Zone::graveyard);
                x->cards[i].controlled_since=0;
            }
        }
        auto p=load(*x);require(bool(p),"power sum import");
        auto mark=cards_priority_mark(p.get()),hash=cards_priority_hash(p.get());
        apply(p.get(),ActionKind::cast,0);settle(p.get());
        require(image(p.get())->life[0]==20+(high?2:0),"aggregate sum of own creature powers");
        restore(p.get(),mark,hash);
    }
    {
        auto x=board(static_cast<int>(CardKind::r1s_mana_trigger),Zone::hand);
        auto p=load(*x);require(bool(p),"runtime-only creature import");
        auto mark=cards_priority_mark(p.get()),hash=cards_priority_hash(p.get());
        apply(p.get(),ActionKind::cast,0);settle(p.get());
        require(image(p.get())->life[0]==22,"runtime-only creature entry trigger");
        restore(p.get(),mark,hash);
        x=board(static_cast<int>(CardKind::r1s_mana_trigger),Zone::battlefield);
        p=load(*x);require(bool(p),"runtime-only mature creature import");
        mark=cards_priority_mark(p.get());hash=cards_priority_hash(p.get());
        apply(p.get(),ActionKind::activate,0,0);
        require(image(p.get())->mana[static_cast<int>(Color::green)][0]==x->mana[static_cast<int>(Color::green)][0]+1,"runtime-only mana ability");
        restore(p.get(),mark,hash);
    }
    std::cout<<"R1S runtime-only rules, target life, numeric history, conditional discard, aggregate and undo passed\n";
}
#endif
}
int main() {
    death();damaged_death();attack_group(2);attack_group(3);tap();
    mixed_abilities(CardKind::r1r_utility_land,{});
    mixed_abilities(CardKind::r1r_mixed_land,{Color::blue,Color::red});
    mixed_abilities(CardKind::r1r_mixed_creature,{Color::green});
    mixed_abilities(CardKind::r1r_mixed_artifact,{Color::black});
#ifdef CARDS_RUNTIME_ONLY_CATALOG
    runtime_only_predicates();
    bound_results();
    composable_target_filters();
    bound_pair_programs();
#endif
    std::cout<<"R1R ordinary/mana activation dispatch, source tap, no intrinsic phantom mana and undo passed\n";
    std::cout<<"R1J event regression passed: death, attack count/color, tap transitions, undo and snapshots\n";
}
