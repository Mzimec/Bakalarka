#include "../engine/priority_state.hpp"

namespace r1 = cards::r1;
using namespace cards::detail;

// Adapter deliberately delegates mutation to existing journaled operations,
// including replacement processing, event capture, and stack settlement.
struct PriorityPosition::SemanticHost {
    PriorityPosition& p;
    Word actor, origin, origin_revision, bound_target, bound_revision;
    TriggerFacts& facts;
    Word event, event_revision;
    Word bound_second, second_revision, x_value, bonus;
    std::span<const Word> selected_targets;
    Word choice_amount=0, chooser=0;
    bool choice(r1::Choice op, Word who, Word amount, const cards::LibrarySearch* search) {
        bool opened=false;
        if (op==r1::Choice::library_search) {
            if (!search || !search->valid() || search->maximum!=amount) throw std::logic_error("R1 invalid library selection");
            p.begin_library_search(origin,1,who,*search);
            opened=true;
        } else if (op==r1::Choice::discard || op==r1::Choice::force_sacrifice)
            opened=p.begin_move_choice(origin,first_player_target+who,amount,op==r1::Choice::discard?1:0,actor);
        else if (op==r1::Choice::binary) {
            p.write(decision,code(Decision::optional_effect));
            p.write(resolving_card,origin+1);
            p.write(resolving_controller_override,who+1);
            p.write(program_counter,1);
            p.write(resolving_target,0);
            opened=true;
        }
        else {
            if (amount>max_scry_cards) throw std::logic_error("R1 library look exceeds capacity");
            opened=p.begin_scry(origin,1,amount,who,no_target,op==r1::Choice::surveil);
        }
        if (opened) { choice_amount=amount; chooser=who; }
        return opened;
    }
    Word controller() const { return actor; }
    Word active_player() const { return p.fields[active]; }
    r1::Value source() const { return r1::object_ref(origin, origin_revision); }
    r1::Value target(r1::Binding binding) const {
        if (binding == r1::Binding::player && player_target(bound_target)) return bound_target-first_player_target;
        if (binding == r1::Binding::damageable && player_target(bound_target)) return -2-(bound_target-first_player_target);
        if ((binding == r1::Binding::object || binding==r1::Binding::optional_object || binding == r1::Binding::spell || binding == r1::Binding::damageable) && bound_revision >= 0)
            return r1::object_ref(bound_target, bound_revision);
        throw std::logic_error("R1 target does not match owning ability");
    }
    r1::Value second_target() const { return r1::object_ref(bound_second,second_revision); }
    Word payment_x() const { return x_value; }
    Word payment_bonus() const { return bonus; }
    Word land_count_by_source_color(Word who) {
        if (who<0 || who>1) throw std::logic_error("R1 invalid land-count player");
        return p.land_count(who,cards::definition(source_kind()).color);
    }
    void apply_layers(const cards::LayerProgram& program,r1::Value ref) {
        if (program.selector || in_zone(ref,Zone::battlefield))
            p.apply_layers(program.selector?no_target:r1::object_slot(ref),{.op=cards::Op::apply_layers,.layers=&program},actor);
    }
    r1::Value event_subject(r1::Binding binding) const {
        if (binding==r1::Binding::player && player_target(event)) return event-first_player_target;
        if (binding==r1::Binding::object && event_revision>=0) return r1::object_ref(event,event_revision);
        throw std::logic_error("R1 event does not match owning ability");
    }
    bool exists(r1::Value ref) const {
        const Word slot = r1::object_slot(ref);
        return p.valid_card(slot) && p.fields[p.layout.revisions+slot] == r1::object_revision(ref)
               && p.zone_of(slot) != Zone::absent;
    }
    bool in_zone(r1::Value ref, Zone zone) const {
        return exists(ref) && p.in_zone(r1::object_slot(ref), zone);
    }
    r1::Value moved_to(r1::Value ref,Zone zone) const {
        const auto slot=r1::object_slot(ref),rev=r1::object_revision(ref);
        if (!p.valid_card(slot) || rev<0 || p.fields[p.layout.revisions+slot]!=rev+1 || !p.in_zone(slot,zone))
            return r1::missing_object;
        return r1::object_ref(slot,rev+1);
    }
    r1::Value attached_to(r1::Value ref) const {
        if (!in_zone(ref,Zone::battlefield)) return r1::missing_object;
        const auto slot=p.fields[p.layout.attached+r1::object_slot(ref)]-1;
        return p.valid_card(slot) && p.in_zone(slot,Zone::battlefield)? r1::object_ref(slot,p.fields[p.layout.revisions+slot]):r1::missing_object;
    }
    Word source_kind() {
        if (exists(source())) facts=p.semantic_source_facts(origin);
        if (!facts.kind) throw std::logic_error("R1 missing source facts");
        return facts.kind;
    }
    Word player_read(r1::Opcode op, Word who) const {
        if (who < 0 || who > 1) throw std::logic_error("R1 invalid player");
        switch(op) {
        case r1::Opcode::life: return p.fields[life + who];
        case r1::Opcode::life_lost: return p.fields[history_life_lost + who];
        case r1::Opcode::life_gained: return p.fields[history_life_gained + who];
        case r1::Opcode::attack_groups: return p.fields[history_attack_groups + who];
        case r1::Opcode::spells_cast: return p.fields[history_spells_cast + who];
        case r1::Opcode::cards_drawn: return p.fields[history_cards_drawn + who];
        default: throw std::logic_error("R1 invalid player property");
        }
    }
    Word deaths() const { return p.fields[history_creatures_died]; }
    Word source_read(r1::Opcode op) {
        if (exists(source())) facts=p.semantic_source_facts(origin);
        if (!facts.kind || !facts.controller) throw std::logic_error("R1 missing source facts");
        switch(op) {
        case r1::Opcode::source_power_lki: return facts.power;
        case r1::Opcode::source_toughness_lki: return facts.toughness;
        case r1::Opcode::source_counters_lki: return facts.counters;
        default: throw std::logic_error("R1 invalid source property");
        }
    }
    Word object_read(r1::Opcode op, r1::Value ref, int operand) {
        if (!exists(ref)) throw std::logic_error("R1 invalid object incarnation");
        const Word slot = r1::object_slot(ref);
        const auto zone = p.zone_of(slot);
        const auto& def = p.definition(slot);
        switch (op) {
        case r1::Opcode::owner: return p.owner_of(slot);
        case r1::Opcode::controller_of: return p.controller_of(slot);
        // Noncreatures contribute zero to numeric power/toughness folds.
        case r1::Opcode::power: return p.is_creature(slot) ? p.power(slot) : 0;
        case r1::Opcode::toughness: return p.is_creature(slot) ? p.toughness(slot) : 0;
        case r1::Opcode::mana_value: {
            const auto cost = def.cost();
            Word value = cost.generic;
            for (int c=0;c<color_count;++c) value += cost.required(c);
            return value;
        }
        case r1::Opcode::same_as_source: return p.definition_id(slot)==source_kind();
        case r1::Opcode::has_color: return (def.colors() & operand)!=0;
        case r1::Opcode::counters: return p.fields[p.layout.counters+slot];
        case r1::Opcode::attacking: return p.has_bit(p.layout.attackers,slot);
        case r1::Opcode::declared_attacker: return p.layout.attack_group_storage && p.has_bit(p.layout.declared_attackers,slot);
        case r1::Opcode::tapped: return p.has_bit(p.layout.tapped, slot);
        case r1::Opcode::token: return cards::definition(p.physical_definition_id(slot)).token;
        case r1::Opcode::has_type: return (p.object_types(slot, zone) & operand) != 0;
        case r1::Opcode::has_keyword: return (p.keywords(slot) & operand) != 0;
        case r1::Opcode::has_subtype: return def.has_subtype(static_cast<cards::Subtype>(operand));
        default: throw std::logic_error("R1 invalid object property");
        }
    }
    template<class Visitor>
    void each(Zone zone,bool targets,Visitor visit) const {
        if (targets) {
            for (const auto packed:selected_targets) {
                const auto ref=r1::object_ref(cards::detail::event_subject(packed),cards::detail::event_revision(packed));
                if (in_zone(ref,zone)) visit(ref);
            }
            return;
        }
        if (zone != Zone::battlefield && zone != Zone::graveyard && zone != Zone::exile)
            throw std::logic_error("R1 unsupported zone");
        for (int b=0;b<p.layout.blocks;++b) {
            for (Mask objects = p.mask(p.layout.zone(zone)+b); objects; objects &= objects-1) {
                const Word slot = b*block_bits + std::countr_zero(objects);
                visit(r1::object_ref(slot, p.fields[p.layout.revisions+slot]));
            }
        }
    }
    void counter_spell(r1::Value ref) {
        if (in_zone(ref,Zone::stack)) p.counter_spell(r1::object_slot(ref));
    }
    void fight(r1::Value first,r1::Value second) {
        if (in_zone(first,Zone::battlefield) && in_zone(second,Zone::battlefield))
            p.fight_creatures(r1::object_slot(first),r1::object_slot(second));
    }
    void damage(r1::Binding binding, std::span<const r1::Value> selected, Word amount) {
        if (amount<=0) return;
        const bool live=exists(source());
        if (live) facts=p.semantic_source_facts(origin);
        damage_packet(origin,live,facts,binding,selected,amount);
    }
    void damage_from(r1::Value ref,r1::Binding binding,std::span<const r1::Value> selected,Word amount) {
        if (!in_zone(ref,Zone::battlefield) || amount<=0) return;
        const auto slot=r1::object_slot(ref);
        damage_packet(slot,true,p.semantic_source_facts(slot),binding,selected,amount);
    }
    void damage_packet(Word damage_origin,bool live,TriggerFacts damage_facts,r1::Binding binding,std::span<const r1::Value> selected,Word amount) {
        if (!damage_facts.kind || !damage_facts.controller) throw std::logic_error("R1 missing damage source facts");
        const auto who=damage_facts.controller-1;
        const auto abilities=damage_facts.keywords;
        const DamageContext context{DamageOrigin::noncombat,who,damage_facts.kind};
        // Explicit player and union-player recipients are separate from physical object slots.
        if (binding==r1::Binding::player || (binding==r1::Binding::damageable && selected.size()==1 && selected.front()<=-2)) {
            if (selected.size()!=1) throw std::logic_error("R1 invalid player damage");
            const auto recipient=binding==r1::Binding::player ? selected.front() : -2-selected.front();
            if (recipient<0 || recipient>1) throw std::logic_error("R1 invalid damage recipient");
            const auto dealt=p.replace_damage(damage_origin,first_player_target+static_cast<Word>(recipient),amount,context);
            if (dealt>0) {
                p.change_life(static_cast<Word>(recipient),-dealt);
                if (abilities & cards::lifelink) p.gain_life(who,dealt);
            }
            return;
        }
        if (binding!=r1::Binding::object && binding!=r1::Binding::damageable)
            throw std::logic_error("R1 invalid damage binding");
        Masks victims{}, deathtouch_victims{};
        Word life_gain=0;
        const auto apply=[&](Word target,Word dealt) {
            if (dealt<=0) return;
            if (live && p.layout.damage_sources) p.record_damage(damage_origin,target,dealt);
            if (abilities&cards::lifelink) life_gain+=dealt;
            if (p.apply_creature_damage(target,dealt,abilities&cards::deathtouch)) {
                victims[block(target)] |= bit(target);
                if (abilities&cards::deathtouch) deathtouch_victims[block(target)] |= bit(target);
            }
        };
        // Shared finite prevention can require affected-player ordering. Use
        // the native simultaneous packet ordering/rewrite path, not sequential deaths.
        if (p.fields[player_replacement_count] && p.has_shared_damage(context)) {
            DamageBatch batch(damage_origin);
            for (auto ref:selected) if (in_zone(ref,Zone::battlefield) && p.is_creature(r1::object_slot(ref))) {
                const auto slot=r1::object_slot(ref);
                batch.add(p.controller_of(slot),slot,amount);
            }
            p.rewrite_damage_batch(batch,context);
            p.visit_damage_batch(batch,[&](const DamagePacket& packet){apply(packet.target,packet.amount);});
        } else {
            for (auto ref:selected) if (in_zone(ref,Zone::battlefield) && p.is_creature(r1::object_slot(ref))) {
                const auto slot=r1::object_slot(ref);
                apply(slot,p.replace_damage(damage_origin,slot,amount,context));
            }
        }
        if (life_gain) p.gain_life(who,life_gain);
        if (std::any_of(victims.begin(),victims.end(),[](Mask m){return m!=0;})) p.settle_lethal_moves(victims,deathtouch_victims);
    }
    void create_tokens(Word kind, Word who, Word amount,Word defender,DelayedAction delay) {
        if (!p.layout.token_storage || !cards::valid_definition(kind) || !cards::definition(kind).token)
            throw std::logic_error("R1 unlinked token definition");
        if (delay!=DelayedAction::none && (!p.layout.stores_delayed_batches() || amount>delayed_member_capacity))
            throw std::logic_error("R1 delayed token batch exceeds capacity");
        cards::Command command{.op=defender<0?cards::Op::create_tokens:cards::Op::create_attacking_tokens,
                               .amount=amount,.token=static_cast<CardKind>(kind)};
        command.delay=delay;
        p.create_tokens(who,command,amount,defender<0?no_target:first_player_target+defender,
                        {origin,origin_revision,delay==DelayedAction::none?0:source_kind()});
    }
    void object_effect(r1::ObjectEffect op, Zone zone, std::span<const r1::Value> selected,
                       r1::Value first, r1::Value second, int grants) {
        using O = r1::ObjectEffect;
        if (zone != Zone::battlefield && zone != Zone::graveyard && zone != Zone::exile)
            throw std::logic_error("R1 invalid object effect zone");
        if (op != O::exile && op != O::return_hand && op!=O::return_battlefield && op!=O::return_battlefield_tapped && zone != Zone::battlefield)
            throw std::logic_error("R1 invalid permanent effect zone");
        Masks moves{}, modified{};
        for (auto ref : selected) {
            if (!in_zone(ref, zone)) continue; // An old incarnation never acts on a new one.
            const Word slot = r1::object_slot(ref);
            const auto b = block(slot);
            const auto member = bit(slot);
            switch (op) {
            case O::tap: p.tap_permanent(slot); break;
            case O::tap_skip_untap:
                if (!p.layout.untap_storage) throw std::logic_error("R1 missing skip untap storage");
                p.tap_permanent(slot);p.set_bit(p.layout.skip_untap,slot);break;
            case O::return_battlefield: case O::return_battlefield_tapped:
                if (zone!=Zone::battlefield && (cards::printed_permanent_types(p.definition(slot))&(creature_type|land_type))) moves[b]|=member;
                break;
            case O::untap: p.clear_bit(p.layout.tapped, slot); break;
            case O::add_counters:
                if (p.is_creature(slot) && first > 0) p.add_plus_counters(slot, static_cast<Word>(first));
                break;
            case O::modify_until_cleanup:
                if (p.is_creature(slot)) {
                    p.modify_creature(slot, {.op=cards::Op::modify_target, .amount=static_cast<Word>(first),
                        .granted_keywords=static_cast<std::uint16_t>(grants), .toughness_delta=static_cast<Word>(second)}, 1, false);
                    if (second) modified[b] |= member;
                }
                break;
            case O::destroy:
                if (!(p.keywords(slot) & cards::indestructible)) moves[b] |= member;
                break;
            case O::sacrifice:
                if (p.controller_of(slot) == actor) moves[b] |= member;
                break;
            case O::exile: if (zone != Zone::exile) moves[b] |= member; break;
            case O::return_hand: moves[b] |= member; break;
            }
        }
        if (op == O::modify_until_cleanup) {
            // Check after all selected creatures receive their modifiers, as
            // on the existing group-modifier path.
            Masks lethal{};
            for (int b=0;b<p.layout.blocks;++b)
                for (Mask members=modified[b];members;members&=members-1) {
                    const Word slot=b*block_bits+std::countr_zero(members);
                    if (p.has_lethal_damage(slot, false)) lethal[b] |= bit(slot);
                }
            if (std::any_of(lethal.begin(), lethal.end(), [](Mask m){return m!=0;}))
                p.settle_lethal_moves(lethal, Masks{});
        }
        if (op==O::return_battlefield || op==O::return_battlefield_tapped) {
            std::array<PriorityPosition::ZoneMove,cards_capacity> entries; std::size_t count=0;
            for (int b=0;b<p.layout.blocks;++b) for (Mask members=moves[b];members;members&=members-1)
                entries[count++]={b*block_bits+std::countr_zero(members),zone,Zone::battlefield,{.tapped=op==O::return_battlefield_tapped?1:0}};
            p.apply_zone_batch(std::span(entries).first(count));
        } else if (std::any_of(moves.begin(), moves.end(), [](Mask m){return m!=0;}))
            p.move_batch(moves, zone, op==O::exile ? Zone::exile : op==O::return_hand ? Zone::hand : Zone::graveyard);
    }
    Word effect_result(r1::Effect op, Word who, Word amount) {
        if (op!=r1::Effect::draw && op!=r1::Effect::lose_life) throw std::logic_error("R1 unsupported effect result");
        return p.resolve_player_command({.op=op==r1::Effect::draw?cards::Op::draw:cards::Op::lose_life,
                                          .amount=amount,.player=cards::PlayerSelector::bound_player,.result_slot=0},
                                         first_player_target+who, actor);
    }
    void effect(r1::Effect op, Word who, Word amount) {
        cards::Op primitive;
        switch (op) {
        case r1::Effect::gain_life: primitive = cards::Op::gain_life; break;
        case r1::Effect::lose_life: primitive = cards::Op::lose_life; break;
        case r1::Effect::draw: primitive = cards::Op::draw; break;
        case r1::Effect::mill: primitive = cards::Op::mill; break;
        default: throw std::logic_error("R1 unsupported effect");
        }
        p.resolve_player_command({.op=primitive, .amount=amount, .player=cards::PlayerSelector::bound_player},
                                 first_player_target+who, actor);
    }
};

void PriorityPosition::execute_semantic(const r1::Program& program, Word source, SemanticContinuation frame,std::span<const Word> selected) {
    auto& facts=frame.source_facts;
    Word x=0,bonus=0;
    if (program.reads_payment) {
        if (!cards::valid_definition(frame.definition)) throw std::logic_error("R1 missing owning payment context");
        const auto& def=cards::definition(frame.definition);
        const auto forms=frame.role==static_cast<Word>(SemanticRole::spell)?def.payments:
            frame.role==static_cast<Word>(SemanticRole::activation)&&frame.ability>=0&&static_cast<std::size_t>(frame.ability)<def.activations.size()
                ?def.activations[frame.ability].payments:std::span<const cards::PaymentForm>{};
        if (!cards::accepts_payment(forms,cards::cast_payment(frame.payment))) throw std::logic_error("R1 invalid payment context");
        x=cards::payment_x(frame.payment);
        if (!forms.empty()) bonus=forms[cards::payment_form(frame.payment)].effect_bonus;
    }
    SemanticHost host{*this,frame.actor,source,frame.source_revision,frame.target,frame.target_revision,facts,frame.subject,frame.subject_revision,
                      frame.second_target,frame.second_revision,x,bonus,selected};
    // Non-persistent stack-local observer; all durable captures use journaled fields.
    struct SourceObserver {
        PriorityPosition& p;
        SourceObserver(PriorityPosition& p, TriggerFacts* facts, Word source, Word revision):p(p) {
            if (facts) {
                if (p.executing_source_facts) throw std::logic_error("R1 nested source observer");
                p.executing_source_facts=facts; p.executing_source=source; p.executing_revision=revision;
            }
        }
        ~SourceObserver() { p.executing_source_facts=nullptr; p.executing_source=no_target; p.executing_revision=0; }
    } observer(*this,program.reads_source_facts?&facts:nullptr,source,frame.source_revision);
    if (program.event!=r1::Binding::none) (void)host.event_subject(program.event);
    if (program.target != r1::Binding::none && program.target!=r1::Binding::object_range) (void)host.target(program.target);
    r1::Machine machine{program, host};
    if (frame.pc) machine.restore(frame);
    const auto next=machine.run(frame.pc);
    if (next) {
        frame.pc=next;
        frame.amount=host.choice_amount;
        frame.chooser=host.chooser;
        machine.capture(frame);
        write_semantic(frame);
    }
}

void PriorityPosition::resolve_semantic_program(const r1::Program& program, Word who, Word source, Word revision,
                                                Word target, Word kind, Word role, Word ability, TriggerFacts facts, Word event, Word event_revision,
                                                Word second,Word payment,std::span<const Word> selected) {
    if (program.can_suspend && semantic_spec(kind,role,ability)!=&program)
        throw std::logic_error("R1 choice needs a complete supported owning body");
    SemanticContinuation frame{};
    frame.definition=kind; frame.role=role; frame.ability=ability; frame.actor=who;
    frame.source_revision=revision; frame.target=target;
    frame.target_revision=valid_card(target) ? fields[layout.revisions+target] : 0;
    frame.second_target=program.second_target==r1::Binding::object?second:no_target;
    frame.second_revision=valid_card(frame.second_target)?fields[layout.revisions+frame.second_target]:0;
    frame.payment=payment;
    frame.subject=program.event==r1::Binding::none?no_target:event; frame.subject_revision=program.event==r1::Binding::none?0:event_revision;
    if (program.reads_source_facts) {
        frame.source_facts=valid_card(source)&&fields[layout.revisions+source]==revision&&zone_of(source)!=Zone::absent?
            semantic_source_facts(source):facts;
    }
    execute_semantic(program, source, frame,selected);
}

void PriorityPosition::resume_semantic_program() {
    const auto frame=semantic_state();
    const auto* program=semantic_spec(frame.definition,frame.role,frame.ability);
    if (!program || !program->can_suspend) throw std::logic_error("R1 invalid continuation");
    const auto source=fields[resolving_card]-1;
    write_semantic({});
    write(decision,code(Decision::priority));
    write(resolving_card,0);
    write(resolving_controller_override,0);
    write(resolving_target,0);
    write(program_counter,0);
    execute_semantic(*program,source,frame);
    if (!fields[semantic_frame] && frame.role==static_cast<Word>(SemanticRole::spell))
        move_card(source,Zone::stack,Zone::graveyard);
}
