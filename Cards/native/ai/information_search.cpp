#include "frontier_profile.hpp"
#include "frontier_cache_budget.hpp"
/*!
 * @file information_search.cpp
 * @brief Run information-set search across reversible sampled positions.
 * Search keys use the acting player's observable facts and recall.
 *
 * Runs information-set search across sampled positions. Its tree distinguishes
 * what the acting player can observe and remember from the hidden data used to run the rules.
 */
#include "../engine/priority_state.hpp"
#include "../model/encoder.hpp"
#include "combat_ordering.hpp"
#include "neural_candidate_product.hpp"
#include "root_gumbel.hpp"
#include "completed_q.hpp"

#include <cmath>
#include <cstdlib>
#include <cstring>
#include <map>
#include <memory>
#include <new>
#include <numeric>
#include <optional>
#include <random>
#include <set>
#include <stdexcept>
#include <tuple>
#include <unordered_map>
#include <unordered_set>

namespace cards::detail {
struct GreedyPlayoutTrace {
    GreedyTraceObserver observer;
    void* context;
    std::int32_t trajectory = 0, world = 0;
    GreedyTraceStage leaf = GreedyTraceStage::leaf_start;

    void record(const PriorityPosition& position, GreedyTraceStage stage, int step = 0,
                PriorityAction action = {-1, no_target, no_target}, double value = 0) const {
        const GreedyTraceEvent event{stage, trajectory, world, step, action, value};
        observer(context, &position, &event);
    }
};

namespace {
using Index = std::uint32_t;
using ActionKey = std::array<Word, 8>;

struct ProposalScores {
    std::vector<std::pair<ActionKey, double>> rows;

    auto find(const ActionKey& key) const {
        return std::ranges::lower_bound(rows, key, {}, &std::pair<ActionKey, double>::first);
    }
    bool contains(const ActionKey& key) const {
        const auto row = find(key);
        return row != rows.end() && row->first == key;
    }
    double at(const ActionKey& key) const {
        const auto row = find(key);
        if (row == rows.end() || row->first != key) throw std::out_of_range("Missing proposal score");
        return row->second;
    }
    std::size_t size() const { return rows.size(); }
};

constexpr Word private_hand = 1 << 22;
constexpr Word viewed_top = 1 << 20;
constexpr Word player_address = viewed_top - 2;

/*!
 * @brief Combine ordered facts into a compact search key.
 *
 * Combines visible facts and canonical references into keys used by search tables.
 */
struct Digest {
    std::uint64_t first = 14695981039346656037ULL;
    std::uint64_t second = 0x9e3779b97f4a7c15ULL;

    void add(Word value) noexcept {
        const auto word = static_cast<std::uint32_t>(value);
        first = (first ^ word) * 1099511628211ULL;
        second = std::rotl(second ^ (word + 0x9e3779b97f4a7c15ULL), 23) * 0x94d049bb133111ebULL;
    }
    void add(Digest value) noexcept {
        for (const auto half : {value.first, value.second}) {
            add(std::bit_cast<Word>(static_cast<std::uint32_t>(half)));
            add(std::bit_cast<Word>(static_cast<std::uint32_t>(half >> 32)));
        }
    }
    bool operator==(const Digest&) const = default;
};

struct DigestHash {
    std::size_t operator()(Digest value) const noexcept {
        return static_cast<std::size_t>(value.first ^ std::rotl(value.second, 31));
    }
};

/*!
 * @brief Accumulate changes to one stream of visible observations.
 *
 * Accumulates observations and announcements into a rolling recall value for one seat.
 */
struct History {
    Digest previous, recall;
    bool started = false;
    void observe(Digest current) noexcept {
        if (!started || current != previous) {
            recall.add(current);
            previous = current;
            started = true;
        }
    }
};

/*!
 * @brief Carry public and per-player private recall into a trajectory.
 *
 * Carries the accumulated recall at a boundary where a live or sampled view can resume.
 */
struct RecallPrefix {
    Digest public_recall;
    std::array<Digest, 2> private_recall;
};

}

// Scratch state for one trajectory. Reads the live flat state without exporting it.
/*!
 * @brief Read observable facts directly from the live position and maintain recall for the trajectory.
 *
 * Assigns references according to what each seat can see. These references let
 * equivalent observations and actions compare across different physical slot assignments.
 */
struct InformationView {
    explicit InformationView(SearchKnowledge knowledge, Word observer) : known(knowledge) {
        if (player(observer)) known.library_top[1 - observer] = known.library_bottom[1 - observer] = 0;
        library_count.fill(-1);
    }

    RecallPrefix prefix() const noexcept {
        return {public_history.recall, {private_history[0].recall, private_history[1].recall}};
    }

    /*!
     * @brief Restore public recall and the private recall permitted for this observer.
     */
    void inherit(const RecallPrefix& previous, Word observer) noexcept {
        public_history.recall = previous.public_recall;
        for (Word actor = 0; actor < 2; ++actor) {
            if (observer == no_target || actor == observer) private_history[actor].recall = previous.private_recall[actor];
        }
    }

    /*!
     * @brief Use the opponent's own recall and library knowledge from the sampled path.
     */
    void inherit_sampled_opponent(const InformationView& sampled, Word opponent) noexcept {
        private_history[opponent] = sampled.private_history[opponent];
        known.library_top[opponent] = sampled.known.library_top[opponent];
        known.library_bottom[opponent] = sampled.known.library_bottom[opponent];
    }

    /*!
     * @brief Read the current public state and each side's own visible facts into recall.
     *
     * Refresh both seats' visible facts and references from the current rules state.
     */
    void observe(const PriorityPosition& position) {
        P57_SCOPE(observe_view);
        observe_impl(position, false);
    }

    // The mark belongs to this trajectory's last observed state. In
    // particular, it can precede multiple deferred forced passes.
    void observe_after(const PriorityPosition& position, std::size_t mark, bool verify) {
        P57_SCOPE(observe_view);
        const bool reuse = [&] {
            P57_SCOPE(observe_journal);
            const auto& layout = position.layout;
            return layout_ready && (position.current_decision() != Decision::scry && position.current_decision() != Decision::surveil)
                && std::none_of(position.changes.begin() + mark, position.changes.end(), [&](const Change& change) {
                    const auto f = change.field;
                    return f == card_count || (f >= layout.zones && f < layout.tapped)
                        || (f >= layout.revisions + layout.roster && f < layout.damage)
                        || (f >= layout.token_meta && f < layout.token_owners)
                        || (f >= layout.copies && f < layout.words);
                });
        }();
        if (!verify) {
            observe_impl(position, reuse);
            return;
        }
        auto reference = *this;
        observe_impl(position, reuse);
        reference.observe_impl(position, false);
        if (!same_observation(reference))
            throw std::logic_error("Incremental information view differs from full reconstruction");
    }

private:
    bool same_observation(const InformationView& other) const noexcept {
        const auto equal_history = [](const History& a, const History& b) {
            return a.previous == b.previous && a.recall == b.recall && a.started == b.started;
        };
        return zones == other.zones && public_id == other.public_id && address == other.address
            && token_revision == other.token_revision && last_public == other.last_public
            && library_count == other.library_count && setup_mulligans == other.setup_mulligans
            && setup_was_bottom == other.setup_was_bottom
            && std::ranges::equal(known.library_top, other.known.library_top)
            && std::ranges::equal(known.library_bottom, other.known.library_bottom)
            && std::ranges::equal(known.public_hand, other.known.public_hand)
            && equal_history(public_history, other.public_history)
            && equal_history(private_history[0], other.private_history[0])
            && equal_history(private_history[1], other.private_history[1]);
    }

    void observe_impl(const PriorityPosition& position, bool reuse_layout) {
        const auto& f = position.fields;
        const Word count = f[card_count];
        auto next_libraries = library_count;
        std::array<Word, 2> new_library_top{};
        if (reuse_layout) {
            P57_SCOPE(observe_layout_reused);
        } else {
            P57_SCOPE(observe_layout);
            next_libraries.fill(0);
            hand_counts.fill(0);
            std::array<Word, cards_capacity> revealed{};
            Word revealed_count = 0;
            address.fill(0);

            for (Word slot = 0; slot < count; ++slot) {
                const auto previous = zones[slot];
                const Zone zone = position.definition_id(slot) ? position.zone_of(slot) : Zone::absent;
                zones[slot] = zone;
                if (zone == Zone::absent) continue;
                const Word owner = position.owner_of(slot);
                if (zone == Zone::library) {
                    ++next_libraries[owner];
                    if (previous != Zone::absent && previous != Zone::library) ++new_library_top[owner];
                }
                if (zone == Zone::hand) ++hand_counts[owner];
                if (zone == Zone::hand && public_zone(previous)) known.public_hand[block(slot)] |= bit(slot);
                if (zone != Zone::hand && !(zone == Zone::library && f[decision] == code(Decision::library_search)
                        && f[replacement_decision])) known.public_hand[block(slot)] &= ~bit(slot);
                if (slot >= position.layout.roster && f[position.layout.revisions + slot] != token_revision[slot]) {
                    public_id[slot] = 0;
                    token_revision[slot] = f[position.layout.revisions + slot];
                }
                if ((public_zone(zone) || known_hand(slot)) && !public_id[slot]) revealed[revealed_count++] = slot;
            }
            std::sort(revealed.begin(), revealed.begin() + revealed_count, [&](Word a, Word b) {
                return std::tuple{zones[a], position.owner_of(a), position.definition_id(a), a}
                     < std::tuple{zones[b], position.owner_of(b), position.definition_id(b), b};
            });
            for (Word i = 0; i < revealed_count; ++i) public_id[revealed[i]] = ++last_public;

            std::array<std::array<Word, catalog.size()>, 2> anonymous{};
            std::array<std::array<std::uint64_t, (catalog.size()+63)/64>, 2> hand_kinds{};
            public_count = 0;
            for (Word slot = 0; slot < count; ++slot) {
                if (zones[slot] == Zone::hand && !known_hand(slot)) {
                    const Word owner = position.owner_of(slot), kind = position.definition_id(slot);
                    hand_kinds[owner][(kind-1)/64] |= std::uint64_t{1} << ((kind-1)%64);
                    address[slot] = private_hand + kind * (cards_capacity + 1) + anonymous[owner][kind - 1]++;
                } else if (public_zone(zones[slot]) || known_hand(slot)) {
                    address[slot] = public_id[slot];
                    public_slots[public_count++] = slot;
                }
            }

            std::sort(public_slots.begin(), public_slots.begin() + public_count, [&](Word a, Word b) {
                return public_id[a] < public_id[b];
            });
            for (Word owner = 0; owner < 2; ++owner) {
                Digest personal;
                for (std::size_t block = 0; block < hand_kinds[owner].size(); ++block) {
                    for (auto bits = hand_kinds[owner][block]; bits; bits &= bits-1) {
                        const auto kind = static_cast<Word>(64*block + std::countr_zero(bits));
                        personal.add(kind);
                        personal.add(anonymous[owner][kind]);
                    }
                }
                personal.add(-1);
                hand_digests[owner] = personal;
            }
        }
        // Scry temporarily assigns synthetic library addresses. A later
        // observation must clear them even if the zones themselves are unchanged.
        layout_ready = (position.current_decision() != Decision::scry && position.current_decision() != Decision::surveil);

        const auto choice = position.current_decision();
        {
            P57_SCOPE(observe_public);
            Digest visible;
            if (track_setup && f[phase] == code(Phase::pregame)) {
                visible.add(f[setup_actor]);
                visible.add(f[setup_pending]);
                visible.add(f[setup_redraw]);
                visible.add(f[opening_hand_size]);
            }
            // Include rule state needed to distinguish current public transitions.
            for (const auto offset : {active, priority, passes, phase, turn, decision, decision_remaining, had_attackers,
                                      trigger_player, cast_resume_player, failed_draw_players,
                                      damage_source, program_counter, skip_first_draw, resolving_controller_override}) {
                visible.add(offset == damage_source ? public_ref(f[offset] - 1) : f[offset]);
            }
            for (std::size_t i = 0; i < history_words; ++i) visible.add(f[turn_history + i]);
            visible.add(public_ref(f[resolving_card] - 1));
            visible.add(public_ref(f[resolving_target] - 1));
            if (f[layer_change_count]) {
                visible.add(-1);
                visible.add(f[layer_change_count]);
            }
            for (Word i = 0; i < f[layer_change_count]; ++i) {
                const auto layer = position.layer_change(i);
                visible.add(bound_ref(position, layer.target - 1, layer.revision));
                visible.add(layer.until_cleanup);
                visible.add(static_cast<Word>(layer.change.layer));
                visible.add(layer.change.power);
                visible.add(layer.change.toughness);
                visible.add(layer.change.grant);
                visible.add(layer.change.remove);
                visible.add(std::bit_cast<Word>(layer.change.tag));
                visible.add(std::bit_cast<Word>(layer.change.dependencies));
                visible.add(layer.base_controller);
                visible.add(layer.dependency_group);
                visible.add(layer.required_types);
                visible.add(layer.excluded_types);
                visible.add(layer.selector_controller);
            }
            if (f[semantic_frame]) {
                const auto frame=position.semantic_state();
                visible.add(-3);
                visible.add(frame.definition); visible.add(frame.role); visible.add(frame.ability); visible.add(frame.pc);
                visible.add(frame.actor); visible.add(frame.chooser); visible.add(frame.amount);
                visible.add(bound_ref(position,f[resolving_card]-1,frame.source_revision));
                visible.add(bound_ref(position,frame.target,frame.target_revision));
                visible.add(bound_ref(position,frame.subject,frame.subject_revision));
                visible.add(bound_ref(position,frame.second_target,frame.second_revision));
                visible.add(frame.payment);
                for (auto v:std::bit_cast<std::array<Word,trigger_fact_words>>(frame.source_facts)) visible.add(v);
                for (auto v:frame.locals) visible.add(v);
            }
            if (f[resolving_facts]) {
                visible.add(-2);
                for (std::size_t i = 0; i < trigger_fact_words; ++i) visible.add(f[resolving_facts + i]);
            }
            const auto append_provider = [&](const ReplacementSource& provider) {
                visible.add(public_ref(provider.slot - 1));
                visible.add(std::bit_cast<Word>(provider.active_zones));
            };
            const auto append_program = [&](const EventProgram& program) {
                for (Word i = 0; i < program.size; ++i) {
                    const auto step = position.event_instruction(program.offset + i);
                    visible.add(static_cast<Word>(step.op));
                    visible.add(step.input);
                    const bool bound_slot = step.op == EventOp::attach_entry || (step.op == EventOp::copy_into && step.value);
                    visible.add(bound_slot ? public_ref(step.value - 1) : step.value);
                }
                visible.add(0);
            };
            for (Word i = 0; i < f[zone_replacement_count]; ++i) {
                const auto rule = position.zone_replacement(i);
                if (!rule.uses) continue;
                visible.add(code(rule.requested));
                visible.add(code(rule.destination));
                visible.add(rule.controller);
                visible.add(rule.uses);
                visible.add(rule.priority);
                visible.add(rule.optional);
                visible.add(rule.source_zone);
                visible.add(static_cast<Word>(rule.transform));
                visible.add(rule.transform == ZoneMoveTransform::copy_entry ? public_ref(rule.amount - 1) : rule.amount);
                append_provider(rule.provider);
                const auto& entry = rule.entry_condition;
                visible.add(entry.required_types);
                visible.add(entry.excluded_types);
                visible.add(entry.minimum_counters);
                visible.add(entry.maximum_counters_plus_one);
                visible.add(static_cast<Word>(entry.tap));
                visible.add(entry.self_only);
                append_program(rule.program);
            }
            visible.add(-1);
            if (f[player_replacement_count]) {
                visible.add(f[player_replacement_count]);
                for (Word i = 0; i < f[player_replacement_count]; ++i) {
                    const auto rule = position.player_replacement(i);
                    if (!rule.uses || !rule.budget) {
                        visible.add(0);
                        continue;
                    }
                    for (const auto field : {static_cast<Word>(rule.transform),
                             rule.player, rule.amount, rule.uses, rule.budget, rule.priority, rule.optional, rule.expires_turn}) {
                        visible.add(field);
                    }
                    visible.add(public_ref(rule.creature - 1));
                    visible.add(rule.creature ? f[position.layout.revisions + rule.creature - 1] - rule.creature_revision : 0);
                    append_provider(rule.provider);
                    visible.add(rule.condition.minimum);
                    visible.add(rule.condition.maximum);
                    visible.add(static_cast<Word>(rule.condition.origin));
                    visible.add(static_cast<Word>(rule.condition.controller));
                    visible.add(static_cast<Word>(rule.damage_targets));
                    append_program(rule.program);
                }
                visible.add(-1);
            }
            if (choice == Decision::spell_target) {
                visible.add(position.definition_id(f[draft_spell] - 1));
                visible.add(f[draft_mode]);
                visible.add(f[draft_count]);
                for (Word i = 0; i < f[draft_count]; ++i) {
                    const auto binding = f[position.layout.draft_bindings + i];
                    visible.add(bound_ref(position, event_subject(binding), event_revision(binding)));
                }
            }
            if (f[replacement_decision]) {
                // Rules and ordering selections are public. The underlying action
                // may still be in its former zone while it waits to be replayed.
                for (const auto field : {replacement_decision, replacement_actor, replacement_zone, replacement_origin,
                                         replacement_rule, replacement_player_event, replacement_event_amount}) {
                    visible.add(f[field]);
                }
                if (f[replacement_damage_target]) visible.add(public_ref(f[replacement_damage_target] - 1));
                const auto append_slot = [&](Word slot) {
                    if (slot >= 0 && slot < count && zones[slot] == Zone::hand) {
                        visible.add(private_hand + position.definition_id(slot) * (cards_capacity + 1));
                    } else {
                        const Word reference = public_ref(slot);
                        const bool transient_slot = slot >= 0 && slot < cards_capacity;
                        visible.add(reference ? reference : transient_slot ? player_address - cards_capacity + slot : 0);
                    }
                };
                append_slot(f[replacement_card]);
                if (f[replacement_other_damage_source]) append_slot(f[replacement_other_damage_source] - 1);
                const auto origin = static_cast<ReplacementOrigin>(f[replacement_origin]);
                if (origin == ReplacementOrigin::action) {
                    const auto kind = static_cast<ActionKind>(f[replacement_action]);
                    visible.add(code(kind));
                    if (kind == ActionKind::cast || kind == ActionKind::activate) {
                        append_slot(f[replacement_action + 1]);
                        append_slot(f[replacement_action + 2]);
                        visible.add(f[replacement_action + 3]);
                        append_slot(f[replacement_action + 4]);
                        append_slot(f[replacement_action + 5]);
                    } else if (kind == ActionKind::attack || kind == ActionKind::block || kind == ActionKind::target_trigger
                            || kind == ActionKind::sacrifice || kind == ActionKind::skip_combat_card) {
                        append_slot(f[replacement_action + 1]);
                        append_slot(f[replacement_action + 2]);
                    } else if (kind == ActionKind::assign_damage) {
                        append_slot(f[replacement_action + 1]);
                        visible.add(f[replacement_action + 2]);
                    } else if (kind == ActionKind::order_trigger && f[replacement_action + 2] >= 0
                            && f[replacement_action + 2] < f[pending_size]) {
                        for (const Word value : action(position, {code(kind), f[replacement_action + 1],
                                                                 f[replacement_action + 2]})) visible.add(value);
                    }
                } else {
                    append_slot(f[replacement_action + 1]);
                    visible.add(f[replacement_action + 2]);
                    if (origin == ReplacementOrigin::move) {
                        for (int i = 0; i < 4; ++i) visible.add(f[replacement_entry + i]);
                        append_slot(f[replacement_entry + 4]);
                    }
                }
                visible.add(f[replacement_count]);
                for (Word i = 0; i < f[replacement_count]; ++i) {
                    visible.add((static_cast<Mask>(f[replacement_choices + i / 4]) >> (8 * (i % 4))) & 255U);
                }
                for (int b = 0; b < block_count; ++b) {
                    for (Mask options = position.mask(replacement_options + b); options; options &= options - 1) {
                        const Word option = b * block_bits + std::countr_zero(options);
                        if (choice == Decision::replacement_order || choice == Decision::damage_order || choice == Decision::entry_copy || choice == Decision::entry_attachment || choice == Decision::legend_keep) append_slot(option);
                        else visible.add(option);
                    }
                }
                visible.add(-1);
            }
            if (choice == Decision::attackers || choice == Decision::blockers || choice == Decision::combat_damage) {
                visible.add(public_ref(f[decision_card] - 1));
            } else if (choice == Decision::trigger_target) {
                visible.add(f[decision_card]);
            }
            for (Word owner = 0; owner < 2; ++owner) {
                visible.add(f[life + owner]);
                visible.add(f[lands_played + owner]);
                visible.add(f[mulligans + owner]);
                visible.add(hand_counts[owner]);
                visible.add(next_libraries[owner]);
                for (Word color = 0; color < color_count; ++color) visible.add(f[mana + 2 * color + owner]);
            }

            // Traverse public cards by visible address, independent of hidden slot assignment.
            visible.add(public_count);
            for (Word i = 0; i < public_count; ++i) append_card(visible, position, public_slots[i], public_slots, public_count);
            append_stack(visible, position);
            if (position.layout.stores_delayed_batches()) {
                for (Word i=0;i<delayed_batch_capacity;++i) {
                    const auto d=position.delayed_batch(i);
                    if(!d.state) continue;
                    visible.add(-3);visible.add(i);visible.add(d.state);visible.add(d.controller);
                    visible.add(d.source_kind);visible.add(static_cast<Word>(d.action));visible.add(d.count);
                    for(Word n=0;n<d.count;++n)
                        visible.add(bound_ref(position,event_subject(d.members[n]),event_revision(d.members[n])));
                }
            }
            public_history.observe(visible);

        }
        P57_SCOPE(observe_private);
        for (Word owner = 0; owner < 2; ++owner) {
            auto& top = known.library_top[owner];
            auto& bottom = known.library_bottom[owner];
            const Word size = next_libraries[owner];
            if (track_setup) {
                // A redraw shuffles away previous bottom knowledge. When a
                // staged bottom request commits, its owner's ordered suffix is known.
                if (setup_mulligans[owner] >= 0 && setup_mulligans[owner] != f[mulligans + owner]) {
                    top = bottom = 0;
                } else if (setup_was_bottom && choice != Decision::bottom) {
                    bottom += new_library_top[owner];
                }
                setup_mulligans[owner] = f[mulligans + owner];
            }
            if (new_library_top[owner]) top = 0;
            else if (library_count[owner] >= 0) top = std::max(0, top - std::max(0, library_count[owner] - size));
            top = std::clamp(top, Word{0}, size);
            bottom = std::clamp(bottom, Word{0}, size - top);
            library_count[owner] = size;

            auto personal = hand_digests[owner];
            const bool scrying = (choice == Decision::scry || choice == Decision::surveil) && position.actor() == owner;
            const Word seen_top = scrying ? std::max(top, f[decision_remaining]) : top;
            const Word seen_bottom = std::min(bottom, size - seen_top);
            personal.add(seen_top);
            personal.add(seen_bottom);
            if (seen_top || seen_bottom) {
                Word slot = f[library_top + owner];
                for (Word i = 0; i < (seen_bottom ? size : seen_top); ++i) {
                    if (i < seen_top || i >= size - seen_bottom) personal.add(position.definition_id(slot));
                    if (scrying && i < seen_top) address[slot] = viewed_top + i;
                    slot = f[position.layout.library_next + slot] - 1;
                }
            }
            if (track_setup && choice == Decision::bottom) {
                const auto start = position.layout.bottom + owner * f[opening_hand_size];
                for (Word i = 0; i < f[mulligans + owner]; ++i) {
                    // Each player's private digest includes only their own ordered draft.
                    if (const Word slot = f[start + i] - 1; slot >= 0) personal.add(ref(slot));
                }
            }
            if (choice == Decision::library_search && position.actor() == owner) {
                const auto& query = *position.current_library_search();
                if (query.look_count) {
                    personal.add(query.look_count);
                    personal.add(f[decision_remaining]);
                    Word slot = f[library_top + owner];
                    for (Word i = 0; i < query.look_count && slot != no_target; ++i) {
                        personal.add(position.definition_id(slot));
                        personal.add(position.has_bit(position.layout.discarded, slot));
                        slot = f[position.layout.library_next + slot] - 1;
                    }
                } else {
                std::array<Word, catalog.size()+1> copies{}, drafted{};
                for (Word slot = 0; slot < count; ++slot) {
                    if (zones[slot] != Zone::library || position.owner_of(slot) != owner) continue;
                    const auto id = position.definition_id(slot);
                    ++copies[id];
                    if (position.has_bit(position.layout.discarded, slot)) ++drafted[id];
                }
                personal.add(f[decision_remaining]);
                for (Word id = 1; id <= static_cast<Word>(catalog.size()); ++id) {
                    if (copies[id]) { personal.add(id); personal.add(copies[id]); personal.add(drafted[id]); }
                }
                }
            }
            if ((choice == Decision::discard || choice == Decision::choose_move) && position.actor() == owner) {
                personal.add(ref(f[decision_card] - 1));
                std::array<Word, cards_capacity> drafted{};
                Word total = 0;
                for (Word slot = 0; slot < count; ++slot) {
                    if (position.has_bit(position.layout.discarded, slot)) drafted[total++] = ref(slot);
                }
                std::sort(drafted.begin(), drafted.begin() + total);
                for (Word i = 0; i < total; ++i) personal.add(drafted[i]);
            }
            private_history[owner].observe(personal);
        }
        if (track_setup) setup_was_bottom = choice == Decision::bottom;
    }

public:
    /*!
     * @brief Express a legal move in information-view references so it can share statistics across worlds.
     */
    ActionKey action(const PriorityPosition& position, PriorityAction move) const noexcept {
        const auto kind = static_cast<ActionKind>(move.kind);
        if (kind == ActionKind::order_damage_packet) {
            return {move.kind, public_ref(move.second_target), public_ref(move.target)};
        }
        if (kind == ActionKind::choose_starter) return {move.kind, 0, ref(move.target)};
        if (kind == ActionKind::keep || kind == ActionKind::mulligan || kind == ActionKind::concede) return {move.kind};
        if (kind == ActionKind::order_trigger) {
            const auto row = position.pending_trigger(move.target);
            return {move.kind, public_ref(row.card), row.ability,
                    row.ability==cards::delayed_batch_ability ? row.event_subject+1 : bound_ref(position, row.event_subject, row.event_revision),
                    position.fields[position.layout.revisions + row.card] - row.source_revision,
                    position.trigger_controller(row)};
        }
        if (kind == ActionKind::choose_replacement || kind == ActionKind::order_zone_move
                || kind == ActionKind::accept_replacement || kind == ActionKind::decline_replacement
                || kind == ActionKind::order_player_damage) {
            const Word subject = public_ref(move.card);
            return {move.kind, subject ? subject : player_address - cards_capacity + move.card,
                    kind == ActionKind::order_player_damage ? public_ref(move.target) : move.target};
        }
        if (kind == ActionKind::search_select) return {move.kind, position.definition_id(move.card)};
        if (kind == ActionKind::search_finish || kind == ActionKind::search_decline) return {move.kind};
        if (kind == ActionKind::choose_legend) {
            const Word reference = ref(move.card);
            return {move.kind, reference ? reference : player_address - cards_capacity + move.card};
        }
        const bool scalar_target = kind == ActionKind::assign_damage || kind == ActionKind::scry_order || kind == ActionKind::surveil_order;
        return {move.kind, ref(move.card), scalar_target ? move.target : ref(move.target),
                move.ability, ref(move.second_target), ref(move.cost_card)};
    }

    static std::optional<ActionKey> announcement(PriorityAction move, ActionKey key) noexcept {
        const auto type = static_cast<ActionKind>(move.kind);
        switch (type) {
        case ActionKind::pass: case ActionKind::cast: case ActionKind::play_land: case ActionKind::activate:
        case ActionKind::order_trigger: case ActionKind::target_trigger: case ActionKind::accept_effect:
        case ActionKind::decline_effect: case ActionKind::attack: case ActionKind::block:
        case ActionKind::skip_combat_card: case ActionKind::assign_damage: case ActionKind::tap_mana:
        case ActionKind::sacrifice: case ActionKind::choose_starter: case ActionKind::keep:
        case ActionKind::mulligan: case ActionKind::concede: case ActionKind::bind_spell_target: case ActionKind::choose_entry_copy: case ActionKind::choose_entry_attachment: case ActionKind::choose_legend:
            break;
        default:
            return std::nullopt;
        }
        for (std::size_t field = 1; field < key.size(); ++field) {
            if (key[field] < private_hand) continue;
            // The cast card, its discarded cost, and a played land are announced by name.
            const bool revealed = (field == 1 && (type == ActionKind::cast || type == ActionKind::play_land || type == ActionKind::choose_legend))
                || (field == 5 && type == ActionKind::cast);
            key[field] = revealed
                ? private_hand + (key[field] - private_hand) / (cards_capacity + 1) * (cards_capacity + 1) : 0;
        }
        return key;
    }

    /*!
     * @brief Append an action to the actor's private recall and record its public announcement when present.
     *
     * Record the action announcement using the original position, before the move changes
     * visibility or replaces any bound incarnation.
     */
    void record(const PriorityPosition& position, PriorityAction move, const ActionKey& key) noexcept {
        const Word actor = position.actor();
        for (const Word entry : key) private_history[actor].recall.add(entry);
        if (const auto visible = announcement(move, key)) {
            Digest announced;
            announced.add(actor);
            for (const Word entry : *visible) announced.add(entry);
            public_history.recall.add(announced);
            if (track_public_features) record_public_features(position, move, actor);
        }
        if (position.current_decision() == Decision::library_search) {
            const auto kind = static_cast<ActionKind>(move.kind);
            const auto& q = *position.current_library_search();
            if (kind == ActionKind::search_finish || (kind == ActionKind::search_select && position.fields[decision_remaining] == 1)) {
                if (q.look_count && !q.remaining_bottom_random) {
                    // The observed prefix is private known information. observe()
                    // subtracts the number of cards that leave the library.
                    known.library_top[actor] = std::max(known.library_top[actor],
                        std::min(static_cast<Word>(q.look_count), library_count[actor]));
                    known.library_bottom[actor] = std::min(known.library_bottom[actor],
                        library_count[actor] - known.library_top[actor]);
                } else known.library_top[actor] = known.library_bottom[actor] = 0;
                if (q.reveal)
                    for (Word slot = 0; slot < position.fields[card_count]; ++slot)
                        if (position.has_bit(position.layout.discarded, slot) || (kind == ActionKind::search_select && slot == move.card))
                            known.public_hand[block(slot)] |= bit(slot);
            }
            return;
        }
        if ((position.current_decision() != Decision::scry && position.current_decision() != Decision::surveil)) return;
        const auto type = static_cast<ActionKind>(move.kind);
        const Word viewed = position.fields[decision_remaining];
        const bool surveil=position.current_decision()==Decision::surveil;
        const Word kept = (type == ActionKind::scry_order || type==ActionKind::surveil_order) ? move.target % (viewed + 1)
            : static_cast<Word>(type == ActionKind::scry_keep || type==ActionKind::surveil_keep);
        auto& top = known.library_top[actor];
        auto& bottom = known.library_bottom[actor];
        top = std::max(0, top - viewed) + kept;
        bottom = std::min(bottom, library_count[actor] - viewed) + (surveil ? 0 : viewed - kept);
    }

    /*!
     * @brief Combine public recall with the current actor and that actor's private recall.
     * The result identifies the decision's information set across compatible sampled worlds.
     *
     * `observe` has already folded the latest changed observation into those histories.
     */
    Digest identity(Word actor) const noexcept {
        P57_SCOPE(key);
        Digest key = public_history.recall;
        key.add(actor);
        key.add(private_history[actor].recall);
        return key;
    }

    Digest reuse_identity(Digest path, Word actor) const noexcept {
        path.add(actor);
        path.add(public_history.previous);
        path.add(private_history[actor].previous);
        return path;
    }

    const SearchKnowledge& encoder_knowledge() const noexcept { return known; }
    bool track_public_features = false;
    bool track_setup = false;
    std::array<Word, 2> setup_mulligans{-1, -1};
    bool setup_was_bottom = false;
    PublicHistorySummary public_features{};
    Word public_target(Word slot) const noexcept { return public_ref(slot); }

private:
    void record_public_features(const PriorityPosition& position, PriorityAction move, Word actor) noexcept {
        auto& features = public_features.player[actor];
        const auto& fields = position.fields;
        switch (static_cast<ActionKind>(move.kind)) {
        case ActionKind::cast: ++features[0]; return;
        case ActionKind::activate: ++features[1]; return;
        case ActionKind::play_land: ++features[2]; return;
        case ActionKind::attack: ++features[3]; return;
        case ActionKind::block: ++features[4]; return;
        case ActionKind::pass: break;
        default: return;
        }
        const auto stage = static_cast<Phase>(fields[phase]);
        if (stage == Phase::pregame) return;
        if (fields[stack_size]) ++features[5];
        features[10] = fields[turn];
        Word sources = 0;
        for (int color = 0; color < color_count; ++color) {
            auto available = fields[mana + 2 * color + actor];
            for (int block = 0; block < position.layout.blocks; ++block) {
                available += std::popcount(position.untapped_lands(actor, color, block));
            }
            features[11 + color] = available;
            sources += available;
        }
        if (!sources || fields[stack_size]) return;
        if (stage == Phase::precombat_main) ++features[6];
        else if (stage >= Phase::begin_combat && stage <= Phase::end_combat) ++features[7];
        else if (stage == Phase::postcombat_main) ++features[8];
        else if (stage == Phase::end_step) ++features[9];
    }
    bool known_hand(Word slot) const noexcept {
        return zones[slot] == Zone::hand && (known.public_hand[block(slot)] & bit(slot));
    }
    Word ref(Word id) const noexcept {
        if (id == no_target) return id;
        if (player_target(id)) return player_address + id - first_player_target;
        return id >= 0 && id < cards_capacity ? address[id] : 0;
    }
    Word public_ref(Word id) const noexcept {
        if (id == no_target) return id;
        if (id == skipped_trigger_target) return -3;
        if (player_target(id)) return player_address + id - first_player_target;
        return id >= 0 && id < cards_capacity ? public_id[id] : 0;
    }
    Word bound_ref(const PriorityPosition& p, Word id, Word revision) const noexcept {
        if (id >= 0 && id < cards_capacity && (!p.valid_card(id) || p.fields[p.layout.revisions + id] != revision)) return -2;
        return public_ref(id);
    }

    void append_card(Digest& visible, const PriorityPosition& p, Word slot,
                     const std::array<Word, cards_capacity>& public_slots, Word public_count) const noexcept {
        visible.add(public_id[slot]);
        visible.add(p.owner_of(slot));
        visible.add(p.definition_id(slot));
        if (p.copied_kind(slot)) visible.add(-p.physical_definition_id(slot));
        visible.add(code(zones[slot]));
        if (zones[slot] != Zone::battlefield) return;
        visible.add(p.controller_of(slot));
        const auto& l = p.layout;
        const auto& f = p.fields;
        for (const auto field : {l.tapped, l.attackers, l.blocked, l.early_damage}) visible.add(p.has_bit(field, slot));
        visible.add(l.attack_group_storage && p.has_bit(l.declared_attackers, slot));
        visible.add(l.untap_storage && p.has_bit(l.skip_untap, slot));
        for (const auto field : {l.damage, l.controlled, l.assignment, l.counters, l.temporary}) visible.add(f[field + slot]);
        visible.add(p.temporary_keywords(slot));
        visible.add(l.stores_trigger_limits() ? f[l.triggered_this_turn + slot] : 0);
        visible.add(p.temporary_toughness(slot));
        visible.add(public_ref(f[l.attached + slot] - 1));
        visible.add(public_ref(f[l.blocking + slot] - 1));
        if (p.damage_rows[slot]) {
            const auto history = l.damage_history + (p.damage_rows[slot] - 1) * l.blocks;
            for (Word i = 0; i < public_count; ++i) {
                if (p.has_bit(history, public_slots[i])) visible.add(public_id[public_slots[i]]);
            }
            visible.add(0);
        }
    }

    void append_stack(Digest& visible, const PriorityPosition& p) const noexcept {
        const auto& f = p.fields;
        const auto& l = p.layout;
        visible.add(f[stack_size]);
        for (Word i = 0; i < f[stack_size]; ++i) {
            const Word row = f[l.stack + i];
            const auto kind = stack_kind(row);
            const Word source = p.stack_card(i);
            visible.add(public_ref(source));
            visible.add(code(kind));
            Word ability_or_payment = stack_ability(row);
            if (kind == StackKind::spell && l.stores_sources()) ability_or_payment = f[l.stack_sources + i];
            if (kind == StackKind::activated && l.stores_activation_payments()) {
                ability_or_payment = activation_key(ability_or_payment, f[l.stack_payments + i]);
            }
            visible.add(ability_or_payment);
            visible.add(bound_ref(p, unpack_target(row), f[l.stack_revisions + i]));
            const Word second = l.stores_second_targets() ? f[l.stack_second + i] : 0;
            visible.add(bound_ref(p, event_subject(second), event_revision(second)));
            if (kind == StackKind::spell && l.extra_bindings) {
                const auto count = std::max(0, p.definition(source).spell_binding_count(ability_or_payment) - 2);
                for (Word j = 0; j < count; ++j) {
                    const auto binding = f[l.bindings(i) + j];
                    visible.add(bound_ref(p, event_subject(binding), event_revision(binding)));
                }
            }
            if (kind == StackKind::activated && p.stack_source_kind(i)) visible.add(-p.stack_source_kind(i));
            if (kind != StackKind::spell) {
                visible.add(f[l.revisions + source] - f[l.stack_sources + i]);
                visible.add(p.stack_controller(row));
            }
            if (kind == StackKind::triggered) {
                const Word event = f[l.stack_events + i];
                visible.add(stack_ability(row)==cards::delayed_batch_ability ? event_subject(event)+1
                    : bound_ref(p, event_subject(event), event_revision(event)));
                if (l.stores_trigger_facts()) {
                    const auto base = l.stack_facts + i * trigger_fact_words;
                    if (f[base]) {
                        visible.add(-2);
                        for (std::size_t j = 0; j < trigger_fact_words; ++j) visible.add(f[base + j]);
                    }
                }
            }
        }
        visible.add(f[pending_size]);
        // Native pending order uses slot IDs. Its public identity is an unordered multiset.
        std::array<std::array<Word, 6 + trigger_fact_words>, cards_capacity> pending;
        for (Word i = 0; i < f[pending_size]; ++i) {
            const auto row = p.pending_trigger(i);
            pending[i] = {public_ref(row.card), row.ability,
                          row.ability==cards::delayed_batch_ability ? row.event_subject+1 : bound_ref(p, row.event_subject, row.event_revision),
                          f[l.revisions + row.card] - row.source_revision, p.trigger_controller(row), row.deferred};
            if (l.stores_trigger_facts()) {
                const auto facts = std::bit_cast<std::array<Word, trigger_fact_words>>(row.source_facts);
                std::copy(facts.begin(), facts.end(), pending[i].begin() + 6);
            }
        }
        std::sort(pending.begin(), pending.begin() + f[pending_size]);
        for (Word i = 0; i < f[pending_size]; ++i) {
            for (const auto entry : std::span(pending[i]).first(6)) visible.add(entry);
            if (pending[i][6]) {
                visible.add(-2);
                for (const auto entry : std::span(pending[i]).subspan(6)) visible.add(entry);
            }
        }
    }

    SearchKnowledge known;
    std::array<Word, 2> library_count;
    std::array<Zone, cards_capacity> zones{};
    std::array<Word, cards_capacity> public_id{}, address{}, token_revision{};
    std::array<Word, cards_capacity> public_slots{};
    std::array<Word, 2> hand_counts{};
    std::array<Digest, 2> hand_digests{};
    Word public_count = 0;
    bool layout_ready = false;
    Word last_public = 0;
    History public_history;
    std::array<History, 2> private_history{};
};

namespace {
constexpr int history_length = 6;
constexpr int history_attempts_per_world = 4;
constexpr std::size_t reuse_limit = 512;

using ReuseHints = std::unordered_map<Digest, ActionKey, DigestHash>;

struct ReuseEdge {
    ActionKey action;
    int visits;
    double total;
};

struct ReuseSnapshot {
    std::vector<std::uint64_t> worlds;
    std::vector<ReuseEdge> edges;
};

struct ReuseSettings {
    int depth, settlement;
    std::uint32_t history_options;
    bool combat_plans;
    bool operator==(const ReuseSettings&) const = default;
};

struct ReuseCache {
    ReuseSettings settings{};
    std::unordered_map<Digest, ReuseSnapshot, DigestHash> nodes;
};

struct ReuseSamples {
    std::vector<std::uint64_t> keys;
    std::uint64_t seen = 0;
    bool mixed = false;

    void observe(int sample, std::uint64_t key) noexcept {
        const auto bit = std::uint64_t{1} << sample;
        if ((seen & bit) && keys[sample] != key) mixed = true;
        keys[sample] = key;
        seen |= bit;
    }

    bool complete() const noexcept {
        return !mixed && static_cast<std::size_t>(std::popcount(seen)) == keys.size();
    }
};

void record_reuse_action(Digest& path, Word viewer, Word actor, const ActionKey& own,
                         const std::optional<ActionKey>& visible) noexcept {
    path.add(actor);
    if (actor == viewer) {
        for (const auto field : own) path.add(field);
    } else if (visible) {
        for (const auto field : *visible) path.add(field);
    } else {
        path.add(-1);
    }
}

/*!
 * @brief Describe how a recorded priority pass affects the replayed library prefix.
 */
struct DrawStep {
    bool continues_prefix = false;
    Word owner = no_target;
    Word kind = 0;
};

/*!
 * @brief Store a move and evidence used to check its replay.
 */
struct RecordedMove {
    Word actor;
    ActionKey own_action;
    std::optional<ActionKey> public_action;
    std::array<Digest, 2> next;
    DrawStep draw;
};
}
}

/*!
 * @brief Track a replay anchor and a bounded action sequence for the current real game.
 *
 * Matches the live position and its key before continuing the record. The anchor
 * and bounded move list let the sampler check a proposed history against the current root.
 */
struct SearchHistory {
    const PriorityPosition* position = nullptr;
    std::uint64_t position_key = 0;
    cards::detail::InformationView view{{}, no_target};
    PositionImage anchor{};
    SearchKnowledge anchor_knowledge{};
    cards::detail::RecallPrefix anchor_prefix{};
    std::array<cards::detail::RecordedMove, cards::detail::history_length> moves{};
    int size = 0;
    bool anchored = false;
    mutable bool reuse_enabled = false;
    mutable bool reuse_stats_enabled = false;
    std::array<cards::detail::Digest, 2> reuse_paths{};
    mutable std::array<cards::detail::ReuseHints, 2> reuse_hints;
    mutable std::array<cards::detail::ReuseCache, 2> reuse_stats;
    mutable std::array<std::optional<std::uint32_t>, 2> anchor_sampling_seeds;

    bool matches(const PriorityPosition& current) const noexcept {
        return position == &current && position_key == current.key;
    }
};

namespace cards::detail {
namespace {
bool can_observe_history(const PriorityPosition& position) noexcept {
    return !position.fields[closed] && !position.fields[replacement_decision];
}

/*!
 * @brief Check whether this priority boundary can be saved as a replay anchor.
 */
bool can_anchor_history(const PriorityPosition& position) noexcept {
    return can_observe_history(position) && position.fields[phase] != code(Phase::pregame)
        && position.current_decision() == Decision::priority;
}

// Conservatively invalidate around a public event that can change hidden
// information. Compare visible counts and evidence along with the action kind.
bool invalidates_reuse_stats(const PositionImage& before, const PositionImage& after,
                             PriorityAction action, const SearchKnowledge& prior, const SearchKnowledge& known) noexcept {
    switch (static_cast<ActionKind>(action.kind)) {
    case ActionKind::pass: case ActionKind::tap_mana: case ActionKind::activate:
    case ActionKind::attack: case ActionKind::block: case ActionKind::assign_damage: case ActionKind::skip_combat_card:
        break;
    default: return true;
    }
    if (before.stack_size > after.stack_size || !std::ranges::equal(prior.public_hand, known.public_hand)) return true;
    const auto counts = [](const PositionImage& image) {
        std::array<int, 4> result{};
        for (const auto& card : std::span{image.cards}.first(image.card_count)) {
            if (card.zone == code(Zone::hand)) ++result[card.owner];
            if (card.zone == code(Zone::library)) ++result[2 + card.owner];
        }
        return result;
    };
    return counts(before) != counts(after);
}

DrawStep draw_step(const PositionImage& before, PriorityAction action, const PositionImage& after) noexcept {
    if (action != pass_action || before.decision != code(Decision::priority)
            || before.stack_size || before.pending_size) return {};
    // Only fall-through priority and turn windows with a known library contract
    // may extend the anchor prefix. An observed unchanged order alone is insufficient.
    if ((before.passes | (1 << before.priority)) != 3) return {true};
    switch (static_cast<Phase>(before.phase)) {
    case Phase::upkeep: {
        if (after.phase != code(Phase::draw)) return {after.phase == code(Phase::precombat_main)};
        if (before.player_replacement_count) return {};
        const Word who = before.active;
        const Word card = before.library_top[who];
        if (card == no_target || after.cards[card].zone != code(Zone::hand)
                || after.library_top[who] != before.cards[card].next_in_library) return {};
        return {true, who, before.cards[card].kind};
    }
    case Phase::draw:
    case Phase::precombat_main:
    case Phase::postcombat_main:
    case Phase::end_step:
        return {true};
    default:
        return {};
    }
}

/*!
 * @brief Pairs an executable action in one world with the canonical key and search score used in the tree.
 */
struct Candidate {
    ActionKey key;
    PriorityAction move;
    Index edge = 0;
    float prior = 0;
    std::vector<PriorityAction> continuation;
    double compound_score = 0;
    std::size_t payment_steps = 0;

    PriorityAction policy_action() const noexcept {
        return payment_steps ? continuation[payment_steps - 1] : move;
    }
};

struct PlanHash {
    std::size_t operator()(const std::vector<ActionKey>& plan) const noexcept {
        Digest digest;
        for (const auto& action : plan) {
            for (const auto word : action) digest.add(word);
        }
        return DigestHash{}(digest);
    }
};

using PlanDirectory = std::unordered_map<std::vector<ActionKey>, Word, PlanHash>;

/*!
 * @brief Collect the concrete legal actions for the current sampled position.
 */
template<class Emit>
void enumerate_uct_menu(const PriorityPosition& position, bool full_menu, Emit emit) {
    if (!full_menu) {
        position.enumerate_sampled_search(emit);
        return;
    }
    position.enumerate([&](PriorityAction action) {
        if (action.kind != code(ActionKind::concede)) emit(action);
    });
}

void collect_menu(std::vector<Candidate>& menu, const PriorityPosition& position, bool full_menu = false) {
    P57_SCOPE(legal);
    menu.clear();
    enumerate_uct_menu(position, full_menu, [&](PriorityAction action) {
        menu.push_back({{}, action});
    });
}

enum class RolloutPolicy { greedy, softmax, uniform, mast };

struct RolloutOptions {
    int steps = 0, samples = 1;
    bool terminal_only = false;
    RolloutPolicy policy = RolloutPolicy::greedy;
    bool full_menu = false;
};

constexpr RolloutOptions rollout_options(SearchBackend backend) {
    constexpr int full_cap = 1000;
    switch (backend) {
    case SearchBackend::ismcts_greedy_playout:
    case SearchBackend::ismcts_neural_playout:
    case SearchBackend::ismcts_final_greedy_8: return {8};
    case SearchBackend::ismcts_final_greedy_32: return {32};
    case SearchBackend::ismcts_uct_terminal_greedy:
    case SearchBackend::ismcts_terminal_greedy: return {full_cap, 1, true};
    case SearchBackend::ismcts_terminal_softmax: return {full_cap, 1, true, RolloutPolicy::softmax};
    case SearchBackend::ismcts_terminal_softmax_twice: return {full_cap, 2, true, RolloutPolicy::softmax};
    case SearchBackend::ismcts_final_softmax_8_twice: return {8, 2, false, RolloutPolicy::softmax};
    case SearchBackend::ismcts_final_softmax_32_twice: return {32, 2, false, RolloutPolicy::softmax};
    case SearchBackend::ismcts_uct_c04:
    case SearchBackend::ismcts_uct_robust:
    case SearchBackend::ismcts_uct_c04_robust:
    case SearchBackend::ismcts_uct_reuse:
    case SearchBackend::ismcts_uct_terminal:
    case SearchBackend::ismcts_uct_reuse_stats:
    case SearchBackend::ismcts_uct_fresh:
    case SearchBackend::ismcts_uct_tuned:
    case SearchBackend::ismcts_uct_fpu:
    case SearchBackend::ismcts_uct_adaptive:
    case SearchBackend::ismcts_uct_staged:
    case SearchBackend::ismcts_uct_paired:
    case SearchBackend::ismcts_uct_anchor_pool:
    case SearchBackend::ismcts_uct_anchor_reuse:
    case SearchBackend::ismcts_uct_staged_amaf:
    case SearchBackend::ismcts_uct_ranked_combat:
    case SearchBackend::ismcts_uct_ranked_combat_80:
    case SearchBackend::ismcts_uct_ranked_requests:
    case SearchBackend::ismcts_uct_mana_requests:
    case SearchBackend::ismcts_uct_uniform_mana:
    case SearchBackend::ismcts_terminal_uniform: return {full_cap, 1, true, RolloutPolicy::uniform};
    case SearchBackend::ismcts_uct_mast:
    case SearchBackend::ismcts_uct_mast_frozen: return {full_cap, 1, true, RolloutPolicy::mast};
    case SearchBackend::ismcts_uct_legal:
    case SearchBackend::ismcts_uct_solved:
    case SearchBackend::ismcts_uct_staged_amaf_legal: return {full_cap, 1, true, RolloutPolicy::uniform, true};
    default: return {};
    }
}

// A native combat declaration or discard can occupy several consecutive
// actions. Count it once, as in the Magarena menu.
bool new_simulator_choice(Word& previous, Decision choice) noexcept {
    const Word current = code(choice);
    const bool counted = previous != current || (!combat_declaration(choice) && choice != Decision::discard);
    previous = current;
    return counted;
}

double terminal_reward(Word lost, Word observer) noexcept {
    if (!lost || lost == 3) return 0;
    return lost == (1 << observer) ? -1 : 1;
}

/*! @brief Learn rollout weights from the terminal returns of this search. */
class MoveAverages {
    static constexpr auto definitions = cards::catalog.size() + 1;
    static constexpr auto action_kinds = static_cast<std::size_t>(ActionKind::search_decline) + 1;
    std::vector<UctMastBucket> table;
    const UctMastBucket* frozen;
    UctMastBucket* aggregate;

public:
    static constexpr auto size = action_kinds * definitions;

    MoveAverages(const UctMastBucket* prior, UctMastBucket* output)
        : table(prior ? 0 : size), frozen(prior), aggregate(output) {}

    static std::size_t key(const PriorityPosition& world, PriorityAction action) noexcept {
        return static_cast<std::size_t>(action.kind) * definitions + world.catalog_id(action.card);
    }

    double mean(std::size_t index) const noexcept {
        const auto& row = frozen ? frozen[index] : table[index];
        return row.count ? row.total / row.count : 0;
    }

    void record(std::size_t index, double result) noexcept {
        if (!frozen) {
            ++table[index].count;
            table[index].total += result;
        }
        if (aggregate) {
            ++aggregate[index].count;
            aggregate[index].total += result;
        }
    }
};

struct CombatAverages {
    struct Stats { int count = 0; double total = 0; };
    std::unordered_map<Digest, Stats, DigestHash> values;
    std::vector<Digest> played;

    static Digest key(const PriorityPosition& world, PriorityAction action) noexcept {
        Digest result;
        for (const auto word : {world.fields[turn], world.actor(), code(world.current_decision()),
                                action.kind, action.card, action.target}) result.add(word);
        return result;
    }

    void note(const PriorityPosition& world, PriorityAction action) {
        if (combat_declaration(world.current_decision())) played.push_back(key(world, action));
    }

    void finish(double score) {
        for (const auto id : played) {
            auto& row = values[id];
            ++row.count;
            row.total += score;
        }
        played.clear();
    }

    double blend(const PriorityPosition& world, PriorityAction action, int visits, double mean) const {
        const auto entry = values.find(key(world, action));
        if (entry == values.end()) return mean;
        const auto& row = entry->second;
        const double weight = static_cast<double>(row.count) / (row.count + visits + (row.count / 16.0) * visits);
        return mean + weight * (row.total / row.count - mean);
    }
};

// Reuse the sampled world for each continuation. The journal restores its
// rules and chance cursor while the rollout policy keeps its own RNG stream.
class RolloutEvaluator {
    RolloutOptions options;
    std::uint32_t seed, cursor = 0;
    std::vector<std::pair<PriorityAction, double>> alternatives;
    std::optional<MoveAverages> averages;
    std::vector<std::pair<std::size_t, Word>> played;

    std::pair<PriorityAction, double> choose(const PriorityPosition& world) {
        std::pair<PriorityAction, double> best{pass_action, -std::numeric_limits<double>::infinity()};
        alternatives.clear();
        if (options.policy == RolloutPolicy::uniform) {
            enumerate_uct_menu(world, options.full_menu, [&](PriorityAction action) { alternatives.emplace_back(action, 0.0); });
            if (alternatives.empty()) throw std::logic_error("rollout has no legal choice");
            const auto count = static_cast<Word>(alternatives.size());
            return alternatives[count == 1 ? 0 : bounded_random(seed, cursor, count)];
        }
        world.enumerate_sampled_search([&](PriorityAction action) {
            const auto score = averages ? averages->mean(MoveAverages::key(world, action)) : world.prior_score(action);
            if (score > best.second) best = {action, score};
            if (options.policy != RolloutPolicy::greedy) alternatives.emplace_back(action, score);
        });
        if (!std::isfinite(best.second)) throw std::logic_error("rollout has no legal choice");
        if (alternatives.size() < 2) return best;
        if (averages && std::ranges::all_of(alternatives, [&](const auto& action) { return action.second == best.second; })) {
            return alternatives[bounded_random(seed, cursor, static_cast<Word>(alternatives.size()))];
        }
        constexpr double temperature = 1.0;
        double total = 0;
        for (auto& [action, score] : alternatives) {
            score = std::exp((score - best.second) / temperature);
            total += score;
        }
        constexpr auto range = std::numeric_limits<Word>::max();
        double sample = total * (static_cast<double>(bounded_random(seed, cursor, range)) / range);
        for (const auto& candidate : alternatives) {
            if ((sample -= candidate.second) < 0) return candidate;
        }
        return best;
    }

public:
    RolloutEvaluator(RolloutOptions settings, std::uint32_t policy_seed,
                     const UctMastBucket* mast_prior = nullptr, UctMastBucket* mast_output = nullptr)
        : options(settings), seed(policy_seed) {
        if (options.policy == RolloutPolicy::mast) averages.emplace(mast_prior, mast_output);
    }

    void resample(std::uint32_t policy_seed) noexcept {
        seed = policy_seed;
        cursor = 0;
    }

    double run(PriorityPosition& world, Word observer, RolloutStatistics& work, const GreedyPlayoutTrace* trace = nullptr,
               SimulatorChoiceWork* choice_work = nullptr, Word previous_choice = no_target,
               CombatAverages* combat = nullptr) {
        const auto mark = world.changes.size();
        const auto key = world.key;
        double total = 0;
        for (int sample = 0; sample < options.samples; ++sample) {
            if (averages) played.clear();
            if (trace) trace->record(world, trace->leaf, 0, {-1, no_target, no_target}, world.material_value(observer));
            int step = 0;
            auto previous = previous_choice;
            for (; step < options.steps && !world.fields[closed]; ++step) {
                if (choice_work && new_simulator_choice(previous, world.current_decision())) ++choice_work->rollout_choices;
                const auto [action, score] = choose(world);
                if (trace) trace->record(world, GreedyTraceStage::playout_step, step, action, score);
                if (averages) played.emplace_back(MoveAverages::key(world, action), world.actor());
                if (combat) combat->note(world, action);
                world.apply_legal(action);
            }
            const auto lost = world.fields[lost_players];
            const bool terminal = lost != 0;
            const auto score = options.terminal_only ? terminal_reward(lost, observer) : world.material_value(observer);
            if (averages && terminal) {
                for (const auto& [index, actor] : played) averages->record(index, terminal_reward(lost, actor));
            }
            if (trace) trace->record(world, GreedyTraceStage::playout_end, step, {-1, no_target, no_target}, score);
            ++work.runs;
            work.steps += step;
            work.terminal += terminal;
            work.capped += !terminal;
            // Concessions are filtered out of the rollout menu. A single player
            // losing with positive life here failed to draw for the turn.
            work.deck_outs += (lost == 1 && world.fields[life] > 0) || (lost == 2 && world.fields[life + 1] > 0);
            total += score;
            world.restore(mark, key);
        }
        return total / options.samples;
    }
};

/*!
 * @brief Map concrete actions to keys suitable for sharing statistics across worlds.
 *
 * Derives canonical keys and folds equivalent actions so they share a single menu entry.
 */
void identify_menu(std::vector<Candidate>& menu, const PriorityPosition& position, const InformationView& view) {
    for (auto& candidate : menu) candidate.key = view.action(position, candidate.move);
    if (menu.size() < 2) return;
    std::sort(menu.begin(), menu.end(), [](const Candidate& a, const Candidate& b) {
        return std::tie(a.key, a.move.card, a.move.target, a.move.second_target, a.move.cost_card)
             < std::tie(b.key, b.move.card, b.move.target, b.move.second_target, b.move.cost_card);
    });
    menu.erase(std::unique(menu.begin(), menu.end(), [](const Candidate& a, const Candidate& b) {
        return a.key == b.key;
    }), menu.end());
}

// Probe ordinary casts and automatic resolution only. A draw, new life total,
// or suspended decision can make the timing itself valuable.
bool resolve_probe_cast(PriorityPosition& probe, PriorityAction move) {
    if (!probe.legal(move)) return false;
    const auto top_a = probe.fields[library_top], top_b = probe.fields[library_top + 1];
    const auto life_a = probe.fields[life], life_b = probe.fields[life + 1];
    probe.apply_legal(move);
    for (int i = 0; probe.fields[stack_size] && i < 8; ++i) {
        if (probe.current_decision() != Decision::priority || probe.fields[closed]) return false;
        probe.apply_legal(pass_action);
    }
    return !probe.fields[stack_size] && !probe.fields[closed] && probe.current_decision() == Decision::priority
        && probe.fields[library_top] == top_a && probe.fields[library_top + 1] == top_b
        && probe.fields[life] == life_a && probe.fields[life + 1] == life_b;
}

bool same_combat_if_delayed(PriorityPosition& early, PriorityPosition& late, PriorityAction move,
                            Word actor, int& remaining) {
    std::vector<PriorityAction> early_menu, late_menu;
    while (remaining > 0) {
        --remaining;
        const auto choice = early.current_decision();
        if (early.fields[closed] || late.fields[closed] || early.fields[phase] != late.fields[phase]
                || early.actor() != late.actor() || early.fields[stack_size] != late.fields[stack_size]
                || choice != late.current_decision()) return false;
        if (early.fields[phase] == code(Phase::postcombat_main)) {
            return resolve_probe_cast(late, move) && early.fields == late.fields;
        }
        early_menu.clear();
        late_menu.clear();
        if (choice == Decision::priority) {
            if (early.actor() == actor) {
                early.enumerate_sampled_search([&](PriorityAction action) { early_menu.push_back(action); });
                late.enumerate_sampled_search([&](PriorityAction action) { late_menu.push_back(action); });
                // Waiting may preserve extra responses. Playing early must not
                // create a response the delayed line would miss.
                for (const auto action : early_menu) {
                    if (std::ranges::find(late_menu, action) == late_menu.end()) return false;
                }
            }
            early.apply_legal(pass_action);
            late.apply_legal(pass_action);
            continue;
        }
        if (choice != Decision::attackers && choice != Decision::blockers && choice != Decision::combat_damage) return false;
        early.enumerate([&](PriorityAction action) { early_menu.push_back(action); });
        late.enumerate([&](PriorityAction action) { late_menu.push_back(action); });
        if (early_menu.empty() || early_menu != late_menu) return false;
        const auto early_mark = early.changes.size(), late_mark = late.changes.size();
        const auto early_key = early.key, late_key = late.key;
        for (const auto action : early_menu) {
            early.apply_legal(action);
            late.apply_legal(action);
            if (!same_combat_if_delayed(early, late, move, actor, remaining)) return false;
            early.restore(early_mark, early_key);
            late.restore(late_mark, late_key);
        }
        return true;
    }
    return false;
}

bool delay_probe_window(const PriorityPosition& position, const PositionImage& image) {
    return image.phase == code(Phase::precombat_main) && image.active == position.actor()
        && !image.stack_size && !image.pending_size && image.decision == code(Decision::priority)
        && !image.replacement.decision && !image.zone_replacement_count && !image.player_replacement_count;
}

void sanitize_delay_probe(PositionImage& image, const SearchKnowledge& knowledge) {
    for (Word slot = 0; slot < image.card_count; ++slot) {
        auto& row = image.cards[slot];
        if (row.zone == code(Zone::library) || (row.zone == code(Zone::hand) && row.owner != image.active
                && !(knowledge.public_hand[block(slot)] & bit(slot)))) row.kind = static_cast<Word>(CardKind::mountain);
    }
}

bool delay_probe(const PositionImage& image, PriorityAction move) {
    PriorityPosition early(image), late(image);
    int remaining = 96;
    return resolve_probe_cast(early, move) && same_combat_if_delayed(early, late, move, image.active, remaining);
}

/*!
 * @brief Find casts that commute with bounded, public combat lines from the root.
 *
 * The probe plays passes at priority and enumerates small combat declarations.
 * The normal search still considers reactions and can select any legal move.
 */
std::vector<bool> deferred_casts(const PriorityPosition& position, const PositionImage& original,
                                 const SearchKnowledge& knowledge, const std::vector<Candidate>& menu) {
    if (!delay_probe_window(position, original)) return {};
    std::vector<bool> deferred(menu.size());
    if (std::ranges::none_of(menu, [&](const Candidate& candidate) {
        return position.can_probe_delayed_cast(candidate.move);
    })) return deferred;

    auto image = original;
    sanitize_delay_probe(image, knowledge);
    int probes = 0;
    for (std::size_t i = 0; i < menu.size() && probes < 6; ++i) {
        const auto move = menu[i].move;
        if (!position.can_probe_delayed_cast(move)) continue;
        ++probes;
        deferred[i] = delay_probe(image, move);
    }
    return deferred;
}

/*!
 * @brief Replace small compound decisions with complete plans from the actor's current state.
 * The last action can resolve rules or open a decision for a different player. Enumerating
 * the plan stops before applying it. If the full menu is too large, keep the staged path.
 */
void flatten_menu(std::vector<Candidate>& menu, PriorityPosition& world, const InformationView& view,
                  PlanDirectory& plans, bool score_options) {
    constexpr std::size_t maximum_plans = 256;
    if (menu.size() > maximum_plans || !world.declaration_fits(maximum_plans)) return;
    if (std::ranges::none_of(menu, [&](const Candidate& candidate) {
        return world.composition_after(candidate.move) != Decision::priority;
    })) return;

    struct Complete {
        Candidate candidate;
        std::vector<ActionKey> sequence;
    };
    std::vector<Complete> complete;
    std::vector<PriorityAction> moves;
    std::vector<ActionKey> keys;
    const auto enumerate = [&](auto&& recurse, PriorityAction move, double score) -> bool {
        moves.push_back(move);
        keys.push_back(view.action(world, move));
        if (score_options) score += world.prior_score(move);
        const auto next = world.composition_after(move);
        bool within_limit = true;
        if (next == Decision::priority) {
            within_limit = complete.size() < maximum_plans;
            if (within_limit) {
                Candidate candidate{keys.front(), moves.front()};
                if (moves.size() > 1) {
                    candidate.continuation.assign(moves.begin() + 1, moves.end());
                    candidate.compound_score = score;
                }
                complete.push_back({std::move(candidate), moves.size() > 1 ? keys : std::vector<ActionKey>{}});
            }
        } else {
            const auto mark = world.changes.size();
            const auto key = world.key;
            world.apply_legal(move);
            assert(world.current_decision() == next);
            world.enumerate_sampled_search([&](PriorityAction action) {
                if (within_limit) within_limit = recurse(recurse, action, score);
            });
            world.restore(mark, key);
        }
        keys.pop_back();
        moves.pop_back();
        return within_limit;
    };
    for (const auto& candidate : menu) {
        if (!enumerate(enumerate, candidate.move, 0.0)) return;
    }
    menu.clear();
    for (auto& entry : complete) {
        if (!entry.sequence.empty()) {
            // The first six words retain the atomic action. Intern the whole sequence by
            // equality so distinct target bindings share a statistic only when identical.
            const auto id = static_cast<Word>(plans.size() + 1);
            entry.candidate.key[6] = plans.try_emplace(std::move(entry.sequence), id).first->second;
        }
        menu.push_back(std::move(entry.candidate));
    }
    std::ranges::sort(menu, {}, &Candidate::key);
    menu.erase(std::unique(menu.begin(), menu.end(), [](const Candidate& a, const Candidate& b) {
        return a.key == b.key;
    }), menu.end());
}

constexpr std::size_t ranked_combat_proposals = 256;

class SearchStageTimer {
    using Clock = std::chrono::steady_clock;
    SearchStageWork* work;
    Clock::time_point started;
public:
    SearchStageTimer(CandidateSearchWork* profile, SearchStageWork CandidateSearchWork::* section)
        : work(profile ? &(profile->*section) : nullptr), started(work ? Clock::now() : Clock::time_point{}) {}
    ~SearchStageTimer() {
        if (!work) return;
        ++work->calls;
        work->wall_ns += std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - started).count();
    }
};

struct CombatMenuBudget {
    std::size_t width, exploration;
    bool reserve_extremes = false;
    bool random_only = false;
};

constexpr CombatMenuBudget random_combat_budget(int width, CombatMenuBudget fallback) noexcept {
    const auto limit = static_cast<std::size_t>(width);
    return width ? CombatMenuBudget{limit, limit, true, true} : fallback;
}

constexpr CombatMenuBudget combat_menu_budget(SearchBackend backend, std::size_t random_candidates) noexcept {
    switch (backend) {
    case SearchBackend::ismcts_final_neural_bounded:
    case SearchBackend::ismcts_bounded_prior:
    case SearchBackend::ismcts_bounded_value:
    case SearchBackend::ismcts_uct_mana_requests:
    case SearchBackend::ismcts_uct_ranked_requests: return {64, random_candidates + 2, true};
    case SearchBackend::ismcts_uct_ranked_combat: return {64, 16, true};
    case SearchBackend::ismcts_uct_ranked_combat_80: return {80, 32};
    default: return {64, 0};
    }
}

std::vector<std::vector<std::size_t>> rank_combat_declarations(const PriorityPosition& world,
        const std::vector<std::vector<Candidate>>& groups, std::span<const std::size_t> order,
        std::size_t combinations, CombatMenuBudget budget, std::uint32_t seed, CandidateSearchWork* work) {
    constexpr auto proposal_limit = ranked_combat_proposals;
    std::optional<CombatOrdering> ordering;
    std::set<std::vector<std::size_t>> seen;
    std::vector<std::vector<std::size_t>> selected;
    std::vector<std::pair<double, std::vector<std::size_t>>> ranked;
    std::vector<std::size_t> indices(groups.size());
    std::vector<PriorityAction> moves;
    const auto propose = [&] {
        if (!seen.insert(indices).second) return;
        if (work) ++work->proposals;
        if (selected.size() < budget.exploration) {
            selected.push_back(indices);
            return;
        }
        SearchStageTimer timing(work, &CandidateSearchWork::ranking);
        if (!ordering) {
            ordering.emplace(world);
            moves.reserve(groups.size());
        }
        if (work) ++work->scored_proposals;
        moves.clear();
        for (const auto i : order) moves.push_back(groups[i][indices[i]].move);
        const auto score = std::round(1000 * ordering->score(moves));
        ranked.emplace_back(score, indices);
    };
    const auto propose_extremes = [&] {
        std::ranges::fill(indices, 0);
        propose();
        for (const auto i : order) indices[i] = groups[i].size() - 1;
        propose();
    };
    if (budget.reserve_extremes) propose_extremes();
    std::uint32_t cursor = 0;
    std::vector<std::size_t> flexible, sampled_groups;
    // On wide ranked menus, sample the number of participants first. Each
    // flexible group has skip as its first canonical choice.
    if (budget.reserve_extremes && (budget.random_only || combinations > proposal_limit)) {
        for (const auto i : order) {
            if (groups[i].size() > 1) flexible.push_back(i);
        }
        if (!std::ranges::all_of(flexible, [&](const auto i) {
                return groups[i].front().move.kind == code(ActionKind::skip_combat_card);
            })) flexible.clear();
    }
    const auto sample = [&] {
        if (work) ++work->random_attempts;
        if (flexible.empty()) {
            for (const auto i : order) indices[i] = bounded_random(seed, cursor, static_cast<Word>(groups[i].size()));
        } else {
            std::ranges::fill(indices, 0);
            sampled_groups = flexible;
            const auto participants = bounded_random(seed, cursor, static_cast<Word>(sampled_groups.size() + 1));
            for (Word i = 0; i < participants; ++i) {
                const auto pick = i + bounded_random(seed, cursor, static_cast<Word>(sampled_groups.size() - i));
                std::swap(sampled_groups[i], sampled_groups[pick]);
                const auto group = sampled_groups[i];
                indices[group] = 1 + bounded_random(seed, cursor, static_cast<Word>(groups[group].size() - 1));
            }
        }
        propose();
    };
    const auto enumerate = [&](std::size_t ordinal) {
        for (const auto i : order) {
            indices[i] = ordinal % groups[i].size();
            ordinal /= groups[i].size();
        }
        propose();
    };
    // Reserve unique random plans before scoring alternatives.
    const auto attempts = budget.random_only ? 8 * budget.width : proposal_limit;
    for (std::size_t i = 0; i < attempts && selected.size() < budget.exploration; ++i) sample();
    if (selected.size() < budget.exploration && combinations <= proposal_limit && budget.exploration > 16) {
        // Near a full random menu, fill rare collision shortfalls without systematic ordinal bias.
        std::vector<std::size_t> ordinals(combinations);
        std::iota(ordinals.begin(), ordinals.end(), 0);
        for (std::size_t i = 0; i < ordinals.size() && selected.size() < budget.exploration; ++i) {
            const auto next = i + bounded_random(seed, cursor, static_cast<Word>(ordinals.size() - i));
            std::swap(ordinals[i], ordinals[next]);
            enumerate(ordinals[i]);
        }
    }
    // A filled random slate needs neither joint scoring nor local improvement.
    if (budget.random_only || selected.size() == budget.width) return selected;
    if (!budget.reserve_extremes) propose_extremes();
    if (combinations <= proposal_limit) {
        for (std::size_t i = 0; i < combinations; ++i) enumerate(i);
    } else {
        // Start near the per-creature policy and improve some complete plans
        // with single-creature substitutions evaluated by the joint score.
        for (const auto i : order) {
            indices[i] = std::ranges::max_element(groups[i], {}, &Candidate::compound_score) - groups[i].begin();
        }
        propose();
        for (std::size_t i = 0; i < 128 && seen.size() < 128; ++i) sample();
        for (int pass = 0; pass < 2 && !ranked.empty() && seen.size() < proposal_limit; ++pass) {
            const auto best = std::ranges::max_element(ranked, {}, [](const auto& row) { return row.first; })->second;
            indices = best;
            for (const auto i : order) {
                for (std::size_t option = 0; option < groups[i].size() && seen.size() < proposal_limit; ++option) {
                    indices[i] = option;
                    propose();
                }
                indices[i] = best[i];
                if (seen.size() == proposal_limit) break;
            }
        }
        for (std::size_t i = 0; i < proposal_limit && seen.size() < proposal_limit; ++i) sample();
        // Repeated samples cannot leave the menu short when the product is large.
        for (std::size_t i = 0; i < budget.width && seen.size() < budget.width; ++i) enumerate(i);
    }
    {
        SearchStageTimer timing(work, &CandidateSearchWork::ranking);
        std::stable_sort(ranked.begin(), ranked.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
    }
    for (auto& row : ranked) {
        if (selected.size() == budget.width) break;
        selected.push_back(std::move(row.second));
    }
    return selected;
}

/* Build complete declarations from the atomic legality rules used by combat.
 * Small menus are exhaustive. Large menus use either a reproducible sample
 * or a mix of sampled and scored declarations, depending on the backend.
 */
void collect_combat_plans(std::vector<Candidate>& menu, const PriorityPosition& world,
                          const InformationView& view, PlanDirectory& plans, bool score_options,
                          std::uint32_t seed, CombatMenuBudget budget, CandidateSearchWork* work = nullptr,
                          const ProposalScores* neural_scores = nullptr, bool subset = false) {
    SearchStageTimer timing(work, &CandidateSearchWork::combat);
    score_options &= !budget.random_only && !neural_scores;
    const bool rank_candidates = budget.exploration != 0;
    constexpr auto proposal_limit = ranked_combat_proposals;
    std::vector<std::vector<Candidate>> groups;
    world.enumerate_declaration([&](PriorityAction action) {
        const auto key = view.action(world, action);
        if (subset && neural_scores && !neural_scores->contains(key)) return;
        if (groups.empty() || groups.back().front().move.card != action.card) groups.emplace_back();
        Candidate& option = groups.back().emplace_back();
        option.move = action;
        option.key = key;
        if (neural_scores) option.compound_score = neural_scores->at(option.key);
        else if (score_options) option.compound_score = world.prior_score(action);
    });
    if (groups.empty()) return;
    if (groups.size() == 1) return; // The existing menu is already a complete declaration.

    std::vector<std::size_t> order(groups.size());
    std::iota(order.begin(), order.end(), 0);
    std::ranges::sort(order, {}, [&](std::size_t group) {
        return view.public_target(groups[group].front().move.card);
    });
    const auto count_limit = rank_candidates ? proposal_limit : budget.width;
    std::size_t combinations = 1;
    for (auto& group : groups) {
        std::ranges::sort(group, {}, &Candidate::key);
        if (combinations <= count_limit) {
            combinations = group.size() > count_limit / combinations
                ? count_limit + 1 : combinations * group.size();
        }
    }

    menu.clear();
    const bool exhaustive = combinations <= budget.width;
    const auto limit = exhaustive ? combinations : budget.width;
    menu.reserve(limit);
    const auto add_plan = [&](std::span<const std::size_t> indices) {
        Candidate declaration = groups[0][indices[0]];
        declaration.continuation.reserve(groups.size() - 1);
        for (std::size_t i = 1; i < groups.size(); ++i) {
            const auto& option = groups[i][indices[i]];
            declaration.continuation.push_back(option.move);
            declaration.compound_score += option.compound_score;
        }
        // Canonical identity uses visible coordinates. Execution follows slot order.
        std::vector<ActionKey> sequence;
        sequence.reserve(groups.size());
        for (const auto index : order) sequence.push_back(groups[index][indices[index]].key);
        declaration.key = sequence.front();
        const auto id = static_cast<Word>(plans.size() + 1);
        declaration.key[6] = plans.try_emplace(std::move(sequence), id).first->second;
        menu.push_back(std::move(declaration));
        if (work) ++work->combat_plans;
    };
    if (neural_scores && !exhaustive) {
        // Independent per-card logits define an additive proposal distribution.
        // Exact top-K for that factorization, without enumerating the product.
        std::vector<std::vector<double>> logits;
        for (const auto i : order) {
            auto& row = logits.emplace_back();
            for (const auto& option : groups[i]) row.push_back(option.compound_score);
        }
        std::vector<std::size_t> indices(groups.size());
        for (const auto& proposal : neural_candidates::top_product(logits, limit)) {
            for (std::size_t i = 0; i < order.size(); ++i) indices[order[i]] = proposal.indices[i];
            add_plan(indices);
        }
        std::ranges::sort(menu, {}, &Candidate::key);
        return;
    }
    if (rank_candidates && !exhaustive) {
        if (!budget.random_only && !score_options && combinations > proposal_limit) {
            for (auto& group : groups) {
                for (auto& candidate : group) candidate.compound_score = world.prior_score(candidate.move);
            }
        }
        for (const auto& plan : rank_combat_declarations(world, groups, order, combinations, budget, seed, work)) add_plan(plan);
        std::ranges::sort(menu, {}, &Candidate::key);
        return;
    }
    std::set<std::vector<std::size_t>> seen;
    std::vector<std::size_t> indices(groups.size());
    std::uint32_t cursor = 0;
    for (std::size_t attempt = 0; menu.size() < limit && attempt < 4 * limit; ++attempt) {
        std::size_t ordinal = attempt;
        for (const auto index : order) {
            const auto width = groups[index].size();
            if (exhaustive) {
                indices[index] = ordinal % width;
                ordinal /= width;
            } else if (attempt < 2) {
                // Keep both extremes available even when they are unlikely in the sample.
                indices[index] = attempt == 0 ? 0 : width - 1;
            } else {
                indices[index] = bounded_random(seed, cursor, static_cast<Word>(width));
            }
        }
        if (!exhaustive && !seen.insert(indices).second) continue;
        add_plan(indices);
    }
    std::ranges::sort(menu, {}, &Candidate::key);
}

constexpr std::size_t request_width = 64;
constexpr std::size_t request_proposals = 256;
static_assert(request_width == max_ranked_random_candidates + 2);

// A source, mode and first target identify a branch of a broad targeting menu.
// Other requests already have one canonical branch per atomic choice.
auto request_branch(const Candidate& row) {
    auto key = row.key;
    if (key[0] == code(ActionKind::cast) || key[0] == code(ActionKind::activate)) {
        key[4] = key[5] = key[6] = 0;
    }
    return key;
}

void limit_request_menu(std::vector<Candidate>& menu, const PriorityPosition& world, std::uint32_t seed,
                        std::size_t random_count, CandidateSearchWork* work = nullptr) {
    if (menu.size() <= request_width) return;
    SearchStageTimer timing(work, &CandidateSearchWork::filtering);
    if (work) work->discarded_candidates += menu.size() - request_width;
    std::map<ActionKey, std::vector<std::size_t>> branches;
    for (std::size_t i = 0; i < menu.size(); ++i) {
        if (menu[i].continuation.empty()) menu[i].compound_score = world.search_request_score(menu[i].move);
        branches[request_branch(menu[i])].push_back(i);
    }
    std::vector<Candidate> selected;
    std::vector<bool> used(menu.size());
    const auto add = [&](std::size_t i) {
        if (used[i]) return;
        used[i] = true;
        selected.push_back(std::move(menu[i]));
    };
    const auto pass = std::ranges::find(menu, pass_action, &Candidate::move);
    if (pass != menu.end()) add(pass - menu.begin());
    const auto score_order = [&](std::size_t a, std::size_t b) {
        if (menu[a].compound_score != menu[b].compound_score) return menu[a].compound_score > menu[b].compound_score;
        return menu[a].key < menu[b].key;
    };
    std::vector<const std::vector<std::size_t>*> groups;
    for (auto& [key, branch] : branches) {
        std::ranges::sort(branch, score_order);
        groups.push_back(&branch);
    }
    std::ranges::sort(groups, [&](const auto* a, const auto* b) { return score_order(a->front(), b->front()); });
    add(groups.front()->front());
    if (selected.size() < 2) {
        for (const auto* group : groups) {
            add(group->front());
            if (selected.size() == 2) break;
        }
    }
    auto cursor = std::uint32_t{};
    const auto random_limit = selected.size() + random_count;
    for (std::size_t i = 0; i < request_proposals && selected.size() < random_limit; ++i) {
        const auto& branch = *groups[bounded_random(seed, cursor, static_cast<Word>(groups.size()))];
        add(branch[bounded_random(seed, cursor, static_cast<Word>(branch.size()))]);
    }
    if (selected.size() < random_limit) {
        std::vector<std::size_t> unused;
        for (std::size_t i = 0; i < menu.size(); ++i) {
            if (!used[i]) unused.push_back(i);
        }
        for (std::size_t i = 0; selected.size() < random_limit; ++i) {
            const auto next = i + bounded_random(seed, cursor, static_cast<Word>(unused.size() - i));
            std::swap(unused[i], unused[next]);
            add(unused[i]);
        }
    }
    for (std::size_t rank = 0; selected.size() < request_width; ++rank) {
        for (const auto* group : groups) {
            if (rank < group->size()) add((*group)[rank]);
            if (selected.size() == request_width) break;
        }
    }
    menu = std::move(selected);
}

void limit_uniform_request_menu(std::vector<Candidate>& menu, std::uint32_t seed) {
    if (menu.size() <= request_width) return;
    std::vector<Candidate> base_actions, alternatives;
    std::set<ActionKey> seen_bases;
    for (auto& candidate : menu) {
        auto base = candidate.key;
        base[6] = 0;
        if (seen_bases.insert(base).second) {
            base_actions.push_back(std::move(candidate));
        } else {
            alternatives.push_back(std::move(candidate));
        }
    }
    const auto shuffle_prefix = [&](std::vector<Candidate>& items, std::size_t keep, std::size_t start,
                                    std::uint32_t& cursor) {
        for (std::size_t i = start; i < keep; ++i) {
            const auto next = i + bounded_random(seed, cursor, static_cast<Word>(items.size() - i));
            std::swap(items[i], items[next]);
        }
    };
    const auto pass = std::ranges::find(base_actions, pass_action, &Candidate::move);
    const std::size_t reserved = pass != base_actions.end();
    if (reserved) std::iter_swap(base_actions.begin(), pass);
    std::uint32_t cursor = 0;
    if (base_actions.size() >= request_width) {
        shuffle_prefix(base_actions, request_width, reserved, cursor);
        base_actions.resize(request_width);
        menu = std::move(base_actions);
        return;
    }
    const std::size_t extra = std::min(alternatives.size(), request_width - base_actions.size());
    shuffle_prefix(alternatives, extra, 0, cursor);
    menu = std::move(base_actions);
    menu.insert(menu.end(), std::make_move_iterator(alternatives.begin()),
                std::make_move_iterator(alternatives.begin() + extra));
}

void collect_request_menu(std::vector<Candidate>& menu, const PriorityPosition& world, const InformationView& view,
                          bool full_menu, bool ranked, std::uint32_t seed, CandidateSearchWork* work = nullptr) {
    SearchStageTimer timing(work, &CandidateSearchWork::atomic);
    if (ranked && world.current_decision() == Decision::combat_damage) {
        const auto [low, high] = world.search_damage_range();
        if (high - low + 1 > static_cast<Word>(request_width)) {
            menu.clear();
            const auto card = world.fields[decision_card] - 1;
            const auto emit = [&](Word amount) { menu.push_back({{}, {code(ActionKind::assign_damage), card, amount}}); };
            const Word lethal = world.search_damage_lethal({code(ActionKind::assign_damage), card, low});
            const Word face = world.fields[life + 1 - world.actor()];
            for (const Word boundary : {low, high, lethal, high - face}) {
                for (Word offset = -1; offset <= 1; ++offset) emit(std::clamp(boundary + offset, low, high));
            }
            std::uint32_t cursor = 0;
            for (std::size_t i = menu.size(); i < request_proposals; ++i) {
                emit(low + bounded_random(seed, cursor, high - low + 1));
            }
            identify_menu(menu, world, view);
            return;
        }
    }
    collect_menu(menu, world, full_menu);
    identify_menu(menu, world, view);
}

struct RequestPlan {
    std::vector<PriorityAction> moves;
    std::vector<ActionKey> keys;
    double score = 0;
};

// Probe only the construction of the current request. The final action of a
// cast, damage assignment or discard can resume rules, so it is left unapplied.
class RequestPlanBuilder {
public:
    RequestPlanBuilder(PriorityPosition& state, const InformationView& information, std::uint32_t request_seed,
                       std::size_t random_candidates)
        : world(state), view(information), seed(request_seed), random_count(random_candidates), actor(state.actor()),
          attacker(state.current_decision() == Decision::combat_damage ? state.fields[damage_source] : 0) {}

    std::vector<RequestPlan> build(const std::vector<Candidate>& roots) {
        for (const auto& root : roots) {
            if (!enumerate(root.move, 0)) {
                complete.clear();
                sample(roots);
                break;
            }
        }
        return std::move(complete);
    }

private:
    template<class Next>
    bool walk(PriorityAction move, double score, Next next) {
        current.moves.push_back(move);
        current.keys.push_back(view.action(world, move));
        score += world.search_request_score(move) / current.moves.size();
        bool result;
        if (!world.may_extend_search_request(move)) {
            result = finish(score);
        } else {
            const auto mark = world.changes.size();
            const auto key = world.key;
            const auto before = world.current_decision();
            world.apply_legal(move);
            const auto after = world.current_decision();
            const bool same_request = !world.fields[closed] && world.actor() == actor
                && (before == after || (before == Decision::priority && after == Decision::spell_target))
                && (!attacker || world.fields[damage_source] == attacker);
            result = same_request ? next(score) : finish(score);
            world.restore(mark, key);
        }
        current.moves.pop_back();
        current.keys.pop_back();
        return result;
    }

    bool finish(double score) {
        if (exhaustive && complete.size() == request_width) return false;
        current.score = score;
        complete.push_back(current);
        return true;
    }

    bool enumerate(PriorityAction move, double score) {
        if (!remaining || current.moves.size() == 24) return false;
        --remaining;
        return walk(move, score, [&](double value) {
            std::vector<Candidate> next;
            collect_request_menu(next, world, view, false, true, seed);
            if (next.size() > request_width) return false;
            for (const auto& row : next) {
                if (!enumerate(row.move, value)) return false;
            }
            return true;
        });
    }

    bool draw(PriorityAction move, double score, bool random) {
        if (current.moves.size() == 24) return false;
        return walk(move, score, [&](double value) {
            std::vector<Candidate> next;
            collect_request_menu(next, world, view, false, true, seed ^ cursor);
            if (next.empty()) return false;
            if (random) {
                return draw(next[bounded_random(seed, cursor, static_cast<Word>(next.size()))].move, value, true);
            }
            const auto best = std::ranges::max_element(next, {}, [&](const auto& option) {
                return world.search_request_score(option.move);
            });
            return draw(best->move, value, false);
        });
    }

    void sample(const std::vector<Candidate>& roots) {
        exhaustive = false;
        std::set<std::vector<ActionKey>> seen;
        std::vector<RequestPlan> ranked, sampled;
        const auto propose = [&](std::size_t root, bool random, bool reserve) {
            if (!draw(roots[root].move, 0, random)) return;
            auto plan = std::move(complete.back());
            complete.pop_back();
            if (!seen.insert(plan.keys).second) return;
            (reserve ? sampled : ranked).push_back(std::move(plan));
        };
        // One scored completion per first action, then draw additional legal paths.
        for (std::size_t i = 0; i < roots.size(); ++i) propose(i, false, false);
        for (std::size_t i = roots.size(); i < request_proposals; ++i) {
            const auto root = bounded_random(seed, cursor, static_cast<Word>(roots.size()));
            propose(root, true, sampled.size() < random_count);
        }
        std::ranges::stable_sort(ranked, std::greater<>{}, &RequestPlan::score);
        // Keep the ordinary pass and the best scored option in the initial prefix.
        const auto pass = std::ranges::find_if(ranked, [](const auto& plan) { return plan.moves.front() == pass_action; });
        if (pass != ranked.end()) std::rotate(ranked.begin(), pass, pass + 1);
        while (sampled.size() < random_count && ranked.size() > 2) {
            const auto index = 2 + bounded_random(seed, cursor, static_cast<Word>(ranked.size() - 2));
            sampled.push_back(std::move(ranked[index]));
            ranked.erase(ranked.begin() + index);
        }
        for (auto& row : ranked) {
            if (complete.size() == 2) break;
            complete.push_back(std::move(row));
        }
        for (auto& row : sampled) complete.push_back(std::move(row));
        for (std::size_t i = 2; i < ranked.size() && complete.size() < request_width; ++i) {
            complete.push_back(std::move(ranked[i]));
        }
    }

    PriorityPosition& world;
    const InformationView& view;
    std::uint32_t seed, cursor = 0;
    std::size_t random_count;
    Word actor, attacker;
    std::size_t remaining = request_proposals;
    bool exhaustive = true;
    RequestPlan current;
    std::vector<RequestPlan> complete;
};

bool composes_search_request(const std::vector<Candidate>& menu, const PriorityPosition& world) {
    return world.fields[phase] != code(Phase::pregame)
        && std::ranges::any_of(menu, [&](const auto& row) { return world.may_extend_search_request(row.move); });
}

void prepare_search_request(std::vector<Candidate>& menu, PriorityPosition& world, const InformationView& view,
                            PlanDirectory& plans, std::uint32_t seed, bool compound, std::size_t random_count,
                            CandidateSearchWork* work = nullptr) {
    SearchStageTimer timing(work, &CandidateSearchWork::requests);
    limit_request_menu(menu, world, seed, random_count, work);
    if (!compound || !composes_search_request(menu, world)) return;
    const auto complete = RequestPlanBuilder(world, view, seed, random_count).build(menu);
    if (complete.empty()) return;
    if (work) work->request_plans += complete.size();
    menu.clear();
    for (const auto& row : complete) {
        Candidate candidate{row.keys.front(), row.moves.front()};
        candidate.compound_score = row.score;
        if (row.moves.size() > 1) {
            candidate.continuation.assign(row.moves.begin() + 1, row.moves.end());
            const auto id = static_cast<Word>(plans.size() + 1);
            candidate.key[6] = plans.try_emplace(row.keys, id).first->second;
        }
        menu.push_back(std::move(candidate));
    }
}

void add_search_payments(std::vector<Candidate>& menu, PriorityPosition& world, const InformationView& view,
                         PlanDirectory& plans) {
    const auto count = menu.size();
    if (count + 4 > request_width) return;
    std::set<std::tuple<Word, Word, Word>> tried;
    for (std::size_t i = 0; i < count && menu.size() < count + 4 && tried.size() < 4; ++i) {
        const auto move = menu[i].move;
        if (!menu[i].continuation.empty() || !world.may_try_search_payment(move)
                || !tried.emplace(move.kind, move.card, move.ability).second) continue;
        for (const auto tap : world.search_payment_prefixes(move)) {
            const auto key = view.action(world, tap);
            Candidate candidate{key, tap};
            candidate.continuation.push_back(move);
            const auto id = static_cast<Word>(plans.size() + 1);
            candidate.key[6] = plans.try_emplace(std::vector{key, menu[i].key}, id).first->second;
            menu.push_back(std::move(candidate));
            if (menu.size() == count + 4) break;
        }
    }
}

bool validates_mana_plan(PriorityPosition& world, const Candidate& base, std::span<const PriorityAction> sources) {
    const auto mark = world.changes.size();
    const auto key = world.key;
    // Validate target bindings after producing mana. Leave the final action
    // unapplied so probing cannot resolve the spell or open an opponent choice.
    const auto execute = [&](PriorityAction action) {
        if (!world.legal(action)) return false;
        world.apply_legal(action);
        return true;
    };
    bool valid = std::ranges::all_of(sources, execute) && world.legal(base.move);
    auto previous = base.move;
    for (const auto& next : base.continuation) {
        if (!valid || !execute(previous) || !world.legal(next)) {
            valid = false;
            break;
        }
        previous = next;
    }
    world.restore(mark, key);
    return valid;
}

void add_mana_plans(std::vector<Candidate>& menu, PriorityPosition& world, const InformationView& view,
                    PlanDirectory& plans, std::uint32_t seed, std::size_t random_count, bool score_sources = true,
                    CandidateSearchWork* work = nullptr, std::size_t proposal_cap = request_proposals) {
    if (world.current_decision() != Decision::priority) return;
    SearchStageTimer timing(work, &CandidateSearchWork::mana);
    const auto count = menu.size();
    if (count < proposal_cap) {
        std::map<std::tuple<Word, Word, Word>, std::vector<PriorityPosition::SearchManaPayment>> payments;
        struct PendingBase {
            std::size_t index;
            const std::vector<PriorityPosition::SearchManaPayment>* list;
            std::size_t next = 0;
        };
        std::vector<PendingBase> pending;
        // Keep at most eight distinct priced requests and distribute proposals
        // round-robin across eligible moves up to the joint cap.
        for (std::size_t i = 0; i < count; ++i) {
            const auto move = menu[i].move;
            const auto price = std::tuple{move.kind, move.card, move.ability};
            auto found = payments.find(price);
            if (found == payments.end()) {
                cards::ManaCost cost{};
                Word reserved;
                if (payments.size() == 8 || !world.search_payment_request(move, cost, reserved)) continue;
                found = payments.emplace(price, world.search_mana_payments(move, seed, score_sources)).first;
            }
            if (!found->second.empty()) pending.push_back({i, &found->second});
        }
        for (bool progress = true; progress && menu.size() < proposal_cap;) {
            progress = false;
            for (auto& entry : pending) {
                if (menu.size() == proposal_cap) break;
                while (entry.next < entry.list->size()) {
                    const auto& payment = (*entry.list)[entry.next++];
                    const auto& base = menu[entry.index];
                    if (!validates_mana_plan(world, base, payment.sources)) continue;
                    Candidate candidate{base.key, payment.sources.front()};
                    if (score_sources) {
                        candidate.compound_score = base.continuation.empty()
                            ? world.search_request_score(base.move) : base.compound_score;
                        candidate.compound_score += payment.score;
                    }
                    candidate.payment_steps = payment.sources.size();
                    candidate.continuation.assign(payment.sources.begin() + 1, payment.sources.end());
                    candidate.continuation.push_back(base.move);
                    candidate.continuation.insert(candidate.continuation.end(),
                                                  base.continuation.begin(), base.continuation.end());
                    std::vector<ActionKey> sequence;
                    sequence.reserve(payment.sources.size() + 1);
                    for (const auto& source : payment.sources) sequence.push_back(view.action(world, source));
                    sequence.push_back(base.key);
                    const auto id = static_cast<Word>(plans.size() + 1);
                    candidate.key[6] = plans.try_emplace(std::move(sequence), id).first->second;
                    menu.push_back(std::move(candidate));
                    if (work) ++work->mana_plans;
                    progress = true;
                    break;
                }
            }
        }
    }
    if (score_sources) limit_request_menu(menu, world, seed, random_count, work);
}

/*!
 * @brief Score and normalize the current menu with the rules-based policy.
 */
void prepare_priors(std::vector<Candidate>& menu, const PriorityPosition& position, std::vector<float>& scores) {
    if (menu.size() <= 1) return;
    scores.clear();
    for (const auto& row : menu) {
        scores.push_back(static_cast<float>(row.continuation.empty() ? position.prior_score(row.move) : row.compound_score));
    }
    normalize_priors(scores);
    for (std::size_t i = 0; i < menu.size(); ++i) menu[i].prior = scores[i];
}

std::size_t widening_width(int visits) {
    return static_cast<std::size_t>(std::ceil(4.0 * std::sqrt(visits + 1.0)));
}

bool widening_before(const Candidate& a, const Candidate& b) {
    if ((a.move == pass_action) != (b.move == pass_action)) return a.move == pass_action;
    if (a.prior != b.prior) return a.prior > b.prior;
    return a.key < b.key;
}

/*!
 * @brief Keep independent target pairs in rows until search asks for executable actions.
 *
 * A row fixes the spell and first target. Its second targets share the score and
 * differ only in the second-target field of the canonical key. Counts and
 * prior normalization cover the entire search menu, including the unseen tail.
 */
class WideningMenu {
    struct TargetOption {
        Word slot;
        Word key;
    };
    struct Row {
        Candidate head;
        std::size_t group = 0;
    };

public:
    void collect(const PriorityPosition& position) {
        rows.clear();
        targets.clear();
        ranking.clear();
        exposed.clear();
        next_row = next_column = 0;
        position.enumerate_sampled_search([&](PriorityAction action) { rows.push_back({{{}, action}}); },
            [&](PriorityAction base, std::span<const Word> first, std::span<const Word> second) {
                auto& options = targets.emplace_back();
                options.reserve(second.size());
                for (const Word target : second) options.push_back({target, 0});
                for (const Word target : first) {
                    base.target = target;
                    rows.push_back({{{}, base}, targets.size()});
                }
            });
    }

    bool forced_pass() const {
        return rows.size() == 1 && rows.front().head.move == pass_action;
    }

    bool composes(const PriorityPosition& position) const {
        return std::ranges::any_of(rows, [&](const Row& row) {
            return position.composition_after(row.head.move) != Decision::priority;
        });
    }

    // Compound declarations still use the existing bounded flat generator.
    void assign_flat(std::vector<Candidate>& candidates) {
        rows.clear();
        targets.clear();
        for (auto& candidate : candidates) rows.push_back({std::move(candidate)});
        candidates.clear();
        count = rows.size();
    }

    void fold_symmetric_targets(const PriorityPosition& position, const InformationView& view) {
        const auto eligible = [&](const Row& row) {
            return position.can_merge_spell_targets(row.head.move, row.group != 0);
        };
        if (std::ranges::none_of(rows, eligible)) return;
        std::array<Word, cards_capacity> groups;
        if (!position.equivalent_target_groups(groups)) return;

        std::array<Word, cards_capacity> representatives;
        representatives.fill(no_target);
        const Word slots = position.fields[card_count];
        for (Word slot = 0; slot < slots; ++slot) {
            if (groups[slot] == no_target) continue;
            auto& representative = representatives[groups[slot]];
            if (representative == no_target || view.public_target(slot) < view.public_target(representative)) {
                representative = slot;
            }
        }
        const auto redundant = [&](Word target) {
            return target >= 0 && target < slots && groups[target] != no_target
                && target != representatives[groups[target]];
        };
        // Rows for the same spell and mode share one list of second targets.
        // Filter each list once, before the eventual product is expanded.
        std::size_t last_group = 0;
        for (const auto& row : rows) {
            if (!row.group || row.group == last_group || !eligible(row)) continue;
            last_group = row.group;
            std::erase_if(targets[last_group - 1], [&](const TargetOption& option) { return redundant(option.slot); });
            assert(!targets[last_group - 1].empty());
        }
        std::erase_if(rows, [&](const Row& row) { return redundant(row.head.move.target) && eligible(row); });
    }

    void identify(const PriorityPosition& position, const InformationView& view) {
        for (auto& options : targets) {
            PriorityAction move{};
            move.kind = code(ActionKind::cast);
            for (auto& option : options) {
                move.second_target = option.slot;
                option.key = view.action(position, move)[4];
            }
            std::ranges::sort(options, [](const TargetOption& a, const TargetOption& b) {
                return std::tie(a.key, a.slot) < std::tie(b.key, b.slot);
            });
            options.erase(std::ranges::unique(options, {}, &TargetOption::key).begin(), options.end());
        }
        for (auto& row : rows) {
            if (row.group) row.head.move.second_target = targets[row.group - 1].front().slot;
            row.head.key = view.action(position, row.head.move);
        }
        std::ranges::sort(rows, [](const Row& a, const Row& b) {
            return std::tie(a.head.key, a.head.move.card, a.head.move.target, a.head.move.second_target, a.head.move.cost_card)
                 < std::tie(b.head.key, b.head.move.card, b.head.move.target, b.head.move.second_target, b.head.move.cost_card);
        });
        rows.erase(std::ranges::unique(rows, {}, [](const Row& row) { return row.head.key; }).begin(), rows.end());
        count = 0;
        for (const auto& row : rows) count += size(row);
    }

    void score(const PriorityPosition& position) {
        if (count < 2) return;
        float max_score = -std::numeric_limits<float>::infinity();
        for (auto& row : rows) {
            auto& candidate = row.head;
            candidate.prior = static_cast<float>(candidate.continuation.empty()
                ? position.prior_score(candidate.move) : candidate.compound_score);
            max_score = std::max(max_score, candidate.prior);
        }
        double total = 0;
        for (auto& row : rows) {
            row.head.prior = std::exp(row.head.prior - max_score);
            total += row.head.prior * static_cast<double>(size(row));
        }
        for (auto& row : rows) {
            row.head.prior = static_cast<float>(0.95 * row.head.prior / total + 0.05 / count);
        }
    }

    std::size_t size() const { return count; }

    bool matches(const WideningMenu& other) const {
        if (count != other.count || rows.size() != other.rows.size()) return false;
        for (std::size_t i = 0; i < rows.size(); ++i) {
            const auto& a = rows[i];
            const auto& b = other.rows[i];
            if (a.head.key != b.head.key || size(a) != other.size(b) || bool(a.group) != bool(b.group)) return false;
            if (a.group && !std::ranges::equal(targets[a.group - 1], other.targets[b.group - 1],
                    std::equal_to<>{}, &TargetOption::key, &TargetOption::key)) return false;
        }
        return true;
    }

    void expand(std::vector<Candidate>& menu) const {
        menu.clear();
        for (const auto& row : rows) append(menu, row, 0, size(row));
    }

    std::span<Candidate> prefix(std::size_t width) {
        if (width >= count) {
            if (exposed.size() != count) expand(exposed);
            return exposed;
        }
        if (ranking.empty()) {
            ranking.resize(rows.size());
            for (std::size_t i = 0; i < ranking.size(); ++i) ranking[i] = i;
            std::ranges::sort(ranking, [&](std::size_t a, std::size_t b) {
                return widening_before(rows[a].head, rows[b].head);
            });
        }
        // Visits only grow for a stored root. A rebuilt descendant starts at row zero.
        assert(exposed.size() < count);
        while (exposed.size() < width) {
            const auto& row = rows[ranking[next_row]];
            const auto length = std::min(width - exposed.size(), size(row) - next_column);
            append(exposed, row, next_column, length);
            next_column += length;
            if (next_column == size(row)) {
                ++next_row;
                next_column = 0;
            }
        }
        return std::span{exposed}.first(width);
    }

    void selected(std::vector<Candidate>& menu, std::vector<ActionKey>& keys) const {
        std::ranges::sort(keys);
        keys.erase(std::ranges::unique(keys).begin(), keys.end());
        for (const auto& key : keys) {
            const auto upper = std::ranges::upper_bound(rows, key, {}, [](const Row& row) { return row.head.key; });
            assert(upper != rows.begin());
            const auto& row = *std::prev(upper);
            auto& candidate = menu.emplace_back(row.head);
            if (!row.group) continue;
            const auto& options = targets[row.group - 1];
            const auto option = std::ranges::lower_bound(options, key[4], {}, &TargetOption::key);
            assert(option != options.end() && option->key == key[4]);
            candidate.move.second_target = option->slot;
            candidate.key[4] = option->key;
        }
    }

private:
    std::size_t size(const Row& row) const { return row.group ? targets[row.group - 1].size() : 1; }

    void append(std::vector<Candidate>& menu, const Row& row, std::size_t offset, std::size_t length) const {
        if (!row.group) {
            menu.push_back(row.head);
            return;
        }
        const auto& options = targets[row.group - 1];
        for (const auto& option : std::span{options}.subspan(offset, length)) {
            auto& candidate = menu.emplace_back(row.head);
            candidate.move.second_target = option.slot;
            candidate.key[4] = option.key;
        }
    }

    std::vector<Row> rows;
    std::vector<std::vector<TargetOption>> targets;
    std::vector<std::size_t> ranking;
    std::vector<Candidate> exposed;
    std::size_t next_row = 0, next_column = 0;
    std::size_t count = 0;
};

/*!
 * @brief Samples an earlier position and replays the recorded moves to verify that the sampled
 * hidden assignments can produce the observations needed at the current decision.
 */
std::unique_ptr<PriorityPosition> replay_history(const SearchHistory& history, Word observer,
        const SampledSearchConfig& config, std::uint32_t& cursor, InformationView& view,
        std::vector<Candidate>& menu, std::vector<float>& scores, SampledSearchResult& summary,
        std::span<const Word> observed_draws, bool uniform_private_choices) {
    auto image = [&]{ P57_SCOPE(image_copy); return history.anchor; }();
    auto proposal = config;
    proposal.knowledge = history.anchor_knowledge;
    ++summary.history_attempts;
    if (![&]{ P57_SCOPE(determinize); return sample_hidden_cards(image, observer, proposal, cursor, observed_draws); }()) return {};
    auto world = [&]{ P57_SCOPE(world_init); return std::make_unique<PriorityPosition>(image); }();
    view = InformationView(proposal.knowledge, observer);
    view.inherit(history.anchor_prefix, observer);
    view.observe(*world);

    for (int i = 0; i < history.size; ++i) {
        const auto& step = history.moves[i];
        if (world->actor() != step.actor) return {};
        menu.clear();
        // The live menu also admits explicit mana actions and concessions.
        world->enumerate([&](PriorityAction action) { menu.push_back({{}, action}); });
        identify_menu(menu, *world, view);
        auto chosen = menu.end();
        if (step.actor == observer) {
            chosen = std::find_if(menu.begin(), menu.end(), [&](const Candidate& row) {
                return row.key == step.own_action;
            });
        } else if (step.public_action) {
            chosen = std::find_if(menu.begin(), menu.end(), [&](const Candidate& row) {
                return InformationView::announcement(row.move, row.key) == step.public_action;
            });
        } else {
            // Strict UCT proposes all private choices uniformly. Other backends
            // retain the prior mixture with support for every compatible choice.
            std::erase_if(menu, [](const Candidate& row) { return InformationView::announcement(row.move, row.key).has_value(); });
            if (menu.size() == 1) {
                chosen = menu.begin();
            } else if (uniform_private_choices && !menu.empty()) {
                chosen = menu.begin() + bounded_random(config.seed, cursor, static_cast<Word>(menu.size()));
            } else if (menu.size() > 1) {
                prepare_priors(menu, *world, scores);
                const auto chance = bounded_random(config.seed, cursor, 1000000);
                double draw = chance / 1000000.0;
                const double uniform = 0.2 / menu.size();
                chosen = menu.end() - 1;
                for (auto it = menu.begin(); it != chosen; ++it) {
                    draw -= uniform + 0.8 * it->prior;
                    if (draw < 0) { chosen = it; break; }
                }
            }
        }
        if (chosen == menu.end()) return {};
        view.record(*world, chosen->move, chosen->key);
        world->apply_legal(chosen->move);
        ++summary.history_advances;
        if (!can_observe_history(*world)) return {};
        view.observe(*world);
        if (view.identity(observer) != step.next[observer]) return {};
    }
    world->changes.clear();
    return world;
}

/*!
 * @brief Check the writes since a mark for the fast path between priority decisions.
 *
 * Recognizes journal entries that permit deferring the next view refresh across forced passes.
 */
bool only_priority_changed(const PriorityPosition& position, std::size_t mark) noexcept {
    return std::all_of(position.changes.begin() + mark, position.changes.end(), [](const Change& change) {
        const auto field = change.field;
        return field == priority || field == passes || field == phase || field == main_phase
            || (field >= mana && field < mana + 2 * color_count);
    });
}

struct Edge {
    double total = 0;
    int visits = 0, available = 0;
};

/*!
 * @brief Identify shared action statistics by parent node and canonical action.
 *
 * The pair separates identical action keys used at different decision nodes.
 */
struct EdgeKey {
    Index parent;
    ActionKey action;
    bool operator==(const EdgeKey&) const = default;
};

struct EdgeKeyHash {
    std::size_t operator()(const EdgeKey& key) const noexcept {
        Digest digest;
        digest.add(std::bit_cast<Word>(key.parent));
        for (const Word word : key.action) digest.add(word);
        return DigestHash{}(digest);
    }
};

using EdgeDirectory = std::unordered_map<EdgeKey, Index, EdgeKeyHash>;

std::uint64_t reuse_world_key(const PriorityPosition& world) noexcept {
    // Sample generation reseeds future randomness independently of the world's
    // cards and rules state. Compare the latter and keep the new random stream.
    return world.key ^ zobrist(random_seed, world.fields[random_seed])
        ^ zobrist(random_cursor, world.fields[random_cursor]);
}

void retain_reuse_hints(ReuseHints& hints, const std::unordered_map<Digest, Index, DigestHash>& positions,
                        std::span<const Edge> edges, const EdgeDirectory& directory, std::size_t node_count,
                        ReuseCache* cache, std::unordered_map<Index, ReuseSamples>& samples, UctReuseWork* work) {
    std::vector<std::pair<int, ActionKey>> best(node_count);
    std::unordered_map<Index, std::vector<ReuseEdge>> visited;
    for (auto& [index, set] : samples) {
        if (set.complete()) {
            std::ranges::sort(set.keys);
            visited.try_emplace(index);
        }
    }
    for (const auto& [key, index] : directory) {
        if (key.action[6]) continue; // Compound plan indices are scoped to one search.
        const auto& edge = edges[index];
        const auto candidate = std::pair{edge.visits, key.action};
        if (candidate > best[key.parent]) best[key.parent] = candidate;
        if (edge.visits && !visited.empty()) {
            if (const auto found = visited.find(key.parent); found != visited.end()) {
                found->second.push_back({key.action, edge.visits, edge.total});
            }
        }
    }
    hints.clear();
    if (cache) cache->nodes.clear();
    for (const auto& [key, index] : positions) {
        if (best[index].first) hints.emplace(key, best[index].second);
        if (cache && !visited.empty()) {
            const auto found = visited.find(index);
            if (found != visited.end() && !found->second.empty()) {
                const auto& sample = samples.at(index);
                cache->nodes.emplace(key, ReuseSnapshot{sample.keys, found->second});
            }
        }
    }
    if (work && cache) work->retained_nodes += cache->nodes.size();
}

int import_reuse_statistics(const ReuseCache& cache, ReuseSettings settings, Digest path,
                            std::span<const std::unique_ptr<PriorityPosition>> worlds, int iterations,
                            std::span<const Candidate> menu, std::vector<Edge>& edges,
                            EdgeDirectory& directory, UctReuseWork* work) {
    if (cache.settings != settings || cache.nodes.empty()) return 0;
    const auto found = cache.nodes.find(path);
    if (found == cache.nodes.end()) return 0;
    const auto& snapshot = found->second;
    std::vector<std::uint64_t> keys;
    keys.reserve(worlds.size());
    for (const auto& world : worlds) keys.push_back(reuse_world_key(*world));
    std::ranges::sort(keys);
    // Keep sample multiplicity. Matching a subset would overweight worlds
    // that happened to be reached more often in the previous search.
    if (keys != snapshot.worlds) {
        if (work) ++work->incompatible_worlds;
        return 0;
    }
    const auto total = std::accumulate(snapshot.edges.begin(), snapshot.edges.end(), std::int64_t{0},
                                       [](std::int64_t visits, const ReuseEdge& edge) { return visits + edge.visits; });
    const auto budget = std::min<std::int64_t>(total, std::clamp(iterations / 8, 1, 16));
    int imported = 0;
    for (const auto& edge : snapshot.edges) {
        if (std::ranges::find(menu, edge.action, &Candidate::key) == menu.end()) continue;
        const auto visits = static_cast<int>(edge.visits * budget / total);
        if (!visits) continue;
        directory.emplace(EdgeKey{0, edge.action}, static_cast<Index>(edges.size()));
        edges.push_back({edge.total * (static_cast<double>(visits) / edge.visits), visits, 0});
        imported += visits;
    }
    // Every admitted action at the new root is legal in every sampled world.
    for (auto& edge : edges) edge.available = imported;
    if (work && imported) {
        ++work->imported_searches;
        work->imported_visits += imported;
    }
    return imported;
}

// Certify from live facts only. Both libraries must be empty and every
// opposing hand card public. A move that consumes randomness is outside
// this proof even if the sampled outcome would win.
bool exact_terminal_win(const SearchKnowledge& knowledge, Word observer, const PositionImage& image,
                        std::span<const Candidate> options, std::size_t& winning, UctExperimentWork* experiment) {
    if (image.library_top[0] != no_target || image.library_top[1] != no_target) return false;
    for (Word slot = 0; slot < image.card_count; ++slot) {
        const auto& card = image.cards[slot];
        if (card.zone == code(Zone::hand) && card.owner != observer
                && !(knowledge.public_hand[block(slot)] & bit(slot))) return false;
    }
    if (experiment) ++experiment->terminal_probes;
    PriorityPosition scratch(image);
    const auto key = scratch.key;
    const auto cursor = scratch.fields[random_cursor];
    for (std::size_t i = 0; i < options.size(); ++i) {
        scratch.apply_legal(options[i].move);
        for (auto action : options[i].continuation) scratch.apply_legal(action);
        const bool won = scratch.fields[lost_players] == (1 << (1 - observer))
            && scratch.fields[random_cursor] == cursor;
        scratch.restore(0, key);
        if (won) {
            winning = i;
            return true;
        }
    }
    return false;
}

bool fully_public(const PositionImage& image, const SearchKnowledge& knowledge) noexcept {
    if (image.library_top[0] != no_target || image.library_top[1] != no_target) return false;
    for (Word i = 0; i < image.card_count; ++i) {
        if (image.cards[i].zone == code(Zone::hand) && !(knowledge.public_hand[block(i)] & bit(i))) return false;
    }
    return true;
}

struct SolvedMove {
    PriorityAction action;
    double value;
};

// Prove a forced outcome by rules alone. A partial reply set can prove an
// extremal move, but proving a draw or the other outcome needs every reply.
std::optional<SolvedMove> solve_public_position(PriorityPosition& world, Word observer, int depth,
                                                int& remaining, SimulatorChoiceWork* work, Word previous = no_target) {
    if (world.fields[lost_players]) return SolvedMove{pass_action, terminal_reward(world.fields[lost_players], observer)};
    if (!depth || !remaining || world.fields[closed]) return {};
    const auto kind = world.current_decision();
    if (kind != Decision::priority && kind != Decision::combat_damage && !combat_declaration(kind)) return {};
    std::vector<PriorityAction> menu;
    enumerate_uct_menu(world, true, [&](PriorityAction action) { menu.push_back(action); });
    const bool own = world.actor() == observer;
    const auto key = world.key;
    const auto mark = world.changes.size();
    const auto cursor = world.fields[random_cursor];
    const bool counted = new_simulator_choice(previous, kind);
    std::optional<SolvedMove> best;
    bool complete = true;
    for (const auto action : menu) {
        if (!remaining) return {};
        --remaining;
        if (work && counted) {
            if (menu.size() > 1) ++work->tree_choices;
            else ++work->forced_tree_choices;
        }
        world.apply_legal(action);
        const auto child = world.fields[random_cursor] == cursor
            ? solve_public_position(world, observer, depth - 1, remaining, work, previous) : std::nullopt;
        world.restore(mark, key);
        if (!child) {
            complete = false;
            continue;
        }
        if (child->value == (own ? 1 : -1)) return SolvedMove{action, child->value};
        if (!best || (own ? child->value > best->value : child->value < best->value)) {
            best = SolvedMove{action, child->value};
        }
    }
    return complete ? best : std::nullopt;
}

/*
 * Keep the selection estimate separate from the observed return and visit
 * counts. Only borrow a child's estimate for a single observed successor
 * information set, since hidden outcomes can lead to different menus.
 */
struct RobustBackup {
    double total = 0;
    int samples = 0;
    int child_visits = 16;
    static constexpr Index unobserved = std::numeric_limits<Index>::max();
    static constexpr Index ambiguous = unobserved - 1;
    Index successor = unobserved;

    bool has_successor() const { return successor < ambiguous; }

    void record(double score, Index next_node) {
        total += score;
        ++samples;
        if (next_node == unobserved || successor == next_node) return;
        successor = successor == unobserved ? next_node : ambiguous;
    }
};

/*!
 * @brief Keeps the acting seat, visits and whether multiple samples reach it. Edges live in a
 * separate array because a menu can differ between sampled positions.
 */
struct Node {
    Word actor;
    int visits = 0;
    int first_sample = -1;
    bool shared = false;

    void observe_sample(int sample) noexcept {
        if (first_sample < 0) first_sample = sample;
        else shared |= first_sample != sample;
    }
};

// Each slot identifies one exact sequence of physical actions in one sampled
// world. The information-set tree still shares canonical edges between worlds.
constexpr Index uncached_menu = std::numeric_limits<Index>::max();
struct CachedMenu {
    std::vector<Candidate> menu;
    std::vector<Index> children;
    std::uint64_t position_key;
    bool refresh_view;
};

struct CachedPass {
    Candidate candidate;
    Index child = uncached_menu;
    std::uint64_t position_key = 0;
};

// Child links are borrowed until the next simulated action. Fixed-size
// blocks keep their addresses stable when the directory grows.
class ForcedPassMenus {
public:
    static constexpr Index tag = Index{1} << (std::numeric_limits<Index>::digits - 1);

    Index append(const Candidate& candidate, std::uint64_t key) {
        const Index slot = count;
        if (slot % block_size == 0) blocks.push_back(std::make_unique<Block>());
        auto& row = (*this)[slot];
        row.candidate = candidate;
        row.position_key = key;
        ++count;
        return slot | tag;
    }

    CachedPass& operator[](Index handle) noexcept {
        const auto slot = handle & ~tag;
        return (*blocks[slot / block_size])[slot % block_size];
    }

#ifdef CARDS_P57_PROFILE
    std::size_t size() const noexcept { return count; }
    std::size_t retained_bytes() const noexcept {
        return blocks.capacity() * sizeof(std::unique_ptr<Block>) + blocks.size() * sizeof(Block);
    }
#endif

private:
    static constexpr Index block_size = 64;
    using Block = std::array<CachedPass, block_size>;
    std::vector<std::unique_ptr<Block>> blocks;
    Index count = 0;
};


struct UctSelectionOptions {
    bool lower_exploration, tuned, fpu;
    std::vector<double> squares, parent_totals;
    double puct_multiplier = 1.0;
};

/*!
 * @brief Select an edge among the actions available in the current sampled world.
 *
 * Updates action availability for the current menu and selects an edge using
 * the configured exploration rule.
 */
const Candidate& pick(Index parent, const Node& node, std::vector<Edge>& edges, EdgeDirectory& edge_directory,
               std::span<Candidate> menu, SearchSelection selection, Word observer, bool widening,
               UctSelectionOptions& options, std::span<const RobustBackup> backups,
               const PriorityPosition& world, const CombatAverages* combat) {
    if (widening) {
        // Same visit-to-width schedule as the Python preset. Keep pass in its initial prefix.
        const auto width = widening_width(node.visits);
        if (width < menu.size()) {
            std::partial_sort(menu.begin(), menu.begin() + width, menu.end(), widening_before);
            menu = menu.first(width);
        }
    }
    for (auto& candidate : menu) {
        const auto [entry, inserted] = edge_directory.try_emplace(
            EdgeKey{parent, candidate.key}, static_cast<Index>(edges.size()));
        if (inserted) edges.emplace_back();
        candidate.edge = entry->second;
        ++edges[candidate.edge].available;
    }
    if (options.tuned) options.squares.resize(edges.size());
    const double sign = node.actor == observer ? 1.0 : -1.0;
    const bool weighted = selection == SearchSelection::heuristic_puct || selection == SearchSelection::neural_puct;
    const double exploration = std::sqrt(2.0 * node.visits) / (weighted ? 1.0 : static_cast<double>(menu.size()));
    if (weighted) {
        const Candidate* unexplored = nullptr;
        for (const auto& candidate : menu) {
            if (!edges[candidate.edge].visits && (!unexplored || candidate.prior > unexplored->prior)) unexplored = &candidate;
        }
        if (unexplored) return *unexplored;
    }
    double best = -std::numeric_limits<double>::infinity();
    const Candidate* chosen = &menu.front();
    for (const auto& candidate : menu) {
        const auto& edge = edges[candidate.edge];
        if (!edge.visits && (!options.fpu || parent == 0 || !node.visits)) return candidate;
        const double frequency = selection == SearchSelection::uct ? std::log(edge.available) / std::max(1, edge.visits) : 0;
        double bonus = selection != SearchSelection::uct
            ? exploration * (weighted ? candidate.prior : 1.0) / (1 + edge.visits)
            : (options.lower_exploration ? 0.8 * std::sqrt(frequency) : std::sqrt(2.0 * frequency));
        if (selection == SearchSelection::neural_puct) bonus *= options.puct_multiplier;
        const auto* backup = static_cast<std::size_t>(candidate.edge) < backups.size() ? &backups[candidate.edge] : nullptr;
        double mean = backup && backup->has_successor() ? backup->total / backup->samples
            : edge.visits ? edge.total / edge.visits : options.parent_totals[parent] / node.visits;
        if (combat && combat_declaration(world.current_decision())) {
            mean = combat->blend(world, candidate.move, edge.visits, mean);
        }
        if (options.tuned) {
            const double variance = std::max(0.0, options.squares[candidate.edge] / edge.visits - mean * mean) * 0.25;
            bonus = 2.0 * std::sqrt(frequency * std::min(0.25, variance + std::sqrt(2.0 * frequency)));
        }
        const double score = sign * mean + bonus;
        if (score > best) {
            chosen = &candidate;
            best = score;
        }
    }
    return *chosen;
}

std::optional<std::size_t> separated_root(std::span<const Candidate> menu, const EdgeDirectory& directory,
                                          std::span<const Edge> edges) {
    if (menu.size() < 2) return {};
    int leader = -1;
    double lower = -std::numeric_limits<double>::infinity();
    double upper = lower, second_upper = lower;
    int upper_index = -1;
    for (int i = 0; i < static_cast<int>(menu.size()); ++i) {
        const auto found = directory.find({0, menu[i].key});
        if (found == directory.end() || edges[found->second].visits < 16) return {};
        const auto& edge = edges[found->second];
        const double mean = edge.total / edge.visits;
        // Bounded-return separation is a conservative search trigger, not a
        // calibrated confidence interval for adaptively sampled MCTS returns.
        const double radius = std::sqrt(2 * std::log(40.0 * menu.size()) / edge.visits);
        if (mean - radius > lower) {
            lower = mean - radius;
            leader = i;
        }
        if (mean + radius > upper) {
            second_upper = upper;
            upper = mean + radius;
            upper_index = i;
        } else {
            second_upper = std::max(second_upper, mean + radius);
        }
    }
    if (lower > (leader == upper_index ? second_upper : upper)) return static_cast<std::size_t>(leader);
    return {};
}

/*! @brief Count hand multisets and library orders after rejection and fallback. */
void describe_belief(const PositionImage& root, Word opponent, Word tracked,
                     const std::vector<std::unique_ptr<PriorityPosition>>& worlds, BeliefDiagnostics& output) {
    const auto hand = [opponent](const PositionImage& position) {
        std::vector<Word> kinds;
        for (Word slot = 0; slot < position.card_count; ++slot) {
            const auto& card = position.cards[slot];
            if (card.zone == code(Zone::hand) && card.owner == opponent) kinds.push_back(card.kind);
        }
        std::ranges::sort(kinds);
        return kinds;
    };
    const auto actual_hand = hand(root);
    BeliefDiagnostics result{};
    result.actual_hand_has_tracked_card = std::ranges::binary_search(actual_hand, tracked);
    std::vector<std::vector<Word>> hands, libraries;
    PositionImage image;
    for (const auto& world : worlds) {
        world->export_image(image);
        auto sampled_hand = hand(image);
        result.actual_hand_matches += sampled_hand == actual_hand;
        result.tracked_card_worlds += std::ranges::binary_search(sampled_hand, tracked);
        if (std::ranges::find(hands, sampled_hand) == hands.end()) hands.push_back(std::move(sampled_hand));
        std::vector<Word> library;
        for (Word slot = image.library_top[opponent]; slot != no_target; slot = image.cards[slot].next_in_library) {
            library.push_back(image.cards[slot].kind);
        }
        if (std::ranges::find(libraries, library) == libraries.end()) libraries.push_back(std::move(library));
    }
    result.distinct_hands = static_cast<Word>(hands.size());
    result.distinct_library_orders = static_cast<Word>(libraries.size());
    output = result;
}

} // namespace

/*!
 * @brief Reuse sampled runtime positions to search a shared information-set tree.
 * Try to condition sampled worlds on recorded evidence and restore each world with its undo journal after use.
 *
 * Admits sampled roots that agree with the live actor's information and canonical menu.
 * Each trajectory advances one concrete world while contributing to the shared tree.
 */
bool information_search(const PriorityPosition& position, const SampledSearchConfig& config,
                        InformationSearchResult& output, std::vector<RootActionStatistics>* rows,
                        SearchBackend backend, std::vector<PriorityAction>* plan,
                        BeliefDiagnostics* diagnostics, Word tracked_definition, PairedRootProbe* paired,
                        GreedyPlayoutTrace* trace, RolloutStatistics* rollout_work,
                        const std::chrono::steady_clock::time_point* deadline, bool combat_plans, UctExperimentWork* experiment,
                        TreeUpdateWork* tree_work, SimulatorChoiceWork* choice_work, std::int64_t choice_budget, int frontier_expansions,
                        UctReuseWork* reuse_work, const UctMastBucket* mast_prior, UctMastBucket* mast_output,
                        int random_candidates, const SelfPlayExploration* exploration, PriorityAction* policy_choice,
                        CandidateSearchOptions candidate_options, CandidateSearchWork* candidate_work,
                        NeuralSearchWork* neural_work, int forward_options, double neural_leaf_weight,
                        NativeLeafScoreObserver leaf_observer, void* leaf_context,
                        NativeLeafEmbeddingObserver embedding_observer, int diagnostic_root_id,
                        double value_scale, double puct_multiplier, bool strict_neural, int candidate_mode,
                        const RootCalibrationOptions* calibration,
                        std::vector<RootCalibrationRow>* calibration_rows,
                        std::vector<double>* improved_policy, NativeValuePathObserver path_observer, int path_stride,
                        const PooledModel* path_model, const PooledModel* label_model,
                        NativeValueDistillationObserver label_observer, NativeRootWorldWork* world_work,
                        NativeMenuWidthWork* menu_width_work, int prefilter_cap, NativePrefilterWork* prefilter_work,
                        NativeTimedDepthWork* timed_depth) {
    const auto record_width = [](auto& buckets, std::size_t width) {
        const auto i = width <= 1 ? 0 : width <= 4 ? 1 : width <= 8 ? 2 : width <= 16 ? 3
            : width <= 32 ? 4 : width <= 64 ? 5 : width <= 128 ? 6 : 7;
        ++buckets[i].menus;
        buckets[i].candidates += width;
    };
    if (menu_width_work) *menu_width_work = {};
    if (prefilter_work) *prefilter_work = {};
    if ((prefilter_cap || prefilter_work) && (!strict_neural || (candidate_mode != 4 && candidate_mode != 6)
            || (prefilter_cap && (prefilter_cap < 2 || prefilter_cap > 64)))) return false;
    const auto* diagnostic_model = path_model ? path_model : config.model;
    const bool observe_values = path_observer || label_observer;
    if (label_observer && (!label_model || !path_model || path_observer)) return false;
    if (observe_values && (path_stride < 1 || !config.model || strict_neural || deadline
            || (backend != SearchBackend::ismcts_final_neural_bounded
                && !(label_observer && backend == SearchBackend::ismcts_bounded_value)))) return false;
    if (improved_policy) {
        improved_policy->clear();
        if (!strict_neural || !rows || !plan) return false;
    }
    // 0: legacy ranked; 1: atomic; 2: sampled; 3: neural compound slate;
    // 4: same neural slate with an explicit basic-land mana abstraction.
    // 5/6 legacy, 7/8 Q20, 9/10 combined-zero: root-only over mode 0/4.
    if (!valid_root_mode(candidate_mode) || (candidate_mode && !strict_neural)) return false;
    const int root_mode = candidate_mode;
    const bool gumbel_root = gumbel_root_mode(root_mode);
    const bool cap_atomic_root = capped_atomic_root(root_mode);
    if (atomic_root_mode(root_mode)) {
        if (deadline || choice_budget || exploration || paired || improved_policy
                || candidate_options.internal_random_width
                || (!cap_atomic_root && candidate_options.root_random_width)) return false;
        candidate_mode = 1; // identical full atomic internal policy in all P38 lanes
    }
    if (gumbel_root) {
        // Fixed-iteration, evaluation-only; do not combine match presets with overrides.
        if (deadline || choice_budget || exploration || paired || (root_mode > 6 && !atomic_root_mode(root_mode) && calibration)) return false;
        candidate_mode = gumbel_base_mode(root_mode);
    }
    const bool neural_proposals = candidate_mode >= 3;
    // Strict mode deliberately supports only final neural bounded PUCT. In
    // particular, it cannot mix material leaves or call rollout evaluators.
    if (strict_neural && (backend != SearchBackend::ismcts_final_neural_bounded
            || !config.model || cards_native_model_schema(config.model) != 5
            || config.selection != SearchSelection::neural_puct || neural_leaf_weight != 1.0
            || leaf_observer || embedding_observer || rollout_options(backend).steps)) return false;
    const bool terminal_uct = terminal_rollout_uct(backend, config);
    if ((experimental_uct_backend(backend) || backend == SearchBackend::ismcts_uct_terminal_greedy)
            && !terminal_uct) return false;
    const bool frozen_mast = backend == SearchBackend::ismcts_uct_mast_frozen;
    if (frozen_mast && !mast_prior) return false;
    const bool neural_opening = strict_neural && config.model && config.model->pregame_features
        && position.fields[phase] == code(Phase::pregame);
    if (position.fields[closed] || position.fields[phase] == code(Phase::isolated)
            || (position.fields[phase] == code(Phase::pregame) && !terminal_uct && !neural_opening)) return false;
    PositionImage original;
    position.export_image(original);
    const Word observer = position.actor();
    const auto* history = config.history && config.history->matches(position) ? config.history : nullptr;
    InformationView root_view(config.knowledge, observer);
    root_view.track_setup = neural_opening;
    if (history && config.model && config.model->encode_history) root_view.public_features = history->view.public_features;
    const auto prefix = history ? history->view.prefix() : RecallPrefix{};
    root_view.inherit(prefix, observer);
    root_view.observe(position);
    const auto root_key = root_view.identity(observer);
    const bool anchor_pool = backend == SearchBackend::ismcts_uct_anchor_pool || backend == SearchBackend::ismcts_uct_anchor_reuse;
    const bool reuse_stats = backend == SearchBackend::ismcts_uct_reuse_stats || backend == SearchBackend::ismcts_uct_anchor_reuse;
    const bool reuse = (reuse_stats || anchor_pool || backend == SearchBackend::ismcts_uct_reuse)
        && history && can_observe_history(position);
    const bool terminal = backend == SearchBackend::ismcts_uct_terminal && !paired && !trace;
    const bool fresh_world = backend == SearchBackend::ismcts_uct_fresh;
    const bool clean_amaf = backend == SearchBackend::ismcts_uct_staged_amaf_legal;
    const bool amaf = backend == SearchBackend::ismcts_uct_staged_amaf || clean_amaf;
    const bool staged_combat = backend == SearchBackend::ismcts_uct_staged || amaf;
    const auto random_count = static_cast<std::size_t>(random_candidates);
    const auto combat_budget = combat_menu_budget(backend, random_count);
    const auto neutral_combat = CombatMenuBudget{64, 64, true, true};
    const auto root_combat_budget = random_combat_budget(candidate_options.root_random_width,
        candidate_mode >= 2 ? neutral_combat : combat_budget);
    const auto internal_combat_budget = random_combat_budget(candidate_options.internal_random_width,
        candidate_mode >= 2 ? neutral_combat : combat_budget);
    const bool uniform_mana = backend == SearchBackend::ismcts_uct_uniform_mana;
    const bool bounded = bounded_backend(backend);
    const bool value_only = backend == SearchBackend::ismcts_bounded_value;
    const bool mana_requests = !candidate_mode && (bounded || backend == SearchBackend::ismcts_uct_mana_requests);
    const bool ranked_requests = !candidate_mode && (mana_requests || backend == SearchBackend::ismcts_uct_ranked_requests);
    const bool compound_root = ranked_requests && plan && (!rows || bounded);
    const bool solved = backend == SearchBackend::ismcts_uct_solved;
    // Full rules enumeration (concede excluded) also restores ordinary mana
    // activations suppressed by enumerate_sampled_search. Canonical folding
    // remains unchanged. Do not rank/truncate wide noncombat menus.
    const bool full_menu = candidate_mode || backend == SearchBackend::ismcts_uct_legal || solved || clean_amaf;
    const auto total_choices = [&] {
        return choice_work ? choice_work->tree_choices + choice_work->forced_tree_choices + choice_work->rollout_choices : 0;
    };
    const auto initial_choices = total_choices();
    if (reuse) {
        history->reuse_enabled = true;
        history->reuse_stats_enabled |= reuse_stats;
    }
    const auto reuse_path = reuse ? history->reuse_paths[observer] : Digest{};
    const bool flat = flat_backend(backend);
    const bool symmetry = symmetric_target_backend(backend);
    const bool widening = backend == SearchBackend::ismcts_widening || backend == SearchBackend::ismcts_flat_widening
        || backend == SearchBackend::ismcts_widening_target_symmetry;
    const bool ranked_menu = (widening && !config.model) || symmetry;
    const bool weighted = config.selection == SearchSelection::heuristic_puct || config.model;
    PlanDirectory plans;
    std::vector<Candidate> menu, root_menu;
    WideningMenu root_widening, widening_menu;
    const auto groups_combat = [combat_plans, staged_combat, candidate_mode](const PriorityPosition& state) {
        return candidate_mode != 1 && combat_plans && !staged_combat && combat_declaration(state.current_decision());
    };
    const auto inference = config.model ? std::make_unique<PooledInference>() : nullptr;
    auto* forward_work = neural_work ? &neural_work->forward : nullptr;
    InformationSearchResult result{};
    auto& summary = result.summary;
    // Unwind only this sampled search; all its worlds and edges are local.
    // The match runner catches the typed failure before committing a move.
    const auto reject_neural = [&](int kind, LeafInferenceStatus status,
                                   const PriorityPosition& world, int viewer, int menu_size) {
        if (status == LeafInferenceStatus::ok) status = LeafInferenceStatus::forward_rejected;
        throw NativeNeuralFailure{kind, status, world.fields[turn], world.fields[phase],
            code(world.current_decision()), viewer, world.actor(), diagnostic_root_id,
            position.fields[turn], position.fields[phase], code(position.current_decision()),
            menu_size, summary.neural_priors, summary.neural_values};
    };
    // Do not change the leaf definition to share a forward. A policy evaluation
    // sees the actor *before* moving; the evaluator sees the observer *after*
    // moving/settling. Admit a memo hit only for the exact same world + input.
    struct ValueMemo {
        struct Entry {
            const PriorityPosition* world = nullptr;
            const GameDeckProfiles* decks = nullptr;
            std::uint64_t key = 0;
            Word viewer = no_target;
            std::vector<Word> fields;
            SearchKnowledge knowledge{};
            PublicHistorySummary history{};
            double value = 0.;
            bool policy = false;
        };
        explicit ValueMemo(const PooledModel& m) : model(m) {}
        ~ValueMemo() {
            for (std::size_t i=0;i<stats.size();++i)
                if (stats[i]) model.value_memo_stats[i].fetch_add(stats[i],std::memory_order_relaxed);
        }
        Entry& slot(const PriorityPosition& world, Word viewer) {
            const auto stride = std::max<std::size_t>(1,world.fields.size()*sizeof(Word));
            // 64 slots or fewer, at most 4MiB of dynamic-field payload.
            const auto count = std::max<std::size_t>(1,std::min<std::size_t>(64, (4u<<20)/stride));
            return entries[(world.key ^ (world.key>>32) ^ (std::uintptr_t(&world)>>4) ^ viewer)%count];
        }
        std::optional<double> find(const PriorityPosition& world, Word viewer, const InformationView& view) {
            ++stats[0];
            const auto& e=slot(world,viewer);
            if (e.world!=&world || e.decks!=world.deck_profiles.get() || e.key!=world.key || e.viewer!=viewer
                    || e.fields!=world.fields || std::memcmp(&e.knowledge,&view.encoder_knowledge(),sizeof(SearchKnowledge))
                    || std::memcmp(&e.history,&view.public_features,sizeof(PublicHistorySummary))) return {};
            ++stats[1];
            stats[2]+=e.policy;
            return e.value;
        }
        void put(const PriorityPosition& world, Word viewer, const InformationView& view, double v, bool policy) {
            if (!std::isfinite(v) || std::abs(v)>1. || world.fields.size()*sizeof(Word)>(4u<<20)/64) return;
            auto& e=slot(world,viewer);
            e.world=&world; e.decks=world.deck_profiles.get(); e.key=world.key; e.viewer=viewer;
            e.fields=world.fields; e.knowledge=view.encoder_knowledge(); e.history=view.public_features;
            e.value=v; e.policy=policy;
            ++stats[policy ? 4 : 3];
        }
        const PooledModel& model;
        std::array<Entry,64> entries{};
        // requests, hits, policy hits, value stores, policy stores, verified, failures
        std::array<std::uint64_t,7> stats{};
    };
    const bool scope = strict_neural && candidate_mode == 4;
    // This is a different search frontier, not an exact inference-cache shortcut.
    // Modes 1/2 retain the physical menu frontier. Modes 3/4 stop on the
    // first globally novel decision information set, independent of menu caching.
    const int expansion_leaf = config.model ? config.model->expansion_leaf_mode : 0;
    const bool information_expansion = expansion_leaf >= 3;
    const int frontier_limit = config.model ? config.model->information_frontier_steps : 0;
    if (frontier_limit && (!information_expansion || frontier_limit<1 || frontier_limit>1024)) return false;
    std::array<std::uint64_t,10> frontier_stats{};
#ifdef CARDS_P57_PROFILE
    const auto enabled = [](const char* key) {
        const char* value = std::getenv(key);
        return value && std::strcmp(value, "1") == 0;
    };
    const bool reference_view = frontier_limit && enabled("CARDS_FRONTIER_FULL_VIEW");
    const bool verify_view = frontier_limit && enabled("CARDS_FRONTIER_VERIFY_VIEW");
    const bool compact_passes = frontier_limit && !enabled("CARDS_FRONTIER_FULL_MENUS");
#else
    constexpr bool reference_view = false, verify_view = false;
    const bool compact_passes = frontier_limit != 0;
#endif
    const bool expansion_root_view = expansion_leaf == 2 || expansion_leaf == 4;
    if (expansion_leaf && (!scope || root_mode != 4 || !candidate_options.cache_menus
            || config.model->policy_depth != -1 || config.model->internal_policy_width
            || config.model->value_memo_mode == 2 || config.model->external_forward
            || config.model->sparse_forward || config.model->replay_visitor
            || config.model->incremental_measure || config.model->feature_cache_measure
            || candidate_work || neural_work || observe_values || leaf_observer || embedding_observer
            || forward_options != neural_default_forward || prefilter_cap || prefilter_work
            || paired || choice_budget)) return false;
    std::array<std::uint64_t,7> expansion_stats{};
    // searches, nodes (including roots), novel nodes, novel with policy,
    // same-actor separate, policy on known nodes, policy on forced menus, root policy
    std::array<std::uint64_t,8> information_expansion_stats{};
    if (config.model && config.model->information_cache && !information_expansion) return false;
    auto information_cache = information_expansion && config.model->information_cache
        ? std::make_unique<InformationInferenceCache>() : nullptr;
    const int internal_width = scope ? config.model->internal_policy_width : 0;
    const int policy_depth = scope ? config.model->policy_depth : -1;
    if (prefilter_cap && (internal_width || policy_depth>=0)) return false;
    // No observer must read stale borrowed state embeddings on cache hits.
    const bool memo_enabled = scope && config.model->value_memo_mode && !candidate_work && !neural_work
        && !leaf_observer && !embedding_observer && !observe_values && !config.model->external_forward
        && !config.model->sparse_forward && !config.model->replay_visitor
        && !config.model->incremental_measure && !config.model->feature_cache_measure
        && forward_options == neural_default_forward;
    auto memo = memo_enabled ? std::make_unique<ValueMemo>(*config.model) : nullptr;
    const auto predict_value = [&](PooledInference& target, const PriorityPosition& world,
                                    Word viewer, const InformationView& view) {
        const auto hit = memo ? memo->find(world,viewer,view) : std::optional<double>{};
        if (hit && !config.model->value_memo_verify) {
            target.value=*hit;
            return true;
        }
        const bool ok=target.predict(*config.model,world,viewer,view.encoder_knowledge(),{},
                                    &view.public_features,candidate_work,forward_work,forward_options);
        if (hit) {
            ++memo->stats[5];
            if (!ok || std::memcmp(&target.value,&*hit,sizeof(double))) {
                ++memo->stats[6];
                reject_neural(2,LeafInferenceStatus::forward_rejected,world,viewer,0);
            }
        } else if (ok && memo) memo->put(world,viewer,view,target.value,false);
        return ok;
    };
    ProposalScores root_proposal_scores, internal_proposal_scores;
    std::set<ActionKey> root_full_proposal_keys;
    struct AtomicProposal { ActionKey key; PriorityAction move; std::size_t ordinal; };
    std::vector<AtomicProposal> atomic;
    std::vector<PriorityAction> proposal_actions;
    std::vector<Word> canonical_proposals;
    const auto predict_proposals = [&](const PriorityPosition& world, const InformationView& view,
                                       const std::vector<Candidate>& candidates,
                                       ProposalScores& logits, bool root = false, int step = 0) {
        const int cap = root ? prefilter_cap : (prefilter_cap ? prefilter_cap : internal_width);
        logits.rows.clear();
        atomic.clear();
        const auto add = [&](PriorityAction move) {
            atomic.push_back({view.action(world, move), move, atomic.size()});
        };
        const bool declaration = groups_combat(world);
        if (declaration) { P57_SCOPE(legal); world.enumerate_declaration(add); }
        else for (const auto& candidate : candidates) add(candidate.move);
        // Keep the first enumerated concrete action for each canonical key,
        // as map::try_emplace did. Feed inference the same sorted key order.
        std::ranges::sort(atomic, [](const auto& lhs, const auto& rhs) {
            return std::tie(lhs.key, lhs.ordinal) < std::tie(rhs.key, rhs.ordinal);
        });
        atomic.erase(std::ranges::unique(atomic, {}, &AtomicProposal::key).begin(), atomic.end());
        const auto before = atomic.size();
        if (root && cap) {
            for (const auto& row : atomic) root_full_proposal_keys.insert(row.key);
        }
        std::size_t required = 0;
        if (cap && before > static_cast<std::size_t>(cap)) {
            SearchStageTimer timing(candidate_work, &CandidateSearchWork::filtering);
            // Rank by seeded random priority on observable coordinates. Equal
            // information sets/seed give the same order, independent of hidden
            // cards and the requested cap. No material or card strength score.
            const auto context = view.identity(world.actor());
            std::vector<std::pair<std::uint64_t, ActionKey>> order;
            order.reserve(before);
            for (const auto& row : atomic) {
                const auto& key = row.key;
                Digest random = context;
                random.add(std::bit_cast<Word>(config.seed ^ 0x7d36fbd1U));
                for (Word w : key) random.add(w);
                const auto bits = random.first ^ std::rotl(random.second, 31);
                order.emplace_back(random_word(bits >> 32, std::bit_cast<Word>(static_cast<std::uint32_t>(bits))), key);
            }
            std::ranges::sort(order);
            std::set<ActionKey> keep;
            std::set<Word> represented;
            for (const auto& [priority, key] : order) {
                const auto move = std::ranges::lower_bound(atomic, key, {}, &AtomicProposal::key)->move;
                if (declaration && move.kind == code(ActionKind::skip_combat_card)) {
                    keep.insert(key);
                    represented.insert(key[1]);
                } else if (!declaration && move.kind == code(ActionKind::pass)) keep.insert(key);
            }
            if (declaration) {
                // A forced blocker may have no legal skip. Keep one uniform
                // option for that card. Never construct an incomplete macro.
                for (const auto& [priority, key] : order) {
                    if (represented.insert(key[1]).second) keep.insert(key);
                }
            }
            required = keep.size();
            // Do not turn a nontrivial declaration into a forced all-skip
            // plan just because mandatory per-card choices exhaust the cap.
            // Retain at least one randomly ordered additional component.
            if (declaration && required < before) ++required;
            const auto limit = std::max(required, static_cast<std::size_t>(cap));
            for (const auto& [priority, key] : order) {
                if (keep.size() >= limit) break;
                keep.insert(key);
            }
            if (candidate_work) candidate_work->discarded_candidates += before - keep.size();
            std::erase_if(atomic, [&](const auto& row) { return !keep.contains(row.key); });
        }
        if (prefilter_work) {
            auto& w = *prefilter_work;
            if (root) { w.root_before = before; w.root_after = atomic.size(); w.root_required = required; }
            ++w.menus;
            w.before += before;
            w.after += atomic.size();
            w.required += required;
            w.binding_menus += atomic.size() < before;
            const bool overflow = cap && atomic.size() > static_cast<std::size_t>(cap);
            w.overflow_menus += overflow;
            if (declaration) {
                ++w.combat_menus;
                w.combat_before += before;
                w.combat_after += atomic.size();
                w.combat_overflow_menus += overflow;
            }
        }
        if (atomic.size() <= 1 || (!root && policy_depth >= 0 && step > policy_depth)) {
            for (const auto& row : atomic) logits.rows.emplace_back(row.key, 0.0);
            return;
        }
        auto& actions = proposal_actions;
        actions.clear();
        actions.reserve(atomic.size());
        for (const auto& row : atomic) actions.push_back(row.move);
        if (prefilter_work) {
            ++prefilter_work->policy_calls;
            prefilter_work->policy_rows += actions.size();
        }
        SearchStageTimer timing(candidate_work, &CandidateSearchWork::policy); P57_SCOPE(policy);
        bool predicted;
        if (information_cache) {
            auto& canonical = canonical_proposals;
            canonical.clear();
            canonical.reserve(atomic.size()*ActionKey{}.size());
            for (const auto& row : atomic) canonical.insert(canonical.end(),row.key.begin(),row.key.end());
            const auto key=view.identity(world.actor());
            predicted=inference->predict_information(*config.model,world,world.actor(),view.encoder_knowledge(),
                actions,&view.public_features,*information_cache,{key.first,key.second},canonical);
        } else {
            predicted=inference->predict(*config.model, world, world.actor(), view.encoder_knowledge(), actions,
                                &view.public_features, candidate_work, forward_work, forward_options);
        }
        if (!predicted) {
            reject_neural(1, inference->failure_stage(), world, world.actor(), static_cast<int>(actions.size()));
        }
        if (inference->logits.size() != actions.size()) {
            reject_neural(1, LeafInferenceStatus::forward_rejected, world, world.actor(), static_cast<int>(actions.size()));
        }
        std::size_t index = 0;
        for (const auto& row : atomic) {
            const auto logit = inference->logits[index++];
            if (!std::isfinite(logit)) {
                reject_neural(1, LeafInferenceStatus::nonfinite_value, world, world.actor(), static_cast<int>(actions.size()));
            }
            logits.rows.emplace_back(row.key, logit);
        }
        ++summary.neural_priors;
        if (memo && config.model->value_memo_mode==2 && world.actor()==observer)
            memo->put(world,observer,view,inference->value,true);
    };
    std::vector<ActionKey> payment_bases, sorted_payment_bases;
    const auto build_neural_menu = [&](std::vector<Candidate>& candidates, PriorityPosition& world,
                                       const InformationView& view, const ProposalScores& logits,
                                       CombatMenuBudget combat, bool add_payments, bool internal = false) {
        const bool reduced = prefilter_cap || (internal && internal_width);
        if (reduced) {
            std::erase_if(candidates, [&](const auto& row) { return !logits.contains(row.key); });
        }
        if (candidates.empty()) return;
        const bool declaration = groups_combat(world);
        if (declaration) {
            collect_combat_plans(candidates, world, view, plans, false, config.seed, combat, candidate_work, &logits,
                                 reduced);
            // Single-card declarations keep the original atomic menu.
            for (auto& row : candidates) {
                row.compound_score = logits.at(view.action(world, row.move));
                for (const auto move : row.continuation) row.compound_score += logits.at(view.action(world, move));
            }
        } else {
            // This is an experimental abstraction, NOT a proof of action equivalence.
            // Keep mana creatures, nonbasic lands and all reactive mana actions.
            // Only suppress standalone basic-land taps in an empty-stack window
            // when a rule-valid priced strategic action can use the normal payer.
            if (candidate_mode == 4 && world.current_decision() == Decision::priority && !world.fields[stack_size]
                    && std::ranges::any_of(candidates, [&](const auto& row) {
                        cards::ManaCost cost{};
                        Word reserved;
                        return world.search_payment_request(row.move, cost, reserved);
                    })) {
                std::erase_if(candidates, [&](const auto& row) {
                    if (row.move.kind != code(ActionKind::tap_mana)) return false;
                    const auto kind = static_cast<CardKind>(world.catalog_id(row.move.card));
                    return kind == CardKind::plains || kind == CardKind::island || kind == CardKind::swamp
                        || kind == CardKind::mountain || kind == CardKind::forest;
                });
            }
            if (candidates.empty()) return;
            for (auto& row : candidates) row.compound_score = logits.at(row.key);
            // Canonical tie break. Cap before constructing payment proposals so
            // no strategic heuristic or unbounded Cartesian product is needed.
            std::ranges::sort(candidates, [](const auto& a, const auto& b) {
                if (a.compound_score != b.compound_score) return a.compound_score > b.compound_score;
                return a.key < b.key;
            });
            if (candidates.size() > request_width) {
                if (candidate_work) candidate_work->discarded_candidates += candidates.size() - request_width;
                candidates.resize(request_width);
            }
            if (add_payments && world.current_decision() == Decision::priority) {
                add_mana_plans(candidates, world, view, plans, config.seed, random_count, false, candidate_work, request_width);
            }
            // Canonical payment keys can coincide after equivalent-source folding.
            std::ranges::sort(candidates, {}, &Candidate::key);
            candidates.erase(std::unique(candidates.begin(), candidates.end(), [](const auto& a, const auto& b) {
                return a.key == b.key;
            }), candidates.end());
            // Retain the canonical auto-payment and share the base action's
            // probability mass equally among retained payment alternatives.
            // No learned conditional payment policy is claimed by this mode.
            payment_bases.clear();
            for (const auto& row : candidates) payment_bases.push_back(view.action(world, row.policy_action()));
            sorted_payment_bases = payment_bases;
            std::ranges::sort(sorted_payment_bases);
            for (std::size_t i = 0; i < candidates.size(); ++i) {
                const auto& base = payment_bases[i];
                const auto copies = std::ranges::equal_range(sorted_payment_bases, base).size();
                candidates[i].compound_score = logits.at(base) - std::log(double(copies));
            }
        }
        if (!std::ranges::all_of(candidates, [](const auto& row) { return std::isfinite(row.compound_score); })) {
            reject_neural(1, LeafInferenceStatus::nonfinite_value, world, world.actor(), static_cast<int>(candidates.size()));
        }
        const double maximum = std::ranges::max_element(candidates, {}, &Candidate::compound_score)->compound_score;
        double total = 0.;
        for (auto& row : candidates) {
            row.compound_score = std::exp(row.compound_score - maximum);
            total += row.compound_score;
        }
        for (auto& row : candidates) row.prior = static_cast<float>(row.compound_score / total);
        std::ranges::sort(candidates, {}, &Candidate::key);
    };
    const auto prepare_ranked_menu = [&](WideningMenu& choices, const PriorityPosition& state,
                                         const InformationView& view, PriorityPosition* writable) {
        if (symmetry) choices.fold_symmetric_targets(state, view);
        choices.identify(state, view);
        if (groups_combat(state)) {
            choices.expand(menu);
            collect_combat_plans(menu, state, view, plans, weighted || widening, config.seed, combat_budget);
            choices.assign_flat(menu);
        } else if (flat && choices.composes(state)) {
            choices.expand(menu);
            if (writable) {
                flatten_menu(menu, *writable, view, plans, true);
            } else {
                auto scratch = state;
                flatten_menu(menu, scratch, view, plans, true);
            }
            choices.assign_flat(menu);
        }
        if (widening || weighted) choices.score(state);
    };
    if (ranked_menu) {
        root_widening.collect(position);
        prepare_ranked_menu(root_widening, position, root_view, nullptr);
    } else {
        collect_request_menu(root_menu, position, root_view, full_menu, ranked_requests, config.seed, candidate_work);
        if (menu_width_work) menu_width_work->root_atomic_width = root_menu.size();
        if (neural_proposals) {
            // Infer only on the observer's real information set. Reuse these
            // logits for all admitted worlds, never re-rank from hidden cards.
            predict_proposals(position, root_view, root_menu, root_proposal_scores, true);
            auto scratch = position;
            build_neural_menu(root_menu, scratch, root_view, root_proposal_scores, root_combat_budget, plan != nullptr);
        } else if (groups_combat(position)) {
            collect_combat_plans(root_menu, position, root_view, plans, !candidate_mode && (weighted || widening), config.seed,
                                 root_combat_budget, candidate_work);
        } else if (candidate_mode == 2) {
            // Add rule-valid payment prefixes without material penalties. Keep
            // every canonical atomic action, even when the proposal cap is hit.
            if (plan && position.current_decision() == Decision::priority) {
                auto scratch = position;
                add_mana_plans(root_menu, scratch, root_view, plans, config.seed, random_count, false, candidate_work);
            }
        } else if (uniform_mana) {
            const bool may_pay = plan && std::ranges::any_of(root_menu, [&](const auto& candidate) {
                cards::ManaCost cost{};
                Word reserved;
                return position.search_payment_request(candidate.move, cost, reserved);
            });
            if (may_pay) {
                auto scratch = position;
                add_mana_plans(root_menu, scratch, root_view, plans, config.seed, random_count, false);
            }
            limit_uniform_request_menu(root_menu, config.seed);
        } else if (ranked_requests) {
            const bool may_pay = (mana_requests || root_menu.size() + 4 <= request_width)
                && std::ranges::any_of(root_menu, [&](const auto& candidate) {
                    cards::ManaCost cost{};
                    Word reserved;
                    return mana_requests ? position.search_payment_request(candidate.move, cost, reserved)
                        : position.may_try_search_payment(candidate.move);
                });
            if (compound_root && (may_pay || composes_search_request(root_menu, position))) {
                auto scratch = position;
                prepare_search_request(root_menu, scratch, root_view, plans, config.seed, true, random_count, candidate_work);
                if (mana_requests) add_mana_plans(root_menu, scratch, root_view, plans, config.seed, random_count, true, candidate_work);
                else if (may_pay) add_search_payments(root_menu, scratch, root_view, plans);
            } else limit_request_menu(root_menu, position, config.seed, random_count, candidate_work);
        } else if (flat && std::ranges::any_of(root_menu, [&](const Candidate& candidate) {
            return position.composition_after(candidate.move) != Decision::priority;
        })) {
            auto scratch = position;
            flatten_menu(root_menu, scratch, root_view, plans, weighted || widening);
        }
    }
    if (terminal && root_menu.size() <= 16) {
        std::size_t winning = 0;
        if (exact_terminal_win(config.knowledge, observer, original, root_menu, winning, experiment)) {
            const auto& move = root_menu[winning];
            output = {};
            output.summary.search.choice = move.move;
            output.summary.mean_value = 1.0;
            output.summary.root_actions = static_cast<Word>(root_menu.size());
            if (plan) {
                plan->assign(1, move.move);
                plan->insert(plan->end(), move.continuation.begin(), move.continuation.end());
            }
            if (rows) {
                for (const auto& row : root_menu) rows->push_back({row.move, 0, 0.0});
            }
            if (rollout_work) *rollout_work = {};
            if (experiment) ++experiment->terminal_proofs;
            return true;
        }
    }
    int proof_advances = 0;
    if (solved && !trace && !paired && position.current_decision() == Decision::priority
            && position.fields[phase] != code(Phase::pregame) && fully_public(original, config.knowledge)) {
        const auto limit = static_cast<int>(choice_budget ? std::min<std::int64_t>(96, choice_budget / 4) : 96);
        auto remaining = limit;
        PriorityPosition scratch(original);
        if (experiment && limit) ++experiment->terminal_probes;
        const auto proof = solve_public_position(scratch, observer, std::min(5, config.depth), remaining, choice_work);
        proof_advances = limit - remaining;
        if (proof) {
            output = {};
            output.summary.search.choice = proof->action;
            output.summary.search.advances = proof_advances;
            output.summary.mean_value = proof->value;
            output.summary.root_actions = static_cast<Word>(root_menu.size());
            if (plan) plan->assign(1, proof->action);
            if (rows) {
                for (const auto& row : root_menu) rows->push_back({row.move, 0, 0.0});
            }
            if (rollout_work) *rollout_work = {};
            if (experiment) ++experiment->terminal_proofs;
            return true;
        }
    }
    std::array<ActionKey, 2> paired_keys{};
    if (paired) {
        for (std::size_t arm = 0; arm < paired_keys.size(); ++arm) {
            paired_keys[arm] = root_view.action(position, paired->actions[arm]);
            if (std::ranges::find(root_menu, paired_keys[arm], &Candidate::key) == root_menu.end()) return false;
        }
        if (paired_keys[0] == paired_keys[1]) return false;
    }
    const bool use_delay_prior = backend == SearchBackend::ismcts_delay_prior
        && config.selection == SearchSelection::heuristic_puct;
    const auto deferred = (backend == SearchBackend::ismcts_delay_tiebreak || use_delay_prior)
        ? deferred_casts(position, original, config.knowledge, root_menu) : std::vector<bool>{};
    const bool delay_prior = use_delay_prior && std::ranges::any_of(deferred, std::identity{});

    std::vector<std::unique_ptr<PriorityPosition>> worlds;
    std::vector<InformationView> initial_views;
    std::vector<std::vector<Candidate>> initial_menus;
    std::vector<WideningMenu> initial_widening;
    worlds.reserve(config.worlds);
    initial_views.reserve(config.worlds);
    if (ranked_menu) initial_widening.reserve(config.worlds);
    else initial_menus.reserve(config.worlds);
    std::vector<float> scores;
    std::vector<PriorityAction> inference_menu;
    const auto priors = [&](std::vector<Candidate>& candidates, const PriorityPosition& world, const InformationView& view) {
        if (value_only || neural_proposals) return; // Mode 3/4 priors were assigned during proposal construction.
        if ((!weighted && !widening) || candidates.size() <= 1) return;
        SearchStageTimer timing(candidate_work, &CandidateSearchWork::policy); P57_SCOPE(policy);
        if (config.model) {
            inference_menu.clear();
            const bool grouped = groups_combat(world) && !candidates.front().continuation.empty();
            std::vector<std::size_t> components;
            if (grouped) {
                // Score distinct atomic moves once on the same board. Summed logits
                // give a prior to each complete declaration with the existing models.
                std::map<ActionKey, std::size_t> indices;
                const auto add = [&](PriorityAction move) {
                    const auto [it, inserted] = indices.try_emplace(view.action(world, move), inference_menu.size());
                    if (inserted) inference_menu.push_back(move);
                    components.push_back(it->second);
                };
                for (const auto& row : candidates) {
                    add(row.move);
                    for (const auto move : row.continuation) add(move);
                }
            } else {
                for (const auto& row : candidates) inference_menu.push_back(bounded ? row.policy_action() : row.move);
            }
            std::array<std::uint64_t, 3> subtree_before{};
            const bool audit = neural_work && (forward_options & neural_detailed_profile);
            if (audit) subtree_before = {forward_work->argument_subtrees, forward_work->unique_argument_subtrees,
                                         forward_work->duplicate_subtrees_in_chunk};
            const bool predicted = inference->predict(*config.model, world, world.actor(), view.encoder_knowledge(),
                                                       inference_menu, &view.public_features, candidate_work,
                                                       forward_work, forward_options);
            if (audit) {
                const auto add_subtrees = [&](auto& slice) {
                    slice.nodes += forward_work->argument_subtrees - subtree_before[0];
                    slice.unique += forward_work->unique_argument_subtrees - subtree_before[1];
                    slice.within_chunk_duplicates += forward_work->duplicate_subtrees_in_chunk - subtree_before[2];
                };
                const auto turn_number = world.fields[turn];
                add_subtrees(neural_work->subtrees_by_request[code(world.current_decision())]);
                add_subtrees(neural_work->subtrees_by_turn[turn_number <= 8 ? 0 : turn_number < 30 ? 1 : 2]);
            }
            if (strict_neural && predicted && inference->logits.size() != inference_menu.size()) {
                reject_neural(1, LeafInferenceStatus::forward_rejected, world, world.actor(),
                              static_cast<int>(inference_menu.size()));
            }
            if (strict_neural && predicted && !std::ranges::all_of(inference->logits,
                    [](double value) { return std::isfinite(value); })) {
                reject_neural(1, LeafInferenceStatus::nonfinite_value, world, world.actor(),
                              static_cast<int>(inference_menu.size()));
            }
            if (predicted) {
                if (grouped) {
                    std::vector<double> logits;
                    logits.reserve(candidates.size());
                    auto component = components.begin();
                    for (const auto& row : candidates) {
                        double sum = inference->logits[*component++];
                        for (std::size_t i = 0; i < row.continuation.size(); ++i) {
                            sum += inference->logits[*component++];
                        }
                        logits.push_back(sum);
                    }
                    inference->logits.swap(logits);
                } else if (bounded && std::ranges::any_of(candidates, [](const auto& row) {
                        return !row.continuation.empty();
                    })) {
                    // A cast retains its share of prior mass when it has several payment plans.
                    std::map<ActionKey, std::size_t> duplicates;
                    for (const auto move : inference_menu) ++duplicates[view.action(world, move)];
                    for (std::size_t i = 0; i < inference_menu.size(); ++i) {
                        inference->logits[i] -= std::log(double(duplicates.at(view.action(world, inference_menu[i]))));
                    }
                }
                if (strict_neural && !std::ranges::all_of(inference->logits,
                        [](double value) { return std::isfinite(value); })) {
                    reject_neural(1, LeafInferenceStatus::nonfinite_value, world, world.actor(),
                                  static_cast<int>(inference_menu.size()));
                }
                const double maximum = *std::max_element(inference->logits.begin(), inference->logits.end());
                double total = 0.;
                for (double& logit : inference->logits) {
                    logit = std::exp(logit - maximum);
                    total += logit;
                }
                if (total > 0 && std::isfinite(total)) {
                    for (std::size_t i = 0; i < candidates.size(); ++i) {
                        candidates[i].prior = static_cast<float>(inference->logits[i] / total);
                    }
                    ++summary.neural_priors;
                    return;
                }
            }
            if (strict_neural) {
                reject_neural(1, predicted ? LeafInferenceStatus::nonfinite_value : inference->failure_stage(),
                              world, world.actor(), static_cast<int>(inference_menu.size()));
            }
        }
        if (config.model) ++summary.heuristic_priors;
        prepare_priors(candidates, world, scores);
    };
    const auto rollout = rollout_options(backend);
    const bool final_only = final_leaf_backend(backend);
    if (frontier_limit && !final_only) return false;
    const int traversal_limit = frontier_limit ? frontier_limit : config.depth + config.settlement_steps;
    if (final_only && static_cast<std::int64_t>(config.iterations) * (traversal_limit
            + rollout.steps * rollout.samples) > std::numeric_limits<std::int32_t>::max()) return false;
    RolloutStatistics local_work{};
    std::int64_t advances = proof_advances;
    RolloutEvaluator continuation(rollout, config.seed ^ 0xa6c72551U, frozen_mast ? mast_prior : nullptr, mast_output);
    std::optional<CombatAverages> combat_statistics;
    if (amaf) combat_statistics.emplace();
    auto* combat_work = combat_statistics ? &*combat_statistics : nullptr;
    const auto simulate = [&](PriorityPosition& world, Word previous_choice) {
        const auto steps = local_work.steps;
        const auto result = continuation.run(world, observer, local_work, trace, choice_work, previous_choice, combat_work);
        advances += local_work.steps - steps;
        return result;
    };
    const bool neural_value = neural_leaf_weight > 0 && config.model && backend != SearchBackend::ismcts_neural_prior
        && backend != SearchBackend::ismcts_bounded_prior
        && backend != SearchBackend::ismcts_greedy_playout
        && (!final_only || backend == SearchBackend::ismcts_final_neural_value || bounded);
    // Extra predictions use private scratch, never the active search inference or
    // its counters. A different diagnostic model also re-encodes final leaves;
    // only the behavior model's prediction is backed up.
    const auto path_inference = observe_values ? std::make_unique<PooledInference>() : nullptr;
    const auto label_inference = label_observer ? std::make_unique<PooledInference>() : nullptr;
    std::vector<double> path_inputs;
    const auto emit_path = [&](ValuePathStage stage, const PriorityPosition& world, const PooledInference& pred,
                               LeafInferenceStatus status, int iteration, int sample, int depth, int edge,
                               int action_kind, int atomic_advances, const InformationView* label_view = nullptr) {
        if (status == LeafInferenceStatus::ok && !std::isfinite(pred.value))
            status = LeafInferenceStatus::nonfinite_value;
        auto embedding = status == LeafInferenceStatus::ok ? pred.state_embedding() : std::span<const double>{};
        auto global_width = status == LeafInferenceStatus::ok ? pred.copy_state_inputs(path_inputs) : 0;
        if (status == LeafInferenceStatus::ok && (embedding.empty() || !global_width)) {
            status = LeafInferenceStatus::forward_rejected;
            embedding = {};
        }
        const bool ok = status == LeafInferenceStatus::ok;
        const NativeValuePathSample row{{world.fields[turn], world.fields[phase], code(world.current_decision()),
            observer, world.actor(), diagnostic_root_id, position.fields[turn], position.fields[phase],
            code(position.current_decision()), iteration, sample, depth, edge, status,
            world.material_value(observer), ok ? pred.value : 0., embedding.data(), embedding.size()},
            stage, action_kind, atomic_advances, ok ? path_inputs.data() : nullptr,
            ok ? path_inputs.size() : 0, ok ? global_width : 0};
        if (path_observer) path_observer(leaf_context, &row);
        if (label_observer) {
            auto teacher_status = LeafInferenceStatus::terminal_state;
            double teacher_value = 0.;
            if (!world.fields[lost_players]) {
                // Both encoders consume the exact same observer-relative view.
                // No value used for the diagnostic enters selection or backup.
                const bool predicted = label_view && label_inference->predict(*label_model, world,
                    observer, label_view->encoder_knowledge(), {}, &label_view->public_features,
                    nullptr, nullptr, forward_options);
                teacher_status = !label_view ? LeafInferenceStatus::unsupported_request
                    : predicted ? LeafInferenceStatus::ok : label_inference->failure_stage();
                if (predicted && !std::isfinite(label_inference->value))
                    teacher_status = LeafInferenceStatus::nonfinite_value;
                if (teacher_status == LeafInferenceStatus::ok) teacher_value = label_inference->value;
            }
            const NativeValueDistillationSample paired{row, teacher_status, teacher_value};
            label_observer(leaf_context, &paired);
        }
    };
    const auto extra_path = [&](ValuePathStage stage, const PriorityPosition& world, const InformationView& view,
                                int iteration = -1, int sample = -1, int depth = 0, int edge = -1,
                                int action_kind = -1, int atomic_advances = 0) {
        if (!observe_values || (label_observer && stage != ValuePathStage::live_search
                && stage != ValuePathStage::final_leaf)) return;
        auto status = LeafInferenceStatus::terminal_state;
        if (!world.fields[lost_players]) {
            const bool ok = stage == ValuePathStage::live_export
                ? path_inference->predict_export_board(*diagnostic_model, world, config.knowledge,
                    history ? &history->view.public_features : nullptr)
                : path_inference->predict(*diagnostic_model, world, observer, view.encoder_knowledge(), {},
                    &view.public_features, nullptr, nullptr, forward_options);
            status = ok ? LeafInferenceStatus::ok : path_inference->failure_stage();
        }
        emit_path(stage, world, *path_inference, status, iteration, sample, depth, edge, action_kind, atomic_advances, &view);
    };
    const auto evaluate = [&](PriorityPosition& world, const InformationView& view, Word previous_choice,
                              int diagnostic_iteration = -1, int diagnostic_world = -1,
                              int diagnostic_depth = 0, int diagnostic_edge = -1,
                              bool observe_path = false, int path_action = -1, int path_advances = 0) {
        if (world.fields[lost_players]) {
            if (observe_path) emit_path(ValuePathStage::final_leaf, world, *path_inference,
                LeafInferenceStatus::terminal_state, diagnostic_iteration, diagnostic_world,
                diagnostic_depth, diagnostic_edge, path_action, path_advances, &view);
            return terminal_reward(world.fields[lost_players], observer);
        }
        double score;
        if (neural_value) {
            SearchStageTimer timing(candidate_work, &CandidateSearchWork::value);
            const bool supported = config.model->schema >= 2 || world.current_decision() == Decision::priority;
            const bool predicted = supported && predict_value(*inference, world, observer, view);
            const bool finite = predicted && std::isfinite(inference->value);
            if (embedding_observer && diagnostic_iteration >= 0) {
                const auto status = !supported ? LeafInferenceStatus::unsupported_request
                    : !predicted ? inference->failure_stage()
                    : !finite ? LeafInferenceStatus::nonfinite_value : LeafInferenceStatus::ok;
                const auto embedding = finite ? inference->state_embedding() : std::span<const double>{};
                const NativeLeafEmbeddingSample sample{world.fields[turn], world.fields[phase],
                    code(world.current_decision()), observer, world.actor(), diagnostic_root_id,
                    position.fields[turn], position.fields[phase], code(position.current_decision()),
                    diagnostic_iteration, diagnostic_world, diagnostic_depth, diagnostic_edge, status,
                    world.material_value(observer), finite ? inference->value : 0., embedding.data(), embedding.size()};
                embedding_observer(leaf_context, &sample);
            }
            if (observe_path && diagnostic_model != config.model)
                extra_path(ValuePathStage::final_leaf, world, view, diagnostic_iteration, diagnostic_world,
                           diagnostic_depth, diagnostic_edge, path_action, path_advances);
            else if (observe_path) emit_path(ValuePathStage::final_leaf, world, *inference,
                !supported ? LeafInferenceStatus::unsupported_request : !predicted ? inference->failure_stage()
                    : !finite ? LeafInferenceStatus::nonfinite_value : LeafInferenceStatus::ok,
                diagnostic_iteration, diagnostic_world, diagnostic_depth, diagnostic_edge, path_action, path_advances, &view);
            if (finite) {
                ++summary.neural_values;
                score = inference->value;
                if (leaf_observer || neural_leaf_weight != 1.0) {
                    const auto material = world.material_value(observer);
                    if (leaf_observer) {
                        const NativeLeafScoreSample sample{world.fields[turn], world.fields[phase],
                            code(world.current_decision()), observer, material, score};
                        leaf_observer(leaf_context, &sample);
                    }
                    if (neural_leaf_weight != 1.0) score = std::lerp(material, score, neural_leaf_weight);
                }
                // Diagnostic scaling never changes terminal rewards or inference failures.
                score *= value_scale;
            } else {
                if (strict_neural) {
                    reject_neural(2, !supported ? LeafInferenceStatus::unsupported_request
                        : !predicted ? inference->failure_stage() : LeafInferenceStatus::nonfinite_value,
                        world, observer, 0);
                }
                ++summary.heuristic_values;
                score = world.material_value(observer);
            }
            if (!rollout.steps) return score;
            return 0.5 * (score + simulate(world, previous_choice));
        }
        if (strict_neural) reject_neural(2, LeafInferenceStatus::forward_rejected, world, observer, 0);
        return rollout.steps ? simulate(world, previous_choice) : world.material_value(observer);
    };
    // Use the root identity and canonical menu as separate checks on sample admission.
    const auto admit_world = [&](std::unique_ptr<PriorityPosition> world, const InformationView* replayed) {
        world->deck_profiles = position.deck_profiles;
        auto knowledge = config.knowledge;
        if (replayed) {
            // Public hand slot IDs can differ from the live position after replay.
            std::copy_n(replayed->encoder_knowledge().public_hand, cards_capacity / 32, knowledge.public_hand);
        }
        InformationView view(knowledge, observer);
        view.track_setup = neural_opening;
        view.track_public_features = config.model && config.model->encode_history;
        if (view.track_public_features && history) view.public_features = history->view.public_features;
        view.inherit(prefix, observer);
        view.observe(*world);
        if (view.identity(observer) != root_key) return false;
        if (ranked_menu) {
            widening_menu.collect(*world);
            prepare_ranked_menu(widening_menu, *world, view, world.get());
            if (!widening_menu.matches(root_widening)) return false;
            initial_widening.push_back(std::move(widening_menu));
        } else {
            collect_request_menu(menu, *world, view, full_menu, ranked_requests, config.seed, candidate_work);
            if (neural_proposals) {
                // Reject a sample whose legal canonical menu disagrees with
                // the observed root. Never fill an absent logit from a sampled hand.
                std::set<ActionKey> keys;
                if (groups_combat(*world)) {
                    world->enumerate_declaration([&](PriorityAction move) { keys.insert(view.action(*world, move)); });
                } else for (const auto& row : menu) keys.insert(row.key);
                if (prefilter_cap) {
                    // Verify the *entire* observed legal menu, not merely the
                    // retained subset; reuse the live root logits verbatim.
                    if (keys != root_full_proposal_keys) return false;
                } else if (keys.size() != root_proposal_scores.size() || !std::ranges::all_of(keys,
                        [&](const auto& key) { return root_proposal_scores.contains(key); })) return false;
                build_neural_menu(menu, *world, view, root_proposal_scores, root_combat_budget, plan != nullptr);
            } else if (groups_combat(*world)) {
                collect_combat_plans(menu, *world, view, plans, !candidate_mode && (weighted || widening), config.seed,
                                     root_combat_budget, candidate_work);
            } else if (candidate_mode == 2) {
                if (plan) add_mana_plans(menu, *world, view, plans, config.seed, random_count, false, candidate_work);
            } else if (uniform_mana) {
                if (plan) add_mana_plans(menu, *world, view, plans, config.seed, random_count, false);
                limit_uniform_request_menu(menu, config.seed);
            } else if (ranked_requests) {
                prepare_search_request(menu, *world, view, plans, config.seed, compound_root, random_count, candidate_work);
                if (compound_root) {
                    if (mana_requests) add_mana_plans(menu, *world, view, plans, config.seed, random_count, true, candidate_work);
                    else add_search_payments(menu, *world, view, plans);
                }
            } else if (flat) flatten_menu(menu, *world, view, plans, weighted || widening);
            if (menu.size() != root_menu.size() || !std::ranges::equal(menu, root_menu,
                    std::equal_to<>{}, &Candidate::key, &Candidate::key)) return false;
            initial_menus.push_back(menu);
        }
        if (replayed) view.inherit_sampled_opponent(*replayed, 1 - observer);
        initial_views.push_back(view);
        worlds.push_back(std::move(world));
        return true;
    };
    const bool condition_history = !current_belief_backend(backend) && history && history->anchored && history->size;
    auto sampling_config = config;
    if (anchor_pool && condition_history) {
        // Recreate the same proposal stream while the replay anchor is live.
        // New evidence can still reject particles or change the proposals.
        auto& seed = history->anchor_sampling_seeds[observer];
        if (!seed) seed = config.seed;
        sampling_config.seed = *seed;
    }
    std::array<Word, history_length> draws{};
    if (condition_history) {
        if (config.history_options & condition_history_draws) {
            for (int i = 0; i < history->size; ++i) {
                const auto& evidence = history->moves[i].draw;
                if (!evidence.continues_prefix) break;
                if (evidence.owner == observer) draws[summary.history_draws++] = evidence.kind;
            }
        }
    }
    const auto observed_draws = std::span{draws}.first(summary.history_draws);
    std::uint32_t history_cursor = 0, direct_cursor = 0;
    const auto sample_history_pool = [&](int count) {
        SearchStageTimer timing(candidate_work, &CandidateSearchWork::sampling); P57_SCOPE(sampling);
        InformationView replayed({}, observer);
        const int attempts = history_attempts_per_world * count;
        for (int i = 0; i < attempts && worlds.size() < static_cast<std::size_t>(count); ++i) {
            auto world = replay_history(*history, observer, sampling_config, history_cursor, replayed, menu, scores, summary,
                                        observed_draws, terminal_uct);
            if (world) admit_world(std::move(world), &replayed);
        }
    };
    const auto clear_samples = [&] {
        worlds.clear();
        initial_views.clear();
        initial_menus.clear();
        initial_widening.clear();
    };
    const auto sample_direct_pool = [&](int count) {
        SearchStageTimer timing(candidate_work, &CandidateSearchWork::sampling); P57_SCOPE(sampling);
        auto sampling = sampling_config;
        if (backend == SearchBackend::ismcts_oracle_hand) {
            // Freeze the opponent's current hand in the proposal only.
            for (Word slot = 0; slot < original.card_count; ++slot) {
                const auto& card = original.cards[slot];
                if (card.owner != observer && card.zone == code(Zone::hand)) {
                    sampling.knowledge.public_hand[block(slot)] |= bit(slot);
                }
            }
        }
        for (int index = 0; index < count; ++index) {
            auto image = [&]{ P57_SCOPE(image_copy); return original; }();
            if (![&]{ P57_SCOPE(determinize); return sample_hidden_cards(image, observer, sampling, direct_cursor); }()
                    || !admit_world([&]{ P57_SCOPE(world_init); return std::make_unique<PriorityPosition>(image); }(), nullptr)) return false;
        }
        return true;
    };
    const auto sample_fresh_world = [&] {
        clear_samples();
        if (condition_history) {
            sample_history_pool(1);
            if (!worlds.empty()) {
                ++summary.history_candidates;
                ++summary.history_worlds;
                return true;
            }
        }
        return sample_direct_pool(1);
    };
    if (fresh_world) {
        if (!sample_fresh_world()) return false;
    } else if (condition_history) {
        sample_history_pool(config.worlds);
        summary.history_candidates = static_cast<Word>(worlds.size());
        // A partial set reuses its validated worlds without mixing in untested
        // worlds or counting the same sample as multiple independent ones.
        if ((config.history_options & use_partial_history) || summary.history_candidates == config.worlds) {
            summary.history_worlds = summary.history_candidates;
        } else {
            clear_samples();
        }
    }
    if (worlds.empty() && !sample_direct_pool(config.worlds)) return false;
    if (diagnostics) describe_belief(original, 1 - observer, tracked_definition, worlds, *diagnostics);
    const auto world_count = static_cast<Word>(worlds.size());
    if (world_work && (fresh_world || paired || backend == SearchBackend::ismcts_uct_paired || world_count < 1 || world_count > 64))
        return false;
    std::array<int, 64> world_loads{};

    if (label_observer) extra_path(ValuePathStage::live_search, position, root_view);
    if (path_observer) {
        extra_path(ValuePathStage::live_export, position, root_view);
        extra_path(ValuePathStage::live_search, position, root_view);
        for (int sample = 0; sample < world_count; ++sample)
            extra_path(ValuePathStage::sampled_root, *worlds[sample], initial_views[sample], -1, sample);
    }
    if (paired) {
        paired->report.worlds = world_count;
        if (tracked_definition) {
            PositionImage image;
            for (int sample = 0; sample < world_count; ++sample) {
                worlds[sample]->export_image(image);
                paired->report.samples[sample].opponent_has_tracked_card =
                    std::ranges::any_of(std::span(image.cards).first(image.card_count), [&](const CardRow& card) {
                        return card.owner != observer && card.zone == code(Zone::hand) && card.kind == tracked_definition;
                    });
            }
        }
    }
    if (config.model) priors(root_menu, position, root_view);
    // P38: a controlled neural Top-W root-only prefilter, after belief
    // admission. All lanes have the same canonical atomic menu and sampled
    // worlds before this step; keep the worlds' rows in identical order.
    if (cap_atomic_root) {
        const auto width = static_cast<std::size_t>(candidate_options.root_random_width
            ? candidate_options.root_random_width : 64);
        if (root_menu.size() > width) {
            std::vector<std::size_t> keep(root_menu.size());
            std::iota(keep.begin(), keep.end(), 0);
            std::partial_sort(keep.begin(), keep.begin() + width, keep.end(), [&](auto a, auto b) {
                if (root_menu[a].prior != root_menu[b].prior) return root_menu[a].prior > root_menu[b].prior;
                return root_menu[a].key < root_menu[b].key;
            });
            keep.resize(width);
            std::ranges::sort(keep);
            const auto filter = [&](std::vector<Candidate>& candidates) {
                std::vector<Candidate> retained;
                retained.reserve(width);
                for (auto index : keep) retained.push_back(std::move(candidates[index]));
                candidates = std::move(retained);
            };
            if (candidate_work) candidate_work->discarded_candidates += root_menu.size() - width;
            filter(root_menu);
            for (auto& candidates : initial_menus) filter(candidates);
            double total = 0.;
            for (const auto& candidate : root_menu) total += candidate.prior;
            if (!(total > 0) || !std::isfinite(total)) return false;
            for (auto& candidate : root_menu) candidate.prior = static_cast<float>(candidate.prior / total);
        }
    }
    // Freeze the clean compound prior before any Dirichlet exploration.
    std::vector<double> clean_prior;
    double raw_root_value = 0.;
    if (improved_policy) {
        if (ranked_menu || root_menu.empty()) return false;
        clean_prior.reserve(root_menu.size());
        for (const auto& candidate : root_menu)
            clean_prior.push_back(root_menu.size() == 1 ? 1. : candidate.prior);
        auto value_inference = std::make_unique<PooledInference>();
        const bool predicted = predict_value(*value_inference, position, observer, root_view);
        if (!predicted || !std::isfinite(value_inference->value) || std::abs(value_inference->value) > 1.)
            reject_neural(2, predicted ? LeafInferenceStatus::nonfinite_value : value_inference->failure_stage(),
                          position, observer, 0);
        raw_root_value = value_inference->value;
        ++summary.neural_values;
    }
    if (exploration && exploration->noise_fraction > 0 && root_menu.size() > 1) {
        std::mt19937 noise_rng(config.seed ^ 0x913be655U);
        std::gamma_distribution<double> gamma(exploration->total_concentration / root_menu.size(), 1.0);
        std::vector<double> noise(root_menu.size());
        double total = 0;
        for (auto& sample : noise) {
            sample = gamma(noise_rng);
            total += sample;
        }
        if (total > 0 && std::isfinite(total)) {
            const double fraction = exploration->noise_fraction;
            for (std::size_t i = 0; i < root_menu.size(); ++i) {
                root_menu[i].prior = static_cast<float>((1 - fraction) * root_menu[i].prior + fraction * noise[i] / total);
            }
        }
    }
    std::optional<RootGumbel> root_scheduler;
    if (gumbel_root) {
        if (ranked_menu || root_menu.empty()) return false;
        std::vector<double> probabilities;
        probabilities.reserve(root_menu.size());
        for (const auto& candidate : root_menu) probabilities.push_back(candidate.prior);
        auto settings = match_gumbel_settings(root_mode, world_count);
        if (calibration) settings = {static_cast<std::size_t>(calibration->top_k), calibration->q_scale,
            calibration->noise_scale, calibration->visit_offset, calibration->world_aware ? world_count : 1};
        root_scheduler.emplace(probabilities, config.iterations, config.seed, settings);
    }
    for (int index = 0; !ranked_menu && index < world_count; ++index) {
        auto& candidates = initial_menus[index];
        if (config.model) {
            for (std::size_t i = 0; i < candidates.size(); ++i) candidates[i].prior = root_menu[i].prior;
        } else {
            priors(candidates, *worlds[index], initial_views[index]);
            if (delay_prior) {
                constexpr float delay_factor = 0.5f;
                double total = 0;
                for (std::size_t i = 0; i < candidates.size(); ++i) {
                    if (deferred[i]) candidates[i].prior *= delay_factor;
                    total += candidates[i].prior;
                }
                for (auto& candidate : candidates) candidate.prior = static_cast<float>(candidate.prior / total);
            }
        }
    }
    std::unordered_map<Digest, Index, DigestHash> reusable_positions;
    std::unordered_map<Index, ReuseSamples> reuse_samples;
    auto* reuse_cache = reuse && reuse_stats ? &history->reuse_stats[observer] : nullptr;
    const ReuseSettings reuse_settings{frontier_limit ? frontier_limit : config.depth,
        frontier_limit ? 0 : config.settlement_steps, config.history_options, combat_plans};
    if (reuse) {
        if (experiment) ++experiment->reuse_searches;
        const auto& hints = history->reuse_hints[observer];
        const auto match = hints.find(root_view.reuse_identity(reuse_path, observer));
        if (match != hints.end()) {
            if (experiment) ++experiment->reuse_matches;
            const auto hint = std::ranges::find(root_menu, match->second, &Candidate::key);
            if (hint != root_menu.end() && hint != root_menu.begin()) {
                const auto offset = hint - root_menu.begin();
                for (auto& candidates : initial_menus) {
                    std::rotate(candidates.begin(), candidates.begin() + offset, candidates.begin() + offset + 1);
                }
                if (experiment) ++experiment->reuse_orderings;
            }
        }
    }
    // A restored sampled root with the same action has an identical rule
    // continuation. Keep terminal answers local to that world.
    std::vector<std::int8_t> terminal_results(terminal ? world_count * root_menu.size() : 0);
    summary.worlds = world_count;
    summary.root_actions = static_cast<Word>(ranked_menu ? root_widening.size() : root_menu.size());
    std::unordered_map<Digest, Index, DigestHash> lookup;
    lookup.emplace(root_key, 0);
    std::vector<Node> nodes{{observer}};
    std::vector<Edge> edges;
    EdgeDirectory edge_directory;
    const bool robust = backend == SearchBackend::ismcts_uct_robust || backend == SearchBackend::ismcts_uct_c04_robust;
    UctSelectionOptions selection_options{
        backend == SearchBackend::ismcts_uct_c04 || backend == SearchBackend::ismcts_uct_c04_robust,
        backend == SearchBackend::ismcts_uct_tuned, backend == SearchBackend::ismcts_uct_fpu, {}, {}, puct_multiplier};
    if (selection_options.fpu) selection_options.parent_totals.push_back(0);
    const bool adaptive = backend == SearchBackend::ismcts_uct_adaptive;
    const bool paired_finish = backend == SearchBackend::ismcts_uct_paired && root_menu.size() > 1
        && (choice_budget >= 128 || (!choice_budget && config.iterations >= 32));
    std::vector<RobustBackup> backups;
    std::vector<ActionKey> selected_root_keys;
    const int initial_capacity = deadline || choice_budget ? std::min(config.iterations, 1024) : config.iterations;
    nodes.reserve(initial_capacity + 1);
    edges.reserve(2 * initial_capacity);
    if (reuse_cache && !groups_combat(position)) {
        nodes[0].visits = import_reuse_statistics(*reuse_cache, reuse_settings, root_view.reuse_identity(reuse_path, observer),
                                                  worlds, config.iterations, root_menu, edges, edge_directory, reuse_work);
    }
    std::array<std::pair<Index, Index>, search_depth_limit + search_settlement_limit> legacy_path;
    std::vector<std::pair<Index, Index>> frontier_path(frontier_limit);
    std::span<std::pair<Index, Index>> path = frontier_limit
        ? std::span(frontier_path) : std::span(legacy_path);
    const int limit = traversal_limit;
    constexpr int world_mask_capacity = std::numeric_limits<std::uint64_t>::digits;
    const bool shuffle_worlds = backend == SearchBackend::ismcts_shuffled_worlds && world_count > 1;
    std::array<Word, world_mask_capacity> world_order;
    std::uint32_t order_cursor = 0;
    if (shuffle_worlds) std::iota(world_order.begin(), world_order.begin() + world_count, Word{0});
    int iteration = 0;
    std::optional<std::size_t> adaptive_pick;
    std::vector<std::vector<Index>> root_children;
    std::vector<CachedMenu> cached_menus;
    ForcedPassMenus pass_menus;
    std::size_t cache_limit = default_menu_cache_bytes;
    if (frontier_limit && !frontier_menu_cache_budget(std::getenv("CARDS_FRONTIER_MENU_CACHE_MIB"), cache_limit))
        return false;
#ifdef CARDS_P57_PROFILE
    auto* cache_profile = p57::cache_active;
    if (cache_profile) cache_profile->menu_limit = cache_limit;
#endif
    std::size_t cached_bytes = 0;
    bool expansion_cache_limited = false;
    if (candidate_options.cache_menus) {
        root_children.reserve(initial_menus.size());
        for (const auto& candidates : initial_menus) {
            root_children.emplace_back(candidates.size(), uncached_menu);
            cached_bytes += candidates.size() * sizeof(Index);
        }
    }
    std::optional<std::unordered_set<Digest, DigestHash>> profiled_states;
    if (candidate_work) profiled_states.emplace();
    struct NeuralInputs {
        std::unordered_set<Digest, DigestHash> policy, leaves;
    };
    std::optional<NeuralInputs> neural_inputs;
    if (neural_work) neural_inputs.emplace();
    Digest profiled_trajectory, profiled_paths, profiled_root_visits;
    if (information_expansion) information_expansion_stats[7] = summary.neural_priors;
    for (; iteration < config.iterations; ++iteration) {
        if (choice_budget && iteration && total_choices() - initial_choices >= choice_budget) break;
        if (paired_finish && (iteration >= config.iterations * 3 / 4
                || (iteration >= 2 && choice_budget && total_choices() - initial_choices >= choice_budget * 3 / 4))) break;
        if (adaptive && iteration >= 64 && iteration % 16 == 0) {
            adaptive_pick = separated_root(root_menu, edge_directory, edges);
            if (adaptive_pick) break;
        }
        if (tree_work) {
            ++tree_work->tree_updates;
        // Timed strict mode 4 must back up at least one trajectory per
        // admitted world. Afterwards stop cooperatively between trajectories.
        } else if (deadline && iteration >= (scope ? world_count : 1)
                && std::chrono::steady_clock::now() >= *deadline) {
            break;
        }
        if (fresh_world && iteration && !sample_fresh_world()) return false;
        if (combat_work) combat_work->played.clear();
        // The nth evaluation of every Gumbel arm starts in the same sampled world.
        const int ordinal = root_scheduler ? root_scheduler->next_world(world_count)
            : (paired ? iteration / 2 : iteration) % world_count;
        // Both arms start from the same world and its restored chance cursor.
        // Alternate which arm goes first between successive traversals of that world.
        const int arm = paired ? (iteration % 2) ^ ((iteration / 2 / world_count + ordinal) % 2) : 0;
        // Keep equal exposure within each complete round. A separate random
        // stream leaves the admitted pool and in-game randomness unchanged.
        if (shuffle_worlds && ordinal == 0) {
            for (Word i = world_count - 1; i > 0; --i) {
                std::swap(world_order[i], world_order[bounded_random(config.seed ^ 0x85e2a04bU, order_cursor, i + 1)]);
            }
        }
        const int sample = shuffle_worlds ? world_order[ordinal] : ordinal;
        if (world_work) ++world_loads[sample];
        if (candidate_work) profiled_trajectory.add(sample);
        if (neural_work) profiled_paths.add(sample);
        if (trace) {
            trace->trajectory = iteration;
            trace->world = sample;
        }
        auto& world = *worlds[sample];
        const auto saved_key = world.key;
        auto view = initial_views[sample];
        std::size_t view_mark = world.changes.size();
        const auto observe_world = [&] {
            if (frontier_limit && !reference_view) view.observe_after(world, view_mark, verify_view);
            else view.observe(world);
            view_mark = world.changes.size();
        };
        auto simulated_path = reuse_path;
        bool reusable_path = reuse;
        Digest neural_prefix;
        if (neural_inputs) neural_prefix.add(sample);
        const auto neural_input = [&] {
            auto input = neural_prefix;
            input.add(Digest{world.key, 0});
            return input;
        };
        std::optional<double> terminal_score;
        std::optional<double> expansion_score;
        bool expansion_stop = false, expansion_opponent = false;
        bool frontier_deadline = false;
        Word previous_choice = no_target;
        int path_size = 0, transitions = 0;
        bool evaluated_early = false, current_view = true;
        int expanded_edges = 0;
        // Sample complete world rounds, including the first; no additional RNG.
        const bool observe_path = observe_values && (iteration / world_count) % path_stride == 0;
        int path_action = -1, path_advances = 0;
        double early = 0;
        Index* next_menu = nullptr;
        for (int step = 0; step < limit && !world.fields[closed]; ++step) {
            // Preserve at least one backed-up trajectory for every admitted
            // world. Later long traversals cooperate with the search clock.
            if (frontier_limit && deadline && iteration>=world_count && step && step%8==0 && path_size
                    && std::chrono::steady_clock::now()>=*deadline) {
                if (!current_view) observe_world();
                frontier_deadline = true;
                break;
            }
            P57_SCOPE(forced_step);
            const auto prior_predictions = summary.neural_priors;
            WideningMenu* choices = nullptr;
            std::span<Candidate> active_menu;
            std::span<Index> children;
            const auto menu_handle = next_menu ? *next_menu : uncached_menu;
            const bool linked = menu_handle != uncached_menu;
            const bool pass_link = linked && (menu_handle & ForcedPassMenus::tag);
            auto* cached_pass = pass_link ? &pass_menus[menu_handle] : nullptr;
            auto* cached = linked && !pass_link ? &cached_menus[menu_handle] : nullptr;
            if (ranked_menu) {
                choices = step == 0 ? &initial_widening[sample] : &widening_menu;
                if (step != 0) {
                    choices->collect(world);
                    if (!current_view && !choices->forced_pass()) observe_world();
                    prepare_ranked_menu(*choices, world, view, &world);
                }
            } else if (step == 0) {
                if (candidate_options.cache_menus) {
                    active_menu = initial_menus[sample];
                    children = root_children[sample];
                } else {
                    menu = initial_menus[sample];
                    active_menu = menu;
                }
            } else if (cached_pass && cached_pass->position_key == world.key) {
                // A sole pass never requests a deferred view refresh.
                active_menu = {&cached_pass->candidate, 1};
                children = {&cached_pass->child, 1};
            } else if (cached && cached->position_key == world.key) {
                auto& entry = cached_menus[*next_menu];
                if (!current_view && entry.refresh_view) observe_world();
                active_menu = entry.menu;
                children = entry.children;
                if (candidate_work) {
                    ++candidate_work->cache_hits;
                    candidate_work->cached_priors += active_menu.size() > 1;
                }
            } else {
                bool refresh_view = true;
                if (!ranked_requests || world.current_decision() != Decision::combat_damage) {
                    {
                        SearchStageTimer timing(candidate_work, &CandidateSearchWork::atomic);
                        collect_menu(menu, world, full_menu);
                    }
                    refresh_view = menu.size() != 1 || menu.front().move != pass_action;
                }
                if (!current_view && refresh_view) observe_world();
                if (ranked_requests && world.current_decision() == Decision::combat_damage) {
                    collect_request_menu(menu, world, view, full_menu, true, config.seed, candidate_work);
                } else identify_menu(menu, world, view);
                if (menu_width_work) record_width(menu_width_work->internal_atomic, menu.size());
                const bool forced_pass = compact_passes && !refresh_view && menu.size() == 1
                    && menu.front().move == pass_action && menu.front().continuation.empty()
                    && !groups_combat(world);
                if (forced_pass) {
                    // The single atomic proposal has score zero, has no
                    // payment alternatives, and normalizes to exactly one.
                    menu.front().compound_score = 1.;
                    menu.front().prior = 1.f;
                } else if (neural_proposals) {
                    predict_proposals(world, view, menu, internal_proposal_scores, false, step);
                    build_neural_menu(menu, world, view, internal_proposal_scores, internal_combat_budget, true, true);
                } else if (groups_combat(world)) {
                    collect_combat_plans(menu, world, view, plans, !candidate_mode && (weighted || widening), config.seed,
                                         internal_combat_budget, candidate_work);
                } else if (candidate_mode == 2) {
                    add_mana_plans(menu, world, view, plans, config.seed, random_count, false, candidate_work);
                } else if (uniform_mana) {
                    add_mana_plans(menu, world, view, plans, config.seed, random_count, false);
                    limit_uniform_request_menu(menu, config.seed);
                } else if (ranked_requests) {
                    prepare_search_request(menu, world, view, plans, config.seed, true, random_count, candidate_work);
                    if (mana_requests) add_mana_plans(menu, world, view, plans, config.seed, random_count, true, candidate_work);
                } else if (flat) flatten_menu(menu, world, view, plans, weighted || widening);
                priors(menu, world, view);
                if (neural_inputs && world.actor() == observer
                        && summary.neural_priors > prior_predictions && std::isfinite(inference->value)) {
                    neural_inputs->policy.insert(neural_input());
                }
                active_menu = menu;
                if (menu_width_work) record_width(menu_width_work->internal_generated, active_menu.size());
                if (candidate_work) {
                    ++candidate_work->internal_menus;
                    candidate_work->cache_misses += candidate_options.cache_menus != 0;
                    auto identity = view.identity(world.actor());
                    identity.add(Digest{world.key, static_cast<std::uint64_t>(sample)});
                    candidate_work->repeated_internal_menus += !profiled_states->insert(identity).second;
                }
                if (next_menu && !linked) {
                    std::size_t bytes = sizeof(CachedMenu) + menu.size() * (sizeof(Candidate) + sizeof(Index));
                    for (const auto& candidate : menu) bytes += candidate.continuation.size() * sizeof(PriorityAction);
                    if (menu_cache_fits(cached_bytes, bytes, cache_limit)) {
                        if (forced_pass) {
                            *next_menu = pass_menus.append(menu.front(), world.key);
                            auto& entry = pass_menus[*next_menu];
                            active_menu = {&entry.candidate, 1};
                            children = {&entry.child, 1};
                        } else {
                            const auto index = static_cast<Index>(cached_menus.size());
                            cached_menus.push_back({menu, std::vector<Index>(menu.size(), uncached_menu),
                                                   world.key, refresh_view});
                            *next_menu = index;
                            active_menu = cached_menus.back().menu;
                            children = cached_menus.back().children;
                        }
                        // Preserve the original logical byte budget and stop
                        // point even though passes now have a smaller payload.
                        cached_bytes += bytes;
                    } else {
#ifdef CARDS_P57_PROFILE
                        if (cache_profile) ++cache_profile->menu_denied;
#endif
                        if (expansion_leaf && deadline && timed_depth) {
                            // Finish this backup, then stop after the minimum
                            // world coverage rather than lose a physical menu.
                            expansion_cache_limited = true;
                        }
                    }
                }
                if (expansion_leaf && !information_expansion && summary.neural_priors > prior_predictions) {
                    // The joint output belongs to this pre-action state and the
                    // acting seat, not to the subsequent settled world. The
                    // menu must actually be retained for later traversals,
                    // unless this timed backup is the last before a cache stop.
                    if (active_menu.empty() || !path_size
                            || (children.empty() && (!expansion_cache_limited || iteration + 1 < world_count))) return false;
                    if (!std::isfinite(inference->value) || std::abs(inference->value)>1.)
                        reject_neural(2,LeafInferenceStatus::nonfinite_value,world,world.actor(),0);
                    expansion_stop = true;
                    expansion_opponent = world.actor()!=observer;
                    if (!expansion_root_view || !expansion_opponent)
                        expansion_score = (expansion_opponent ? -inference->value : inference->value) * value_scale;
                    // Do not select or back up an unexecuted child edge.
                    break;
                }
            }
            const auto count = choices ? choices->size() : active_menu.size();
            if (!count) return false;
            if (menu_width_work && step > 0) record_width(menu_width_work->internal_visits, count);
            const Candidate* selected;
            const Word actor = world.actor();
            const auto fresh_policy = summary.neural_priors - prior_predictions;
            if (information_expansion && step && count == 1)
                information_expansion_stats[6] += fresh_policy;
            if (candidate_work) {
                auto& request = candidate_work->by_request[code(world.current_decision())];
                auto& depth = candidate_work->by_depth[step];
                ++request.menus;
                ++depth.menus;
                request.candidates += count;
                depth.candidates += count;
            }
            // Keep forced continuations in the simulation. Only decisions with alternatives
            // and the initial decision participate in tree selection.
            if (step == 0 || count > 1) {
                SearchStageTimer timing(candidate_work, &CandidateSearchWork::tree);
                if (candidate_work) ++candidate_work->node_visits;
                const auto key = view.identity(actor);
                const auto [entry, inserted] = [&]{ P57_SCOPE(lookup); return lookup.try_emplace(key, static_cast<Index>(nodes.size())); }();
#ifdef CARDS_P57_PROFILE
                p57_scope_forced_step.stage=inserted ? p57::novel_step : p57::known_step;
#endif
                if (inserted) {
                    P57_SCOPE(expansion);
                    nodes.push_back({actor});
                    if (selection_options.fpu) selection_options.parent_totals.push_back(0);
                }
                if (reusable_path && step && actor == observer && !groups_combat(world)
                        && reusable_positions.size() < reuse_limit) {
                    const auto [_, retained] = reusable_positions.try_emplace(view.reuse_identity(simulated_path, actor), entry->second);
                    if (reuse_cache && retained && inserted) {
                        reuse_samples.emplace(entry->second, ReuseSamples{std::vector<std::uint64_t>(world_count)});
                    }
                }
                if (!reuse_samples.empty()) {
                    if (const auto found = reuse_samples.find(entry->second); found != reuse_samples.end()) {
                        found->second.observe(sample, reuse_world_key(world));
                    }
                }
                auto& node = nodes[entry->second];
                node.observe_sample(fresh_world ? iteration : sample);
                auto visible = choices ? choices->prefix(widening ? widening_width(node.visits) : count) : active_menu;
                if (information_expansion && step) {
                    if (inserted) {
                        P57_SCOPE(expansion);
                        if (!path_size) return false;
                        ++information_expansion_stats[2];
                        information_expansion_stats[3] += fresh_policy;
                        // Register the legal canonical outgoing edges, but do
                        // not select or increment availability/visit statistics.
                        // Other sampled worlds may admit additional edges later.
                        for (const auto& candidate : visible) {
                            const auto [edge, added] = edge_directory.try_emplace(
                                EdgeKey{entry->second, candidate.key}, static_cast<Index>(edges.size()));
                            if (added) edges.emplace_back();
                        }
                        expansion_stop = true;
                        expansion_opponent = actor != observer;
                        if (fresh_policy && (!expansion_root_view || !expansion_opponent)) {
                            if (!std::isfinite(inference->value) || std::abs(inference->value)>1.)
                                reject_neural(2,LeafInferenceStatus::nonfinite_value,world,actor,0);
                            expansion_score = (expansion_opponent ? -inference->value : inference->value) * value_scale;
                        }
                        // Unlike the physical frontier, this node already exists
                        // in the information tree before backing up its value.
                        break;
                    }
                    information_expansion_stats[5] += fresh_policy;
                }
                if (root_scheduler && step == 0) {
                    const auto arm = root_scheduler->next();
                    if (entry->second != 0 || arm >= visible.size() || visible[arm].key != root_menu[arm].key)
                        return false;
                    visible = visible.subspan(arm, 1);
                }
                if (paired && step == 0) {
                    const auto forced = std::ranges::find(visible, paired_keys[arm], &Candidate::key);
                    if (forced == visible.end()) return false;
                    visible = visible.subspan(forced - visible.begin(), 1);
                }
                const auto selection = value_only ? SearchSelection::uct : config.selection;
                { P57_SCOPE(selection);
                selected = &pick(entry->second, node, edges, edge_directory, visible, selection, observer,
                                 widening && !choices, selection_options, backups, world, combat_work); }
                if (choices && entry->second == 0 && !edges[selected->edge].visits) selected_root_keys.push_back(selected->key);
                if (!edges[selected->edge].visits) ++expanded_edges;
                path[path_size++] = {entry->second, selected->edge};
            } else {
                selected = &(choices ? choices->prefix(1).front() : active_menu.front());
            }
            const Candidate& move = *selected;
            next_menu = children.empty() ? nullptr : &children[selected - active_menu.data()];
            if (neural_inputs) for (const auto word : move.key) neural_prefix.add(word);
            if (candidate_work) {
                for (const auto word : move.key) profiled_trajectory.add(word);
                profiled_trajectory.add(Digest{world.key, static_cast<std::uint64_t>(step)});
            }
            if (neural_work) {
                for (const auto word : move.key) profiled_paths.add(word);
                profiled_paths.add(Digest{world.key, static_cast<std::uint64_t>(step)});
            }
            std::int8_t* terminal_result = nullptr;
            if (terminal && step == 0) {
                const auto entry = std::ranges::lower_bound(root_menu, move.key, {}, &Candidate::key);
                terminal_result = &terminal_results[sample * root_menu.size() + (entry - root_menu.begin())];
                if (*terminal_result) {
                    terminal_score = static_cast<double>(*terminal_result - 2);
                    if (experiment) ++experiment->terminal_cache_hits;
                    break;
                }
            }
            const auto record_move = [&](PriorityAction action, const ActionKey& key) {
                if (reusable_path) record_reuse_action(simulated_path, observer, world.actor(), key,
                                                       InformationView::announcement(action, key));
                view.record(world, action, key);
            };
            record_move(move.move, move.continuation.empty() ? move.key : view.action(world, move.move));
            const auto mark = world.changes.size();
            if (trace) trace->record(world, GreedyTraceStage::tree, step, move.move);
            if (combat_work) combat_work->note(world, move.move);
            if (choice_work && new_simulator_choice(previous_choice, world.current_decision())) {
                if (count > 1) ++choice_work->tree_choices;
                else ++choice_work->forced_tree_choices;
            }
            {
                SearchStageTimer timing(candidate_work, &CandidateSearchWork::apply); P57_SCOPE(advance);
                world.apply_legal(move.move);
            }
            ++transitions;
            ++advances;
            if (path_observer && observe_path && step == 0 && !move.continuation.empty()) {
                // Capture the intermediate atomic state of a compound edge.
                // The normal continuation still receives its original view.
                auto atomic_view = view;
                if (!world.fields[lost_players]) atomic_view.observe(world);
                extra_path(ValuePathStage::first_atomic, world, atomic_view, iteration, sample, path_size,
                    path_size ? static_cast<int>(path[0].second) : -1, move.move.kind, 1);
            }
            for (const auto action : move.continuation) {
                observe_world();
                record_move(action, view.action(world, action));
                if ((ranked_requests || uniform_mana) && choice_work && new_simulator_choice(previous_choice, world.current_decision())) {
                    if (world.current_decision() == Decision::combat_damage) {
                        const auto [low, high] = world.search_damage_range();
                        if (low < high) ++choice_work->tree_choices;
                        else ++choice_work->forced_tree_choices;
                    } else {
                        int legal = 0;
                        enumerate_uct_menu(world, full_menu, [&](PriorityAction) { ++legal; });
                        if (legal > 1) ++choice_work->tree_choices;
                        else ++choice_work->forced_tree_choices;
                    }
                }
                {
                    SearchStageTimer timing(candidate_work, &CandidateSearchWork::apply); P57_SCOPE(advance);
                    world.apply_legal(action);
                }
                ++advances;
            }
            if (terminal_result && world.fields[lost_players]) {
                *terminal_result = static_cast<std::int8_t>(2 + terminal_reward(world.fields[lost_players], observer));
            }
            if (reusable_path && !can_observe_history(world)) reusable_path = false;
            const bool settled = world.settled_for_search();
            const bool stop = world.fields[closed]
                || (!frontier_limit && settled && ((!expansion_leaf && expanded_edges >= frontier_expansions)
                                || step + 1 >= config.depth));
            // Pass was already recorded. Only defer the next projection while every
            // intervening pass leaves card identities, public rules and private facts intact.
            current_view = move.move != pass_action || !only_priority_changed(world, mark);
            if (current_view && ((!stop && step + 1 < limit) || (neural_value && !world.fields[lost_players]))) {
                observe_world();
            } else if (verify_view && !world.fields[closed]) {
                // Check an atomic boundary even if normal traversal defers it.
                // Discard the audit copy so recall still matches production.
                auto audit = view;
                audit.observe_after(world, view_mark, true);
            }
            if (observe_path && step == 0) {
                path_action = move.move.kind;
                path_advances = 1 + static_cast<int>(move.continuation.size());
                extra_path(ValuePathStage::first_edge, world, view, iteration, sample, path_size,
                    path_size ? static_cast<int>(path[0].second) : -1, path_action, path_advances);
            }
            // Avoid repeating a costly evaluation at the same final position.
            if (!final_only && settled && !evaluated_early
                && ((!neural_value && !rollout.steps) || (!stop && step + 1 < limit))) {
                if (trace) trace->leaf = GreedyTraceStage::early_start;
                early = evaluate(world, view, previous_choice);
                evaluated_early = true;
            }
            if (stop) break;
        }
        // Like Magarena, the measured mode can visit the tree once more
        // after the deadline and leave that attempt without a backed-up value.
        // Keep one scored trajectory available even under a sub-millisecond budget.
        if (tree_work && deadline && iteration && std::chrono::steady_clock::now() >= *deadline) {
            ++tree_work->deadline_stops;
            world.restore(0, saved_key);
            break;
        }
        if (trace) trace->leaf = GreedyTraceStage::leaf_start;
        const auto leaf_predictions = summary.neural_values;
        const int first_edge = (embedding_observer || observe_path) && path_size && path[0].first == 0
            ? static_cast<int>(path[0].second) : -1;
        double score;
        if (expansion_score) {
            score = *expansion_score;
            ++summary.neural_values; // logical value, produced by the policy forward
        } else if (information_expansion && expansion_stop) {
            // No fresh joint value for the required viewer (e.g. root-view
            // opponent leaf or a compound menu without atomic policy logits).
            const Word viewer = expansion_root_view ? observer : world.actor();
            const bool predicted = predict_value(*inference, world, viewer, view);
            if (!predicted || !std::isfinite(inference->value) || std::abs(inference->value)>1.)
                reject_neural(2, predicted ? LeafInferenceStatus::nonfinite_value : inference->failure_stage(),
                              world,viewer,0);
            score = (viewer == observer ? inference->value : -inference->value) * value_scale;
            ++summary.neural_values;
            information_expansion_stats[4] += !expansion_opponent;
        } else {
            score = terminal_score ? *terminal_score : evaluate(world, view, previous_choice,
                iteration, sample, path_size, first_edge, observe_path, path_action, path_advances);
        }
        if (expansion_leaf) {
            ++expansion_stats[0];
            expansion_stats[1] += expansion_stop;
            expansion_stats[2] += expansion_score.has_value();
            expansion_stats[3] += expansion_score.has_value() && expansion_opponent;
            expansion_stats[4] += expansion_stop && !expansion_score.has_value() && expansion_opponent;
            expansion_stats[5] += !expansion_stop && summary.neural_values > leaf_predictions;
            expansion_stats[6] += world.fields[lost_players] != 0;
        }
        if (frontier_limit) {
            ++frontier_stats[1];
            if (expansion_stop) ++frontier_stats[2];
            else if (world.fields[lost_players]) ++frontier_stats[3];
            else if (frontier_deadline) ++frontier_stats[5];
            else if (transitions>=limit) ++frontier_stats[4];
            else ++frontier_stats[6];
            frontier_stats[7] += transitions;
            frontier_stats[8] += path_size + expansion_stop;
            frontier_stats[9] = std::max(frontier_stats[9],static_cast<std::uint64_t>(transitions));
        }
        if (neural_inputs && summary.neural_values > leaf_predictions) {
            const auto key = neural_input();
            ++neural_work->leaf_predictions;
            neural_inputs->leaves.insert(key);
            neural_work->leaf_calls_with_prior_value += neural_inputs->policy.contains(key);
        }
        if (evaluated_early && !world.fields[lost_players]) score = 0.75 * score + 0.25 * early;
        if (candidate_work) profiled_trajectory.add(Digest{std::bit_cast<std::uint64_t>(score), 0});
        if (trace) trace->record(world, GreedyTraceStage::backup, 0, {-1, no_target, no_target}, score);
        if (combat_work) combat_work->finish(score);
        if (paired) {
            auto& row = paired->report.samples[sample].arms[arm];
            const auto lost = world.fields[lost_players];
            ++row.visits;
            row.value_sum += score;
            row.wins += lost == (1 << (1 - observer));
            row.losses += lost == (1 << observer);
            row.draws += lost == 3;
        }
        { P57_SCOPE(backup);
        for (int i = 0; i < path_size; ++i) {
            const auto [parent, chosen] = path[i];
            ++nodes[parent].visits;
            ++edges[chosen].visits;
            edges[chosen].total += score;
            if (selection_options.tuned) selection_options.squares[chosen] += score * score;
            if (selection_options.fpu) selection_options.parent_totals[parent] += score;
        }
        }
#ifdef CARDS_P57_PROFILE
        if (p57::active) ++p57::active->loads[sample];
#endif
        if (timed_depth) {
            ++timed_depth->trajectories;
            timed_depth->transition_sum += transitions;
            timed_depth->branching_sum += path_size;
            timed_depth->max_transitions = std::max(timed_depth->max_transitions, static_cast<std::int64_t>(transitions));
            timed_depth->max_branching = std::max(timed_depth->max_branching, static_cast<std::int64_t>(path_size));
        }
        if (root_scheduler) root_scheduler->record(score);
        if (robust) {
            backups.resize(edges.size());
            for (int i = path_size - 1; i >= 0; --i) {
                auto& backup = backups[path[i].second];
                const bool has_child = i + 1 < path_size;
                backup.record(score, has_child ? path[i + 1].first : RobustBackup::unobserved);
                if (!has_child || !backup.has_successor()) continue;
                const auto child = path[i + 1].second;
                if (edges[child].visits <= backup.child_visits) continue;
                const auto& value = backups[child];
                backup.child_visits = edges[child].visits;
                backup.total = value.has_successor() ? value.total : edges[child].total;
                backup.samples = value.has_successor() ? value.samples : edges[child].visits;
            }
        }
        summary.search.max_undo = std::max(summary.search.max_undo, static_cast<Word>(world.changes.size()));
        // Reuse this world at its sampled root for its next trajectory.
        {
            SearchStageTimer timing(candidate_work, &CandidateSearchWork::rollback); P57_SCOPE(undo);
            world.restore(0, saved_key);
        }
        if (expansion_cache_limited && iteration + 1 >= world_count) {
            ++timed_depth->cache_limited_searches;
            ++iteration; // this trajectory completed and was backed up
            break;
        }
    }
#ifdef CARDS_P57_PROFILE
    if (cache_profile) {
        const auto started = p57::Clock::now();
        cache_profile->menu_charge = cached_bytes;
        cache_profile->menu_normal = cached_menus.size();
        cache_profile->menu_pass = pass_menus.size();
        // Vector/block capacities, including spare slots and continuation
        // buffers; excludes allocator metadata, other tree storage and RSS.
        std::size_t retained = cached_menus.capacity() * sizeof(CachedMenu)
            + pass_menus.retained_bytes() + root_children.capacity() * sizeof(std::vector<Index>);
        for (const auto& children : root_children) retained += children.capacity() * sizeof(Index);
        for (const auto& entry : cached_menus) {
            retained += entry.menu.capacity() * sizeof(Candidate) + entry.children.capacity() * sizeof(Index);
            for (const auto& candidate : entry.menu)
                retained += candidate.continuation.capacity() * sizeof(PriorityAction);
        }
        cache_profile->menu_retained = retained;
        cache_profile->menu_diagnostic_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(
            p57::Clock::now() - started).count();
    }
#endif
    if (candidate_work) {
        candidate_work->cache_entries = cached_menus.size();
        candidate_work->cache_payload_bytes = cached_bytes;
        candidate_work->trajectory_fingerprint = DigestHash{}(profiled_trajectory);
    }
    if (neural_inputs) {
        neural_work->unique_leaf_inputs = neural_inputs->leaves.size();
        neural_work->policy_leaf_overlap = std::ranges::count_if(neural_inputs->leaves, [&](const auto& key) {
            return neural_inputs->policy.contains(key);
        });
    }

    if (ranked_menu) {
        if (rows) root_widening.expand(root_menu);
        else root_widening.selected(root_menu, selected_root_keys);
    }
    const Edge* best = nullptr;
    std::size_t best_index = 0;
    const Edge* pass_edge = nullptr;
    std::size_t pass_index = 0;
    const int supported_visits = std::max(4, world_count);
    double best_supported_mean = -std::numeric_limits<double>::infinity();
    struct PaymentGroup {
        RootActionStatistics report{};
        const Edge* best_edge = nullptr;
        std::size_t best_index = 0;
    };
    if (rows) rows->reserve(root_menu.size());
    const bool group_payments = uniform_mana && plan && position.current_decision() == Decision::priority
        && std::ranges::any_of(root_menu, [](const auto& candidate) { return !candidate.continuation.empty(); });
    const bool grouped = group_payments || (bounded && plan && std::ranges::any_of(root_menu, [](const auto& row) {
        return !row.continuation.empty();
    }));
    std::map<ActionKey, std::size_t> payment_rows;
    std::vector<PaymentGroup> payment_groups;
    for (std::size_t i = 0; i < root_menu.size(); ++i) {
        const auto& move = root_menu[i];
        const auto found = edge_directory.find({0, move.key});
        const Edge* edge = found == edge_directory.end() ? nullptr : &edges[found->second];
        const int visits = edge ? edge->visits : 0;
        if (neural_work) {
            for (const auto word : move.key) profiled_root_visits.add(word);
            profiled_root_visits.add(visits);
        }
        if (grouped) {
            auto base = group_payments ? move.key : root_view.action(position, move.policy_action());
            base[6] = 0;
            const auto [row, inserted] = payment_rows.try_emplace(base, payment_groups.size());
            if (inserted) {
                auto& group = payment_groups.emplace_back();
                group.report.action = group_payments && !move.continuation.empty()
                    ? move.continuation.back() : move.policy_action();
            }
            auto& group = payment_groups[row->second];
            group.report.visits += visits;
            if (visits) {
                group.report.mean_value += edge->total;
                if (!group.best_edge || std::pair{visits, edge->total}
                        > std::pair{group.best_edge->visits, group.best_edge->total}) {
                    group.best_edge = edge;
                    group.best_index = i;
                }
            }
        } else if (rows) rows->push_back({move.move, visits, visits ? edge->total / visits : 0.0});
        if (!visits) continue;
        ++summary.covered_actions;
        if (!deferred.empty() && visits >= supported_visits) {
            best_supported_mean = std::max(best_supported_mean, edge->total / visits);
            if (move.move == pass_action) {
                pass_edge = edge;
                pass_index = i;
            }
        }
        if (!best || visits > best->visits || (visits == best->visits && edge->total > best->total)) {
            best = edge;
            best_index = i;
        }
    }
    if (neural_work) {
        neural_work->trajectory_paths_fingerprint = DigestHash{}(profiled_paths);
        neural_work->root_visits_fingerprint = DigestHash{}(profiled_root_visits);
    }
    if (!best) return false;
    if (grouped) {
        // Choose the policy action by its total visits, then execute its
        // strongest payment edge. The training report uses the same grouping.
        const auto group = std::ranges::max_element(payment_groups, {}, [](const auto& entry) {
            return std::pair{entry.report.visits, entry.report.mean_value};
        });
        best = group->best_edge;
        best_index = group->best_index;
        if (rows) {
            summary.root_actions = static_cast<Word>(payment_groups.size());
            summary.covered_actions = 0;
            for (auto& entry : payment_groups) {
                auto& row = entry.report;
                if (row.visits) {
                    ++summary.covered_actions;
                    row.mean_value /= row.visits;
                }
                rows->push_back(row);
            }
        }
    }
    if (improved_policy) {
        // Calculate at the ungrouped compound-arm level, then marginalize to
        // exactly the existing training rows. No Gumbel/Dirichlet noise in target.
        std::vector<CompletedQArm> arms;
        arms.reserve(root_menu.size());
        for (std::size_t i = 0; i < root_menu.size(); ++i) {
            const auto found = edge_directory.find({0, root_menu[i].key});
            const auto* edge = found == edge_directory.end() ? nullptr : &edges[found->second];
            const int visits = edge ? edge->visits : 0;
            arms.push_back({clean_prior[i], visits ? edge->total / visits : 0., visits});
        }
        const auto probabilities = completed_q_policy(arms, raw_root_value);
        improved_policy->assign(rows->size(), 0.);
        for (std::size_t i = 0; i < root_menu.size(); ++i) {
            const auto& move = root_menu[i];
            std::size_t index = i;
            if (grouped) {
                auto base = group_payments ? move.key : root_view.action(position, move.policy_action());
                base[6] = 0;
                index = payment_rows.at(base);
            }
            improved_policy->at(index) += probabilities[i];
        }
    }
    if (root_scheduler) {
        // Do not replace the surviving compound arm with a visit-count/payment
        // group winner. Root rows, when requested, remain raw visit statistics.
        if (!root_scheduler->done()) return false;
        best_index = root_scheduler->winner();
        best = &edges[edge_directory.at({0, root_menu[best_index].key})];
    }
    if (bounded && rows && exploration && exploration->move_temperature > 0
            && position.fields[turn] <= exploration->temperature_turns && rows->size() > 1) {
        const auto sampled = sample_root_visits(*rows, root_menu[best_index].policy_action(),
                                               config.seed, exploration->move_temperature);
        if (grouped) {
            const auto group = std::ranges::find_if(payment_groups, [&](const auto& entry) {
                return entry.report.action == sampled;
            });
            if (group != payment_groups.end() && group->best_edge) {
                best = group->best_edge;
                best_index = group->best_index;
            }
        } else {
            const auto entry = std::ranges::find(root_menu, sampled, &Candidate::move);
            if (entry != root_menu.end()) {
                const auto found = edge_directory.find({0, entry->key});
                if (found != edge_directory.end() && edges[found->second].visits) {
                    best = &edges[found->second];
                    best_index = static_cast<std::size_t>(entry - root_menu.begin());
                }
            }
        }
    }
    if (adaptive_pick) {
        best_index = *adaptive_pick;
        best = &edges[edge_directory.at({0, root_menu[best_index].key})];
    }
    if (paired_finish) {
        std::optional<std::size_t> challenger;
        const Edge* runner_up = nullptr;
        for (std::size_t i = 0; i < root_menu.size(); ++i) {
            if (i == best_index) continue;
            const auto entry = edge_directory.find({0, root_menu[i].key});
            if (entry == edge_directory.end() || !edges[entry->second].visits) continue;
            const auto& edge = edges[entry->second];
            if (!runner_up || std::pair{edge.visits, edge.total} > std::pair{runner_up->visits, runner_up->total}) {
                runner_up = &edge;
                challenger = i;
            }
        }
        if (challenger) {
            const std::array candidates{best_index, *challenger};
            std::array<double, 2> sums{};
            int pairs_done = 0;
            while (iteration + 2 <= config.iterations
                    && (!choice_budget || total_choices() - initial_choices < choice_budget)
                    && (!deadline || std::chrono::steady_clock::now() < *deadline)) {
                const int sample = pairs_done % world_count;
                auto& world = *worlds[sample];
                const auto key = world.key;
                const auto seed = static_cast<std::uint32_t>(random_word(config.seed ^ 0x7f4a7c15U, pairs_done));
                for (int side = 0; side < 2; ++side) {
                    const int arm = side ^ (pairs_done % 2);
                    const auto& root_move = root_menu[candidates[arm]];
                    const auto move = std::ranges::find(initial_menus[sample], root_move.key, &Candidate::key);
                    if (move == initial_menus[sample].end()) return false;
                    auto previous = code(world.current_decision());
                    if (choice_work) ++choice_work->tree_choices;
                    if (tree_work) ++tree_work->tree_updates;
                    world.apply_legal(move->move);
                    ++advances;
                    for (const auto action : move->continuation) {
                        world.apply_legal(action);
                        ++advances;
                    }
                    continuation.resample(seed);
                    const double score = world.fields[lost_players] ? terminal_reward(world.fields[lost_players], observer)
                        : simulate(world, previous);
                    sums[arm] += score;
                    auto& edge = edges[edge_directory.at({0, move->key})];
                    ++edge.visits;
                    edge.total += score;
                    summary.search.max_undo = std::max(summary.search.max_undo, static_cast<Word>(world.changes.size()));
                    world.restore(0, key);
                    ++iteration;
                }
                ++pairs_done;
            }
            if (pairs_done >= 4 && sums[1] > sums[0]) {
                best_index = *challenger;
                best = runner_up;
            }
            if (rows && pairs_done) {
                for (std::size_t i = 0; i < rows->size(); ++i) {
                    const auto entry = edge_directory.find({0, root_menu[i].key});
                    if (entry != edge_directory.end() && edges[entry->second].visits) {
                        const auto& edge = edges[entry->second];
                        (*rows)[i].visits = edge.visits;
                        (*rows)[i].mean_value = edge.total / edge.visits;
                    }
                }
            }
        }
    }
    if (backend == SearchBackend::ismcts_root_value) {
        // Keep the search and priors identical. Only reconsider the live
        // choice, and only among actions with enough root visits.
        const auto min_visits = std::max(8, (best->visits + 7) / 8);
        for (std::size_t i = 0; i < root_menu.size(); ++i) {
            const auto found = edge_directory.find({0, root_menu[i].key});
            if (found == edge_directory.end()) continue;
            const auto& edge = edges[found->second];
            if (edge.visits < min_visits) continue;
            const double value = edge.total / edge.visits;
            const double best_value = best->total / best->visits;
            if (value > best_value || (value == best_value && edge.visits > best->visits)) {
                best = &edge;
                best_index = i;
            }
        }
    }
    constexpr double delay_tolerance = 0.02;
    if (backend == SearchBackend::ismcts_delay_tiebreak && pass_edge && deferred[best_index]
            && best->visits >= supported_visits && pass_edge->total / pass_edge->visits >= best_supported_mean - delay_tolerance) {
        best = pass_edge;
        best_index = pass_index;
    }
    if (calibration_rows) {
        calibration_rows->clear();
        calibration_rows->reserve(root_menu.size());
        Digest world_digest;
        for (const auto& world : worlds) world_digest.add(Digest{world->key, 0});
        const auto world_fingerprint = world_digest.first ^ std::rotl(world_digest.second, 31);
        for (std::size_t i = 0; i < root_menu.size(); ++i) {
            const auto& move = root_menu[i];
            RootCalibrationRow row{};
            std::copy(move.key.begin(), move.key.end(), row.key);
            auto policy_key = move.key;
            if (grouped) {
                policy_key = group_payments ? move.key : root_view.action(position, move.policy_action());
                policy_key[6] = 0;
            }
            std::copy(policy_key.begin(), policy_key.end(), row.policy_key);
            Digest plan_digest;
            const auto add_move = [&](const PriorityAction& action) {
                for (const auto word : {action.kind, action.card, action.target, action.ability,
                                        action.second_target, action.cost_card}) plan_digest.add(word);
            };
            add_move(move.move);
            for (const auto& action : move.continuation) add_move(action);
            row.plan_fingerprint = plan_digest.first ^ std::rotl(plan_digest.second, 31);
            row.world_fingerprint = world_fingerprint;
            const auto found = edge_directory.find({0, move.key});
            if (found != edge_directory.end()) {
                const auto& edge = edges[found->second];
                row.visits = edge.visits;
                if (edge.visits) row.mean_value = edge.total / edge.visits;
            }
            row.selected = i == best_index;
            row.prior = move.prior;
            row.log_prior = std::log(std::max(static_cast<double>(move.prior), 1e-30));
            row.decision_visits = row.visits;
            row.decision_worlds = -1; // PUCT does not track distinct worlds per edge.
            row.decision_q = row.mean_value;
            if (root_scheduler) {
                const auto& arm = root_scheduler->arm(i);
                row.log_prior = arm.log_prior;
                row.gumbel_noise = arm.noise;
                row.decision_visits = arm.decision_visits;
                row.decision_worlds = std::min(arm.decision_visits, world_count);
                row.decision_q = arm.decision_q;
                row.decision_scale = arm.decision_scale;
                row.decision_score = arm.decision_score;
            }
            calibration_rows->push_back(row);
        }
    }
    const auto& chosen = root_menu[best_index];
    summary.search.choice = chosen.move;
    if (policy_choice) *policy_choice = chosen.policy_action();
    if (plan) {
        plan->assign(1, chosen.move);
        plan->insert(plan->end(), chosen.continuation.begin(), chosen.continuation.end());
        if (staged_combat && combat_plans && combat_declaration(position.current_decision())) {
            auto& world = *worlds.front();
            const auto key = world.key;
            const auto declaration = world.current_decision();
            auto view = initial_views.front();
            auto action = chosen.move;
            std::uint32_t cursor = 0;
            if (choice_work) ++choice_work->tree_choices;
            while (world.current_decision() == declaration && !world.fields[closed]) {
                view.record(world, action, view.action(world, action));
                world.apply_legal(action);
                ++advances;
                if (world.current_decision() != declaration || world.fields[closed]) break;
                view.observe(world);
                collect_menu(menu, world, full_menu);
                identify_menu(menu, world, view);
                if (menu.empty()) return false;
                action = menu[bounded_random(config.seed ^ 0x243f6a88U, cursor, static_cast<Word>(menu.size()))].move;
                const auto node = lookup.find(view.identity(observer));
                int most_visits = 0;
                if (node != lookup.end()) {
                    for (const auto& candidate : menu) {
                        const auto edge = edge_directory.find({node->second, candidate.key});
                        if (edge != edge_directory.end() && edges[edge->second].visits > most_visits) {
                            most_visits = edges[edge->second].visits;
                            action = candidate.move;
                        }
                    }
                }
                plan->push_back(action);
            }
            world.restore(0, key);
        }
    }
    if (reuse) {
        if (reuse_cache) reuse_cache->settings = reuse_settings;
        retain_reuse_hints(history->reuse_hints[observer], reusable_positions, edges, edge_directory, nodes.size(),
                           reuse_cache, reuse_samples, reuse_work);
    }
    if (fresh_world) summary.worlds = iteration;
    summary.search.trajectories = iteration;
    summary.search.advances = static_cast<std::int32_t>(
        std::min<std::int64_t>(advances, std::numeric_limits<std::int32_t>::max()));
    summary.search.nodes = static_cast<Word>(nodes.size());
    summary.mean_value = best->total / best->visits;
    for (std::size_t i = 0; i < nodes.size(); ++i) {
        if (nodes[i].shared) {
            ++result.shared_nodes;
            result.shared_non_root_nodes += i != 0;
        }
        result.opponent_nodes += nodes[i].actor != observer;
    }
    if (rollout_work) *rollout_work = local_work;
    if (tree_work) tree_work->rollout_calls += local_work.runs;
    if (world_work) {
        const auto loads = std::span(world_loads).first(world_count);
        const auto used = std::ranges::count_if(loads, [](int n) { return n > 0; });
        ++world_work->searches;
        world_work->requested_worlds += config.worlds;
        world_work->admitted_worlds += world_count;
        world_work->visited_worlds += used;
        world_work->partial_pool_searches += world_count < config.worlds;
        world_work->unused_pool_searches += used < world_count;
        const auto [low, high] = std::ranges::minmax(loads);
        world_work->min_load_sum += low;
        world_work->max_load_sum += high;
        if (root_scheduler) {
            ++world_work->gumbel_searches;
            world_work->gumbel_menu_arms += root_menu.size();
            for (std::size_t i = 0; i < root_menu.size(); ++i) {
                const auto visits = root_scheduler->arm(i).decision_visits;
                if (!visits) continue;
                ++world_work->gumbel_decision_arms;
                world_work->gumbel_decision_worlds += std::min(visits, world_count);
                world_work->gumbel_decision_slots += world_count;
                world_work->gumbel_full_arms += visits >= world_count;
            }
            const auto selected_visits = root_scheduler->arm(best_index).decision_visits;
            world_work->gumbel_selected_worlds += std::min(selected_visits, world_count);
            world_work->gumbel_selected_slots += world_count;
            world_work->gumbel_selected_full += selected_visits >= world_count;
        }
    }
#ifdef CARDS_P57_PROFILE
    if (p57::active) p57::active->tree_bytes = nodes.capacity()*sizeof(Node)+edges.capacity()*sizeof(Edge);
#endif
    if (expansion_leaf) {
        for (std::size_t i=0;i<expansion_stats.size();++i)
            if (expansion_stats[i]) config.model->expansion_leaf_stats[i].fetch_add(expansion_stats[i],std::memory_order_relaxed);
    }
    if (frontier_limit) {
        frontier_stats[0] = 1;
        if (frontier_stats[1] != frontier_stats[2]+frontier_stats[3]+frontier_stats[4]+frontier_stats[5]+frontier_stats[6])
            return false;
        for (std::size_t i=0;i+1<frontier_stats.size();++i)
            config.model->information_frontier_stats[i].fetch_add(frontier_stats[i],std::memory_order_relaxed);
        auto& maximum=config.model->information_frontier_stats.back();
        auto observed=maximum.load(std::memory_order_relaxed);
        while (observed<frontier_stats.back() && !maximum.compare_exchange_weak(
            observed,frontier_stats.back(),std::memory_order_relaxed)) {}
    }
    if (information_expansion) {
        information_expansion_stats[0] = 1;
        information_expansion_stats[1] = nodes.size();
        if (nodes.size() != 1 + information_expansion_stats[2]
                || information_expansion_stats[2] != expansion_stats[1]
                || information_expansion_stats[2] > expansion_stats[0]) return false;
        for (std::size_t i=0;i<information_expansion_stats.size();++i)
            if (information_expansion_stats[i]) config.model->information_expansion_stats[i].fetch_add(
                information_expansion_stats[i],std::memory_order_relaxed);
    }
    // Training observers suppress singleton canonical roots, but the
    // search (including its memo requests) has already completed. Record
    // the same search population as the native match report, independent of
    // export eligibility. Opt-in to avoid changing other benchmark paths.
    if (scope && config.model->account_search_work) {
        const std::array<std::uint64_t,6> work{1,
            static_cast<std::uint64_t>(summary.search.trajectories),
            static_cast<std::uint64_t>(summary.neural_priors),
            static_cast<std::uint64_t>(summary.neural_values),
            static_cast<std::uint64_t>(summary.heuristic_priors),
            static_cast<std::uint64_t>(summary.heuristic_values)};
        for (std::size_t i=0;i<work.size();++i)
            if (work[i]) config.model->search_work_totals[i].fetch_add(work[i],std::memory_order_relaxed);
    }
    output = result;
    return true;
}
}

#ifdef CARDS_P57_PROFILE
extern "C" CARDS_API bool cards_priority_verify_view_transition(
        const PriorityPosition* position, PriorityAction action) noexcept {
    using namespace cards::detail;
    if (!position || !position->legal(action)) return false;
    try {
        auto world = *position;
        InformationView root({}, world.actor());
        root.track_setup = true;
        root.observe(world);
        const auto mark = world.changes.size();
        const auto key = world.key;
        for (int repeat = 0; repeat < 2; ++repeat) {
            auto view = root;
            view.record(world, action, view.action(world, action));
            world.apply_legal(action);
            if (!world.fields[closed]) view.observe_after(world, mark, true);
            world.restore(mark, key);
        }
        return world.key == position->key && world.fields == position->fields;
    } catch (...) {
        return false;
    }
}
#endif

SearchHistory* cards_priority_history_create() noexcept {
    return new (std::nothrow) SearchHistory;
}

std::size_t cards_uct_mast_bucket_count() noexcept {
    return cards::detail::MoveAverages::size;
}

void cards_priority_history_enable_features(SearchHistory* history) noexcept {
    if (history) history->view.track_public_features = true;
}

const PublicHistorySummary* cards_priority_public_history(const SearchHistory* history,
    const PriorityPosition* position) noexcept {
    return history && position && history->matches(*position) && history->view.track_public_features
        ? &history->view.public_features : nullptr;
}

bool cards_priority_can_defer_cast(const PriorityPosition* position, const SearchKnowledge* knowledge,
                                  PriorityAction action) noexcept {
    using namespace cards::detail;
    if (!position || !knowledge || !position->legal(action) || !position->can_probe_delayed_cast(action)) return false;
    try {
        PositionImage image;
        position->export_image(image);
        if (!delay_probe_window(*position, image)) return false;
        sanitize_delay_probe(image, *knowledge);
        return delay_probe(image, action);
    } catch (...) {
        return false;
    }
}

void cards_priority_history_destroy(SearchHistory* history) noexcept {
    delete history;
}

/*!
 * @brief Commit a real game action and update the optional history and player knowledge.
 */
int cards_priority_apply_with_history(PriorityPosition* position, PriorityAction action,
        SearchHistory* history, SearchKnowledge* knowledge, const PositionImage* before, PositionImage* after) noexcept {
    using namespace cards::detail;
    if (!position || !knowledge || !before || !after || before == after) return 0;
    if (!history) {
        if (!cards_priority_apply(position, action)) return 0;
        position->export_image(*after);
        cards_priority_update_knowledge(knowledge, before, action, after);
        return 1;
    }

    if (!position->legal(action)) return 0;
    const auto previous_knowledge = *knowledge;
    const bool continuing = history->matches(*position);
    const bool observable = can_observe_history(*position);
    const bool new_anchor = can_anchor_history(*position)
        && (!continuing || !history->anchored || history->size == history_length);
    const auto prior = continuing ? history->view.prefix() : RecallPrefix{};
    auto view = continuing ? history->view : InformationView(previous_knowledge, no_target);
    if (new_anchor || !continuing) {
        view = InformationView(previous_knowledge, no_target);
        view.track_public_features = history->view.track_public_features;
        if (continuing && view.track_public_features) view.public_features = history->view.public_features;
        view.inherit(prior, no_target);
        if (observable) view.observe(*position);
    }
    RecordedMove step{};
    if (observable) {
        const auto key = view.action(*position, action);
        step = {position->actor(), key, InformationView::announcement(action, key), {}, {}};
        view.record(*position, action, key);
    }
    const auto mark = position->changes.size();
    const auto before_key = position->key;
    try {
        position->apply_legal(action);
    } catch (...) {
        position->restore(mark, before_key);
        return 0;
    }
    position->export_image(*after);
    cards_priority_update_knowledge(knowledge, before, action, after);
    const bool next_observable = can_observe_history(*position);
    if (next_observable) view.observe(*position);

    if (new_anchor) {
        history->anchor_sampling_seeds = {};
        history->anchor = *before;
        history->anchor_knowledge = previous_knowledge;
        history->anchor_prefix = prior;
        history->size = 0;
    }
    history->anchored = observable && next_observable
        && (new_anchor || (continuing && history->anchored && history->size < history_length));
    if (history->anchored) {
        step.next = {view.identity(0), view.identity(1)};
        step.draw = draw_step(*before, action, *after);
        history->moves[history->size++] = step;
    }
    if (history->reuse_enabled) {
        if (!continuing || !observable || !next_observable) {
            history->reuse_paths = {};
            for (auto& hints : history->reuse_hints) hints.clear();
        } else {
            for (Word actor = 0; actor < 2; ++actor) {
                record_reuse_action(history->reuse_paths[actor], actor, step.actor, step.own_action, step.public_action);
            }
        }
    }
    if (history->reuse_stats_enabled) {
        const bool changed = !continuing || !observable || !next_observable
            || invalidates_reuse_stats(*before, *after, action, previous_knowledge, *knowledge);
        for (Word seat = 0; seat < 2; ++seat) {
            if (changed || previous_knowledge.library_top[seat] != knowledge->library_top[seat]
                    || previous_knowledge.library_bottom[seat] != knowledge->library_bottom[seat]) {
                history->reuse_stats[seat].nodes.clear();
            }
        }
    }
    history->view = view;
    history->position = position;
    history->position_key = position->key;
    return 1;
}

int cards_priority_information_search(const PriorityPosition* position, const SampledSearchConfig* config,
                                      InformationSearchResult* output) noexcept {
    if (!position || !config || !output || !cards::detail::valid_sampled_search_config(*config)) return 0;
    try {
        return cards::detail::information_search(*position, *config, *output, nullptr);
    } catch (...) {
        return 0;
    }
}

int cards_priority_belief_report(const PriorityPosition* position, const SampledSearchConfig* config,
        SearchBackend backend, std::int32_t tracked_definition, SampledSearchResult* output, BeliefDiagnostics* diagnostics) noexcept {
    using namespace cards::detail;
    if (!position || !config || !output || !diagnostics || !valid_sampled_search_config(*config)
            || (backend != SearchBackend::ismcts && backend != SearchBackend::ismcts_shuffled_worlds
                && !current_belief_backend(backend))
            || tracked_definition < 0 || tracked_definition >= static_cast<Word>(CardKind::count)) return 0;
    try {
        InformationSearchResult result{};
        BeliefDiagnostics profile{};
        if (!information_search(*position, *config, result, nullptr, backend, nullptr, &profile, tracked_definition)) return 0;
        *output = result.summary;
        *diagnostics = profile;
        return 1;
    } catch (...) {
        return 0;
    }
}

int cards_priority_compare_root_pair(const PriorityPosition* position, const SampledSearchConfig* config,
        SearchBackend backend, const PriorityAction* actions, std::int32_t tracked_definition, PairedRootResult* output) noexcept {
    using namespace cards::detail;
    if (!position || !config || !actions || !output || !valid_sampled_search_config(*config)
            || config->model || (backend != SearchBackend::ismcts && !current_belief_backend(backend))
            || config->iterations % 2 || config->iterations / 2 < config->worlds
            || tracked_definition < 0 || tracked_definition >= static_cast<Word>(CardKind::count)
            || !position->legal(actions[0]) || !position->legal(actions[1])) return 0;
    try {
        InformationSearchResult search{};
        PairedRootResult result{};
        PairedRootProbe probe{std::span<const PriorityAction, 2>(actions, 2), result};
        if (!information_search(*position, *config, search, nullptr, backend, nullptr, nullptr, tracked_definition, &probe)) return 0;
        *output = result;
        return 1;
    } catch (...) {
        return 0;
    }
}

int cards_priority_trace_greedy_playout(const PriorityPosition* position, const SampledSearchConfig* config,
    GreedyTraceObserver observer, void* context, SampledSearchResult* output) noexcept {
    using namespace cards::detail;
    if (!position || !config || !observer || !output || !valid_sampled_search_config(*config)) return 0;
    try {
        InformationSearchResult result{};
        GreedyPlayoutTrace trace{observer, context};
        if (!information_search(*position, *config, result, nullptr, SearchBackend::ismcts_greedy_playout,
                                nullptr, nullptr, 0, nullptr, &trace)) return 0;
        *output = result.summary;
        return 1;
    } catch (...) {
        return 0;
    }
}

int cards_priority_rollout_report(const PriorityPosition* position, const SampledSearchConfig* config,
    SearchBackend backend, SampledSearchResult* output, RolloutStatistics* work) noexcept {
    using namespace cards::detail;
    if (!position || !config || !output || !work || !final_leaf_backend(backend)
            || !valid_sampled_search_config(*config)) return 0;
    try {
        InformationSearchResult result{};
        if (!information_search(*position, *config, result, nullptr, backend, nullptr, nullptr, 0, nullptr,
                                nullptr, work)) return 0;
        *output = result.summary;
        return 1;
    } catch (...) {
        return 0;
    }
}

int cards_priority_rollout_kernel(const PriorityPosition* position, SearchBackend backend, std::uint32_t seed,
    std::int32_t repeats, RolloutStatistics* work) noexcept {
    using namespace cards::detail;
    const auto options = rollout_options(backend);
    if (!position || !work || !final_leaf_backend(backend) || backend == SearchBackend::ismcts_uct_mast_frozen
            || !options.steps || repeats < 1
            || position->fields[closed]) return 0;
    try {
        auto world = *position;
        const auto observer = world.actor();
        RolloutEvaluator evaluator(options, seed);
        RolloutStatistics counts{};
        for (int repeat = 0; repeat < repeats; ++repeat) evaluator.run(world, observer, counts);
        *work = counts;
        return 1;
    } catch (...) {
        return 0;
    }
}
