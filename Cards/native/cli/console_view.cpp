/*!
 * @file console_view.cpp
 * @brief Render visible game state and the action being built in the terminal.
 * The view reads evaluated characteristics from the rules engine and scopes private cards to the viewer.
 */
#include "console.hpp"
#include "../rules/card_rules.hpp"

#include <algorithm>
#include <array>
#include <ostream>

namespace cards::cli {
static int visible_kind(const CardRow& row) noexcept { return row.copied_kind ? row.copied_kind : row.kind; }

/*!
 * @brief Render a legal action for the terminal menu.
 */
void write_action(std::ostream& out, const PositionImage& image, PriorityAction action) {
    const auto kind = static_cast<ActionKind>(action.kind);
    switch (kind) {
    case ActionKind::pass: out << "Pass"; return;
    case ActionKind::play_land: out << "Play "; break;
    case ActionKind::cast: out << "Cast "; break;
    case ActionKind::skip_combat_card: out << "Skip "; break;
    case ActionKind::attack: out << "Attack with "; break;
    case ActionKind::block: out << "Block with "; break;
    case ActionKind::assign_damage: out << "Assign " << action.target << " damage to "; break;
    case ActionKind::discard: out << "Discard "; break;
    case ActionKind::sacrifice: out << "Sacrifice "; break;
    case ActionKind::choose_starter:
        out << "Player " << action.target - first_player_target + 1 << " plays first";
        return;
    case ActionKind::keep: out << "Keep hand"; return;
    case ActionKind::mulligan: out << "Take a mulligan"; return;
    case ActionKind::put_on_bottom: out << "Put on bottom "; break;
    case ActionKind::tap_mana: out << "Tap for mana "; break;
    case ActionKind::concede: out << "Concede"; return;
    case ActionKind::activate: out << "Activate "; break;
    case ActionKind::order_trigger: out << "Put trigger on stack for "; break;
    case ActionKind::scry_keep: out << "Keep on top "; break;
    case ActionKind::scry_bottom: out << "Put on bottom "; break;
    case ActionKind::accept_effect: out << "Use optional effect of "; break;
    case ActionKind::decline_effect: out << "Decline optional effect of "; break;
    case ActionKind::target_trigger: case ActionKind::bind_spell_target: out << "Choose target for "; break;
    case ActionKind::choose_entry_attachment: out << "Choose a permanent to enchant with "; break;
    case ActionKind::choose_entry_copy: out << "Choose a permanent to copy for "; break;
    case ActionKind::choose_replacement:
        out << "Apply replacement " << action.target + 1 << " to "; break;
    case ActionKind::order_zone_move: out << "Process the zone change of "; break;
    case ActionKind::order_damage_packet: case ActionKind::order_player_damage:
        out << "Order damage from ";
        write_target(out, image, kind == ActionKind::order_damage_packet ? action.second_target : action.card);
        out << " to ";
        write_target(out, image, action.target);
        return;
    case ActionKind::accept_replacement:
    case ActionKind::decline_replacement:
        out << (kind == ActionKind::accept_replacement ? "Accept" : "Decline")
                  << " replacement " << action.target + 1 << " for ";
        break;
    case ActionKind::scry_order: {
        std::array<int, cards_capacity> viewed{};
        std::array<int, cards_capacity> permutation{};
        const int count = image.decision_remaining;
        int card = action.card;
        for (int i = 0; i < count; ++i) {
            viewed[i] = card;
            permutation[i] = i;
            card = image.cards[card].next_in_library;
        }
        for (int rank = action.target / (count + 1); rank > 0; --rank) {
            std::next_permutation(permutation.begin(), permutation.begin() + count);
        }
        const auto print_names = [&](int first, int last) {
            for (int i = first; i < last; ++i) {
                const int slot = viewed[permutation[i]];
                out << ' ' << cards::names[visible_kind(image.cards[slot]) - 1] << " #" << slot;
            }
        };
        const int top = action.target % (count + 1);
        out << "Scry top:";
        print_names(0, top);
        out << " | bottom:";
        print_names(top, count);
        return;
    }
    }
    if (action.card == no_target && image.replacement.player_event == PlayerEvent::draw) {
        out << "draw by player " << image.replacement.actor + 1;
        return;
    }
    write_target(out, image, action.card);
    if (kind == ActionKind::activate) {
        out << " [" << cards::activation_index(action.ability) + 1 << ": ";
        write_ability(out, image, action);
        out << ']';
    }
    if (kind == ActionKind::cast && cards::cast_mode(action.ability)) {
        out << " [";
        write_mode(out, image, action);
        out << ']';
    }
    if (kind == ActionKind::cast || kind == ActionKind::activate) {
        out << " [cost before modifiers: ";
        write_payment(out, image, action);
        out << ']';
    }
    if (kind == ActionKind::assign_damage || kind == ActionKind::choose_replacement
            || kind == ActionKind::accept_replacement || kind == ActionKind::decline_replacement) {
        if (image.replacement.player_event == PlayerEvent::damage) {
            const auto target = image.replacement.damage_target - 1;
            out << " (" << image.replacement.event_amount << " damage to ";
            write_target(out, image, target);
            out << ')';
        }
        return;
    }
    if (kind == ActionKind::order_trigger) {
        out << " (ability " << image.pending[action.target].ability + 1 << ")";
        return;
    }
    if (action.target != no_target) {
        out << " -> ";
        write_target(out, image, action.target);
    }
    if (action.second_target != no_target) {
        out << ", ";
        write_target(out, image, action.second_target);
    }
    if (action.cost_card != no_target) {
        out << (kind == ActionKind::cast ? " | discard " : " | sacrifice ");
        write_target(out, image, action.cost_card);
    }
}

bool private_choice(PriorityAction choice) noexcept {
    const auto kind = static_cast<ActionKind>(choice.kind);
    return kind == ActionKind::scry_keep || kind == ActionKind::scry_bottom || kind == ActionKind::scry_order
        || kind == ActionKind::discard || kind == ActionKind::put_on_bottom;
}

std::string_view card_name(const PositionImage& image, int slot) noexcept {
    const int kind = slot >= 0 && slot < image.card_count ? visible_kind(image.cards[slot]) : 0;
    return valid_definition(kind) ? names[kind - 1] : std::string_view{"departed card"};
}

void write_target(std::ostream& out, const PositionImage& image, int target) {
    if (target == no_target) out << "none";
    else if (target == first_player_target || target == first_player_target + 1) {
        out << "player " << target - first_player_target + 1;
    } else {
        out << '#' << target << ' ' << card_name(image, target);
    }
}

namespace {
void mana_cost(std::ostream& out, ManaCost mana, int extra = 0, int life = 0) {
    bool any = mana.generic || extra || life;
    if (mana.generic || extra) out << '{' << mana.generic + extra << '}';
    for (int c = 0; c < color_count; ++c) {
        for (int n = 0; n < mana.required(c); ++n) {
            out << '{' << "WUBRG"[c] << '}';
            any = true;
        }
    }
    if (life) out << ' ' << life << " life";
    if (!any) out << "{0}";
}

constexpr std::array phases{"Isolated", "", "Upkeep", "Draw", "First main", "Beginning of combat",
    "Declare attackers", "", "Declare blockers", "", "First-strike damage", "Combat damage",
    "End of combat", "Second main", "End step", "Cleanup", "Pregame"};
constexpr std::array zones{"absent", "library", "hand", "battlefield", "stack", "graveyard", "exile"};
constexpr std::array keywords{
    std::pair{flying, "flying"}, std::pair{reach, "reach"}, std::pair{vigilance, "vigilance"},
    std::pair{haste, "haste"}, std::pair{first_strike, "first strike"}, std::pair{double_strike, "double strike"},
    std::pair{deathtouch, "deathtouch"}, std::pair{trample, "trample"}, std::pair{lifelink, "lifelink"},
    std::pair{defender, "defender"}, std::pair{unblockable, "unblockable"}, std::pair{indestructible, "indestructible"},
    std::pair{hexproof, "hexproof"}, std::pair{cant_block, "can't block"}, std::pair{forced_block, "must be blocked"}};

void write_keywords(std::ostream& out, int flags) {
    for (const auto& [bit, label] : keywords) {
        if (flags & bit) out << " | " << label;
    }
}

std::string_view effect_name(Op op) {
    constexpr std::array labels{"no additional effect", "gain life", "add +1/+1 counters",
        "modify this creature", "scry", "draw cards", "deal damage", "destroy target",
        "move target to another zone", "counter spell and untap", "drain life", "create tokens",
        "create tokens based on graveyard", "create attacking tokens", "modify a group of creatures",
        "return this card", "destroy a group of creatures", "deal damage to a group",
        "damage the event subject", "modify the event creature", "modify target",
        "modify target based on graveyard", "tap enchanted permanent", "tap a group", "put counters on a group",
        "modify this creature based on lands", "return the dead source", "make a creature deal damage",
        "mill", "return lands", "damage based on lands", "fight", "force discard", "force sacrifice",
        "make both players lose life", "destroy permanent", "change control", "apply a continuous effect"};
    static_assert(labels.size() == static_cast<std::size_t>(Op::apply_layers) + 1);
    return labels[static_cast<std::size_t>(op)];
}
}

void write_ability(std::ostream& out, const PositionImage& image, PriorityAction action) {
    const auto& ability = definition(visible_kind(image.cards[action.card])).activations[activation_index(action.ability)];
    if (ability.tap) out << "tap, ";
    if (ability.mana) out << "produce " << "WUBRG"[static_cast<int>(ability.mana.color)] << " mana";
    else out << effect_name(ability.command.op);
}

void write_mode(std::ostream& out, const PositionImage& image, PriorityAction action) {
    const auto& def = definition(visible_kind(image.cards[action.card]));
    if (def.has_target_range()) {
        out << def.selected_target_count(action.ability) << " targets";
    } else {
        bool first = true;
        def.for_each_selected_mode(action.ability, [&](const SpellMode& mode, int) {
            if (!first) out << " + ";
            first = false;
            out << mode.name;
        });
    }
}

void write_payment(std::ostream& out, const PositionImage& image, PriorityAction action) {
    const auto& def = definition(visible_kind(image.cards[action.card]));
    const bool cast = action.kind == static_cast<int>(ActionKind::cast);
    const auto* ability = cast ? nullptr : &def.activations[activation_index(action.ability)];
    const auto forms = cast ? def.payments : ability->payments;
    const int payment = cast ? cast_payment(action.ability) : activation_payment(action.ability);
    const int x = payment_x(payment);
    const auto base = cast ? ManaCost{def.color, def.colored_cost, def.generic_cost, def.extra_mana} : ability->cost;
    if (forms.empty()) {
        mana_cost(out, base);
    } else {
        const auto& form = forms[payment_form(payment)];
        mana_cost(out, form.mana, form.generic_per_x * x, form.life);
        if (form.generic_per_x || x) out << " (X=" << x << ')';
    }
}

std::vector<int> scry_cards(const PositionImage& image, int viewer) {
    std::vector<int> cards;
    for (int slot = image.library_top[viewer]; static_cast<int>(cards.size()) < image.decision_remaining
             && slot >= 0 && slot < image.card_count; slot = image.cards[slot].next_in_library) {
        cards.push_back(slot);
    }
    return cards;
}

ConsoleView::ConsoleView(std::ostream& out, const PriorityPosition* position, const PositionImage& image,
                         int viewer, std::span<const PriorityAction> actions)
    : out_(out), position_(position), image_(image), viewer_(viewer), actions_(actions) {
    if (image_.decision == static_cast<int>(Decision::scry) && !image_.replacement.decision
            && (!position_ || cards_priority_actor(position_) == viewer_)) scry_ = scry_cards(image_, viewer_);
}

bool ConsoleView::visible(int slot) const noexcept {
    if (slot < 0 || slot >= image_.card_count || !image_.cards[slot].kind) return false;
    const auto& row = image_.cards[slot];
    switch (static_cast<Zone>(row.zone)) {
    case Zone::hand: return row.owner == viewer_;
    case Zone::library: return std::ranges::find(scry_, slot) != scry_.end();
    case Zone::absent: return false;
    default: return true;
    }
}

void ConsoleView::permanent(int slot) const {
    write_target(out_, image_, slot);
    const auto& row = image_.cards[slot];
    TriggerFacts stats{};
    if (cards_priority_permanent_facts(position_, slot, &stats)) {
        if (stats.types & creature_type) out_ << ' ' << stats.power << '/' << stats.toughness;
        if (stats.counters) out_ << " | +1/+1 counters " << stats.counters;
        if (stats.damage) out_ << " | damage " << stats.damage;
        write_keywords(out_, stats.keywords);
    }
    if (row.tapped) out_ << " | tapped";
    if (row.attached_to != no_target) {
        out_ << " | attached to ";
        write_target(out_, image_, row.attached_to);
    }
    out_ << '\n';
}

void ConsoleView::zone(std::string_view label, Zone zone, int who) const {
    out_ << label << '\n';
    bool any = false;
    for (int slot = 0; slot < image_.card_count; ++slot) {
        const auto& row = image_.cards[slot];
        const int owner = zone == Zone::battlefield ? row.owner ^ row.control_changed : row.owner;
        if (owner != who || row.zone != static_cast<int>(zone) || !visible(slot)) continue;
        any = true;
        out_ << "  ";
        if (zone == Zone::battlefield) permanent(slot);
        else {
            write_target(out_, image_, slot);
            out_ << '\n';
        }
    }
    if (!any) out_ << "  (empty)\n";
}

void ConsoleView::hand() const { zone("Your hand:", Zone::hand, viewer_); }

void ConsoleView::public_zones(Zone zone) const {
    const bool graveyard = zone == Zone::graveyard;
    this->zone(graveyard ? "Your graveyard" : "Your exile", zone, viewer_);
    this->zone(graveyard ? "Opponent graveyard" : "Opponent exile", zone, 1 - viewer_);
}

void ConsoleView::stack() const {
    out_ << "Stack (top first)\n";
    if (!image_.stack_size) out_ << "  (empty)\n";
    for (int i = image_.stack_size - 1; i >= 0; --i) {
        const auto& row = image_.stack[i];
        const auto kind = static_cast<StackKind>(row.kind);
        out_ << "  ";
        if (visible(row.card) && (kind == StackKind::spell || image_.cards[row.card].revision == row.source_revision)) {
            write_target(out_, image_, row.card);
        } else if (valid_definition(row.source_facts.kind)) {
            out_ << names[row.source_facts.kind - 1];
        } else {
            out_ << "departed source";
        }
        if (kind != StackKind::spell) out_ << (kind == StackKind::triggered ? " (trigger)" : " (ability)");
        for (const auto& [target, revision] : {std::pair{row.target, row.target_revision},
                                               std::pair{row.second_target - 1, row.second_revision}}) {
            if (target == no_target) continue;
            out_ << " -> ";
            if (target >= first_player_target || (visible(target) && image_.cards[target].revision == revision)) {
                write_target(out_, image_, target);
            } else {
                out_ << "departed target";
            }
        }
        out_ << '\n';
    }
}

void ConsoleView::combat() const {
    out_ << "Combat\n";
    bool any = false;
    for (int attacker = 0; attacker < image_.card_count; ++attacker) {
        const auto& row = image_.cards[attacker];
        if (row.zone != static_cast<int>(Zone::battlefield) || !(row.combat_flags & CombatFlag::attacking)) continue;
        any = true;
        out_ << "  ";
        write_target(out_, image_, attacker);
        bool paired = false;
        for (int blocker = 0; blocker < image_.card_count; ++blocker) {
            if (image_.cards[blocker].zone != static_cast<int>(Zone::battlefield)
                    || image_.cards[blocker].blocking_card != attacker + 1) continue;
            out_ << (paired ? ", " : " <- ");
            write_target(out_, image_, blocker);
            paired = true;
        }
        if (!paired && (row.combat_flags & CombatFlag::blocked)) out_ << " (blocked)";
        out_ << '\n';
    }
    if (!any) out_ << "  (no attackers)\n";
}

void ConsoleView::status() const {
    const auto phase = static_cast<Phase>(image_.phase);
    out_ << '\n';
    if (phase == Phase::pregame) out_ << "Pregame\n";
    else out_ << "Turn " << image_.turn << " | " << phases[image_.phase]
              << " | " << (image_.active == viewer_ ? "your turn" : "opponent's turn") << '\n';
    for (const int who : {viewer_, 1 - viewer_}) {
        int hand = 0, library = 0;
        for (int slot = 0; slot < image_.card_count; ++slot) {
            const auto& row = image_.cards[slot];
            if (!row.kind || row.owner != who) continue;
            hand += row.zone == static_cast<int>(Zone::hand);
            library += row.zone == static_cast<int>(Zone::library);
        }
        out_ << (who == viewer_ ? "You" : "Opponent") << " | life " << image_.life[who]
             << " | hand " << hand << " | library " << library << " | mana";
        bool any = false;
        for (int c = 0; c < color_count; ++c) {
            if (!image_.mana[c][who]) continue;
            out_ << ' ' << image_.mana[c][who] << "WUBRG"[c];
            any = true;
        }
        if (!any) out_ << " (empty)";
        out_ << '\n';
    }
    if (phase != Phase::pregame) {
        zone("Your battlefield", Zone::battlefield, viewer_);
        zone("Opponent battlefield", Zone::battlefield, 1 - viewer_);
        if (image_.stack_size) stack();
        if (phase >= Phase::declare_attackers && phase <= Phase::end_combat) combat();
    }
    hand();
    if (!scry_.empty()) looked_at();
}

void ConsoleView::inspect(int slot) const {
    write_target(out_, image_, slot);
    const auto& row = image_.cards[slot];
    const auto& def = definition(visible_kind(row));
    TriggerFacts stats{};
    const bool live = cards_priority_permanent_facts(position_, slot, &stats);
    const int types = live ? stats.types : printed_permanent_types(def);
    out_ << " | " << zones[row.zone];
    if (types & creature_type) out_ << " creature";
    if (types & land_type) out_ << " land";
    if (types & artifact_type) out_ << " artifact";
    if (types & enchantment_type) out_ << " enchantment";
    if (!types) out_ << (def.instant ? " instant" : " sorcery");
    if (!def.land() && !def.token) {
        out_ << " | printed cost ";
        mana_cost(out_, {def.color, def.colored_cost, def.generic_cost, def.extra_mana});
    }
    out_ << '\n';
    if (live) {
        out_ << "  ";
        permanent(slot);
    } else if (types & creature_type) {
        out_ << "  " << static_cast<int>(def.power) << '/' << static_cast<int>(def.toughness);
        write_keywords(out_, def.keywords);
        out_ << '\n';
    }
    if (def.immediate.op != Op::none) out_ << "  Spell effect: " << effect_name(def.immediate.op) << '\n';
    if (def.effect == Effect::counter) out_ << "  Spell effect: counter a spell\n";
    for (const auto& mode : def.modes) out_ << "  Mode: " << mode.name << '\n';
    for (const auto& cmd : def.spell_commands) out_ << "  Spell instruction: " << effect_name(cmd.op) << '\n';
    for (const auto& trigger : def.triggers) out_ << "  Triggered effect: " << effect_name(trigger.command.op) << '\n';
    for (std::size_t n = 0; n < def.activations.size(); ++n) {
        out_ << "  Ability " << n + 1 << ": ";
        write_ability(out_, image_, {static_cast<int>(ActionKind::activate), slot, no_target, static_cast<int>(n)});
        out_ << '\n';
    }
    const auto count = std::ranges::count_if(actions_, [&](PriorityAction a) {
        const auto kind = static_cast<ActionKind>(a.kind);
        return a.card == slot && (kind == ActionKind::play_land || kind == ActionKind::cast
            || kind == ActionKind::activate || kind == ActionKind::tap_mana);
    });
    if (count) out_ << "  " << count << " legal play/activation variants at this decision.\n";
}

void ConsoleView::looked_at() const {
    out_ << "Scry cards (top first)\n";
    for (const int slot : scry_) {
        out_ << "  ";
        write_target(out_, image_, slot);
        out_ << '\n';
    }
}

}
