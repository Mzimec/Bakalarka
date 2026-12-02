/*!
 * @file console.cpp
 * @brief Translate terminal commands into legal native actions.
 * Builder steps narrow the current menu. Only confirmation returns an action to the game loop.
 */
#include "console.hpp"
#include "../rules/card_rules.hpp"

#include <algorithm>
#include <array>
#include <charconv>
#include <cctype>
#include <iomanip>
#include <iostream>
#include <map>
#include <memory>
#include <sstream>
#include <string>

namespace cards::cli {
namespace {
enum class PromptResult { chosen, back, cancelled, quit };

ActionKind kind(PriorityAction action) { return static_cast<ActionKind>(action.kind); }

Decision decision(const PositionImage& image) {
    return static_cast<Decision>(image.replacement.decision ? image.replacement.decision : image.decision);
}

std::string lower(std::string_view input) {
    std::string result(input);
    for (char& ch : result) ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
    return result;
}

std::optional<int> number(std::string_view text) {
    if (text.empty()) return std::nullopt;
    int value;
    const auto end = text.data() + text.size();
    const auto result = std::from_chars(text.data(), end, value);
    if (result.ec == std::errc{} && result.ptr == end && value >= 0) return value;
    return std::nullopt;
}

std::optional<int> slot_number(std::string_view text) {
    if (text.starts_with('#') || text.starts_with('c')) return number(text.substr(1));
    return number(text);
}

bool read_tokens(std::string_view line, std::vector<std::string>& tokens) {
    std::istringstream input{std::string(line)};
    tokens.clear();
    for (input >> std::ws; !input.eof(); input >> std::ws) {
        std::string token;
        if (!(input >> std::quoted(token))) return false;
        tokens.push_back(std::move(token));
    }
    return true;
}

bool mana_action(const PositionImage& image, PriorityAction action) {
    if (kind(action) == ActionKind::tap_mana) return true;
    if (kind(action) != ActionKind::activate) return false;
    const auto& row = image.cards[action.card];
    return static_cast<bool>(definition(row.copied_kind ? row.copied_kind : row.kind)
        .activations[activation_index(action.ability)].mana);
}

bool routine_mana(const PositionImage& image, PriorityAction action) {
    if (!mana_action(image, action)) return false;
    if (kind(action) == ActionKind::tap_mana) return true;
    const auto& row = image.cards[action.card];
    const auto& ability = definition(row.copied_kind ? row.copied_kind : row.kind)
        .activations[activation_index(action.ability)];
    if (!ability.tap || !ability.payments.empty() || ability.cost.generic || action.target != no_target
            || action.cost_card != no_target || ability.command.op != Op::none) return false;
    for (int c = 0; c < color_count; ++c) {
        if (ability.cost.required(c)) return false;
    }
    return true;
}

enum class Step { card, ability, mode, target, second_target, payment, x, cost, amount, order_damage,
                  rule, trigger, starter };
enum class Command { play, activate, tap, attack, block, assign, discard, sacrifice, bottom,
                     target, order, replace, copy, attach, start, keep, mulligan, accept, decline,
                     pass, concede };

struct Spec {
    std::string_view name;
    Command command;
    std::span<const Step> steps;
};

template<Step... Steps>
constexpr std::array<Step, sizeof...(Steps)> sequence{Steps...};

constexpr Spec specs[]{
    {"play", Command::play, sequence<Step::card, Step::mode, Step::target, Step::second_target, Step::payment, Step::x, Step::cost>},
    {"activate", Command::activate, sequence<Step::card, Step::ability, Step::target, Step::payment, Step::x, Step::cost>},
    {"tap", Command::tap, sequence<Step::card, Step::ability, Step::target, Step::payment, Step::x, Step::cost>},
    {"attack", Command::attack, sequence<Step::card>}, {"block", Command::block, sequence<Step::target>},
    {"assign", Command::assign, sequence<Step::amount>}, {"discard", Command::discard, sequence<Step::card>},
    {"sacrifice", Command::sacrifice, sequence<Step::card>}, {"bottom", Command::bottom, sequence<Step::card>},
    {"target", Command::target, sequence<Step::target>}, {"copy", Command::copy, sequence<Step::target>},
    {"attach", Command::attach, sequence<Step::target>}, {"replace", Command::replace, sequence<Step::rule>},
    {"order", Command::order, {}}, {"start", Command::start, sequence<Step::starter>},
    {"keep", Command::keep, {}}, {"mulligan", Command::mulligan, {}}, {"accept", Command::accept, {}},
    {"decline", Command::decline, {}}, {"pass", Command::pass, {}}, {"concede", Command::concede, {}}
};

std::string_view step_name(Step step) {
    constexpr std::string_view names[]{"card", "ability", "mode", "target", "second target", "payment",
        "X", "cost card", "damage amount", "damage source", "replacement", "trigger", "starting player"};
    return names[static_cast<std::size_t>(step)];
}

bool accepts(const PositionImage& image, Command command, PriorityAction action) {
    using enum ActionKind;
    const auto type = kind(action);
    switch (command) {
    case Command::play: return type == cast || type == play_land;
    case Command::activate: return type == activate || type == tap_mana;
    case Command::tap: return mana_action(image, action);
    case Command::attack: return type == attack;
    case Command::block: return type == block;
    case Command::assign: return type == assign_damage;
    case Command::discard: return type == discard;
    case Command::sacrifice: return type == sacrifice;
    case Command::bottom: return type == put_on_bottom || type == scry_bottom;
    case Command::target: return type == bind_spell_target || type == target_trigger;
    case Command::copy: return type == choose_entry_copy;
    case Command::attach: return type == choose_entry_attachment;
    case Command::replace: return type == choose_replacement;
    case Command::order: return type == order_trigger || type == order_zone_move
        || type == order_player_damage || type == order_damage_packet;
    case Command::start: return type == choose_starter;
    case Command::keep: return type == keep || type == scry_keep;
    case Command::mulligan: return type == mulligan;
    case Command::accept: return type == accept_effect || type == accept_replacement;
    case Command::decline: return type == decline_effect || type == decline_replacement;
    case Command::pass: return type == pass || type == skip_combat_card;
    case Command::concede: return type == concede;
    }
    return false;
}

int step_value(Step step, PriorityAction action) {
    const auto type = kind(action);
    const int payment = type == ActionKind::activate ? activation_payment(action.ability)
                                                     : cast_payment(action.ability);
    switch (step) {
    case Step::card: return action.card;
    case Step::ability: return type == ActionKind::activate ? activation_index(action.ability) + 1 : 0;
    case Step::mode: return cast_mode(action.ability);
    case Step::target: case Step::amount: case Step::starter: return action.target;
    case Step::second_target: return action.second_target;
    case Step::payment: return payment_form(payment) + 1;
    case Step::x: return payment_x(payment);
    case Step::cost: return action.cost_card;
    case Step::order_damage: return type == ActionKind::order_damage_packet ? action.second_target : action.card;
    case Step::rule: case Step::trigger: return action.target + 1;
    }
    return 0;
}

bool card_step(Step step) {
    return step == Step::card || step == Step::target || step == Step::second_target
        || step == Step::cost || step == Step::order_damage || step == Step::starter;
}

bool applies(Step step, PriorityAction action) {
    if (card_step(step)) return step_value(step, action) != no_target;
    if (step == Step::mode) return cast_mode(action.ability) != 0;
    if (step == Step::payment || step == Step::x || step == Step::ability) {
        return kind(action) == ActionKind::cast || kind(action) == ActionKind::activate;
    }
    return true;
}

class Prompt {
public:
    Prompt(std::istream& in, std::ostream& out, bool& autopass, const PriorityPosition* position,
           const PositionImage& image, int viewer, std::span<const PriorityAction> actions)
        : in_(in), out_(out), autopass_(autopass), image_(image), viewer_(viewer), actions_(actions),
          view_(out, position, image, viewer, actions) {}

    bool run(std::vector<PriorityAction>& plan);

private:
    bool read(std::string_view label, std::vector<std::string>& tokens);
    bool helper(const std::vector<std::string>& tokens);
    void commands() const;
    void describe_decision() const;
    std::optional<int> find_card(std::string_view value, std::span<const int> slots) const;
    bool matches(Step step, int value, std::string_view input) const;
    void options(Step step, const std::map<int, PriorityAction>& values) const;
    PromptResult build(const Spec& spec, std::span<const std::string> arguments, std::vector<PriorityAction>& plan);
    PromptResult bind_targets(PriorityAction opening, int count, std::vector<PriorityAction>& plan);
    PromptResult confirm(PriorityAction action, std::span<const PriorityAction> bindings = {});
    PromptResult confirm_input();
    std::optional<PriorityAction> scry(std::span<const std::string> arguments) const;
    std::vector<PriorityAction> declare_combat(bool attack, std::span<const std::string> arguments) const;

    std::istream& in_;
    std::ostream& out_;
    bool& autopass_;
    const PositionImage& image_;
    int viewer_;
    std::span<const PriorityAction> actions_;
    ConsoleView view_;
};

bool Prompt::read(std::string_view label, std::vector<std::string>& tokens) {
    for (std::string line; out_ << label << std::flush, std::getline(in_, line);) {
        if (read_tokens(line, tokens)) {
            if (!tokens.empty()) tokens.front() = lower(tokens.front());
            return true;
        }
        out_ << "Unclosed quoted name.\n";
    }
    return false;
}

std::optional<int> Prompt::find_card(std::string_view value, std::span<const int> slots) const {
    std::optional<int> match;
    const auto id = slot_number(value);
    const auto name = lower(value);
    for (const int slot : slots) {
        if (!view_.visible(slot) || (id ? slot != *id : lower(card_name(image_, slot)) != name)) continue;
        if (match) return std::nullopt;
        match = slot;
    }
    return match;
}

bool Prompt::matches(Step step, int value, std::string_view input) const {
    if (!card_step(step)) return number(input) == value;
    if (value == no_target) return input == "-" || lower(input) == "none";
    if (value == first_player_target || value == first_player_target + 1) {
        const auto who = lower(input);
        return (value == first_player_target + viewer_ ? who == "self" || who == "you" : who == "opponent")
            || number(who) == value - first_player_target + 1;
    }
    return slot_number(input) == value || (view_.visible(value) && lower(card_name(image_, value)) == lower(input));
}

void Prompt::commands() const {
    out_ << "Commands now:";
    for (const auto& spec : specs) {
        if (std::ranges::any_of(actions_, [&](PriorityAction a) { return accepts(image_, spec.command, a); })) {
            out_ << ' ' << spec.name;
        }
    }
    if (decision(image_) == Decision::scry && image_.decision_remaining > 1) out_ << " scry";
    out_ << "\n";
}

void Prompt::describe_decision() const {
    switch (decision(image_)) {
    case Decision::attackers: case Decision::blockers:
        out_ << (decision(image_) == Decision::attackers ? "Declare attacker " : "Declare blocker ");
        write_target(out_, image_, image_.decision_card - 1);
        out_ << " (pass skips this creature if legal).\n";
        break;
    case Decision::combat_damage:
        out_ << "Assign damage to ";
        write_target(out_, image_, image_.decision_card - 1);
        out_ << " (" << image_.decision_remaining << " remaining).\n";
        break;
    case Decision::spell_target:
        out_ << "Choose the next target for ";
        write_target(out_, image_, image_.draft_spell - 1);
        out_ << ".\n";
        break;
    case Decision::discard: case Decision::choose_move:
        out_ << image_.decision_remaining << " selection(s) remaining.\n";
        break;
    case Decision::scry:
        if (image_.decision_remaining > 1) out_ << "Use scry top #ID ... bottom #ID ... in the desired order.\n";
        break;
    default: break;
    }
}

bool Prompt::helper(const std::vector<std::string>& tokens) {
    if (tokens.empty()) return false;
    const auto& cmd = tokens.front();
    if (cmd == "status" || cmd == "hand" || cmd == "stack" || cmd == "combat" || cmd == "graveyard" || cmd == "exile") {
        if (tokens.size() != 1) out_ << "Usage: " << cmd << '\n';
        else if (cmd == "status") { view_.status(); describe_decision(); }
        else if (cmd == "hand") view_.hand();
        else if (cmd == "stack") view_.stack();
        else if (cmd == "combat") view_.combat();
        else view_.public_zones(cmd == "graveyard" ? Zone::graveyard : Zone::exile);
        return true;
    }
    if (cmd == "inspect" || cmd == "info") {
        if (tokens.size() != 2) {
            out_ << "Usage: inspect #ID or inspect \"Card Name\".\n";
        } else {
            std::vector<int> visible;
            for (int slot = 0; slot < image_.card_count; ++slot) {
                if (view_.visible(slot)) visible.push_back(slot);
            }
            if (const auto card = find_card(tokens[1], visible)) view_.inspect(*card);
            else out_ << "Unknown or ambiguous visible card. Use its #ID.\n";
        }
        return true;
    }
    if (cmd == "autopass") {
        if (tokens.size() == 2 && (lower(tokens[1]) == "on" || lower(tokens[1]) == "off")) {
            autopass_ = lower(tokens[1]) == "on";
        } else if (tokens.size() != 1) {
            out_ << "Usage: autopass on | autopass off\n";
            return true;
        }
        out_ << "Autopass " << (autopass_ ? "on" : "off") << '\n';
        return true;
    }
    return false;
}

void Prompt::options(Step step, const std::map<int, PriorityAction>& values) const {
    for (const auto& [value, action] : values) {
        out_ << "  ";
        if (card_step(step)) {
            write_target(out_, image_, value);
            if (value == first_player_target + viewer_) out_ << " (self)";
            else if (value == first_player_target + 1 - viewer_) out_ << " (opponent)";
        } else if (step == Step::trigger || step == Step::rule) {
            out_ << value << " | ";
            write_action(out_, image_, action);
        } else {
            out_ << value;
            if (step == Step::ability) {
                out_ << " | ";
                if (value) write_ability(out_, image_, action);
                else out_ << "tap for mana";
            } else if (step == Step::mode) {
                out_ << " | ";
                write_mode(out_, image_, action);
            } else if (step == Step::payment || step == Step::x) {
                out_ << " | ";
                write_payment(out_, image_, action);
            }
        }
        out_ << '\n';
    }
}

PromptResult Prompt::confirm(PriorityAction action, std::span<const PriorityAction> bindings) {
    out_ << "Ready: ";
    write_action(out_, image_, action);
    for (const auto binding : bindings) {
        out_ << " -> ";
        write_target(out_, image_, binding.target);
    }
    out_ << '\n';
    return confirm_input();
}

PromptResult Prompt::confirm_input() {
    std::vector<std::string> tokens;
    while (read("confirm> ", tokens)) {
        if (helper(tokens)) continue;
        if (tokens.size() == 1) {
            if (tokens.front() == "confirm") return PromptResult::chosen;
            if (tokens.front() == "back") return PromptResult::back;
            if (tokens.front() == "cancel") return PromptResult::cancelled;
            if (tokens.front() == "quit" || tokens.front() == "exit") return PromptResult::quit;
        }
        out_ << "Enter confirm, back or cancel. Helper commands are available here too.\n";
    }
    return PromptResult::quit;
}

PromptResult Prompt::bind_targets(PriorityAction opening, int count, std::vector<PriorityAction>& plan) {
    // Preview only the draft writes. Applying the last binding would pay and cast, so it
    // stays local until confirmation, along with every preceding action in the plan.
    const std::unique_ptr<PriorityPosition, decltype(&cards_priority_destroy)> draft(
        cards_priority_create(&image_), cards_priority_destroy);
    if (!draft || !cards_priority_apply(draft.get(), opening)) {
        out_ << "Cannot open the target builder for this position.\n";
        return PromptResult::cancelled;
    }
    std::vector<PriorityAction> bindings, actions;
    std::vector<std::size_t> marks;
    std::vector<std::string> tokens;
    for (;;) {
        if (static_cast<int>(bindings.size()) == count) {
            const auto result = confirm(opening, bindings);
            if (result == PromptResult::chosen) {
                plan = {opening};
                plan.insert(plan.end(), bindings.begin(), bindings.end());
            }
            if (result != PromptResult::back) return result;
        } else {
            actions.resize(cards_priority_actions(draft.get(), nullptr, 0));
            if (actions.empty() || cards_priority_actions(draft.get(), actions.data(), actions.size()) != actions.size()
                    || std::ranges::any_of(actions, [](auto a) { return kind(a) != ActionKind::bind_spell_target; })) {
                out_ << "No legal continuation for these targets.\n";
                return PromptResult::cancelled;
            }
            std::map<int, PriorityAction> values;
            for (const auto a : actions) values.try_emplace(a.target, a);
            options(Step::target, values);
            const auto label = "target " + std::to_string(bindings.size() + 1) + "/" + std::to_string(count) + "> ";
            if (!read(label, tokens)) return PromptResult::quit;
            if (helper(tokens)) continue;
            const auto input = tokens.size() == 1 ? std::string_view(tokens.front()) : std::string_view{};
            if (input == "quit" || input == "exit") return PromptResult::quit;
            if (input == "cancel") return PromptResult::cancelled;
            if (input != "back") {
                auto match = values.end();
                for (auto it = values.begin(); it != values.end(); ++it) {
                    if (!matches(Step::target, it->first, input)) continue;
                    if (match != values.end()) { match = values.end(); break; }
                    match = it;
                }
                if (match == values.end()) { out_ << "Choose a target above, or use back or cancel.\n"; continue; }
                marks.push_back(cards_priority_mark(draft.get()));
                bindings.push_back(match->second);
                if (static_cast<int>(bindings.size()) < count && !cards_priority_apply(draft.get(), match->second)) {
                    return PromptResult::cancelled;
                }
                continue;
            }
        }
        if (bindings.empty()) return PromptResult::back;
        if (!cards_priority_undo(draft.get(), marks.back())) return PromptResult::cancelled;
        marks.pop_back();
        bindings.pop_back();
    }
}

PromptResult Prompt::build(const Spec& spec, std::span<const std::string> arguments, std::vector<PriorityAction>& plan) {
    std::vector<PriorityAction> legal;
    for (const auto action : actions_) {
        if (accepts(image_, spec.command, action)) legal.push_back(action);
    }
    if (legal.empty()) {
        out_ << "That command has no legal action here.\n";
        return PromptResult::cancelled;
    }
    std::vector<Step> steps(spec.steps.begin(), spec.steps.end());
    if (spec.command == Command::order) {
        switch (decision(image_)) {
        case Decision::trigger_order: steps = {Step::trigger}; break;
        case Decision::replacement_order: steps = {Step::card}; break;
        default: steps = {Step::order_damage, Step::target}; break;
        }
    }
    // Keep only explicit selections. Backtracking also drops all dependent singleton values.
    std::map<std::size_t, int> selected;
    std::size_t argument = 0;
    std::vector<std::string> tokens;
    for (;;) {
        std::vector<PriorityAction> candidates = legal;
        std::map<int, PriorityAction> values;
        std::size_t index = 0;
        for (; index < steps.size(); ++index) {
            const auto step = steps[index];
            if (const auto previous = selected.find(index); previous != selected.end()) {
                std::erase_if(candidates, [&](PriorityAction a) { return step_value(step, a) != previous->second; });
                continue;
            }
            values.clear();
            bool meaningful = false;
            for (const auto action : candidates) {
                meaningful |= applies(step, action);
                values.try_emplace(step_value(step, action), action);
            }
            if (!meaningful) continue;
            if (argument < arguments.size()) {
                const auto input = arguments[argument];
                std::optional<int> match;
                int count = 0;
                for (const auto& [value, action] : values) {
                    if (matches(step, value, input)) { match = value; ++count; }
                }
                if (count == 1) { selected[index] = *match; ++argument; break; }
                if (count > 1 || values.size() > 1 || index == 0) {
                    out_ << "Illegal or ambiguous " << step_name(step) << ". Available values:\n";
                    options(step, values);
                    return PromptResult::cancelled;
                }
            }
            if (values.size() > 1) break;
        }
        if (index < steps.size() && selected.contains(index)) continue;
        if (index == steps.size() && argument < arguments.size()) {
            out_ << "Too many arguments for this action.\n";
            return PromptResult::cancelled;
        }
        if (index == steps.size()) {
            // Different actions must not collapse to the same sequence of builder choices.
            if (std::ranges::any_of(candidates, [&](PriorityAction a) { return a != candidates.front(); })) {
                out_ << "The action needs another binding.\n";
                return PromptResult::cancelled;
            }
            const auto action = candidates.front();
            int bindings = 0;
            if (kind(action) == ActionKind::cast) {
                const auto& card = image_.cards[action.card];
                const auto& def = definition(card.copied_kind ? card.copied_kind : card.kind);
                if (def.uses_target_draft(action.ability)) bindings = def.spell_binding_count(action.ability);
            }
            const auto result = bindings ? bind_targets(action, bindings, plan) : confirm(action);
            if (result == PromptResult::chosen && !bindings) plan = {action};
            if (result != PromptResult::back) return result;
            if (selected.empty()) return PromptResult::cancelled;
            selected.erase(std::prev(selected.end()));
            continue;
        }
        options(steps[index], values);
        const auto label = std::string(spec.name) + "/" + std::string(step_name(steps[index])) + "> ";
        // Inspection does not change the builder's selections.
        for (;;) {
            if (!read(label, tokens)) return PromptResult::quit;
            if (!helper(tokens)) break;
        }
        const auto input = tokens.size() == 1 ? std::string_view(tokens.front()) : std::string_view{};
        if (input == "quit" || input == "exit") return PromptResult::quit;
        if (input == "cancel") return PromptResult::cancelled;
        if (input == "back") {
            if (selected.empty()) return PromptResult::cancelled;
            selected.erase(std::prev(selected.end()));
            continue;
        }
        if (input == "help" || input == "options" || input == "?") {
            out_ << "Choose a value shown above. confirm commits, back revisits a selection, cancel returns to the game prompt.\n";
            continue;
        }
        std::optional<int> match;
        int count = 0;
        for (const auto& [value, action] : values) {
            if (!input.empty() && matches(steps[index], value, input)) { match = value; ++count; }
        }
        if (count == 1) selected[index] = *match;
        else out_ << "Illegal or ambiguous choice. Use the displayed #ID or value.\n";
    }
}

std::optional<PriorityAction> Prompt::scry(std::span<const std::string> arguments) const {
    if (decision(image_) != Decision::scry || image_.decision_remaining <= 1
            || arguments.empty() || lower(arguments.front()) != "top") return std::nullopt;
    auto original = scry_cards(image_, viewer_);
    std::vector<int> order;
    int top = -1;
    for (const auto& arg : arguments.subspan(1)) {
        if (lower(arg) == "bottom" && top == -1) {
            top = static_cast<int>(order.size());
        } else if (const auto slot = find_card(arg, original); slot && std::ranges::find(order, *slot) == order.end()) {
            order.push_back(*slot);
        } else {
            return std::nullopt;
        }
    }
    if (top < 0 || order.size() != original.size()) return std::nullopt;
    std::vector<int> permutation;
    for (std::size_t i = 0; i < original.size(); ++i) permutation.push_back(static_cast<int>(i));
    int rank = 0;
    // Rank permutations of the original positions, independent of the numeric card IDs.
    while (!std::equal(permutation.begin(), permutation.end(), order.begin(),
                       [&](int index, int slot) { return original[index] == slot; })) {
        if (!std::next_permutation(permutation.begin(), permutation.end())) return std::nullopt;
        ++rank;
    }
    const int key = rank * (static_cast<int>(order.size()) + 1) + top;
    for (const auto action : actions_) {
        if (kind(action) == ActionKind::scry_order && action.target == key) return action;
    }
    return std::nullopt;
}

std::vector<PriorityAction> Prompt::declare_combat(bool attack, std::span<const std::string> arguments) const {
    const auto type = attack ? Decision::attackers : Decision::blockers;
    if (decision(image_) != type) return {};
    const bool all = attack && arguments.size() == 1 && lower(arguments.front()) == "all";
    const bool none = arguments.size() == 1 && lower(arguments.front()) == "none";
    std::map<int, int> requested;
    std::vector<int> own, opposing;
    for (int slot = 0; slot < image_.card_count; ++slot) {
        const auto& row = image_.cards[slot];
        if (row.zone != static_cast<int>(Zone::battlefield)) continue;
        if ((row.owner ^ row.control_changed) == viewer_) own.push_back(slot);
        else if (row.combat_flags & CombatFlag::attacking) opposing.push_back(slot);
    }
    if (!all && !none) {
        for (const auto& arg : arguments) {
            const auto divider = arg.find(':');
            const auto source = find_card(std::string_view(arg).substr(0, divider), own);
            if (!source || requested.contains(*source)) return {};
            if (attack) {
                if (divider != std::string::npos) return {};
                requested.emplace(*source, first_player_target + 1 - viewer_);
            } else {
                if (divider == std::string::npos) return {};
                const auto target = find_card(std::string_view(arg).substr(divider + 1), opposing);
                if (!target) return {};
                requested.emplace(*source, *target);
            }
        }
    }

    // Validate the full declaration in the engine before any part reaches live play.
    // In particular, skipping an unlisted blocker can fail if it must block.
    const std::unique_ptr<PriorityPosition, decltype(&cards_priority_destroy)> draft(
        cards_priority_create(&image_), cards_priority_destroy);
    if (!draft) return {};
    auto state = std::make_unique<PositionImage>();
    std::vector<PriorityAction> actions, plan;
    const auto declaration = attack ? ActionKind::attack : ActionKind::block;
    do {
        actions.resize(cards_priority_actions(draft.get(), nullptr, 0));
        if (actions.empty() || cards_priority_actions(draft.get(), actions.data(), actions.size()) != actions.size()) return {};
        const auto entry = requested.find(actions.front().card);
        const auto choice = std::ranges::find_if(actions, [&](PriorityAction a) {
            if (all) return kind(a) == declaration;
            if (entry == requested.end()) return kind(a) == ActionKind::skip_combat_card;
            return kind(a) == declaration && a.target == entry->second;
        });
        if (choice == actions.end() || !cards_priority_apply(draft.get(), *choice)) return {};
        plan.push_back(*choice);
        if (entry != requested.end()) requested.erase(entry);
        cards_priority_image(draft.get(), state.get());
    } while (decision(*state) == type);
    if (!requested.empty()) return {};
    return plan;
}

bool Prompt::run(std::vector<PriorityAction>& plan) {
    view_.status();
    describe_decision();
    commands();
    std::vector<std::string> tokens;
    while (read("you> ", tokens)) {
        if (helper(tokens)) continue;
        auto name = tokens.empty() ? std::string_view("pass") : std::string_view(tokens.front());
        if (name == "quit" || name == "exit") return false;
        if (name == "help" || name == "options" || name == "?") {
            commands();
            out_ << "play or activate starts the builder. Use #IDs or quoted card names.\n"
                 << "Example: play #12 opponent. Use confirm, back, cancel inside the builder.\n"
                 << "attack all | attack none | attack #ID ... | block #blocker:#attacker ... | block none\n"
                 << "block #attacker for the current blocker | assign <damage> | pass (or Enter) | concede | quit\n"
                 << "status | hand | stack | combat | graveyard | exile | inspect <card> | autopass [on|off]\n";
            continue;
        }
        if (name == "cast" || name == "p") name = "play";
        if (name == "a") name = "activate";
        const auto args = std::span<const std::string>(tokens).subspan(tokens.empty() ? 0 : 1);
        // The reference launcher uses these two opening-hand inputs in its smoke test.
        if (decision(image_) == Decision::mulligan && args.empty()) {
            if (name == "1") name = "keep";
            if (name == "2") name = "mulligan";
        }
        const bool block_batch = name == "block" && !args.empty()
            && (lower(args.front()) == "none" || args.front().find(':') != std::string::npos || args.size() > 1);
        if ((name == "attack" && !args.empty()) || block_batch) {
            auto declaration = declare_combat(name == "attack", args);
            if (declaration.empty()) {
                out_ << "Illegal or ambiguous declaration. Use attack #ID ... or block #blocker:#attacker ...\n";
                continue;
            }
            out_ << "Ready:\n";
            for (const auto a : declaration) {
                out_ << "  ";
                write_action(out_, image_, a);
                out_ << '\n';
            }
            const auto result = confirm_input();
            if (result == PromptResult::quit) return false;
            if (result == PromptResult::chosen) { plan = std::move(declaration); return true; }
            continue;
        }
        if (name == "scry") {
            if (const auto selected = scry(args)) {
                const auto result = confirm(*selected);
                if (result == PromptResult::quit) return false;
                if (result == PromptResult::chosen) { plan = {*selected}; return true; }
                continue;
            }
            out_ << "Use scry top #ID ... bottom #ID ... with each looked-at card exactly once.\n";
            continue;
        }
        const auto spec = std::ranges::find_if(specs, [&](const Spec& entry) { return entry.name == name; });
        if (spec == std::end(specs)) {
            out_ << "Unknown command. Type help.\n";
            continue;
        }
        // Passing and keeping an opening hand already express a complete decision.
        if (args.empty() && (spec->command == Command::pass || spec->command == Command::keep
                             || spec->command == Command::mulligan)) {
            const auto found = std::ranges::find_if(actions_, [&](PriorityAction a) { return accepts(image_, spec->command, a); });
            if (found != actions_.end()) { plan = {*found}; return true; }
        }
        const auto result = build(*spec, args, plan);
        if (result != PromptResult::cancelled) return result == PromptResult::chosen;
    }
    return false;
}
}

Console::Console(std::istream& in, std::ostream& out, bool autopass) : in_(in), out_(out), autopass_(autopass) {}

std::optional<PriorityAction> Console::automatic_choice(
    const PositionImage& image, std::span<const PriorityAction> actions) const {
    if (actions.empty()) return std::nullopt;
    if (decision(image) != Decision::priority) {
        return actions.size() == 1 ? std::optional{actions.front()} : std::nullopt;
    }
    if (!autopass_) return std::nullopt;
    std::optional<PriorityAction> pass;
    for (const auto action : actions) {
        if (kind(action) == ActionKind::pass) pass = action;
        else if (kind(action) != ActionKind::concede && (image.stack_size || !routine_mana(image, action))) {
            return std::nullopt;
        }
    }
    return pass;
}

bool Console::choose(const PriorityPosition* position, const PositionImage& image, int viewer,
                     std::span<const PriorityAction> actions, std::vector<PriorityAction>& plan) {
    plan.clear();
    return Prompt(in_, out_, autopass_, position, image, viewer, actions).run(plan);
}

}

