/*!
 * @file main.cpp
 * @brief Run the native executable in automatic or interactive mode.
 */
#include "rules/card_rules.hpp"
#include "deck_list.hpp"
#include "model/encoder.hpp"

#include <algorithm>
#include <array>
#include <charconv>
#include <iostream>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
GameConfig demo_game() {
    GameConfig config{42, no_target, 20, 7, 60, 4, {}, {}, MenuFlag::offer_mana | MenuFlag::offer_concede};
    int next = 0;
    const auto add = [&](int owner, CardKind definition, int count) {
        config.deck_size[owner] += count;
        for (int i = 0; i < count; ++i) config.definitions[next++] = static_cast<int>(definition);
    };
    add(0, CardKind::mountain, 20);
    add(0, CardKind::plains, 16);
    for (const auto card : {CardKind::shock, CardKind::nest_robber, CardKind::fencing_ace,
                           CardKind::serra_angel, CardKind::spiritual_guardian, CardKind::pacifism}) add(0, card, 4);
    add(1, CardKind::island, 18);
    add(1, CardKind::swamp, 26);
    for (const auto card : {CardKind::sworn_guardian, CardKind::typhoid_rats, CardKind::counterspell, CardKind::opt}) add(1, card, 4);
    return config;
}

int visible_kind(const CardRow& row) noexcept { return row.copied_kind ? row.copied_kind : row.kind; }

/*!
 * @brief Render a legal action for the terminal menu.
 */
void write_action(const PositionImage& image, PriorityAction action) {
    const auto kind = static_cast<ActionKind>(action.kind);
    switch (kind) {
    case ActionKind::pass: std::cout << "Pass"; return;
    case ActionKind::play_land: std::cout << "Play "; break;
    case ActionKind::cast: std::cout << "Cast "; break;
    case ActionKind::skip_combat_card: std::cout << "Skip "; break;
    case ActionKind::attack: std::cout << "Attack with "; break;
    case ActionKind::block: std::cout << "Block with "; break;
    case ActionKind::assign_damage: std::cout << "Assign " << action.target << " damage to "; break;
    case ActionKind::discard: std::cout << "Discard "; break;
    case ActionKind::sacrifice: std::cout << "Sacrifice "; break;
    case ActionKind::choose_starter:
        std::cout << "Player " << action.target - first_player_target + 1 << " plays first";
        return;
    case ActionKind::keep: std::cout << "Keep hand"; return;
    case ActionKind::mulligan: std::cout << "Take a mulligan"; return;
    case ActionKind::put_on_bottom: std::cout << "Put on bottom "; break;
    case ActionKind::tap_mana: std::cout << "Tap for mana "; break;
    case ActionKind::concede: std::cout << "Concede"; return;
    case ActionKind::activate: std::cout << "Activate "; break;
    case ActionKind::order_trigger: std::cout << "Put trigger on stack for "; break;
    case ActionKind::scry_keep: std::cout << "Keep on top "; break;
    case ActionKind::scry_bottom: std::cout << "Put on bottom "; break;
    case ActionKind::accept_effect: std::cout << "Use optional effect of "; break;
    case ActionKind::decline_effect: std::cout << "Decline optional effect of "; break;
    case ActionKind::target_trigger: case ActionKind::bind_spell_target: std::cout << "Choose target for "; break;
    case ActionKind::choose_entry_attachment: std::cout << "Choose a permanent to enchant with "; break;
    case ActionKind::choose_entry_copy: std::cout << "Choose a permanent to copy for "; break;
    case ActionKind::choose_replacement:
        std::cout << "Apply replacement " << action.target + 1 << " to "; break;
    case ActionKind::order_zone_move: std::cout << "Process the zone change of "; break;
    case ActionKind::order_damage_packet: {
        const auto describe = [&](int target) {
            if (target >= first_player_target) std::cout << "player " << target - first_player_target + 1;
            else {
                const auto card = visible_kind(image.cards[target]);
                std::cout << (card ? cards::names[card - 1] : "departed card") << " #" << target;
            }
        };
        std::cout << "Order damage from ";
        describe(action.second_target);
        std::cout << " to ";
        describe(action.target);
        return;
    }
    case ActionKind::order_player_damage: std::cout << "Process player damage from "; break;
    case ActionKind::accept_replacement:
    case ActionKind::decline_replacement:
        std::cout << (kind == ActionKind::accept_replacement ? "Accept" : "Decline")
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
                std::cout << ' ' << cards::names[visible_kind(image.cards[slot]) - 1] << " #" << slot;
            }
        };
        const int top = action.target % (count + 1);
        std::cout << "Scry top:";
        print_names(0, top);
        std::cout << " | bottom:";
        print_names(top, count);
        return;
    }
    }
    if (action.card == no_target && image.replacement.player_event == PlayerEvent::draw) {
        std::cout << "draw by player " << image.replacement.actor + 1;
        return;
    }
    const int source_kind = visible_kind(image.cards[action.card]);
    std::cout << (source_kind ? cards::names[source_kind - 1] : "departed card") << " #" << action.card;
    const auto describe_payment = [](const cards::PaymentForm& form, int x) {
        const auto generic = form.mana.generic + form.generic_per_x * x;
        std::cout << " [";
        if (generic) std::cout << '{' << generic << '}';
        constexpr char colors[]{"WUBRG"};
        for (int c = 0; c < color_count; ++c) {
            for (int n = 0; n < form.mana.required(c); ++n) std::cout << '{' << colors[c] << '}';
        }
        if (form.life) std::cout << static_cast<int>(form.life) << " life";
        if (form.generic_per_x) std::cout << ", X=" << x;
        std::cout << ']';
    };
    if (kind == ActionKind::activate) {
        const auto& activation = cards::definition(source_kind).activations[cards::activation_index(action.ability)];
        const auto payment = cards::activation_payment(action.ability);
        if (!activation.payments.empty()) describe_payment(activation.payments[cards::payment_form(payment)], cards::payment_x(payment));
        if (activation.mana) {
            constexpr const char* colors[]{"white", "blue", "black", "red", "green"};
            std::cout << " for " << colors[static_cast<int>(activation.mana.color)] << " mana";
        }
    }
    if (kind == ActionKind::cast) {
        const auto& def = cards::definition(source_kind);
        if (def.has_target_range()) std::cout << " [" << def.selected_target_count(action.ability) << " targets]";
        if (!def.modes.empty()) {
            def.for_each_selected_mode(action.ability, [](const cards::SpellMode& mode, int) {
                std::cout << " [" << mode.name << ']';
            });
        }
        if (!def.payments.empty()) {
            const auto& form = def.payments[cards::payment_form(action.ability)];
            describe_payment(form, cards::payment_x(action.ability));
        }
    }
    if (kind == ActionKind::assign_damage || kind == ActionKind::choose_replacement
            || kind == ActionKind::accept_replacement || kind == ActionKind::decline_replacement) {
        if (image.replacement.player_event == PlayerEvent::damage) {
            const auto target = image.replacement.damage_target - 1;
            std::cout << " (" << image.replacement.event_amount << " damage to ";
            if (target >= first_player_target) std::cout << "player " << image.replacement.actor + 1;
            else std::cout << cards::names[visible_kind(image.cards[target]) - 1] << " #" << target;
            std::cout << ')';
        }
        return;
    }
    if (kind == ActionKind::order_trigger) {
        std::cout << " (ability " << image.pending[action.target].ability + 1 << ")";
        return;
    }
    if (action.target >= first_player_target) {
        std::cout << " on player " << action.target - first_player_target + 1;
    } else if (action.target != no_target) {
        std::cout << " on " << cards::names[visible_kind(image.cards[action.target]) - 1] << " #" << action.target;
    }
    if (action.second_target != no_target) {
        std::cout << ", then " << cards::names[visible_kind(image.cards[action.second_target]) - 1] << " #" << action.second_target;
    }
    if (action.cost_card != no_target) {
        std::cout << " (discard " << cards::names[image.cards[action.cost_card].kind - 1] << " #" << action.cost_card << ')';
    }
}

/*!
 * @brief Render the position using the active viewer's hand and public board information.
 */
void write_human_view(const PositionImage& image) {
    const auto show_zone = [&](const char* label, Zone zone, int owner = no_target) {
        std::cout << label << ':';
        for (int i = 0; i < image.card_count; ++i) {
            const auto& row = image.cards[i];
            if (row.kind && row.zone == static_cast<int>(zone)
                    && (owner == no_target || (zone == Zone::battlefield ? row.owner ^ row.control_changed : row.owner) == owner)) {
                std::cout << " " << cards::names[visible_kind(row) - 1] << " #" << i;
                if (zone == Zone::battlefield && row.tapped) std::cout << " (tapped)";
            }
        }
        std::cout << '\n';
    };
    show_zone("Your hand", Zone::hand, 0);
    if (image.phase == static_cast<int>(Phase::pregame)) return;
    show_zone("Your battlefield", Zone::battlefield, 0);
    show_zone("Opponent battlefield", Zone::battlefield, 1);
    if (image.stack_size) {
        std::cout << "Stack, top first:";
        for (int i = image.stack_size - 1; i >= 0; --i) {
            const auto& item = image.stack[i];
            const auto& source = image.cards[item.card];
            std::cout << ' ' << (source.kind ? cards::names[source.kind - 1] : "departed card");
            if (item.kind != static_cast<int>(StackKind::spell)) std::cout << " (ability)";
        }
        std::cout << '\n';
    }
}

/*!
 * @brief Prompt for a menu entry and return the chosen native action.
 */
bool choose_human(const PositionImage& image, const std::vector<PriorityAction>& actions, PriorityAction& choice) {
    write_human_view(image);
    for (std::size_t i = 0; i < actions.size(); ++i) {
        std::cout << i + 1 << ". ";
        write_action(image, actions[i]);
        std::cout << '\n';
    }
    for (std::string line; std::cout << "> " && std::getline(std::cin, line);) {
        std::size_t used = 0;
        try {
            const auto index = std::stoul(line, &used);
            if (used == line.size() && index > 0 && index <= actions.size()) {
                choice = actions[index - 1];
                return true;
            }
        } catch (const std::logic_error&) {
            // An invalid number asks for another choice.
        }
        std::cout << "Enter an action number.\n";
    }
    return false;
}

/*!
 * @brief Identify choices whose details should be withheld from public output.
 */
bool private_choice(PriorityAction choice) noexcept {
    const auto kind = static_cast<ActionKind>(choice.kind);
    return kind == ActionKind::scry_keep || kind == ActionKind::scry_bottom || kind == ActionKind::scry_order
        || kind == ActionKind::discard || kind == ActionKind::put_on_bottom;
}
}

/*!
 * @brief Parse game and agent settings and dispatch the native match or interactive session.
 */
int main(int argc, char** argv) {
    bool automatic = false;
    auto search_backend = SearchBackend::ismcts;
    auto config = demo_game();
    SampledSearchConfig search_config{0, 4, 128, 8, {}};
    std::unique_ptr<PooledModel, decltype(&cards_pooled_model_destroy)> model(nullptr, cards_pooled_model_destroy);
    int max_turns = 100, max_decisions = 10000;
    const auto read_count = [](std::string_view value, std::string_view name, int minimum, int maximum) {
        int count = 0;
        const auto end = value.data() + value.size();
        const auto parsed = std::from_chars(value.data(), end, count);
        if (parsed.ec != std::errc{} || parsed.ptr != end || count < minimum || count > maximum) {
            throw std::runtime_error(std::string(name) + " must be between "
                + std::to_string(minimum) + " and " + std::to_string(maximum) + ".");
        }
        return count;
    };
    try {
        for (int i = 1; i < argc; ++i) {
            const std::string_view arg(argv[i]);
            if (arg == "--auto") {
                automatic = true;
            } else if (arg == "--decks" && argc - i > 2) {
                cards::load_deck(argv[++i], config, 0);
                cards::load_deck(argv[++i], config, 1);
            } else if (arg == "--seed" && argc - i > 1) {
                const std::string_view value(argv[++i]);
                const auto end = value.data() + value.size();
                const auto parsed = std::from_chars(value.data(), end, config.seed);
                if (parsed.ec != std::errc{} || parsed.ptr != end) throw std::runtime_error("Invalid seed.");
            } else if (arg == "--starting-player" && argc - i > 1) {
                config.starting_player = read_count(argv[++i], "Starting player", 1, 2) - 1;
            } else if (arg == "--max-turns" && argc - i > 1) {
                max_turns = read_count(argv[++i], "Turn limit", 1, std::numeric_limits<int>::max());
            } else if (arg == "--max-decisions" && argc - i > 1) {
                max_decisions = read_count(argv[++i], "Decision limit", 1, std::numeric_limits<int>::max());
            } else if (arg == "--worlds" && argc - i > 1) {
                search_config.worlds = read_count(argv[++i], "Worlds", 0, 64);
            } else if (arg == "--iterations" && argc - i > 1) {
                search_config.iterations = read_count(argv[++i], "Iterations", 1, 1000000);
            } else if (arg == "--depth" && argc - i > 1) {
                search_config.depth = read_count(argv[++i], "Depth", 1, 128);
            } else if (arg == "--settlement-steps" && argc - i > 1) {
                search_config.settlement_steps = read_count(argv[++i], "Settlement steps", 0, 64);
            } else if (arg == "--selection" && argc - i > 1) {
                const std::string_view mode(argv[++i]);
                if (mode == "uct") search_config.selection = SearchSelection::uct;
                else if (mode == "puct") search_config.selection = SearchSelection::uniform_puct;
                else if (mode == "heuristic_puct") search_config.selection = SearchSelection::heuristic_puct;
                else if (mode == "neural_puct") search_config.selection = SearchSelection::neural_puct;
                else throw std::runtime_error("Selection must be uct, puct, heuristic_puct, or neural_puct.");
            } else if ((arg == "--model" || arg == "--pooled-model") && argc - i > 1) {
                model.reset(cards_pooled_model_load(argv[++i]));
                if (!model) throw std::runtime_error("Cannot load the native policy/value model. Export a compatible checkpoint first.");
            } else if (arg == "--search" && argc - i > 1) {
                const std::string_view backend(argv[++i]);
                if (backend == "ismcts") search_backend = SearchBackend::ismcts;
                else if (backend == "pimc") search_backend = SearchBackend::pimc;
                else if (backend == "modular") search_backend = SearchBackend::modular;
                else throw std::runtime_error("Search must be ismcts, pimc, or modular.");
            } else {
                throw std::runtime_error("Unknown or incomplete option: " + std::string(arg));
            }
        }
        if (static_cast<bool>(model) != (search_config.selection == SearchSelection::neural_puct)
                || (model && (search_backend != SearchBackend::ismcts || !search_config.worlds))) {
            throw std::runtime_error("A policy/value model and neural_puct require sampled IS-MCTS.");
        }
        search_config.model = model.get();
        if (model && !cards_native_model_matches_game(model.get(), &config)) {
            throw std::runtime_error("The model's permitted decklists must match both game decks in seat order.");
        }
        if (search_backend != SearchBackend::modular && search_config.iterations < search_config.worlds) {
            throw std::runtime_error("Each sampled world needs at least one iteration.");
        }
        if (search_backend == SearchBackend::modular && search_config.selection != SearchSelection::uct) {
            throw std::runtime_error("Modular uses its own heuristic selection.");
        }
        if (!search_config.worlds && search_config.selection != SearchSelection::uct) {
            throw std::runtime_error("PUCT requires at least one sampled world.");
        }
    } catch (const std::runtime_error& error) {
        std::cerr << error.what() << '\n'
            << "Usage: cards_native [--auto] [--seed N] [--starting-player 1|2] [--max-turns N] [--max-decisions N]"
               " [--worlds N] [--iterations N] [--depth N] [--settlement-steps N]"
               " [--selection uct|puct|heuristic_puct|neural_puct] [--model FILE]"
               " [--search ismcts|pimc|modular] [--decks FIRST SECOND]\n";
        return 2;
    }
    const auto position = std::unique_ptr<PriorityPosition, decltype(&cards_priority_destroy)>(
        cards_start_game(&config), &cards_priority_destroy);
    if (!position) {
        std::cerr << "Cannot start. Each deck needs at least 60 cards and at most four copies of each nonbasic card.\n";
        return 1;
    }
    PositionImage image{};
    cards_priority_image(position.get(), &image);
    const bool track_history = search_backend == SearchBackend::ismcts && search_config.worlds != 0;
    using ModularHandle = std::unique_ptr<ModularPolicy, decltype(&cards_modular_destroy)>;
    std::array policies{ModularHandle(nullptr, cards_modular_destroy), ModularHandle(nullptr, cards_modular_destroy)};
    if (search_backend == SearchBackend::modular) {
        policies[1].reset(cards_modular_create());
        if (automatic) policies[0].reset(cards_modular_create());
        if (!policies[1] || (automatic && !policies[0])) return 1;
    }
    std::unique_ptr<SearchHistory, decltype(&cards_priority_history_destroy)> history(
        track_history ? cards_priority_history_create() : nullptr, &cards_priority_history_destroy);
    if (track_history && !history) return 1;
    search_config.history = history.get();

    std::vector<PriorityAction> actions;
    std::array<int, 2> decisions{};
    while (!image.closed) {
        if (image.turn > max_turns) {
            std::cout << "Turn limit reached.\n";
            return 0;
        }
        const auto actor = cards_priority_actor(position.get());
        if (actor == no_target) return 1;
        if (decisions[actor] >= max_decisions) {
            std::cout << "Decision limit reached.\n";
            return 0;
        }
        actions.resize(cards_priority_actions(position.get(), nullptr, 0));
        if (actions.empty() || cards_priority_actions(position.get(), actions.data(), actions.size()) != actions.size()) {
            return 1;
        }
        PriorityAction choice = actions.front();
        if (actions.size() > 1) {
            const bool setup = image.phase == static_cast<int>(Phase::pregame);
            if (setup) std::cout << "Setup";
            else std::cout << "Turn " << image.turn << ", step " << image.phase;
            std::cout << ", player " << actor + 1 << ", life " << image.life[0] << "-" << image.life[1] << '\n';
            if (automatic || actor == 1) {
                if (policies[actor]) {
                    if (!cards_modular_choose(policies[actor].get(), position.get(), &choice)) {
                        std::cerr << "Native modular policy found no legal action.\n";
                        return 1;
                    }
                } else {
                    const auto backend = search_config.worlds == 0 ? SearchBackend::perfect_information : search_backend;
                    SampledSearchResult result{};
                    if (!cards_priority_choose_search(position.get(), &search_config, backend, &result)) {
                        std::cerr << "Native search rejected the current position.\n";
                        return 1;
                    }
                    ++search_config.seed;
                    choice = result.search.choice;
                }
                if (automatic || !private_choice(choice)) write_action(image, choice);
                else std::cout << "Player " << actor + 1 << " made a private choice.";
                std::cout << '\n';
            } else if (!choose_human(image, actions, choice)) {
                return 0;
            }
        }
        PositionImage next;
        if (!cards_priority_apply_with_history(position.get(), choice, history.get(), &search_config.knowledge,
                                               &image, &next)) return 1;
        ++decisions[actor];
        cards_priority_clear_undo(position.get());
        image = next;
    }

    if (image.closed != static_cast<int>(Stop::loss)) {
        std::cerr << "Simulation stopped before the end of the game.\n";
        return 1;
    }
    if (image.lost_players == 3) std::cout << "Draw\n";
    else std::cout << "Player " << (image.lost_players == 1 ? 2 : 1) << " wins\n";
}
