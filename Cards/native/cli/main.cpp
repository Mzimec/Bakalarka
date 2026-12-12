/*!
 * @file main.cpp
 * @brief Run the native executable in automatic or interactive mode.
 *
 * Parses decks, seats and search options, then drives either an automated match or
 * an interactive decision loop. Console rendering and parsing stay at this boundary.
 */
#include "../rules/card_rules.hpp"
#include "console.hpp"
#include "deck_list.hpp"
#include "../model/encoder.hpp"
#include "../ai/cast_scheduler.hpp"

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

}

/*!
 * @brief Parse game and agent settings and dispatch the native match or interactive session.
 *
 * Builds the game and seat configuration from the arguments. Interactive play
 * exports a view at each decision and applies the chosen native action.
 */
int main(int argc, char** argv) {
    bool automatic = false, autopass = true;
    auto search_backend = SearchBackend::ismcts;
    auto config = demo_game();
    SampledSearchConfig search_config{0, 4, 128, 8, {}};
    std::unique_ptr<PooledModel, decltype(&cards_pooled_model_destroy)> model(nullptr, cards_pooled_model_destroy);
    int max_turns = 100, max_decisions = 10000, external_seat = no_target;
    int random_candidates = no_target;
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
            } else if (arg == "--external-seat" && argc - i > 1) {
                external_seat = read_count(argv[++i], "External seat", 1, 2) - 1;
            } else if (arg == "--no-autopass") {
                autopass = false;
            } else if (arg == "--open-lists") {
                config.menu_flags |= MenuFlag::open_decklists;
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
            } else if (arg == "--random-candidates" && argc - i > 1) {
                random_candidates = read_count(argv[++i], "Random candidates", 0, max_ranked_random_candidates);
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
                else if (backend == "uct-uniform") search_backend = SearchBackend::ismcts_terminal_uniform;
                else if (backend == "uct-uniform-mana") search_backend = SearchBackend::ismcts_uct_uniform_mana;
                else if (backend == "uct-combat-ranked") search_backend = SearchBackend::ismcts_uct_ranked_combat;
                else if (backend == "uct-combat-ranked-80") search_backend = SearchBackend::ismcts_uct_ranked_combat_80;
                else if (backend == "uct-ranked-requests") search_backend = SearchBackend::ismcts_uct_ranked_requests;
                else if (backend == "uct-mana-requests") search_backend = SearchBackend::ismcts_uct_mana_requests;
                else if (backend == "ismcts-neural-prior") search_backend = SearchBackend::ismcts_neural_prior;
                else if (backend == "pimc") search_backend = SearchBackend::pimc;
                else if (backend == "modular") search_backend = SearchBackend::modular;
                else if (backend == "ismcts-flat") search_backend = SearchBackend::ismcts_flat;
                else if (backend == "ismcts-widening") search_backend = SearchBackend::ismcts_widening;
                else if (backend == "ismcts-flat-widening") search_backend = SearchBackend::ismcts_flat_widening;
                else if (backend == "ismcts-target-symmetry") search_backend = SearchBackend::ismcts_target_symmetry;
                else if (backend == "ismcts-widening-target-symmetry") search_backend = SearchBackend::ismcts_widening_target_symmetry;
                else if (backend == "ismcts-delay-tiebreak") search_backend = SearchBackend::ismcts_delay_tiebreak;
                else if (backend == "ismcts-delay-prior") search_backend = SearchBackend::ismcts_delay_prior;
                else if (backend == "ismcts-scheduled") search_backend = SearchBackend::ismcts_scheduled;
                else throw std::runtime_error("Unknown search backend.");
            } else {
                throw std::runtime_error("Unknown or incomplete option: " + std::string(arg));
            }
        }
        if (static_cast<bool>(model) != (search_config.selection == SearchSelection::neural_puct)
                || (model && ((search_backend != SearchBackend::ismcts && search_backend != SearchBackend::ismcts_neural_prior)
                              || !search_config.worlds))
                || (!model && search_backend == SearchBackend::ismcts_neural_prior)) {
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
        if ((search_backend == SearchBackend::ismcts_terminal_uniform || search_backend == SearchBackend::ismcts_uct_ranked_combat
                || search_backend == SearchBackend::ismcts_uct_ranked_combat_80
                || search_backend == SearchBackend::ismcts_uct_ranked_requests
                || search_backend == SearchBackend::ismcts_uct_mana_requests
                || search_backend == SearchBackend::ismcts_uct_uniform_mana)
                && (!search_config.worlds || search_config.selection != SearchSelection::uct)) {
            throw std::runtime_error("Uniform rollout backends require sampled worlds and UCT selection.");
        }
        if (random_candidates != no_target && ((search_backend != SearchBackend::ismcts_uct_ranked_requests
                && search_backend != SearchBackend::ismcts_uct_mana_requests) || external_seat != no_target)) {
            throw std::runtime_error("--random-candidates requires uct-ranked-requests or uct-mana-requests in native play.");
        }
        if (!search_config.worlds && search_config.selection != SearchSelection::uct) {
            throw std::runtime_error("PUCT requires at least one sampled world.");
        }
        if (!search_config.worlds && search_backend >= SearchBackend::ismcts_flat) {
            throw std::runtime_error("Flat actions and widening require sampled IS-MCTS.");
        }
    } catch (const std::runtime_error& error) {
        std::cerr << error.what() << '\n'
            << "Usage: cards_native [--auto] [--external-seat 1|2] [--no-autopass] [--open-lists] [--seed N] [--starting-player 1|2] [--max-turns N] [--max-decisions N]"
               " [--worlds N] [--iterations N] [--depth N] [--settlement-steps N] [--random-candidates 0..62]"
               " [--selection uct|puct|heuristic_puct|neural_puct] [--model FILE]"
               " [--search ismcts|ismcts-neural-prior|pimc|modular|ismcts-flat|ismcts-widening|ismcts-flat-widening"
               "|ismcts-target-symmetry|ismcts-widening-target-symmetry|ismcts-delay-tiebreak|ismcts-delay-prior|ismcts-scheduled"
               "|uct-uniform|uct-uniform-mana|uct-combat-ranked|uct-combat-ranked-80|uct-ranked-requests|uct-mana-requests]"
               " [--decks FIRST SECOND]\n";
        return 2;
    }
    if (external_seat != no_target) {
        const auto backend = search_config.worlds == 0 && search_backend != SearchBackend::modular
            ? SearchBackend::perfect_information : search_backend;
        const MatchAgent agent{backend, search_config.selection, search_config.worlds,
            search_config.iterations, search_config.depth, search_config.settlement_steps, model.get()};
        return cards::cli::external_match(config, agent, external_seat, max_turns, max_decisions);
    }
    const auto position = std::unique_ptr<PriorityPosition, decltype(&cards_priority_destroy)>(
        cards_start_game(&config), &cards_priority_destroy);
    if (!position) {
        std::cerr << "Cannot start. Each deck needs at least 60 cards and at most four copies of each nonbasic card.\n";
        return 1;
    }
    PositionImage image{};
    cards_priority_image(position.get(), &image);
    const bool track_history = search_config.worlds
        && (search_backend == SearchBackend::ismcts || search_backend >= SearchBackend::ismcts_flat);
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
    if (model && model->encode_history) cards_priority_history_enable_features(history.get());
    search_config.history = history.get();

    cards::cli::Console console(std::cin, std::cout, autopass);
    if (!automatic) std::cout << "Human seat: Player 1. Type help at any prompt. Autopass "
                              << (autopass ? "on" : "off") << ".\n";
    std::vector<PriorityAction> actions;
    std::vector<PriorityAction> human_plan;
    std::size_t next_human_choice = 0;
    std::array<PriorityAction, spell_binding_capacity + 1> ai_plan;
    std::size_t next_ai_choice = 0, ai_plan_size = 0;
    std::array<cards::detail::CastScheduler, 2> schedulers;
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
        if (!automatic && actor == 0) {
            if (next_human_choice < human_plan.size()) {
                choice = human_plan[next_human_choice++];
                if (std::ranges::find(actions, choice) == actions.end()) {
                    std::cerr << "The confirmed action no longer matches the engine's legal choices.\n";
                    return 1;
                }
            } else if (const auto automatic_action = console.automatic_choice(image, actions)) {
                choice = *automatic_action;
            } else {
                if (!console.choose(position.get(), image, actor, actions, human_plan)) return 0;
                choice = human_plan.front();
                next_human_choice = 1;
            }
        } else if (next_ai_choice < ai_plan_size) {
            choice = ai_plan[next_ai_choice++];
        } else if (const auto scheduled = schedulers[actor].reuse(image, [&](auto emit) {
            for (const auto action : actions) emit(action);
        })) {
            choice = *scheduled;
        } else if (actions.size() > 1) {
            if (automatic) {
                if (image.phase == static_cast<int>(Phase::pregame)) std::cout << "Setup";
                else std::cout << "Turn " << image.turn << ", step " << image.phase;
                std::cout << ", player " << actor + 1 << ", life " << image.life[0] << "-" << image.life[1] << '\n';
            }
            if (policies[actor]) {
                if (!cards_modular_choose(policies[actor].get(), position.get(), &choice)) {
                    std::cerr << "Native modular policy found no legal action.\n";
                    return 1;
                }
            } else {
                const auto backend = search_config.worlds == 0 ? SearchBackend::perfect_information : search_backend;
                SampledSearchResult result{};
                const auto choose_ranked = backend == SearchBackend::ismcts_uct_mana_requests
                    ? cards_priority_choose_mana_plan : cards_priority_choose_ranked_plan;
                const bool found = random_candidates == no_target
                    ? cards_priority_choose_plan(position.get(), &search_config, backend, &result,
                                                 ai_plan.data(), ai_plan.size(), &ai_plan_size)
                    : choose_ranked(position.get(), &search_config, random_candidates, &result,
                                    ai_plan.data(), ai_plan.size(), &ai_plan_size);
                if (!found) {
                    std::cerr << "Native search rejected the current position.\n";
                    return 1;
                }
                ++search_config.seed;
                next_ai_choice = 1;
                choice = result.search.choice;
                if (search_backend == SearchBackend::ismcts_scheduled) {
                    choice = schedulers[actor].schedule(position.get(), image, search_config.knowledge, choice);
                }
            }
        }
        const auto kind = static_cast<ActionKind>(choice.kind);
        if (automatic && actions.size() > 1) {
            cards::cli::write_action(std::cout, image, choice);
            std::cout << '\n';
        } else if (!automatic && actor == 1 && kind != ActionKind::pass && kind != ActionKind::skip_combat_card) {
            std::cout << "Opponent: ";
            if (cards::cli::private_choice(choice)) std::cout << "made a private choice";
            else cards::cli::write_action(std::cout, image, choice);
            std::cout << '\n';
        }
        PositionImage next;
        if (!cards_priority_apply_with_history(position.get(), choice, history.get(), &search_config.knowledge,
                                               &image, &next)) return 1;
        for (auto& scheduler : schedulers) scheduler.observe(choice, image, next);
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
