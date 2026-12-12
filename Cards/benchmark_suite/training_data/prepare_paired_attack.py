"""Prepare an isolated native build that compares Serra Angel attack and skip during replay."""

import argparse
from pathlib import Path
from shutil import copytree


PAIR_DRIVER = r"""
static void probe_serra_attack(const PriorityPosition& position, const PositionImage& image,
        SampledSearchConfig live) {
    if (!live.model || image.active != 0 || (image.turn != 23 && image.turn != 27)
            || position.current_decision() != Decision::attackers) return;
    const auto card = image.decision_card - 1;
    static const auto serra = cards_definition_id("Serra Angel", 11);
    if (!serra || card < 0 || card >= image.card_count) return;
    const auto& creature = image.cards[card];
    if ((creature.copied_kind ? creature.copied_kind : creature.kind) != serra) return;
    const std::array actions{
        PriorityAction{code(ActionKind::skip_combat_card), card, no_target},
        PriorityAction{code(ActionKind::attack), card, first_player_target + 1}
    };
    const auto hash = cards_priority_hash(&position);
    const auto mark = position.changes.size();
    for (const auto seed : {0u, 0x9e3779b9u, 0x85ebca6bu}) {
        for (const int mode : {0, 1, 2}) {
            auto probe = live;
            probe.seed ^= seed;
            probe.iterations = mode == 0 ? 128 : mode == 1 ? 256 : 1024;
            probe.depth = mode == 1 ? 48 : 16;
            probe.settlement_steps = mode == 1 ? 16 : 8;
            const auto backend = mode == 2 ? SearchBackend::ismcts_terminal_uniform
                                           : SearchBackend::ismcts_final_neural_value;
            if (mode == 2) {
                probe.model = nullptr;
                probe.selection = SearchSelection::uct;
            }
            PairedRootResult result{};
            if (!cards_priority_compare_root_pair(&position, &probe, backend, actions.data(), 0, &result)
                    || cards_priority_hash(&position) != hash || position.changes.size() != mark) {
                throw std::runtime_error("Paired Serra attack comparison failed or changed the live root");
            }
            for (int world = 0; world < result.worlds; ++world) {
                const auto& sample = result.samples[world];
                if (!sample.arms[0].visits || sample.arms[0].visits != sample.arms[1].visits) {
                    throw std::runtime_error("Paired Serra attack comparison got unequal visits");
                }
                for (int action = 0; action < 2; ++action) {
                    const auto& arm = sample.arms[action];
                    std::fprintf(stderr,
                        "PAIRED_ATTACK,%d,%u,%d,%d,%d,%d,%d,%d,%d,%.17g,%d,%d,%d,%lld\n",
                        image.turn, probe.seed, mode, world, action, arm.visits, arm.wins, arm.losses,
                        arm.draws, arm.value_sum, arm.opponent_turns, arm.cutoffs, arm.completed_responses,
                        static_cast<long long>(arm.opponent_life_sum));
                }
            }
        }
    }
}
"""


def patch(path, edits):
    source = path.read_text(encoding="utf-8")
    for old, new in edits:
        if source.count(old) != 1:
            raise ValueError(f"{path} has no unique match for {old!r}")
        source = source.replace(old, new)
    path.write_text(source, encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True, help="new directory for the instrumented sources")
    args = parser.parse_args()
    repo = Path(__file__).resolve().parents[2]
    copytree(repo / "native", args.source)
    patch(args.source / "api/priority.hpp", (
        ("    double value_sum;\n};\nstruct PairedRootWorld",
         "    double value_sum;\n    std::int32_t opponent_turns, cutoffs, completed_responses;\n"
         "    std::int64_t opponent_life_sum;\n};\nstruct PairedRootWorld"),
    ))
    patch(args.source / "ai/information_search.cpp", (
        ("        if (trace) trace->leaf = GreedyTraceStage::leaf_start;\n        double score",
         """        if (trace) trace->leaf = GreedyTraceStage::leaf_start;
        const auto terminal_before = local_work.terminal;
        if (paired && rollout.terminal_only) {
            // Both arms in a pair start the rollout with the same random stream.
            continuation.resample(config.seed ^ (0xa6c72551U + static_cast<std::uint32_t>(iteration / 2)));
        }
        double score"""),
        ("""            row.wins += lost == (1 << (1 - observer));
            row.losses += lost == (1 << observer);
            row.draws += lost == 3;""",
         """            if (rollout.terminal_only && !lost && local_work.terminal > terminal_before) {
                row.wins += score == 1;
                row.losses += score == -1;
                row.draws += score == 0;
            } else {
                row.wins += lost == (1 << (1 - observer));
                row.losses += lost == (1 << observer);
                row.draws += lost == 3;
            }
            row.cutoffs += !lost && local_work.terminal == terminal_before;
            row.opponent_turns += world.fields[turn] > position.fields[turn];
            row.completed_responses += world.fields[turn] >= position.fields[turn] + 2;
            row.opponent_life_sum += world.fields[life + 1 - observer];"""),
        ("""            || config->model || (backend != SearchBackend::ismcts && !current_belief_backend(backend))""",
         """            || (config->model ? backend != SearchBackend::ismcts_final_neural_value
                              : (backend != SearchBackend::ismcts && !current_belief_backend(backend)
                                 && backend != SearchBackend::ismcts_terminal_uniform))"""),
        ("""        if (!information_search(*position, *config, search, nullptr, backend, nullptr, nullptr, tracked_definition, &probe)) return 0;""",
         """        const auto expansions = backend == SearchBackend::ismcts_final_neural_value && config->depth > 16
            ? config->depth : 1;
        if (!information_search(*position, *config, search, nullptr, backend, nullptr, nullptr,
                                tracked_definition, &probe, nullptr, nullptr, nullptr, false, nullptr,
                                nullptr, nullptr, 0, expansions)) return 0;"""),
    ))
    patch(args.source / "api/native_match.cpp", (
        ("#include <chrono>\n", "#include <chrono>\n#include <cstdio>\n#include <stdexcept>\n"),
        ("static int play_match(", PAIR_DRIVER + "\nstatic int play_match("),
        ("                ++config.seed;", """                if (game->seed == 95250002) probe_serra_attack(*position, *image, config);
                ++config.seed;"""),
    ))


if __name__ == "__main__":
    main()
