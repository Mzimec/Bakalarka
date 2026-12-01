"""Differential checks against strict replay, including observations and memory."""
from dataclasses import replace
from types import SimpleNamespace

import pytest

from game.ai.decisions.search_descriptors import ChoiceDescriptor
from game.ai.information.search_observation import ActingPlayerObservation
from game.ai.information.structured_values import StructuredJSON, structural_key
from game.ai.simulation import search_simulator
from game.ai.simulation.search_simulator import (SearchSimulator, starter_scenario)
from game.ai.reference.prefix_replay_simulator import PrefixReplaySimulator
from game.ai.reference.perfect_information_search import (PerfectInformationSearch, SearchBudget)
from benchmarks.search_simulator import diagnostic_choice
from benchmarks.search_tactics import tactical_scenario, tactical_policy, CASES


def test_singleton_replay_digests_use_only_the_actor_and_action(monkeypatch):
    descriptor = ChoiceDescriptor("Pass", ("pass",))
    current = ActingPlayerObservation(0, "PriorityDecisionRequest", StructuredJSON({"self": 0}))
    information = SimpleNamespace(current=current)
    views = ((0, current.structured), (1, StructuredJSON({"self": 1})))
    hashed = []

    def record(value):
        hashed.append(value)
        return structural_key(value)

    monkeypatch.setattr(search_simulator, "structural_key", record)
    keys = search_simulator._decision_digests((descriptor,), views, information, structured=True)
    assert keys == (structural_key(descriptor.data), structural_key(current.structured))
    assert hashed == [descriptor.data, current.structured]

    hashed.clear()
    keys = search_simulator._decision_digests((descriptor,), views, None, structured=True)
    assert keys == (structural_key([descriptor.data]), structural_key(views))
    assert hashed == [[descriptor.data], views]


def test_longer_prefix_preserves_every_decision_menu_view_and_memory():
    slow = SearchSimulator(starter_scenario(seed=3))
    fast = PrefixReplaySimulator(starter_scenario(seed=3))
    a, b = slow.start(), fast.start()
    for _ in range(40):
        assert a == b
        choice = diagnostic_choice(a)
        a, b = slow.advance(a, choice), fast.advance(b, choice)
    assert a == b and slow.fork(a) == fast.fork(b)
    # A sibling must still reconstruct the parent rather than reuse a mutated run.
    for choice in a.choices[:3]:
        assert slow.advance(a, choice) == fast.advance(b, choice)


@pytest.mark.parametrize("case", CASES)
def test_search_outcome_values_variation_and_work_budget_match_reference(case):
    slow = SearchSimulator(tactical_scenario(case), policy_for=tactical_policy)
    fast = PrefixReplaySimulator(tactical_scenario(case), policy_for=tactical_policy)
    search = PerfectInformationSearch(budget=SearchBudget(max_depth=7 if case == "attack_pacified" else 1))
    a, b = search.search(slow, slow.start()), search.search(fast, fast.start())
    assert replace(a, metrics=b.metrics) == b
    assert replace(a.metrics, elapsed_ms=0) == replace(b.metrics, elapsed_ms=0)


def test_full_observations_are_built_only_at_parent_and_returned_boundary(monkeypatch):
    from game.ai.information.observation import PlayerObservationBuilder
    slow = SearchSimulator(starter_scenario(seed=3))
    fast = PrefixReplaySimulator(starter_scenario(seed=3))
    a, b = slow.start(), fast.start()
    for _ in range(8):
        choice = diagnostic_choice(a)
        a, b = slow.advance(a, choice), fast.advance(b, choice)
    original = PlayerObservationBuilder.build
    calls = []
    def tracked(builder, **kwargs):
        calls.append(builder.player.idx)
        return original(builder, **kwargs)
    monkeypatch.setattr(PlayerObservationBuilder, "build", tracked)
    assert slow.fork(a) == a
    assert len(calls) == 2 * (len(a.history) + 1)
    calls.clear()
    assert fast.fork(b) == b
    assert len(calls) == 4
