"""Sequential likelihood for decisive paired UCT results."""

from collections import defaultdict
from math import log


def sweep_sprt(pairs):
    """Test 50% against 65% candidate sweeps among the 2–0 pairs."""
    by_deck = defaultdict(list)
    for (decks, _), scores in sorted(pairs.items()):
        if len(scores) == 2:
            by_deck[decks].append(scores)
    likelihood = 0.0
    boundary = log(19)
    wins = losses = 0
    first_crossing = None
    evaluated = 0
    for round_pairs in zip(*by_deck.values()):
        for scores in round_pairs:
            if scores == [1, 1]:
                wins += 1
                likelihood += log(0.65 / 0.5)
            elif scores == [0, 0]:
                losses += 1
                likelihood += log(0.35 / 0.5)
        evaluated += len(round_pairs)
        if not first_crossing and abs(likelihood) >= boundary:
            first_crossing = dict(pairs=evaluated, favored="p65" if likelihood > 0 else "p50")
    return dict(cards_sweeps=wins, opponent_sweeps=losses,
                evaluated_pairs=evaluated, log_likelihood=likelihood, boundary=boundary,
                first_crossing=first_crossing)
