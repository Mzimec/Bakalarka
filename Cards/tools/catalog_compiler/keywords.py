"""Schema-9 keyword projections for the native keyword-trigger registry.

Runtime keyword abilities are evaluated on the live source. This expansion
is ONLY for the neural compiler's printed semantic and action recipes; never
materialize a second native trigger alongside the intrinsic keyword.
"""
from dataclasses import replace
from . import ir


def prowess(key):
    return ir.Trigger(ir.Event.NONCREATURE_CAST, ir.Program(
        key + "_keyword_prowess", (ir.Command(ir.Op.ADJUST_STATS, amount=1,
            toughness=1, duration=ir.Duration.UNTIL_CLEANUP),)))


TRIGGERED_KEYWORDS = {"prowess": prowess}


def projected_card(card):
    extra = tuple(TRIGGERED_KEYWORDS[k](card.id) for k in card.keywords
                  if k in TRIGGERED_KEYWORDS)
    return replace(card, triggers=card.triggers + extra) if extra else card
