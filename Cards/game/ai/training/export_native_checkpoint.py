"""Export policy/value weights for the standalone native search."""

import argparse
from pathlib import Path
from struct import pack

from game.ai.training.training_model import PolicyValueModel


def _profiles(model, decks):
    from game.ai.evaluation.deck_profile import basic_roles
    from game.ai.training.deck_features import MECHANICS, ROLES, role_counts
    from game.cards.catalog import game_catalog

    model.bind_decks(decks, game_catalog())
    for profile in model.feature_encoder.profiles:
        yield pack("<II", len(profile.entries), len(profile.links))
        for entry in profile.entries:
            name = entry.catalog_key.encode("utf-8")
            base = basic_roles(entry.card)
            indexes = {ability.path: index for index, ability in enumerate(entry.card.abilities)}
            extras = [(indexes[role.ability], ROLES.index(role.role)) for role in entry.roles if role not in base]
            yield pack("<I", len(name)) + name
            yield pack("<16I", entry.copies, sum(count for _, count in entry.card.unknowns),
                       len(entry.missing_support), len(extras), *role_counts(entry.roles))
            for ability, role in extras:
                yield pack("<II", ability, role)
        for link in profile.links:
            event = MECHANICS.index(link.signal.event) if link.signal.event in MECHANICS else -1
            yield pack("<iiii", link.source, link.target, event, len(link.requirements))


def export_checkpoint(source: Path, output: Path, *, decks=()) -> None:
    model = PolicyValueModel.load(source)
    if model.feature_version not in (1, 2, 3, 4) or not 1 <= model.hidden <= 1024:
        raise ValueError("Native search requires a v1–v4 checkpoint with 1–1024 hidden units")
    if (model.feature_version >= 3 and len(decks) != 2) or (model.feature_version <= 2 and decks):
        raise ValueError("Supply two permitted decklists in seat order for schema 3 or 4")
    profiles = tuple(_profiles(model, decks)) if decks else ()
    layers = ('ws', 'bs', 'wa', 'ba')
    if model.feature_version >= 2:
        layers += ('wsem', 'bsem', 'wentity', 'bentity', 'wrelation', 'brelation', 'wargument', 'bargument')
    tails = ("wtree",) if model.feature_version == 4 else ()
    with output.open("xb") as stream:
        stream.write(pack("<8sI", f"CARDPV0{model.feature_version}".encode(), model.hidden))
        for name in (*layers, "wp", "wv", "bv", *tails):
            stream.write(model.weights[name].astype("<f8", copy=False).tobytes(order="C"))
        for part in profiles:
            stream.write(part)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--decks", nargs=2, metavar=("SEAT_1", "SEAT_2"),
                        help="Explicitly public Arena decklists or starter color names")
    args = parser.parse_args()
    try:
        from game.cards.decks import ARENA_STARTERS, DeckList, load_arena_starter
        decks = tuple(load_arena_starter(deck) if deck in ARENA_STARTERS else
                      DeckList.from_arena(Path(deck).read_text(encoding="utf-8-sig"), deck)
                      for deck in args.decks or ())
        export_checkpoint(args.checkpoint, args.output, decks=decks)
    except (OSError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
