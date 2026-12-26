"""Supply real target witnesses for otherwise unprobeable authored fixed actions.

The legacy probe creates battlefield creatures only; graveyard, artifact,
enchantment and stack targets need additional game state. Only authored
fixed programs are routed here. Prior reference and overlay rows retain the
original probe. Templates are derived from legal options, never fabricated.
"""
from __future__ import annotations

SPECIAL = {"GRAVEYARD_CARD", "ARTIFACT", "ENCHANTMENT", "SPELL"}


def special_targets(rule):
    result = {}
    program = getattr(rule, "program", None)
    if program is not None and program.target is not None and program.target.name in SPECIAL:
        result["spell"] = program.target.name
    for activation in rule.activations:
        target = activation.program.target
        if target is not None and target.name in SPECIAL:
            result["activation"] = target.name
    return result


def collect(gen, request, source, action_type, *, project=None):
    offered = tuple(option for option in request.option_space(gen.POLICY)
                    if type(option) is action_type and option.source is source)
    if not offered:
        raise ValueError(f"{source}: no legal authored target witnesses")
    keys = {option.ability.key for option in offered}
    if len(keys) != 1:
        raise ValueError("fixed target witness captured multiple abilities")
    if project is not None:
        # Match the entity generator's ordinary witness path.
        return project(request, offered[0])
    builder = gen.PlayerActionBuilder(request)
    recipes = {gen.template(builder.action(option).describe()) for option in offered}
    if len(recipes) != 1:
        raise ValueError("fixed witness template depends on target")
    return recipes.pop()


def install(gen, entity, rules):
    from game.enums import CardType, TurnPhase, ZoneType

    targets = {(rule.name, role): target for rule in rules
               for role, target in special_targets(rule).items()}
    original = gen.probe

    def pool(state, player):
        player.mana_pool.add({color: 12 for color in gen.COLORS})

    def probe(name, zone, *, project=None):
        role = "spell" if zone is ZoneType.HAND else "activation" if zone is ZoneType.BATTLEFIELD else None
        target = targets.get((name, role))
        if target is None:
            return original(name, zone, project=project)
        if target == "SPELL":
            # Use the same real stack position as the reference counterspell
            # probe, but add the authored spell to the actual priority holder.
            found = []
            def capture(request, options):
                state, player = request.state, request.player
                source = gen.add(state, name, ZoneType.HAND, player.idx)
                pool(state, player)
                fresh = gen.PriorityDecisionRequest(state, player)
                found.append(collect(gen, fresh, source, gen.AbilityAction, project=project))
            gen.python_position("answered_shock", ((1, 1, 257), (0, -1, -1)), observe=capture)
            if len(found) != 1:
                raise ValueError(f"{name}: expected one stack witness")
            return found[0]
        state, player = gen.fixture(TurnPhase.PRECOMBAT_MAIN)
        source = gen.add(state, name, zone)
        gen.add(state, "Nest Robber", ZoneType.BATTLEFIELD)
        gen.add(state, "Sworn Guardian", ZoneType.BATTLEFIELD, 1)
        gen.add(state, "Shock", ZoneType.HAND)
        if target == "GRAVEYARD_CARD":
            gen.add(state, "Nest Robber", ZoneType.GRAVEYARD)
        else:
            kind = CardType[target]
            candidates = sorted(label for label, definition in gen.CATALOG.items()
                                if kind in definition.types)
            if not candidates:
                raise ValueError(f"{name}: no {target} witness in reference catalog")
            gen.add(state, candidates[0], ZoneType.BATTLEFIELD)
        pool(state, player)
        request = gen.PriorityDecisionRequest(state, player)
        return collect(gen, request, source, gen.AbilityAction, project=project)

    gen.probe = probe
    entity.probe = probe
