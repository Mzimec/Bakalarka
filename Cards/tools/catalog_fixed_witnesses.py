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


def collect(gen, request, source, action_type, *, project=None, require_cost=False):
    offered = tuple(option for option in request.option_space(gen.POLICY)
                    if type(option) is action_type and option.source is source)
    if not offered:
        raise ValueError(f"{source}: no legal authored target witnesses")
    keys = {option.ability.key for option in offered}
    if len(keys) != 1:
        raise ValueError("fixed target witness captured multiple abilities")
    if project is not None:
        # Match the entity generator's ordinary witness path.
        result = project(request, offered[0])
        if require_cost and result[6].get((0, "sacrifice")) != 2:
            raise ValueError("sacrifice witness lacks the entity cost-card binding")
        return result
    builder = gen.PlayerActionBuilder(request)
    recipes = {gen.template(builder.action(option).describe()) for option in offered}
    if len(recipes) != 1:
        raise ValueError("fixed witness template depends on target")
    result = recipes.pop()
    if require_cost and result.bindings[2] != 1:
        raise ValueError("sacrifice witness lacks the pooled cost-card binding")
    return result


def install(gen, entity, rules):
    from game.enums import CardType, TurnPhase, ZoneType

    targets = {(rule.name, role): target for rule in rules
               for role, target in special_targets(rule).items()}
    sacrifices = {rule.name: (getattr(ability, "sacrifice_subtype", None), getattr(ability, "sacrifice_kind", None))
                  for rule in rules for ability in rule.activations
                  if getattr(ability, "sacrifice_subtype", None) is not None or getattr(ability, "sacrifice_kind", None) is not None}
    relations = {(rule.name, role): getattr(getattr(program, "target_relation", None), "name", "ANY")
                 for rule in rules
                 for role, program in (("spell", getattr(rule, "program", None)),
                                       *(("activation", ability.program) for ability in rule.activations))
                 if program is not None}
    original = gen.probe

    def pool(state, player):
        player.mana_pool.add({color: 12 for color in gen.COLORS})

    def probe(name, zone, *, project=None):
        role = "spell" if zone is ZoneType.HAND else "activation" if zone is ZoneType.BATTLEFIELD else None
        target = targets.get((name, role))
        sacrifice = sacrifices.get(name) if role == "activation" else None
        if target is None and sacrifice is None:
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
        elif target is not None:
            kind = CardType[target]
            candidates = sorted(label for label, definition in gen.CATALOG.items()
                                if kind in definition.types)
            if not candidates:
                raise ValueError(f"{name}: no {target} witness in reference catalog")
            owner = 1 if relations.get((name, role)) == "OPPOSING" else 0
            gen.add(state, candidates[0], ZoneType.BATTLEFIELD, owner)
        if sacrifice is not None:
            subtype, kind = sacrifice
            if kind is not None and kind.name == "SELF":
                pass  # The source itself is already present and controlled.
            else:
                def qualifies(definition):
                    return CardType.CREATURE in definition.types and (subtype is None or subtype in definition.subtypes)
                candidates = sorted(label for label, definition in gen.CATALOG.items() if qualifies(definition))
                if not candidates:
                    candidates = sorted(label for label, definition in gen.TOKENS.items() if qualifies(definition))
                if not candidates:
                    raise ValueError(f"{name}: no sacrifice witness")
                for owner in (0, 0, 1):
                    gen.add(state, candidates[0], ZoneType.BATTLEFIELD, owner)
        pool(state, player)
        request = gen.PriorityDecisionRequest(state, player)
        if sacrifice is not None:
            return collect(gen, request, source, gen.AbilityAction, project=project, require_cost=True)
        return collect(gen, request, source, gen.AbilityAction, project=project)

    gen.probe = probe
    entity.probe = probe
