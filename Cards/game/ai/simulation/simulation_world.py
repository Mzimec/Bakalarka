"""Owned native-world copies shared by root templates and branch checkpoints."""
from game.ai.simulation.runtime_clone import RuntimeClone


def prepare_cow_indexes(state):
    """!
    @brief Opt-in experiment on an OWNED sampled world, never the live game root.

    Call once before repeated copy_world restores. Sampling/visibility filtering
    must already have happened. Runtime cards, RNG and all other mutable state
    continue to use the ordinary ownership copier.
    """
    from helper.query_system.cow_index import CowIndexProvider
    from helper.query_system.object_register import SimpleObjectIndexProvider

    for register in (state.card_register, state.player_register):
        if register is not None and type(register.idx_provider) is SimpleObjectIndexProvider:
            register._idx_provider = CowIndexProvider.capture(register.idx_provider)


def rebind_replacement_instances(state):
    """!
    @brief Retain consumed replacement budgets under copied source identities.
    """
    instances = getattr(state, "_replacement_instances", None)
    if instances is not None:
        state._replacement_instances = {
            (id(effect.source), revision, index): effect
            for (_, revision, index), effect in instances.items()
        }


def immutable_world_values(state, *, stable_handles=()):
    """!
    @brief Prove a narrow set of index/stat constants shareable once per template.

    Frozen containers alone are not sufficient: players, callbacks, mutable
    effects, arbitrary definitions and custom subclasses always retain graph copy.
    Only reviewed native value records with recursively immutable fields qualify.
    An explicit stable-handle context is valid only for restoring positions in
    that SAME world: frozen records may then refer to those stable handles.
    """
    from dataclasses import fields
    from helper.static_definition import is_static_definition
    from enum import Enum
    from immutabledict import immutabledict
    from helper.mutability_objs import ImmutableSet, ImmutableSequence, ImmutableDict
    from helper.runtime_object import ImmutableKeyedCollection
    from helper.query_system.object_register import IndexKey
    from game.stat_type import StatType
    from game.game_state.stat import Stat, ModifiablePrimitiveStat, ModifiableReferenceStat
    from game.mana.mana_value import (ImmutableManaValue, DeterministicSymbol, ColoredSymbol,
                                     GenericSymbol, VariableSymbol, HybridGenericSymbol, PhyrexianSymbol)
    records = {IndexKey, StatType, Stat, ModifiablePrimitiveStat, ModifiableReferenceStat,
               DeterministicSymbol, ColoredSymbol, GenericSymbol, VariableSymbol,
               HybridGenericSymbol, PhyrexianSymbol}
    shared, checked = {}, {}
    context = {id(value): value for value in stable_handles}

    def visit(value):
        kind, identity = type(value), id(value)
        if identity in context and context[identity] is value:
            shared[identity] = value
            return True
        if is_static_definition(value):
            shared[identity] = value
            return True
        if kind in (str, int, float, bool, type(None)) or isinstance(value, Enum):
            return True
        if identity in checked:
            return checked[identity]
        checked[identity] = False  # Reject recursive structures conservatively.
        if kind in (tuple, frozenset, ImmutableSet, ImmutableSequence):
            if getattr(value, "__dict__", {}):
                return False
            children = value
        elif kind in (immutabledict, ImmutableManaValue, ImmutableDict, ImmutableKeyedCollection):
            # immutabledict stores a private backing dict and a memoized hash;
            # neither is a user-mutable mapping API. Reject extra runtime data.
            attrs = getattr(value, "__dict__", {})
            if (set(attrs) - {"_dict", "_hash"}
                    or type(attrs.get("_hash")) not in (int, type(None))):
                return False
            children = [item for pair in value.items() for item in pair]
        elif kind in records:
            names = tuple(f.name for f in fields(value))
            if set(value.__dict__) != set(names):
                return False
            children = [getattr(value, name) for name in names]
        else:
            return False
        valid = all([visit(child) for child in children])
        checked[identity] = valid
        if valid:
            shared[identity] = value
        return valid

    for register in (state.card_register, state.player_register):
        if register is None:  # Visibility-filtered roots have no live indexes.
            continue
        for snapshot in register._snapshots.values():
            for key, values in snapshot.items():
                visit(key)
                visit(values)
    cards = (state.card_register.storage.get_all() if state.card_register is not None
             else [card for player in state.players for card in player.get_cards()])
    for card in cards:
        visit(card.stats)
    for card in getattr(state, "_sampled_known_cards", {}).values():
        visit(card.stats)
    return shared


def copy_world(state, knowledge, *, immutable_values=(), dictionary_plans=None,
               fast_copy=True, scalar_fields=False, retain_index_projections=True,
               record_plans=False):
    """!
    @brief Copy ownership graph and repair Python-identity indexes, not stable IDs.

    Bitset memberships, runtime IDs, free slots and command/incarnation references
    survive unchanged. Derived caches are reset except for proven invariant
    native index rows rebound through the same ownership memo. Actual effects
    and callbacks are copied together into the new world.

    Record plans may be collected only for a never-executed sampled template.
    They specialize future copies while retaining the same ownership memo.
    """
    from game.game_state.card_snapshot_cache import CardSnapshotCache
    from game.mana.source_cache import StaticManaSourceCache
    from game.game_state.registers.layer_candidate_register import LayerCandidateRegister
    from game.ai.simulation.simulation_clone import SimulationClone
    from game.ai.simulation.runtime_clone import IdentityBindings
    from game.game_actions.triggers.trigger_registry import NativeTriggerRegistry

    objects = [(p.controller, None) for p in state.players if p.controller is not None]
    objects.extend(((state._card_snapshots, CardSnapshotCache()),
                    (state._mana_source_cache, StaticManaSourceCache()),
                    (state._trigger_registry, NativeTriggerRegistry()),
                    (state.card_register.layer_candidates, None)))
    from game.ai.information.runtime_observation import (
        digest_seed_reuse, prepare_digest_seeds, ObservationReaders,
    )
    prepare_digest_seeds(state)
    readers = getattr(state, '_observation_readers', None)
    if readers is not None and digest_seed_reuse():
        # Handles and field caches remain world-owned. Seeds contain only typed
        # immutable facts/digests and are revalidated against the copied world.
        objects.append((readers, ObservationReaders(readers.seeds)))
    if fast_copy:
        clone = SimulationClone(immutable_values, object_replacements=objects, dictionary_plans=dictionary_plans,
                                scalar_fields=scalar_fields)
    else:
        replacements = (immutable_values.new_memo() if type(immutable_values) is IdentityBindings
                        else dict(immutable_values))
        replacements.update((id(old), new) for old, new in objects)
        clone = RuntimeClone(replacements, dictionary_plans=dictionary_plans)
    copied, memories = clone.copy((state, knowledge))
    if (fast_copy and record_plans and dictionary_plans is not None and dictionary_plans.collecting
            and clone.dictionary_plans is dictionary_plans):
        dictionary_plans.prepare_records(clone)
    if retain_index_projections:
        copied._card_snapshots.restore_index_projections(state._card_snapshots, state, clone)
    rebind_replacement_instances(copied)
    register = copied.card_register
    register._introductions = {id(card): (card, seq) for card, seq in register._introductions.values()}
    register._assigned_command_ids = {id(card): (card, ref) for card, ref in register._assigned_command_ids.values()}
    register.layer_candidates = LayerCandidateRegister(register)
    for card in register.storage.get_all():
        register.layer_candidates.invalidate(card)
    return copied, memories


def native_loop():
    """!
    @brief Construct the native resolution loop used by isolated sampled worlds.
    """
    from game.game_loop.game_loop import GameLoop
    from game.game_actions.resolution.action_processor import ActionProcessor
    from game.game_actions.resolution.resolution_engine import ResolutionEngine
    from game.game_actions.resolution.operation_executor import OperationExecutor
    from game.game_actions.resolution.event_bus import EventBus
    return GameLoop(None, ActionProcessor(ResolutionEngine(OperationExecutor(), EventBus())))


