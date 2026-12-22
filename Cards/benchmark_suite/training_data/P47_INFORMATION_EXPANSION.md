# P47: information-set expansion versus physical-menu expansion

## Motivation

P45/P46 expansion was a concrete menu-cache frontier: stop after the first
fresh internal policy forward on a sampled-world path, *before* inserting or
looking up that decision's information node. It could stop at an already
known information set or before a singleton compound menu. It could also
create more than one previously unknown node if those decisions did not
require fresh policy inference. The number of menu expansions therefore did
not measure information-tree growth.

## New profiles (opt-in)

- `expansion`: unchanged P45 physical menu frontier, actor-view signed joint
  policy/value output, memo mode 1.
- `infoset-expansion` (native mode 3): stop on the first newly inserted
  branching information node within the current search. The root is
  pre-created; a legal singleton continuation is simulated without making a
  branching node. Register the novel node's legal canonical action edges,
  but do not select an unexecuted edge or increment its visits/availability.
  Back up the value over the executed path only.
- `infoset-expansion-root-view` (mode 4): identical discovery frontier;
  always use the searching player's perspective for leaf value. A joint
  policy/value forward is usable when the acting seat is the searching
  player; otherwise a separate value request is made.
- `infoset-expansion-no-memo`: mode 3 with memo disabled, for parity.

Both new modes use the existing actor-relative information key (public
recall, acting seat, and that seat's private recall) and the existing action
directory. Different determinizations can reuse a decision node when the
acting player's recall matches; opponent hands can distinguish opponent
information sets. Because a concrete menu can differ by sampled world and
path, the existing menu generator and per-world cache still operate when
entering a known node. New menu policy forwards at known nodes are counted,
not treated as expansion stops. We do not assume actor-view priors can be
copied across hidden worlds, nor that negative opponent-view value exactly
equals root-view evaluation in an imperfect-information game.

At a novel node, use its fresh joint value when the required perspective
matches; otherwise evaluate value-only with the chosen viewer. At ordinary
depth/settlement cutoffs use the existing root-view value; at terminal states
use the terminal reward. Existing root action selection, belief sampling,
macro generation, depth, settlement and memo rules are unchanged. Timed
profiles retain P46's bounded 8 MiB menu cache stop. An information-set node
is local to a search, not a unique position across a whole game.

## Accounting and hypotheses

For every successful information-expansion search:

    new_nodes == expansion_stops <= completed_trajectories
    tree_nodes == 1 + new_nodes

A nonterminal cutoff or a terminal trajectory need not discover a node.
Therefore neither equality to the trajectory budget nor one policy
forward per trajectory is implied. At the aggregate level:

    tree_nodes == searches + new_nodes
    policy_calls == root_policy_calls + new_nodes_with_policy
                  + policy_on_known_nodes + policy_on_forced_menus

The benchmark checks those identities against native match reports and
per-search observed node counts. It separately reports joint values,
opponent-view separate values, same-actor separate values, memo hits, actual
forwards, macro depth and branching depth. Mode 4 is a perspective control,
not a new expansion algorithm.

Hypotheses: the new frontier may use determinizations more effectively by
continuing selection through known information nodes; its policy work per
trajectory can grow when the tree is shared across worlds. Neither speed nor
playing strength is guaranteed. Compare old/new against full-memo at the
same clock settings and use fresh seeds for any confirmation. P46's clock,
cache-saturation and censoring caveats apply. Low ceiling saturation is
necessary for comparing throughput at a requested clock.

## Validation

Set P47_NATIVE_LIBRARY to the newly built DLL/shared library and run
test_information_expansion.py. Existing P45/P46 tests remain available.
The old expansion API and original profile defaults are unchanged.
