# P2.1c — evaluation-only root calibration

The existing match and training ABIs retain their defaults. The separate
`cards_priority_root_calibration` API searches a live state without committing a
move. Modes 0/4 are ranked/macro PUCT; 5/6 use the same respective candidate
construction with the configurable root scheduler. PUCT below the root is
unchanged. No completed Q or improved policy targets are implemented.

The scheduler uses `log(prior) + noise_scale * Gumbel + effective_scale * Q`.
`effective_scale = q_scale` when `visit_offset == 0`, otherwise
`q_scale * (1 + max_arm_visits / visit_offset)`. These are calibration variants,
not the full published Gumbel AlphaZero algorithm. World-aware scheduling uses
full cycles over the admitted world pool before each elimination, reducing
initial Top-K when necessary; when only one arm fits the budget, no elimination
occurs. Remaining budget after selection is spent on that winner. The reported
selection snapshot is taken when eliminated or when the final winner is fixed,
not after its additional simulations. Unvisited arms have no selection snapshot.

The benchmark replays actions from a strict ranked PUCT driver. On every chosen
live position all searches use the same state, history, evidence, and search seed
within a slate. Each configuration is compared to high-budget PUCT with that
slate and seed; the reference is an empirical proxy, not ground truth. Raw
compound identities and grouped policy identities are reported separately.
Unsupported reference Q values remain null; coverage and supported counts must
be considered when interpreting regret. Raw JSONL includes per-arm priors,
Gumbel draws, values, elimination visit/world counts and scores. PUCT world
counts per individual edge are unavailable and marked -1. The root probe
checks unchanged position hash, strict inference and exact trajectory budget.

The reference and low-budget probes use the same deterministic world sampling
configuration and check admitted world count, ordered world-state fingerprint,
canonical slate keys and compound-plan fingerprints. Multiple
seed offsets on the same position measure sensitivity, not independent games.
Missing requested turns are reported. This fixed-position screen is not a
promotion gate; use mirrored matches only after selecting configurations.
