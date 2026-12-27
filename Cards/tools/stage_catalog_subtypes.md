# Append-only subtype registration

This workflow registers literal subtype labels from authored data, not card
mechanics. The native rules mask has 512 bit positions (0 reserved); the
reference enum and native enum have independent existing ID orders.

Apply the corresponding Python feature-vocabulary patch first. It fixes
the established 48 neural membership columns and the semantic/tactical
categorical vocabularies independently of future rules enum additions.

Run `stage_catalog_subtypes.py --help` for options. Use `--definitions FILE`
to inventory explicit subtype metadata, `--subtype LABEL` for reviewed
additional names, or explicitly `--stage-declared` to produce append-only
patches for all valid noncolliding literal labels in the supplied drafts.
Dynamic expressions and invalid labels are reported, not guessed. C++
keywords are encoded reversibly in a reserved native identifier namespace;
the logical labels and existing numeric IDs remain unchanged.

The tool does not write either source worktree. Review the report and apply
`native-subtypes.patch` at the main repository root and
`python-subtypes.patch` at the reference repository root. Re-run the staging
tool after revisions; do not apply stale patches with force.

Before extending production enums, run the existing
`run_catalog_projection_probe.py` against the patched 48-label reference.
After extension, run `build_catalogs.py --check --allow-subtype-projection`
on the existing catalog. Its original generated files and dimensions must
remain unchanged. Run the native build and CTest.

Projection is deliberately lossy with the current checkpoint: extra labels
have full rules identities but no distinct learned membership columns. The
existing semantic/tactical unknown markers remain available. Stage reports
must continue marking affected overlay cards as not fully neural-ready.
A later representation migration is required for lossless neural subtype
information. This is not a new card-type implementation and does not
install any draft cards.
