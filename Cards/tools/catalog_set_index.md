# Set membership index

A source set is an inventory of authored identities, not an append-only
executable overlay. Keep reprints in every inventory where they belong.
Keep one executable identity in the shared catalog; never allocate a native
ID based on the selected set or its position in that set.

```powershell
python Cards/tools/catalog_set_index.py `
  --set first=Cards/tools/catalog_batches/first.json `
  --set second=Cards/tools/catalog_batches/second.json `
  --select first `
  --select second `
  --installed-only `
  --output Cards/artifacts/set-index
```

The report directory must be new.

- `set_index.json` contains set memberships, original row locations, hashes of
  payload variants and existing catalog identities. The hashes exclude ID and
  name, but include schema version. Array order and all authored payload fields
  are significant. This is structural equality, not semantic equivalence.
- `selected_pool.json` contains sorted distinct native IDs for the union of
  selected sets, alongside unresolved records. It is an identity-level pool
  for downstream deck generators; game/deck legality must still be checked.
- `--installed-only` permits explicitly incomplete pools. Without it, the tool
  exits 1 after reporting incomplete selection. Parse/identity input failures
  exit 2. Selecting a subset never changes the global native identity order.
- Existing native identities are authoritative, even if a draft body differs.
  A differing draft is flagged. Identity association does not verify its
  behavior against the installed definition.
- A same-name/different-ID collision is unresolved by default. Supply an
  explicit, reviewed `--aliases aliases.json` mapping such as
  `{"draft_unit": "canonical_unit"}`. Source and target must share the same
  case-folded name, alias chains and native ID rewrites are prohibited, and
  the source ID is preserved in the occurrence record.
- Explicit token or emblem drafts are separate auxiliary records. Invalid
  deck IDs (including legacy uppercase draft IDs) are held for identity
  review, never converted automatically into executable deck entries.
- Uninstalled or conflicting draft groups receive no native ID. Choose and
  validate a single canonical authored definition separately with the
  existing catalog manifest and stage pipeline.

The index verifies the current generated catalog and binds the output to
its identity hash and normalized source hashes. Regenerate it when sources
or the live catalog change. No generated table, executable rule, schema,
neural dimension, model weight or source input is modified.
