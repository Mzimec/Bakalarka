# C24 — existing-catalog reprint regression batch

This is a non-installing regression batch for definitions already present in the
113-definition native baseline. No new definitions or card IDs are introduced.

Baselines:
- Native: 171a97e2350101f6a318eebadfcc40c8c0703d28
- Reference: 29671f39fb5f99f59f7dcac4371d0d89e2cb10bc

Selected existing IDs match the publisher's
[main-set checklist](https://media.wizards.com/ContentResources/WPN/deck_checklists/fdn/MTGFDN_EN_DkCklst.pdf)
or [Beginner Box / Starter Collection checklist](https://media.wizards.com/2024/downloads/card-sets/FDN_Cardlist_11012024.pdf).
This is a partial overlap check, not an exhaustive set coverage report.

The case file checks the following existing definitions:

- Main set: serra_angel, burst_lightning (two payment forms),
  affectionate_indrik (no opposing target).
- Beginner Box: pacifism (cast and resolution), skeleton_archer (entry trigger).
- Starter Collection: unsummon, gigantosaurus, angel_of_vitality.

Each case uses the existing runtime scenario compiler and checks action
legality, final observations, and undo/hash restoration. The case file does
not independently prove complete card rules; it does not exercise Indrik's
optional fight, Pacifism's combat restriction or every interaction of the
other tested definitions. Basic lands and Opt are not covered by this case
file.

Run against a reference-only baseline stage:

```powershell
$Out = "Cards/artifacts/catalog-24-existing"
python Cards/tools/build_catalogs.py --reference ../Bakalarka-python/Cards --check --output "$Out/stage"
if ($LASTEXITCODE -ne 0) { throw "Baseline failed" }
python Cards/tools/validate_catalog_stage.py --stage "$Out/stage" --semantic-cases Cards/tools/catalog_batches/fdn_existing_01_cases.json --jobs 4
if ($LASTEXITCODE -ne 0) { throw "Runtime validation failed" }
```

Local validation: the generated fixture was built and run with GCC against
the native rules/priority sources and original generated rules retrieved at
the native revision above. The full native library, neural inference, Python
reference suite and Windows CTest were not run locally.
