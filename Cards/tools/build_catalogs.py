"""Compile the authored reference catalog into a *staged* native catalog release.

This wraps the existing Python reference generators. It does not import card
text from the network, infer rules, change card definitions or edit live files.
Run with the same Python environment that can import the reference engine.
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile

FILES = (
    "rule_definitions.inc",
    "rule_card_order.inc",
    "encoder_catalog.inc",
    "entity_catalog.inc",
    "ability_bundles.inc",
)
# Matches the native immutable roster's uint16_t definition storage
# (CardKind::count includes the absent sentinel).
NATIVE_DEFINITION_ID_MAX = 65535
NAME_ARRAY = "template_names"
RULE_ID = re.compile(r"^\s*CARDS_SHARED_CARD\((\w+)\)\s*$", re.M)
RULE_NAME = re.compile(
    r'\brule_(\w+)_name\s*=\s*("(?:\\.|[^"\\])*")\s*;'
)
NAMED_ARRAYS = {
    "encoder_catalog.inc": ("card_templates", "spell_templates", "activation_templates"),
    "entity_catalog.inc": tuple(
        f"{family}_v{version}"
        for version in (2, 3, 4)
        for family in ("cards", "spell", "activation", "mana")
    ),
    "ability_bundles.inc": ("ability_groups",),
}


def array_body(source: str, name: str) -> str:
    """Extract the generator's line-formatted outer array (not nested braces)."""
    match = re.search(
        rf"(?m)^constexpr[^\n]*\b{re.escape(name)}\s*"
        r"(?:\[[^\]\n]*\])+\s*=\s*\{\s*\n(.*?)^\};",
        source, re.S | re.M,
    )
    if not match:
        raise ValueError(f"catalog array {name!r} missing or not line-formatted")
    return match.group(1)


def names(source: str) -> list[str]:
    rows = array_body(source, NAME_ARRAY).splitlines()
    result = []
    for line in rows:
        if not line.strip():
            continue
        if not line.strip().endswith(","):
            raise ValueError(f"invalid {NAME_ARRAY} row: {line!r}")
        result.append(json.loads(line.strip()[:-1]))
    if not result or len({name.casefold() for name in result}) != len(result):
        raise ValueError("empty or duplicate card names")
    return result


def shared_ids(source: str) -> list[str]:
    result = RULE_ID.findall(source)
    rows = [line for line in source.splitlines()
            if line.strip() and not line.lstrip().startswith("//")]
    if len(result) != len(rows) or len(set(result)) != len(result):
        raise ValueError("invalid or duplicate shared card IDs")
    return result


def require_prefix(old: list[str], new: list[str], what: str) -> None:
    if new[:len(old)] != old:
        raise ValueError(f"{what} changed existing order or removed entries")


def check_tables(catalogs: dict[str, str], expected: list[str]) -> None:
    # Each source generator emits a row per ID and a trailing name comment.
    # This catches a silent omission, extra row or table-specific reordering.
    target = ["absent", *expected]
    for filename, tables in NAMED_ARRAYS.items():
        for table in tables:
            rows = [line.strip() for line in array_body(catalogs[filename], table).splitlines()
                    if line.strip()]
            actual = []
            for line in rows:
                _, separator, label = line.rpartition("//")
                if not separator:
                    raise ValueError(f"{filename}:{table} row lacks its card label")
                actual.append(label.strip())
            if actual != target:
                raise ValueError(f"{filename}:{table} does not match card ID order")
    # These profile arrays are ordered, but their existing generator doesn't
    # emit labels. Count them; order itself is supplied by the common KIND loop.
    for table in ("profiles_3", "profiles_4"):
        rows = [line for line in array_body(catalogs["entity_catalog.inc"], table).splitlines()
                if line.strip()]
        if len(rows) != len(target):
            raise ValueError(f"{table} has {len(rows)} rows; expected {len(target)}")


def audit(old: dict[str, str], new: dict[str, str]) -> dict:
    old_names = names(old["encoder_catalog.inc"])
    new_names = names(new["encoder_catalog.inc"])
    old_ids = shared_ids(old["rule_card_order.inc"])
    new_ids = shared_ids(new["rule_card_order.inc"])
    require_prefix(old_names, new_names, "card names")
    require_prefix(old_ids, new_ids, "shared rule IDs")
    if len(new_names) - len(old_names) != len(new_ids) - len(old_ids):
        raise ValueError("appended card names and shared rule IDs have different counts")
    mappings = {}
    for key, quoted in RULE_NAME.findall(new["rule_definitions.inc"]):
        if key in mappings:
            raise ValueError(f"duplicate rule name declaration: {key}")
        mappings[key] = json.loads(quoted)
    if any(key not in mappings for key in new_ids):
        raise ValueError("shared rule ID lacks a rule name declaration")
    if new_ids and [mappings[key] for key in new_ids] != new_names[-len(new_ids):]:
        raise ValueError("shared rule order disagrees with encoder names")
    for key in new_ids:
        if not re.search(rf"\bDefinition\s+rule_{re.escape(key)}\s*\{{",
                         new["rule_definitions.inc"]):
            raise ValueError(f"shared rule ID lacks its definition: {key}")
    check_definition_capacity(len(new_names))
    check_tables(old, old_names)
    check_tables(new, new_names)
    width = re.search(r"\bentity_semantic_width\s*=\s*(\d+)",
                      new["entity_catalog.inc"])
    # The identity-only ablation cannot represent a larger catalog, but the
    # semantic feature vocabulary and weights are independent of card count.
    identity_capacity = int(width.group(1)) if width else None
    if not identity_capacity:
        raise ValueError("unrecognized neural semantic feature width")
    identity_only_supported = len(new_names) <= identity_capacity
    return {
        "definition_id_storage_max": NATIVE_DEFINITION_ID_MAX,
        "definition_id_storage_remaining": NATIVE_DEFINITION_ID_MAX - len(new_names),
        "semantic_input_width": identity_capacity,
        "semantic_catalog_has_identity_column_limit": False,
        "identity_only_input_width": identity_capacity,
        "identity_only_supported": identity_only_supported,
        "identity_only_remaining_columns": max(0, identity_capacity - len(new_names)),
        "identity_only_overflow": max(0, len(new_names) - identity_capacity),
        "catalog_model_families": ["semantic", "identity_only"] if identity_only_supported else ["semantic"],
        "identity_capacity_scope": "legacy_identity_only_ablation_not_semantic_evaluation",
        "existing_count": len(old_names),
        "generated_count": len(new_names),
        "appended": [
            {"id": key, "name": label, "native_id": index}
            for index, (key, label) in enumerate(
                zip(new_ids[len(old_ids):], new_names[len(old_names):]),
                start=len(old_names) + 1,
            )
        ],
        "id_order": "passed",
        "table_alignment": "passed",
        "identity_capacity": identity_capacity,
        "identity_capacity_remaining": max(0, identity_capacity - len(new_names)) if width else None,
        "identity_supported": len(new_names) <= identity_capacity if width else None,
        "identity_overflow": max(0, len(new_names) - identity_capacity) if width else None,
        "files": {
            name: {
                "changed": old[name] != new[name],
                "baseline_sha256": digest(old[name]),
                "generated_sha256": digest(new[name]),
            }
            for name in FILES
        },
    }


def check_definition_capacity(count: int) -> None:
    if type(count) is not int or not 1 <= count <= NATIVE_DEFINITION_ID_MAX:
        raise ValueError(f"catalog definition count {count} exceeds native uint16 ID storage bound {NATIVE_DEFINITION_ID_MAX}")


def digest(source: str) -> str:
    # Normalized newlines make checks reproducible on Windows worktrees.
    return hashlib.sha256(source.encode("utf-8")).hexdigest()


def read_catalogs(directory: Path) -> dict[str, str]:
    return {name: (directory / name).read_text(encoding="utf-8") for name in FILES}


def inside(path: Path, parent: Path) -> bool:
    return path == parent or parent in path.parents


def reserved_native_ids(native: Path, baseline: dict[str, str]) -> tuple[list[str], list[str]]:
    """Reserve hand-written base IDs, not earlier authored overlay entries."""
    header = (native / "api/priority.hpp").read_text(encoding="utf-8")
    match = re.search(r"enum class CardKind[^\n]*\{(.*?)#define CARDS_SHARED_CARD", header, re.S)
    if not match:
        raise ValueError("unexpected native CardKind layout")
    body = re.sub(r"//[^\n]*|/\*.*?\*/", "", match.group(1), flags=re.S)
    ids = []
    for row in body.split(","):
        row = row.strip()
        if not row:
            continue
        token = re.fullmatch(r"([a-z][a-z0-9_]*)(?:\s*=\s*\d+)?", row)
        if not token:
            raise ValueError(f"unrecognized base CardKind entry: {row!r}")
        ids.append(token.group(1))
    base_names = names(baseline["encoder_catalog.inc"])
    suffix_count = len(shared_ids(baseline["rule_card_order.inc"]))
    expected = len(base_names) - suffix_count
    if len(ids) != expected or len(set(ids)) != len(ids):
        raise ValueError("base CardKind count does not match current catalog")
    return [*ids, "count"], base_names[:expected]


# Ordered neural feature ABI, not the native enum ID order. Any migration
# of the reference vocabulary needs an explicit model-schema decision.
NEURAL_SUBTYPE_COLUMNS = (
    'ARCHER', 'BIRD', 'CENTAUR', 'DEMON', 'DJINN', 'DRAKE',
    'DRUID', 'HORSE', 'MERFOLK', 'NIGHTMARE', 'OCTOPUS', 'ORC',
    'PLANT', 'RAT', 'SCOUT', 'SERPENT', 'SHAMAN', 'SKELETON',
    'SPHINX', 'SPIDER', 'UNICORN', 'VAMPIRE', 'HUMAN', 'ELF',
    'WIZARD', 'SOLDIER', 'BEAST', 'CAT', 'ANGEL', 'DINOSAUR',
    'SPIRIT', 'CLERIC', 'GOBLIN', 'WARRIOR', 'ROGUE', 'PHOENIX',
    'ELEMENTAL', 'DRAGON', 'WALL', 'PLAINS', 'ISLAND', 'SWAMP',
    'MOUNTAIN', 'FOREST', 'AURA', 'EQUIPMENT', 'THOPTER', 'GRIFFIN',
)


def reference_subtypes(reference: Path) -> list[str]:
    module = ast.parse((reference / "game/enums.py").read_text(encoding="utf-8-sig"))
    classes = [node for node in module.body if isinstance(node, ast.ClassDef) and node.name == "CardSubtype"]
    if len(classes) != 1:
        raise ValueError("expected one reference CardSubtype enum")
    result = []
    for node in classes[0].body:
        if isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant):
            continue
        if (not isinstance(node, ast.Assign) or len(node.targets) != 1
                or not isinstance(node.targets[0], ast.Name)
                or not isinstance(node.value, ast.Call)
                or not isinstance(node.value.func, ast.Name) or node.value.func.id != "auto"):
            raise ValueError("unexpected reference CardSubtype enum layout")
        result.append(node.targets[0].id)
    if not result or len(result) != len(set(result)):
        raise ValueError("empty or duplicate reference subtypes")
    return result


def require_neural_subtype_abi(reference: Path, *, allow_projection=False) -> list[str]:
    # Old references have no separate runtime vocabulary; the isolated adapter
    # still supports them. New references must keep their checked literal.
    frozen = reference / "game/ai/training/subtype_features.py"
    if frozen.is_file():
        tree = ast.parse(frozen.read_text(encoding="utf-8-sig"))
        nodes = [node.value for node in tree.body if isinstance(node, ast.Assign)
                 and any(isinstance(target, ast.Name) and target.id == "NEURAL_SUBTYPE_COLUMNS"
                         for target in node.targets)]
        if len(nodes) != 1 or ast.literal_eval(nodes[0]) != NEURAL_SUBTYPE_COLUMNS:
            raise ValueError("reference frozen neural subtype vocabulary changed")
    names = tuple(reference_subtypes(reference))
    if names[:len(NEURAL_SUBTYPE_COLUMNS)] != NEURAL_SUBTYPE_COLUMNS:
        raise ValueError("reference subtype feature ABI changed; migrate the neural schema before staging")
    extra = list(names[len(NEURAL_SUBTYPE_COLUMNS):])
    if extra and not allow_projection:
        raise ValueError("reference subtype feature ABI changed; explicitly allow subtype projection or migrate the neural schema")
    return extra


def feature_width_contract(source: str) -> tuple:
    # Freeze all entity schema dimensions, not only the subtype mask width.
    dimensions = re.search(r"entity_base_width\s*=\s*(\d+)\s*,\s*entity_semantic_width\s*=\s*(\d+)", source)
    table = re.search(r"EntityWidths entity_widths\[\]\s*=\s*\{(.*?)\};", source, re.S)
    if not dimensions or not table:
        raise ValueError("unrecognized entity feature dimensions")
    rows = re.findall(r"\{\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)\s*\}", table.group(1))
    if len(rows) != 3:
        raise ValueError("expected three entity schema width rows")
    return dimensions.groups(), tuple(rows)


def native_subtype_capacity(native: Path) -> int:
    header = (native / "rules/card_rules.hpp").read_text(encoding="utf-8")
    match = re.search(r"\bsubtype_capacity\s*=\s*(\d+)\s*;", header)
    if not match:
        raise ValueError("native subtype capacity constant missing")
    capacity = int(match.group(1))
    if capacity < 64 or capacity % 64 or capacity > 65535:
        raise ValueError("invalid native subtype capacity")
    return capacity


# C++ reserved words are legal authored labels (case-insensitive). Keep a
# reversible, reserved identifier namespace instead of changing logical tags.
SUBTYPE_ESCAPE_PREFIX = "catalog_kw_"
CPP_SUBTYPE_KEYWORDS = frozenset("""
alignas alignof and and_eq asm auto bitand bitor bool break case catch char
char8_t char16_t char32_t class compl concept const consteval constexpr
constinit const_cast continue co_await co_return co_yield decltype default
delete do double dynamic_cast else enum explicit export extern false float
for friend goto if inline int long mutable namespace new noexcept not not_eq
nullptr operator or or_eq private protected public register reinterpret_cast
requires return short signed sizeof static static_assert static_cast struct
switch template this thread_local throw true try typedef typeid typename
union unsigned using virtual void volatile wchar_t while xor xor_eq
import module final override
""".split())


def native_subtype_identifier(label: str) -> str:
    name = label.lower()
    if (not re.fullmatch(r"[a-z][a-z0-9_]*", name) or name in {"none", "count"}
            or name.startswith(SUBTYPE_ESCAPE_PREFIX)):
        raise ValueError(f"invalid logical subtype label: {label!r}")
    return SUBTYPE_ESCAPE_PREFIX + name if name in CPP_SUBTYPE_KEYWORDS else name


def logical_subtype_name(identifier: str) -> str:
    if identifier.startswith(SUBTYPE_ESCAPE_PREFIX):
        name = identifier[len(SUBTYPE_ESCAPE_PREFIX):]
        if name not in CPP_SUBTYPE_KEYWORDS:
            raise ValueError("invalid escaped native subtype identifier")
        return name
    if native_subtype_identifier(identifier) != identifier:
        raise ValueError("unescaped C++ subtype keyword")
    return identifier


def native_subtype_names(native: Path) -> list[str]:
    """Read logical subtype names in exact native ID order, decoding escapes."""
    header = (native / "rules/card_rules.hpp").read_text(encoding="utf-8")
    match = re.search(r"enum class Subtype[^\n]*\{(.*?)\};", header, re.S)
    if not match:
        raise ValueError("unexpected native Subtype layout")
    body = re.sub(r"//[^\n]*|/\*.*?\*/", "", match.group(1), flags=re.S)
    values = [value.strip() for value in body.split(",") if value.strip()]
    if (not values or values[0] != "none" or values[-1] != "count"
            or len(values) != len(set(values)) or len(values) - 1 > native_subtype_capacity(native)
            or any(not re.fullmatch(r"[a-z][a-z0-9_]*", value) for value in values)):
        raise ValueError("invalid native Subtype layout")
    names = [logical_subtype_name(value) for value in values[1:-1]]
    if len(set(names)) != len(names):
        raise ValueError("duplicate logical native subtype")
    return names


def check_overlay_recipes(catalogs: dict[str, str], overlay: list[dict], *,
                          allow_rules_only=False, allow_entity_choices=False) -> None:
    """Check that the fixed-plan overlay has nonempty generated action recipes."""
    if not overlay:
        return
    labels = [card["name"] for card in overlay]
    dynamic = [card["name"] for card in overlay if card.get("requires_dynamic_recipe")]
    if dynamic and not (allow_rules_only or allow_entity_choices):
        raise ValueError("dynamic action recipes are not neural-ready: " + ", ".join(dynamic)
                         + "; use --allow-rules-only for isolated rules testing")
    if allow_entity_choices and dynamic:
        check_choice_recipes(catalogs["entity_catalog.inc"], overlay)
    fixed = [card["name"] for card in overlay if card["name"] not in dynamic and card.get("kind") != "LAND" and not card.get("token")]
    ids = [card["id"] for card in overlay]
    if names(catalogs["encoder_catalog.inc"])[-len(labels):] != labels or shared_ids(
        catalogs["rule_card_order.inc"]
    )[-len(ids):] != ids:
        raise ValueError("authored overlay is not the final ordered catalog suffix")
    for filename, families in (
        ("encoder_catalog.inc", (("spell_templates", "activation_templates"),)),
        ("entity_catalog.inc", tuple((f"spell_v{v}", f"activation_v{v}") for v in (2, 3, 4))),
    ):
        for spell_table, activation_table in families:
            for table, required in (
                (spell_table, fixed),
                (activation_table, [card["name"] for card in overlay if card["has_activation"]]),
            ):
                rows = {}
                for line in array_body(catalogs[filename], table).splitlines():
                    row, separator, label = line.rpartition("//")
                    if separator:
                        rows[label.strip()] = row.strip()
                for label in required:
                    if not re.match(r"\{\s*true(?:,|\s)", rows.get(label, "")):
                        raise ValueError(f"{filename}:{table} has no supported action recipe for {label!r}")
                if table == spell_table:
                    for label in dynamic:
                        if not re.fullmatch(r"\{\s*\}\s*,", rows.get(label, "")):
                            raise ValueError(f"{filename}:{table} unexpected dynamic recipe for {label!r}")

    mana_cards = {card["name"]: len(card["mana_abilities"]) for card in overlay if card.get("mana_abilities")}
    if mana_cards:
        for schema in (2, 3, 4):
            rows = {line.rpartition("//")[2].strip(): line.rpartition("//")[0]
                    for line in array_body(catalogs["entity_catalog.inc"], f"mana_v{schema}").splitlines() if "//" in line}
            for label, count in mana_cards.items():
                if len(re.findall(r"\{\s*true(?:,|\s)", rows.get(label, ""))) != count:
                    raise ValueError(f"mana_v{schema}: incomplete mana action recipes for {label!r}")


def check_choice_recipes(source, overlay):
    expected = [(card["id"], mode, "false" if card["choice_modes"] else "true")
                for card in overlay if card.get("requires_dynamic_recipe")
                for mode in (range(1, card["choice_modes"] + 1) if card["choice_modes"] else (0,))]
    if not expected or "#define CARDS_AUTHORED_CHOICE_RECIPES 1" not in source:
        raise ValueError("missing authored entity choice table")
    for schema in (2, 3, 4):
        rows = array_body(source, f"choice_v{schema}").splitlines()
        actual = []
        for row in rows:
            match = re.match(r"^\s*\{CardKind::(\w+), (\d+), (true|false), ([0-3]), \{true,", row)
            if not match:
                raise ValueError(f"invalid choice recipe in schema {schema}")
            key, mode, variable, roles = match.groups()
            if (variable == "true") != (int(roles) != 0):
                raise ValueError(f"invalid X role mask in schema {schema}")
            actual.append((key, int(mode), variable))
        if actual != expected:
            raise ValueError(f"incomplete or reordered choice recipes in schema {schema}")


# Start a fresh interpreter to avoid importing native modules from this branch
# and to keep the reference's mutable module globals out of the parent process.
WORKER = r'''
import json
import os
from pathlib import Path
import runpy
import sys

reference, bundles, output = map(Path, sys.argv[1:4])
manifest = json.loads(sys.argv[4])
sys.path.insert(0, str(reference))
os.environ["CARDS_PYTHON_REFERENCE"] = str(reference)

projection = None
if manifest.get("subtype_projection"):
    adapter = runpy.run_path(str(bundles.with_name("catalog_subtype_projection.py")),
                             run_name="catalog_subtype_projection")
    projection = adapter["install"](manifest["neural_subtype_columns"])

overlay = []
if manifest["definitions"]:
    loader = runpy.run_path(str(bundles.with_name("catalog_input.py")), run_name="catalog_input")
    overlay = loader["install"](
        manifest["definitions"],
        reserved_ids=manifest["reserved_ids"],
        reserved_names=manifest["reserved_names"],
    )

from native.tools.catalog.generate_rule_catalog import generated_files
if manifest["native_subtypes"]:
    # The legacy compiler only listed a small subset of the reference enum.
    # Extend its mapping in the isolated process, not in the reference worktree.
    from game.enums import CardSubtype
    rule_module = sys.modules["native.tools.catalog.generate_rule_catalog"]
    allowed = manifest["native_subtype_map"]
    rule_module.SUBTYPES = {
        subtype: allowed[subtype.name.lower()] for subtype in CardSubtype if subtype.name.lower() in allowed
    }
from native.tools.catalog.generate_encoder_catalog import catalog
from native.tools.catalog import generate_entity_catalog as entity_generator

if any(card.get("special_probe_targets") or card.get("sacrifice_subtype") or card.get("sacrifice_kind") for card in overlay):
    from game.cards.rule_catalog import RULE_CARDS
    from native.tools.catalog import generate_encoder_catalog as encoder_generator
    ids = {card["id"] for card in overlay if card.get("special_probe_targets") or card.get("sacrifice_subtype") or card.get("sacrifice_kind")}
    witnesses = runpy.run_path(str(bundles.with_name("catalog_fixed_witnesses.py")),
                               run_name="catalog_fixed_witnesses")
    witnesses["install"](encoder_generator, entity_generator,
                         [rule for rule in RULE_CARDS if rule.id in ids])

def write(name, content):
    (output / name).write_text(content, encoding="utf-8", newline="\n")

for name, content in generated_files().items():
    if name not in ("rule_definitions.inc", "rule_card_order.inc"):
        raise ValueError("unexpected rule generator output: " + name)
    write(name, content)
write("encoder_catalog.inc", "\n".join(catalog()) + "\n")
if manifest.get("entity_choices") and any(card.get("requires_dynamic_recipe") for card in overlay):
    from game.cards.rule_catalog import RULE_CARDS
    ids = {card["id"] for card in overlay if card.get("requires_dynamic_recipe")}
    rules = [rule for rule in RULE_CARDS if rule.id in ids]
    choices = runpy.run_path(str(bundles.with_name("catalog_choice_recipes.py")), run_name="catalog_choice_recipes")
    entity_lines = choices["generate"](entity_generator, rules)
else:
    entity_lines = entity_generator.catalogue()
write("entity_catalog.inc", "\n".join(entity_lines) + "\n")
module = runpy.run_path(str(bundles), run_name="catalog_build_bundles")
write("ability_bundles.inc", "\n".join(module["catalogue"]()) + "\n")
write("overlay.json", json.dumps(overlay, indent=2) + "\n")
if projection:
    from game.enums import CardSubtype
    for subtype in CardSubtype:
        if subtype.name not in manifest["neural_subtype_columns"]:
            projection.verify_unknown_category(subtype.name)
            projection.verify_unknown_tactical_category(subtype.name)
    write("subtype_projection.json", json.dumps(projection.report(), indent=2) + "\n")
'''


def compile_reference(reference: Path, bundles: Path, output: Path, *,
                      definitions=(), reserved_ids=(), reserved_names=(),
                      native_subtypes=(), entity_choices=False, subtype_projection=False) -> list[dict]:
    for name in ("generate_rule_catalog.py", "generate_encoder_catalog.py",
                 "generate_entity_catalog.py"):
        if not (reference / "native/tools/catalog" / name).is_file():
            raise ValueError(f"missing reference generator: {name}")
    native_subtypes = tuple(native_subtypes)
    manifest = json.dumps({
        "definitions": [str(path) for path in definitions],
        "reserved_ids": list(reserved_ids),
        "reserved_names": list(reserved_names),
        "native_subtypes": list(native_subtypes),
        "native_subtype_map": {name: native_subtype_identifier(name) for name in native_subtypes},
        "entity_choices": entity_choices,
        "subtype_projection": subtype_projection,
        "neural_subtype_columns": list(NEURAL_SUBTYPE_COLUMNS),
    })
    result = subprocess.run(
        [sys.executable, "-I", "-B", "-c", WORKER, str(reference), str(bundles), str(output), manifest],
        cwd=reference, capture_output=True, encoding="utf-8", errors="replace", check=False,
    )
    if result.returncode:
        raise ValueError("reference compilation failed:\n" + (result.stderr or result.stdout).strip())
    if result.stdout:
        print(result.stdout, end="")
    if result.stderr:
        print(result.stderr, end="", file=sys.stderr)
    return json.loads((output / "overlay.json").read_text(encoding="utf-8"))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, required=True,
                        help="Path to Cards/ in the authored Python reference worktree")
    parser.add_argument("--native-root", type=Path,
                        default=Path(__file__).resolve().parents[1] / "native")
    parser.add_argument("--output", type=Path, required=True,
                        help="New artifact directory; live catalogs are never changed")
    inputs = parser.add_mutually_exclusive_group()
    inputs.add_argument("--definitions", type=Path, action="append", default=[],
                        help="Authored schema-1–6 JSON batch; repeat in stable catalog order")
    inputs.add_argument("--manifest", type=Path, help="Verified ordered catalog manifest, anchored at Cards root")
    choices = parser.add_mutually_exclusive_group()
    choices.add_argument("--allow-rules-only", action="store_true",
                        help="Stage dynamic-rule definitions for isolated native testing, not neural search")
    choices.add_argument("--allow-entity-choices", action="store_true",
                        help="Stage authored X/modal recipes for entity models only (not pooled schema 1)")
    parser.add_argument("--allow-subtype-projection", action="store_true",
                        help="Allow appended rule subtype names, projecting them out of the frozen neural vocabulary")
    parser.add_argument("--check", action="store_true",
                        help="Require all five regenerated files to equal the baseline")
    args = parser.parse_args()
    reference, native, output = (p.resolve() for p in
                                 (args.reference, args.native_root, args.output))
    baseline = native / "generated"
    if inside(output, baseline) or inside(output, reference):
        parser.error("output must be outside the live generated directory and reference worktree")
    if output.exists():
        parser.error("output directory already exists; choose a fresh path")
    output.mkdir(parents=True)
    report = {
        "reference": str(reference),
        "baseline": str(baseline),
        "mode": "check" if args.check else "stage",
        "status": "failed",
        "native_build": "not_run",
        "runtime_semantics": "not_validated",
        "definition_inputs": [],
        "overlay": [],
    }
    try:
        old = read_catalogs(baseline)
        definitions = [path.resolve() for path in args.definitions]
        manifest_expected = None
        if args.manifest:
            from catalog_manifest import load_manifest, text_sha256
            manifest_path = args.manifest.resolve()
            manifest_hash = text_sha256(manifest_path)
            definitions, manifest_expected = load_manifest(manifest_path, native, old)
            report["manifest"] = {"path": str(manifest_path), "normalized_sha256": manifest_hash,
                                  "expected_count": len(manifest_expected)}
        if len(set(definitions)) != len(definitions):
            raise ValueError("duplicate --definitions path")
        for path in definitions:
            report["definition_inputs"].append({
                "path": str(path),
                "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            })
        reserved_ids, reserved_names = reserved_native_ids(native, old) if definitions else ([], [])
        subtypes = native_subtype_names(native)
        report["native_subtype_count"] = len(subtypes)
        report["native_subtype_capacity"] = native_subtype_capacity(native)
        extra = require_neural_subtype_abi(reference, allow_projection=args.allow_subtype_projection)
        if set(subtypes) != {name.lower() for name in reference_subtypes(reference)}:
            raise ValueError("native and reference subtype vocabularies differ; append matching native names first")
        report["neural_subtype_projection"] = "explicit_lossy" if extra else "not_needed"
        report["unrepresented_neural_subtypes"] = extra
        report["neural_subtype_columns"] = len(NEURAL_SUBTYPE_COLUMNS)
        report["neural_subtype_abi"] = "passed"
        bundles = native.parent / "tools/generate_ability_bundles.py"
        with tempfile.TemporaryDirectory(prefix="catalog-build-", dir=output) as temp:
            temporary = Path(temp)
            report["overlay"] = compile_reference(
                reference, bundles, temporary, definitions=definitions,
                reserved_ids=reserved_ids, reserved_names=reserved_names,
                native_subtypes=subtypes if definitions or extra else (),
                entity_choices=args.allow_entity_choices, subtype_projection=bool(extra),
            )
            new = read_catalogs(temporary)
            if extra:
                expected_widths = feature_width_contract(old["entity_catalog.inc"])
                actual_widths = feature_width_contract(new["entity_catalog.inc"])
                report["expected_feature_widths"] = expected_widths
                report["generated_feature_widths"] = actual_widths
                if expected_widths != actual_widths:
                    raise ValueError("subtype projection changed entity feature dimensions: "
                                     f"expected {expected_widths}, generated {actual_widths}")
                report["projected_subtype_memberships"] = json.loads(
                    (temporary / "subtype_projection.json").read_text(encoding="utf-8"))
                report["model_dimensions_unchanged"] = True
                report["semantic_unknown_subtype_marker"] = "passed"
                report["tactical_unknown_subtype_marker"] = "passed"
            report.update(audit(old, new))
            if manifest_expected is not None:
                from catalog_manifest import identity_rows
                if text_sha256(manifest_path) != manifest_hash:
                    raise ValueError("manifest changed during generation")
                _, final_expected = load_manifest(manifest_path, native, old)
                if final_expected != manifest_expected or identity_rows(native, new) != manifest_expected:
                    raise ValueError("generated catalog does not match manifest identity order")
                report["manifest_identity_order"] = "passed"
            dynamic = [card["name"] for card in report["overlay"] if card.get("requires_dynamic_recipe")]
            report["rules_only_definitions"] = dynamic if not args.allow_entity_choices else []
            report["entity_only_definitions"] = dynamic if args.allow_entity_choices else []
            # A projected card is executable by existing models, but cannot
            # be advertised as having a complete subtype representation.
            report["overlay_neural_ready"] = not dynamic and not report.get("projected_subtype_memberships")
            report["overlay_subtype_features_complete"] = not report.get("projected_subtype_memberships")
            check_overlay_recipes(new, report["overlay"], allow_rules_only=args.allow_rules_only,
                                  allow_entity_choices=args.allow_entity_choices)
            report["overlay_entity_ready"] = (not dynamic or args.allow_entity_choices) and report["overlay_subtype_features_complete"]
            if definitions:
                report["overlay_action_recipes"] = ("entity_only" if args.allow_entity_choices else "rules_only") if dynamic else "passed"
            changed = [name for name in FILES if report["files"][name]["changed"]]
            if args.check and changed:
                raise ValueError("baseline differs: " + ", ".join(changed))
            staged = output / "generated"
            staged.mkdir()
            for name, source in new.items():
                (staged / name).write_text(source, encoding="utf-8", newline="\n")
        report["status"] = "passed"
    except (OSError, ValueError, subprocess.CalledProcessError) as error:
        report["error"] = str(error)
        print(f"Catalog build failed: {error}", file=sys.stderr)
    finally:
        (output / "summary.json").write_text(
            json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(output / "summary.json")
    return 0 if report["status"] == "passed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
