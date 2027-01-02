"""Build test-only native tables exercising the R1 module via normal engine resolution.

A schema-9 stub supplies catalog identity/metadata for synthetic fixture
cards. Its old neural recipe is intentionally NOT the new IR's graph. This
stage is never installable and must not be used for training or evaluation.
"""
import argparse
import json
import tempfile
from pathlib import Path
from compile_rules_ir import compile_module
from stage_native_rules import compile_rules
from stage_native_catalog import compile_catalog, publish, fresh

FIXTURES = Path(__file__).resolve().parent/"rules_ir"/"fixtures"


def stage(native, output):
    native, output = fresh(native, output)
    # For advanced target/payment wrappers, the legacy neural classifier can
    # reject the real rule. Supply explicitly test-only identity-aligned
    # placeholders, then use the real decoded schema-9 wrappers for gameplay.
    rules, rule_report = compile_rules(native, [FIXTURES/"cards.json"])
    stub = json.loads((FIXTURES/"cards.json").read_text())
    for row in stub["cards"]:
        if row["id"] in {"r1_probe_optional","r1_probe_pair","r1_probe_range",
                          "r1_probe_layers","r1_probe_dynamic","r1_probe_payment","r1_probe_distinct","r1_probe_bonus","r1_probe_lands"}:
            row["mana"] = "{0}"
            row.pop("payment_options",None)
            row["program"] = {"commands":[{"op":"GAIN_LIFE","amount":1}]}
    with tempfile.TemporaryDirectory() as temp:
        path = Path(temp)/"fixtures.json"
        path.write_text(json.dumps(stub))
        tables, report = compile_catalog(native, [path])
    if tables["rule_card_order.inc"] != rules["rule_card_order.inc"]:
        raise ValueError("fixture identity alignment")
    tables.update(rules)
    cpp, graph, module = compile_module(FIXTURES/"abilities.json", native)
    name = "rule_definitions.inc"
    base = tables[name]
    pivot = 'inline constexpr std::string_view rule_r1_probe_sequence_name'
    if base.count(pivot) != 1:
        raise ValueError("fixture identity mismatch")
    prefix, suffix = base.split(pivot, 1)
    suffix = pivot + suffix
    for old, replacement in (
        (".immediate = {Op::gain_life, 1}", ".immediate = {.op = Op::semantic_program, .semantic = &r1_program_sequence}"),
        (".command = {Op::gain_life, 1}", ".command = {.op = Op::semantic_program, .semantic = &r1_program_entry}"),
        (".immediate = {Op::destroy}", ".immediate = {.op = Op::semantic_program, .semantic = &r1_program_targeted}"),
        (".immediate = {Op::gain_life, 7}", ".immediate = {.op = Op::semantic_program, .semantic = &r1_program_batch}"),
        (".immediate = {Op::draw, 7}", ".immediate = {.op = Op::semantic_program, .semantic = &r1_program_player_targeted}"),
        (".command = {Op::tap}", ".command = {.op = Op::semantic_program, .semantic = &r1_program_targeted_trigger}"),
        (".command = {Op::untap}", ".command = {.op = Op::semantic_program, .semantic = &r1_program_targeted_activation}"),
        (".immediate = {Op::gain_life, 31}", ".immediate = {.op = Op::semantic_program, .semantic = &r1_program_choices}"),
        (".command = {Op::gain_life, 32}", ".command = {.op = Op::semantic_program, .semantic = &r1_program_choice_trigger}"),
        (".command = {Op::gain_life, 33}", ".command = {.op = Op::semantic_program, .semantic = &r1_program_choice_activation}"),
        (".immediate = {Op::gain_life, 34}", ".immediate = {.op = Op::semantic_program, .semantic = &r1_program_search}"),
        (".immediate = {Op::damage, 71}", ".immediate = {.op = Op::semantic_program, .semantic = &r1_program_damage}"),
        (".immediate = {Op::gain_life, 72}", ".immediate = {.op = Op::semantic_program, .semantic = &r1_program_damage_batch}"),
        (".effect = Effect::counter,\n    .target = Target::spell,\n    .instant = true,", ".effect = Effect::command,\n    .target = Target::spell,\n    .instant = true,\n    .immediate = {.op = Op::semantic_program, .semantic = &r1_program_counter},"),
        (".command = {Op::gain_life, 73}", ".command = {.op = Op::semantic_program, .semantic = &r1_program_event_player}, .binding = EventBinding::player"),
        (".command = {Op::gain_life, 76}", ".command = {.op = Op::semantic_program, .semantic = &r1_program_event_object}, .binding = EventBinding::creature"),
        (".command = {Op::gain_life, 74}", ".command = {.op = Op::semantic_program, .semantic = &r1_program_lki}"),
        (".command = {Op::damage, 77}", ".command = {.op = Op::semantic_program, .semantic = &r1_program_fight}"),
        (".command = {Op::damage, 75}", ".command = {.op = Op::semantic_program, .semantic = &r1_program_damage_activation}"),
        (".command = {Op::gain_life, 78}", ".command = {.op = Op::semantic_program, .semantic = &r1_program_binary}"),
        (".command = {Op::gain_life, 79}", ".command = {.op = Op::semantic_program, .semantic = &r1_program_sacrifice}, .binding = EventBinding::player"),
        (".command = {Op::gain_life, 80}", ".command = {.op = Op::semantic_program, .semantic = &r1_program_delayed}, .binding = EventBinding::player"),
        (".command = {Op::gain_life, 81}", ".command = {.op = Op::semantic_program, .semantic = &r1_program_return}"),
        (".immediate = {Op::gain_life, 82}", ".immediate = {.op = Op::semantic_program, .semantic = &r1_program_reanimate}"),
        (".immediate = {.op = Op::modify_target, .amount = 83, .toughness_delta = 0}", ".immediate = {.op = Op::semantic_program, .semantic = &r1_program_optional}"),
        (".immediate = {Op::creature_deals_damage, 3}", ".immediate = {.op = Op::semantic_program, .semantic = &r1_program_pair}"),
        (".immediate = {.op = Op::modify_target, .amount = 84, .toughness_delta = 0}", ".immediate = {.op = Op::semantic_program, .semantic = &r1_program_range}"),
        (".immediate = {.op = Op::modify_target, .amount = 85, .toughness_delta = 0}", ".immediate = {.op = Op::semantic_program, .semantic = &r1_program_layers}"),
        (".immediate = {Op::gain_life, 86}", ".immediate = {.op = Op::semantic_program, .semantic = &r1_program_dynamic}"),
        (".immediate = {Op::damage, 87}", ".immediate = {.op = Op::semantic_program, .semantic = &r1_program_payment}"),
        (".immediate = {Op::gain_life, 88}", ".immediate = {.op = Op::semantic_program, .semantic = &r1_program_distinct}"),
        (".immediate = {Op::damage, 89}", ".immediate = {.op = Op::semantic_program, .semantic = &r1_program_bonus}"),
        (".immediate = {Op::gain_life, 90}", ".immediate = {.op = Op::semantic_program, .semantic = &r1_program_lands}"),
    ):
        if suffix.count(old) != 1:
            raise ValueError("fixture stub changed; reject substitution")
        suffix = suffix.replace(old, replacement)
    tables[name] = prefix + cpp + "\n" + suffix
    report = {"status": "staged_test_only", "schema_version": 10, "fixture_definitions": report["appended"],
              "installable": False, "neural_ready": False,
              "note": "The fixture's legacy neural rows are placeholders. R1 graphs are separate.",
              "module": module}
    publish(output, {**{Path("generated")/n: t for n,t in tables.items()},
                     Path("semantic_graphs.json"): json.dumps(graph, indent=2)+"\n",
                     Path("summary.json"): json.dumps(report, indent=2)+"\n"})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--native", type=Path, default=Path(__file__).resolve().parents[1]/"native")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    try:
        stage(args.native, args.output)
    except (OSError, ValueError) as exc:
        parser.exit(1, f"R1 fixture error: {exc}\n")
    print(args.output/"summary.json")
