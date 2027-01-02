"""Audit R1 translations of validated schema-9 program bodies (not full cards)."""
import argparse
import csv
import io
import json
from pathlib import Path
from catalog_compiler import ir
from catalog_compiler.vocabulary import native_enums
from catalog_input import load_cards
from rules_ir.legacy_adapter import audit
from stage_native_catalog import fresh, publish

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--definitions", type=Path, action="append", required=True)
    parser.add_argument("--native", type=Path, default=Path(__file__).resolve().parents[1]/"native")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    try:
        native, output = fresh(args.native, args.output)
        enums = native_enums(native)
        cards = load_cards(args.definitions, ir, enums)
        summary, module = audit(cards, [x.name for x in enums.CardSubtype])
        summary["blocker_type_count"]=len(summary["primary_reasons"])
        buf=io.StringIO(newline="")
        writer=csv.DictWriter(buf,fieldnames=("card_id","role","reason"),extrasaction="ignore",lineterminator="\n")
        writer.writeheader()
        writer.writerows(r for r in summary["rows"] if r["status"]=="blocked")
        publish(output, {Path("summary.json"):json.dumps(summary,indent=2)+"\n",
                         Path("translated_abilities.json"):json.dumps(module,indent=2)+"\n",
                         Path("migration_blockers.csv"):buf.getvalue()})
    except (OSError, ValueError) as exc:
        parser.exit(1,f"R1 migration audit error: {exc}\n")
    print(output/"summary.json")

if __name__ == "__main__":
    main()
