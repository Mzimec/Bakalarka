"""Use a local Ollama model as an external agent for evaluate_external.py."""

import argparse
import json
from pathlib import Path
import sys
from urllib.request import Request, urlopen


RULES = Path(__file__).resolve().parents[1] / "data/starter_rules_text.json"
SYSTEM = (
    "You play Magic: The Gathering to win. See the board from your seat and choose one legal action. "
    "Each menu is the current decision; declaring attackers, casting and targeting may take multiple decisions. "
    "Respect combat, mana, threats, and timing. Act only from the provided information. "
    'Respond with one JSON object {"choice": <zero-based menu index>}.'
)


def choose(args, rules, decision):
    view = decision["view"]
    visible = view.casefold()
    descriptions = []
    length = 0
    for name, card in rules.items():
        if name.casefold() not in visible:
            continue
        hint = f"{name}: {card['oracle_text']}"
        if length + len(hint) < 1600:
            descriptions.append(hint)
            length += len(hint)
    options = "\n".join(f"{i}. {item['label']}" for i, item in enumerate(decision["actions"]))
    card_text = "\n".join(descriptions)
    last = len(decision["actions"]) - 1
    prompt = (f"You are player {decision['actor'] + 1}.\n{view}\n"
              f"Card text:\n{card_text}\n"
              f"Legal options (choose an index from 0 to {last}):\n{options}")
    body = {
        "model": args.model, "stream": False, "think": False,
        "messages": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": prompt}],
        "format": {
            "type": "object", "required": ["choice"], "additionalProperties": False,
            "properties": {"choice": {"type": "integer", "minimum": 0, "maximum": last}},
        },
        "options": {"temperature": 0, "seed": args.seed, "num_ctx": args.context, "num_predict": 32},
    }
    request = Request(args.endpoint, json.dumps(body).encode("utf-8"), {"Content-Type": "application/json"})
    with urlopen(request, timeout=args.timeout) as response:
        message = json.load(response)["message"]["content"]
    choice = json.loads(message)["choice"]
    if type(choice) is not int or not 0 <= choice <= last:
        raise ValueError(f"Ollama returned a choice outside [0, {last}].")
    return choice


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="qwen3:8b")
    parser.add_argument("--endpoint", default="http://127.0.0.1:11434/api/chat")
    parser.add_argument("--timeout", type=int, default=75)
    parser.add_argument("--context", type=int, default=4096)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.timeout < 1 or args.context < 512:
        parser.error("timeout must be positive and context must be at least 512")
    rules = json.loads(RULES.read_text(encoding="utf-8"))
    try:
        for line in sys.stdin:
            decision = json.loads(line)
            if decision["version"] != 1 or decision["type"] != "decision":
                raise ValueError("Unsupported agent request.")
            action = choose(args, rules, decision)
            print(json.dumps({"id": decision["id"], "choice": action}), flush=True)
    except (OSError, KeyError, TypeError, ValueError) as error:
        parser.exit(1, f"Ollama agent failed: {error}\n")


if __name__ == "__main__":
    main()
