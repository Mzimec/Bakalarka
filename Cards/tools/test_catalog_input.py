"""Tests for schema-1 decoding and isolated overlays (synthetic definitions)."""
from enum import Enum
from pathlib import Path
from types import SimpleNamespace
import json
import inspect
import shutil
import tempfile
import unittest
from unittest.mock import Mock, patch

import build_catalogs as build
import catalog_input as loader
from test_build_catalogs import make_catalogs


# Minimal stand-ins for the published reference IR constructors. The real
# reference has already been checked on the user's machine by C01; the C02
# smoke batch is intended for a real compile using that worktree.
def record(**kwargs):
    return SimpleNamespace(**kwargs)


def make_rules():
    return SimpleNamespace(
        Target=Enum("Target", "ANY_DAMAGEABLE CREATURE SPELL ARTIFACT ENCHANTMENT GRAVEYARD_CARD PLAYER"),
        Op=Enum("Op", " ".join(loader.OPS)),
        Duration=Enum("Duration", "UNTIL_CLEANUP"),
        SourceCharacteristic=Enum("SourceCharacteristic", "POWER TOUGHNESS COUNTERS"),
        Event=Enum("Event", " ".join(loader.DEATH_TRIGGER_EVENTS)),
        TokenKind=Enum("TokenKind", " ".join(loader.TOKEN_KINDS)),
        SacrificeKind=Enum("SacrificeKind", " ".join(loader.SACRIFICE_KINDS)),
        RecipientController=Enum("RecipientController", "ANY OWN OPPOSING"),
        StaticRecipient=Enum("StaticRecipient", " ".join(loader.STATIC_RECIPIENTS)),
        ManaProduction=lambda color, **kwargs: record(color=color, **kwargs),
        StaticModifier=lambda recipient, **kwargs: record(recipient=recipient, **kwargs),
        CreatureGroup=lambda controller, **kwargs: record(controller=controller, **kwargs),
        Command=lambda op, **kwargs: record(op=op, **kwargs),
        Program=lambda key, commands, **kwargs: record(key=key, commands=commands, **kwargs),
        Mode=lambda label, program: record(label=label, program=program),
        Activation=lambda mana, program, **kwargs: record(mana=mana, program=program, **kwargs),
        Trigger=lambda event, program: record(event=event, program=program),
        RuleCard=lambda **kwargs: record(activations=kwargs.pop("activations", ()),
                                        triggers=kwargs.pop("triggers", ()), **kwargs),
        RULE_CARDS=(),
        APPENDED_RULE_CARDS=(),
    )


ENUMS = SimpleNamespace(
    CardType=Enum("CardType", "CREATURE INSTANT SORCERY ARTIFACT ENCHANTMENT"),
    ManaType=Enum("ManaType", "WHITE BLUE BLACK RED GREEN COLORLESS"),
    CardSubtype=Enum("CardSubtype", "ELF SOLDIER"),
)


def creature(**updates):
    return dict(id="sample_creature", name="Sample Creature", kind="CREATURE", mana="{2}{G}",
                power=4, toughness=2, **updates)


def spell(**updates):
    return dict(id="sample_spell", name="Sample Spell", kind="INSTANT", mana="{2}{W}{U}",
                program={"target": "CREATURE", "commands": [{"op": "DAMAGE", "amount": 2}]},
                **updates)


class DecodeTests(unittest.TestCase):
    def setUp(self):
        self.rules = make_rules()

    def decode(self, raw):
        return loader.decode_card(raw, "test", self.rules, ENUMS)

    def test_creature(self):
        card = self.decode(creature(subtypes=["elf"], keywords=["Reach"]))
        self.assertEqual(card.color.name, "GREEN")
        self.assertEqual(card.colors, (ENUMS.ManaType.GREEN,))
        self.assertEqual(card.subtypes, (ENUMS.CardSubtype.ELF,))
        self.assertEqual(card.keywords, ("reach",))

    def test_multicolor_and_target(self):
        card = self.decode(spell())
        self.assertEqual(tuple(c.name for c in card.colors), ("WHITE", "BLUE"))
        self.assertEqual(card.color.name, "WHITE")
        self.assertEqual(card.program.target.name, "CREATURE")
        self.assertEqual(card.program.commands[0].op.name, "DAMAGE")

    def test_probe_batch(self):
        path = Path(__file__).parent / "catalog_examples/legacy_decoder_probe.json"
        cards = loader.load_cards((path,), self.rules, ENUMS)
        self.assertEqual(len(cards), 2)
        self.assertEqual(cards[0].activations[0].program.commands[0].toughness, 2)
        self.assertEqual(cards[0].triggers[0].event.name, "SELF_ENTERS")
        self.assertEqual([cmd.op.name for cmd in cards[1].program.commands], ["DRAW", "GAIN_LIFE"])

    def test_unsupported_field(self):
        with self.assertRaisesRegex(loader.InputError, "unsupported fields: modes"):
            self.decode(creature(modes=[]))

    def test_unknown_op(self):
        row = spell()
        row["program"]["commands"][0]["op"] = "CUSTOM"
        with self.assertRaisesRegex(loader.InputError, "unsupported operation"):
            self.decode(row)

    def test_ignored_operand_rejected(self):
        row = spell()
        row["program"] = {"target": "SPELL", "commands": [{"op": "COUNTER", "amount": 2}]}
        with self.assertRaisesRegex(loader.InputError, "unsupported fields: amount"):
            self.decode(row)

    def test_invalid_activation_count(self):
        row = {"mana": "{2}", "program": {"commands": [{"op": "DRAW", "amount": 1}]}}
        with self.assertRaisesRegex(loader.InputError, "at most one activation"):
            self.decode(creature(activations=[row, row]))

    def test_variable_mana_rejected(self):
        row = creature()
        row["mana"] = "{X}{G}"
        with self.assertRaisesRegex(loader.InputError, "fixed generic"):
            self.decode(row)

    def test_target_mismatch(self):
        row = spell()
        row["program"]["target"] = None
        with self.assertRaisesRegex(loader.InputError, "operation/target"):
            self.decode(row)

    def test_invalid_native_name(self):
        row = creature()
        row["name"] = 'Invalid " C++ Name'
        with self.assertRaisesRegex(loader.InputError, "printable ASCII"):
            self.decode(row)

    def test_invalid_kind_no_silent_fallback(self):
        row = creature()
        row["kind"] = "LAND"
        with self.assertRaisesRegex(loader.InputError, "unsupported card type"):
            self.decode(row)

    def test_mana_derived_primary_color_cannot_disagree(self):
        with self.assertRaisesRegex(loader.InputError, "primary color"):
            self.decode(creature(primary_color="RED"))

    def test_boolean_stat_rejected(self):
        row = creature()
        row["power"] = True
        with self.assertRaisesRegex(loader.InputError, "expected integer"):
            self.decode(row)

    def test_batch_duplicate_and_reserved_ids(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "cards.json"
            path.write_text(json.dumps({"schema_version": 1, "cards": [creature()]}), encoding="utf-8")
            with self.assertRaisesRegex(loader.InputError, "reserved native ID"):
                loader.load_cards((path,), self.rules, ENUMS, reserved_ids=("sample_creature",))
            with self.assertRaisesRegex(loader.InputError, "duplicate card name"):
                loader.load_cards((path,), self.rules, ENUMS, reserved_names=("SAMPLE CREATURE",))
            with self.assertRaisesRegex(loader.InputError, "duplicate or reserved native ID"):
                loader.load_cards((path, path), self.rules, ENUMS)

    def test_duplicate_json_field(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "cards.json"
            path.write_text('{"schema_version":1,"schema_version":1,"cards":[]}', encoding="utf-8")
            with self.assertRaisesRegex(loader.InputError, "duplicate JSON field"):
                loader.load_cards((path,), self.rules, ENUMS)

    def test_install_refreshes_control_catalog(self):
        cache = Mock()
        control = SimpleNamespace(RULE_CARDS=self.rules.RULE_CARDS, _static_control_catalog=cache)
        modules = {"game.cards.rule_catalog": self.rules, "game.enums": ENUMS,
                   "game.cards.control_cards": control}
        path = Path(__file__).parent / "catalog_examples/legacy_decoder_probe.json"
        with patch.object(loader.importlib, "import_module", side_effect=modules.__getitem__):
            entries = loader.install((path,))
        self.assertEqual(len(entries), 2)
        self.assertTrue(entries[0]["has_activation"])
        self.assertEqual(control.RULE_CARDS, self.rules.RULE_CARDS)
        self.assertEqual(self.rules.APPENDED_RULE_CARDS, self.rules.RULE_CARDS)
        cache.cache_clear.assert_called_once_with()


class IntegrationAuditTests(unittest.TestCase):
    def test_isolated_worker_installs_authored_overlay(self):
        # Exercise the actual loader through the C02 subprocess path. The
        # stand-in generator checks import timing and the control cache refresh.
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            reference = root / "reference"
            modules = reference / "native/tools/catalog"
            cards = reference / "game/cards"
            modules.mkdir(parents=True)
            cards.mkdir(parents=True)
            out = root / "generated"
            out.mkdir()
            source = root / "probe.json"
            source.write_text(json.dumps({"schema_version": 1, "cards": [creature()]}), encoding="utf-8")
            shutil.copyfile(Path(loader.__file__), root / "catalog_input.py")
            ir = (
                "from types import SimpleNamespace\nfrom enum import Enum\n"
                + "loader = SimpleNamespace(OPS=" + repr(loader.OPS)
                + ", DEATH_TRIGGER_EVENTS=" + repr(loader.DEATH_TRIGGER_EVENTS)
                + ", TOKEN_KINDS=" + repr(loader.TOKEN_KINDS)
                + ", SACRIFICE_KINDS=" + repr(loader.SACRIFICE_KINDS)
                + ", STATIC_RECIPIENTS=" + repr(loader.STATIC_RECIPIENTS) + ")\n"
                + inspect.getsource(record) + "\n"
                + inspect.getsource(make_rules) + "\n"
                + "globals().update(vars(make_rules()))\n"
            )
            (cards / "rule_catalog.py").write_text(ir, encoding="utf-8")
            (reference / "game/enums.py").write_text(
                'from enum import Enum\n'
                'CardType=Enum("CardType", "CREATURE INSTANT SORCERY")\n'
                'ManaType=Enum("ManaType", "WHITE BLUE BLACK RED GREEN COLORLESS")\n'
                'CardSubtype=Enum("CardSubtype", "ELF SOLDIER")\n', encoding="utf-8")
            (cards / "control_cards.py").write_text(
                "from game.cards.rule_catalog import RULE_CARDS\n"
                "from functools import lru_cache\n"
                "@lru_cache(maxsize=1)\ndef _static_control_catalog():\n    return RULE_CARDS\n"
                "_static_control_catalog()\n", encoding="utf-8")
            files = make_catalogs((("sample_creature", "Sample Creature"),))
            for filename in ("encoder_catalog.inc", "entity_catalog.inc"):
                files[filename] = files[filename].replace(
                    "{}, // Sample Creature", "{true, 0}, // Sample Creature")
            (modules / "generate_rule_catalog.py").write_text(
                "from game.cards.rule_catalog import RULE_CARDS, APPENDED_RULE_CARDS\n"
                "from game.cards.control_cards import _static_control_catalog\n"
                "assert len(RULE_CARDS) == len(APPENDED_RULE_CARDS) == 1\n"
                "assert _static_control_catalog() == RULE_CARDS\n"
                "def generated_files():\n"
                "    assert set(SUBTYPES.values()) == {'elf', 'soldier'}\n"
                "    return " + repr({name: files[name] for name in (
                    "rule_definitions.inc", "rule_card_order.inc")}) + "\n", encoding="utf-8")
            (modules / "generate_encoder_catalog.py").write_text(
                "def catalog():\n    return " + repr(files["encoder_catalog.inc"].splitlines()) + "\n",
                encoding="utf-8")
            (modules / "generate_entity_catalog.py").write_text(
                "def catalogue():\n    return " + repr(files["entity_catalog.inc"].splitlines()) + "\n",
                encoding="utf-8")
            bundle = root / "generate_ability_bundles.py"
            bundle.write_text(
                "def catalogue():\n    return " + repr(files["ability_bundles.inc"].splitlines()) + "\n",
                encoding="utf-8")
            overlay = build.compile_reference(reference, bundle, out, definitions=[source],
                                              native_subtypes=("elf", "soldier"))
            self.assertEqual(overlay, [{
                "id": "sample_creature", "name": "Sample Creature", "kind": "CREATURE",
                "has_activation": False, "has_trigger": False,
            }])
            actual = build.read_catalogs(out)
            self.assertEqual(build.audit(make_catalogs(), actual)["generated_count"], 2)
            build.check_overlay_recipes(actual, overlay)

    def test_reserved_ids_exclude_old_overlay(self):
        old = make_catalogs((("previous_overlay", "Previous Overlay"),))
        with tempfile.TemporaryDirectory() as temp:
            native = Path(temp)
            (native / "api").mkdir()
            (native / "api/priority.hpp").write_text(
                "enum class CardKind : int {\n  sample_one = 1,\n"
                "#define CARDS_SHARED_CARD(id) id,\n};\n", encoding="utf-8")
            ids, labels = build.reserved_native_ids(native, old)
            self.assertEqual(ids, ["sample_one", "count"])
            self.assertEqual(labels, ["Sample One"])

    def test_overlay_spell_recipe_required(self):
        catalogs = make_catalogs((("sample_two", "Sample Two"),))
        overlay = [{"id": "sample_two", "name": "Sample Two", "has_activation": False}]
        with self.assertRaisesRegex(ValueError, "no supported action recipe"):
            build.check_overlay_recipes(catalogs, overlay)
        # Promote the synthetic cast row in all generated action tables.
        for filename in ("encoder_catalog.inc", "entity_catalog.inc"):
            catalogs[filename] = catalogs[filename].replace("{}, // Sample Two", "{true, 0}, // Sample Two")
        build.check_overlay_recipes(catalogs, overlay)

    def test_overlay_activation_recipe_required(self):
        catalogs = make_catalogs((("sample_two", "Sample Two"),))
        overlay = [{"id": "sample_two", "name": "Sample Two", "has_activation": True}]
        for filename in ("encoder_catalog.inc", "entity_catalog.inc"):
            catalogs[filename] = catalogs[filename].replace("{}, // Sample Two", "{true, 0}, // Sample Two")
        body = "constexpr int activation_templates[] = {\n    {}, // absent\n    {}, // Sample One\n"
        catalogs["encoder_catalog.inc"] = catalogs["encoder_catalog.inc"].replace(
            body + "    {true, 0}, // Sample Two", body + "    {}, // Sample Two")
        with self.assertRaisesRegex(ValueError, "activation_templates"):
            build.check_overlay_recipes(catalogs, overlay)


if __name__ == "__main__":
    unittest.main()
