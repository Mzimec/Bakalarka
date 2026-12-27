from pathlib import Path
import tempfile
import unittest
import subprocess
import sys
from math import log1p
from types import SimpleNamespace
from unittest.mock import patch

from build_catalogs import NEURAL_SUBTYPE_COLUMNS, require_neural_subtype_abi, feature_width_contract
from catalog_subtype_projection import FEATURES, TACTICAL, Projection, project_features, project_generator, project_tactical
from run_catalog_projection_probe import EXTENSIONS, extend_reference, extend_native

# Reviewable miniature of the subtype-dependent reference feature expressions.
FEATURE_SOURCE = """
from enum import Enum
CardType = Enum('CardType', 'CREATURE ARTIFACT')
CardSubtype = Enum('CardSubtype', 'KNOWN EXTRA')
ManaType = Enum('ManaType', 'GREEN')
ZoneType = Enum('ZoneType', 'HAND')
CounterType = Enum('CounterType', 'PLUS')
SUBTYPES = tuple(x.name for x in CardSubtype)
ENUM_VALUES = tuple(dict.fromkeys(x.name for enum in (CardType, CardSubtype, ManaType, ZoneType, CounterType) for x in enum))
"""
TACTICAL_SOURCE = """
from game.ai.training.entity_features import CardType, CardSubtype, ManaType, ZoneType, CounterType
FACT_VALUES = {
    'color': tuple(m.name for m in ManaType),
    'value': tuple(dict.fromkeys(x.name for e in (ManaType, ZoneType, CardType, CardSubtype, CounterType) for x in e)),
    'field': ('type', 'subtype'),
}
"""
GENERATOR_SOURCE = """
from game.ai.training.entity_features import SUBTYPES
from game.ai.training.tactical_features import FACT_VALUES
def compile_cards(name, subtypes):
    for _ in range(1):
        mask = sum(1 << SUBTYPES.index(subtype) for subtype in subtypes)
        return mask
"""


class ProjectionTests(unittest.TestCase):
    def test_feature_vocabulary(self):
        scope = {}
        exec(project_features(FEATURE_SOURCE, ("KNOWN",)), scope)
        self.assertEqual(scope["SUBTYPES"], ("KNOWN",))
        self.assertEqual(scope["ENUM_VALUES"], ("CREATURE", "ARTIFACT", "KNOWN", "GREEN", "HAND", "PLUS"))
        self.assertIsNotNone(scope["CardSubtype"].EXTRA)

    def test_frozen_reference_source_is_still_loss_reported(self):
        features = FEATURE_SOURCE.replace("SUBTYPES = tuple(x.name for x in CardSubtype)",
            "NEURAL_SUBTYPE_COLUMNS = ('KNOWN',)\nNEURAL_SUBTYPE_MEMBERS = (CardSubtype.KNOWN,)\n"
            "SUBTYPES = NEURAL_SUBTYPE_COLUMNS").replace(
                "(CardType, CardSubtype, ManaType, ZoneType, CounterType)",
                "(CardType, NEURAL_SUBTYPE_MEMBERS, ManaType, ZoneType, CounterType)")
        scope = {}
        exec(project_features(features, ("KNOWN",)), scope)
        self.assertEqual(scope["SUBTYPES"], ("KNOWN",))
        self.assertNotIn("EXTRA", scope["ENUM_VALUES"])
        tactical = TACTICAL_SOURCE.replace(
            "(ManaType, ZoneType, CardType, CardSubtype, CounterType)",
            "(ManaType, ZoneType, CardType, NEURAL_SUBTYPE_MEMBERS, CounterType)")
        transformed = project_tactical(tactical, ("KNOWN",))
        self.assertIn("tuple(CardSubtype[name]", transformed)
        generator = GENERATOR_SOURCE.replace(
            "sum(1 << SUBTYPES.index(subtype) for subtype in subtypes)", "neural_subtype_mask(subtypes)")
        self.assertIn("_catalog_project_subtypes(name, subtypes)", project_generator(generator))

    def test_fail_closed_on_drift(self):
        with self.assertRaisesRegex(ValueError, "SUBTYPES"):
            project_features(FEATURE_SOURCE.replace("tuple(x.name for x in CardSubtype)", "()"), ("KNOWN",))
        with self.assertRaisesRegex(ValueError, "ENUM_VALUES"):
            project_features(FEATURE_SOURCE.replace("dict.fromkeys", "set"), ("KNOWN",))
        with self.assertRaisesRegex(ValueError, "mask expression"):
            project_generator(GENERATOR_SOURCE.replace("mask = sum", "mask = max"))

    def test_membership_projection(self):
        projection = Projection(NEURAL_SUBTYPE_COLUMNS)
        # Test mask directly; the importer is tested in a separate interpreter.
        self.assertEqual(projection.mask("probe", ["GRIFFIN", "ARCHER", "NEW", "NEW"]),
                         (1 << 47) | 1)
        self.assertEqual(projection.memberships, {"probe": {"NEW"}})
        self.assertEqual(projection.mask("all unknown", ["NEW"]), 0)
        with self.assertRaisesRegex(ValueError, "did not intercept"):
            projection.report()

    def test_unknown_semantic_marker(self):
        # The reference semantic rows apply log1p normalization, including
        # categorical presence bits. Never compare the marker to raw 1.0.
        features = SimpleNamespace(KINDS=(), NUMBERS=(),
                                   CATEGORIES={"value": ("KNOWN",)},
                                   SEMANTIC_VERSION=1,
                                   normalized=lambda values: tuple(log1p(v) for v in values))
        features.semantic_rows = lambda _: ((0., 0., 0., 0., log1p(1)),)
        with patch.dict(sys.modules, {FEATURES: features}):
            Projection(("KNOWN",)).verify_unknown_category("EXTRA")
            features.semantic_rows = lambda _: ((0., 0., 0., log1p(1), 0.),)
            with self.assertRaisesRegex(ValueError, "unknown-category"):
                Projection(("KNOWN",)).verify_unknown_category("EXTRA")

    def test_tactical_expression_drift(self):
        for changed in (
            TACTICAL_SOURCE.replace("dict.fromkeys", "set"),
            TACTICAL_SOURCE.replace("CardSubtype, CounterType) for x", "CounterType, CardSubtype) for x"),
            TACTICAL_SOURCE.replace("FACT_VALUES =", "OTHER ="),
        ):
            with self.assertRaisesRegex(ValueError, "FACT_VALUES"):
                project_tactical(changed, ("KNOWN",))

    def test_unknown_tactical_marker(self):
        features = SimpleNamespace(REQUIREMENT_KINDS=(), PHASES=(), SUBJECTS=(),
                                   ASSESSMENTS=(), FACT_NUMBERS=(),
                                   FACT_VALUES={"color": ("GREEN",), "value": ("KNOWN",)},
                                   normalized=lambda values: tuple(log1p(v) for v in values))
        features.requirement_row = lambda _: ((0., 0., 0., 0., 0., log1p(1)))
        with patch.dict(sys.modules, {TACTICAL: features}):
            Projection(("KNOWN",)).verify_unknown_tactical_category("EXTRA")
            features.requirement_row = lambda _: (0., 0., 0., 0., log1p(1), 0.)
            with self.assertRaisesRegex(ValueError, "tactical unknown-category"):
                Projection(("KNOWN",)).verify_unknown_tactical_category("EXTRA")

    def test_isolated_loader(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            modules = {
                "game/ai/training/entity_features.py": FEATURE_SOURCE,
                "game/ai/training/tactical_features.py": TACTICAL_SOURCE,
                "native/tools/catalog/generate_entity_catalog.py": GENERATOR_SOURCE,
            }
            for file, source in modules.items():
                path = root / file
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(source)
            code = """
import sys
sys.path[:0] = sys.argv[1:]
from catalog_subtype_projection import install
p = install(('KNOWN',))
from native.tools.catalog.generate_entity_catalog import compile_cards
from game.ai.training.entity_features import CardSubtype, ENUM_VALUES
assert CardSubtype.EXTRA.name == 'EXTRA'
assert 'EXTRA' not in ENUM_VALUES
from game.ai.training.tactical_features import FACT_VALUES
assert FACT_VALUES['value'] == ('GREEN', 'HAND', 'CREATURE', 'ARTIFACT', 'KNOWN', 'PLUS')
assert compile_cards('probe', ('KNOWN', 'EXTRA')) == 1
assert p.report() == {'probe': ['EXTRA']}
"""
            subprocess.run([sys.executable, "-I", "-B", "-c", code,
                            str(root), str(Path(__file__).parent.resolve())], check=True)
            for file, source in modules.items():
                self.assertEqual((root / file).read_text(), source)
            self.assertFalse(list(root.rglob("*.pyc")))

    def test_extension_gate_and_fixture(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (root / "game").mkdir()
            (root / "rules").mkdir()
            path = root / "game/enums.py"
            path.write_text("class CardSubtype(Enum):\n" +
                            "".join(f"    {name} = auto()\n" for name in NEURAL_SUBTYPE_COLUMNS) +
                            "\nclass Other(Enum):\n    TEST = auto()\n")
            header = root / "rules/card_rules.hpp"
            header.write_text("enum class Subtype : unsigned { none, " +
                              ", ".join(name.lower() for name in NEURAL_SUBTYPE_COLUMNS) +
                              ", count }; constexpr unsigned subtype_capacity = 512;")
            extend_reference(root)
            extend_native(root)
            with self.assertRaisesRegex(ValueError, "explicitly allow"):
                require_neural_subtype_abi(root)
            self.assertEqual(require_neural_subtype_abi(root, allow_projection=True), list(EXTENSIONS))
            self.assertIn("catalog_extension_17", header.read_text())
            path.write_text(path.read_text().replace("ARCHER = auto()", "OTHER = auto()"))
            with self.assertRaisesRegex(ValueError, "migrate"):
                require_neural_subtype_abi(root, allow_projection=True)

    def test_width_contract(self):
        source = """constexpr int entity_base_width = 122, entity_semantic_width = 336;
constexpr EntityWidths entity_widths[] = {{}, {42, 122, 8, 11}, {43, 123, 8, 11}, {44, 124, 9, 12}};"""
        self.assertNotEqual(feature_width_contract(source),
                            feature_width_contract(source.replace("336", "337")))
        self.assertNotEqual(feature_width_contract(source),
                            feature_width_contract(source.replace("124", "125")))
        with self.assertRaisesRegex(ValueError, "three"):
            feature_width_contract(source.replace(", {44, 124, 9, 12}", ""))


if __name__ == "__main__":
    unittest.main()
