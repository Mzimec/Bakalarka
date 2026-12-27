"""Opt-in compatibility adapter for the isolated reference compiler.

Keep the reference rules enum intact. Only the three reviewed feature vocabulary
expressions and the generated card membership mask are projected. Never write
to the reference worktree or load transformed bytecode into the parent process.
"""
from importlib.machinery import PathFinder, SourceFileLoader
import ast
import sys
from types import SimpleNamespace


FEATURES = "game.ai.training.entity_features"
TACTICAL = "game.ai.training.tactical_features"
GENERATOR = "native.tools.catalog.generate_entity_catalog"
PROJECTED_MODULES = {FEATURES, TACTICAL, GENERATOR}


def replace_assignment(source, name, expected, replacement):
    """Fail closed if the reviewed reference compiler contract has changed."""
    tree = ast.parse(source)
    assignments = [node for node in tree.body if isinstance(node, ast.Assign)
                   and any(isinstance(target, ast.Name) and target.id == name
                           for target in node.targets)]
    alternatives = (expected,) if isinstance(expected, str) else expected
    expected_nodes = {ast.dump(ast.parse(item, mode="eval").body) for item in alternatives}
    if len(assignments) != 1 or ast.dump(assignments[0].value) not in expected_nodes:
        raise ValueError(f"unrecognized reference feature assignment: {name}")
    node = assignments[0]
    lines = source.splitlines(keepends=True)
    lines[node.lineno-1:node.end_lineno] = [f"{name} = {replacement}\n"]
    return "".join(lines)


def project_features(source, columns):
    frozen = repr(tuple(columns))
    source = replace_assignment(source, "SUBTYPES",
        ("tuple(x.name for x in CardSubtype)", "NEURAL_SUBTYPE_COLUMNS"), frozen)
    source = replace_assignment(source, "ENUM_VALUES",
        ("tuple(dict.fromkeys(x.name for enum in (CardType, CardSubtype, ManaType, ZoneType, CounterType) for x in enum))",
         "tuple(dict.fromkeys(x.name for enum in (CardType, NEURAL_SUBTYPE_MEMBERS, ManaType, ZoneType, CounterType) for x in enum))"),
        "tuple(dict.fromkeys(x.name for enum in "
        "(CardType, tuple(CardSubtype[name] for name in SUBTYPES), ManaType, ZoneType, CounterType) for x in enum))")
    return source


def project_tactical(source, columns):
    """Preserve schema-4 relation/argument category offsets independently."""
    tree = ast.parse(source)
    tables = [node.value for node in tree.body if isinstance(node, ast.Assign)
              and any(isinstance(target, ast.Name) and target.id == "FACT_VALUES"
                      for target in node.targets)]
    if len(tables) != 1 or not isinstance(tables[0], ast.Dict):
        raise ValueError("unrecognized reference tactical FACT_VALUES table")
    values = [value for key, value in zip(tables[0].keys, tables[0].values)
              if isinstance(key, ast.Constant) and key.value == "value"]
    expected = {
        ast.dump(ast.parse(expression, mode="eval").body)
        for expression in (
            "tuple(dict.fromkeys(x.name for e in (ManaType, ZoneType, CardType, CardSubtype, CounterType) for x in e))",
            "tuple(dict.fromkeys(x.name for e in (ManaType, ZoneType, CardType, NEURAL_SUBTYPE_MEMBERS, CounterType) for x in e))",
        )
    }
    if len(values) != 1 or ast.dump(values[0]) not in expected:
        raise ValueError("unrecognized reference tactical FACT_VALUES['value'] expression")
    original = ast.get_source_segment(source, values[0])
    if not original or source.count(original) != 1:
        raise ValueError("ambiguous reference tactical FACT_VALUES expression")
    frozen = repr(tuple(columns))
    replacement = (
        "tuple(dict.fromkeys(x.name for e in "
        f"(ManaType, ZoneType, CardType, tuple(CardSubtype[name] for name in {frozen}), CounterType) "
        "for x in e))")
    return source.replace(original, replacement, 1)


def project_generator(source):
    expressions = (
        "        mask = sum(1 << SUBTYPES.index(subtype) for subtype in subtypes)",
        "        mask = neural_subtype_mask(subtypes)",
    )
    lines = source.splitlines()
    matches = [line for line in expressions for _ in range(lines.count(line))]
    if len(matches) != 1:
        raise ValueError("unrecognized reference card subtype mask expression")
    # Keep compiler-stage loss reporting, even for references with a frozen
    # vocabulary in normal runtime execution.
    return source.replace(matches[0], "        mask = _catalog_project_subtypes(name, subtypes)", 1)


class Projection:
    def __init__(self, columns):
        self.columns = tuple(columns)
        self.memberships = {}
        self.loaded = set()

    def mask(self, name, subtypes):
        missing = sorted(set(subtypes) - set(self.columns))
        if missing:
            self.memberships.setdefault(name, set()).update(missing)
        return sum(1 << self.columns.index(s) for s in set(subtypes) if s in self.columns)

    def report(self):
        if self.loaded != PROJECTED_MODULES:
            raise ValueError("reference subtype projection did not intercept all three required modules")
        return {name: sorted(values) for name, values in sorted(self.memberships.items())}

    def verify_unknown_category(self, name):
        features = sys.modules[FEATURES]
        vocabulary = features.CATEGORIES["value"]
        if name in vocabulary:
            raise ValueError("unexpected new subtype in frozen semantic vocabulary")
        offset = 2 * len(features.KINDS) + 3 + 2 * len(features.NUMBERS)
        for key, values in features.CATEGORIES.items():
            if key == "value":
                break
            offset += len(values) + 1
        description = dict(kind="query_value", attributes=(("value", name),),
                           children=(), schema_version=features.SEMANTIC_VERSION)
        row, = features.semantic_rows(description)
        expected = features.normalized((0.,)*len(vocabulary) + (1.,))
        if tuple(row[offset:offset+len(vocabulary)+1]) != expected:
            raise ValueError("new subtype was not represented by the semantic unknown-category marker")

    def verify_unknown_tactical_category(self, name):
        features = sys.modules[TACTICAL]
        vocabulary = features.FACT_VALUES["value"]
        if name in vocabulary:
            raise ValueError("unexpected new subtype in frozen tactical vocabulary")
        offset = (2 * (len(features.REQUIREMENT_KINDS) + 1)
                  + len(features.PHASES) + len(features.SUBJECTS)
                  + len(features.ASSESSMENTS) + 2 * len(features.FACT_NUMBERS))
        for key, values in features.FACT_VALUES.items():
            if key == "value":
                break
            offset += len(values) + 1
        check = SimpleNamespace(
            requirement=SimpleNamespace(kind="predicate", phase="effect",
                                        subject="target", facts=(("field", "subtype"), ("value", name))),
            status="unknown", children=(), available=None)
        row = features.requirement_row(check)
        expected = features.normalized((0.,)*len(vocabulary) + (1.,))
        if tuple(row[offset:offset+len(vocabulary)+1]) != expected:
            raise ValueError("new subtype was not represented by the tactical unknown-category marker")


    def find_spec(self, fullname, path=None, target=None):
        if fullname not in PROJECTED_MODULES:
            return None
        spec = PathFinder.find_spec(fullname, path, target)
        if spec is None or not isinstance(spec.loader, SourceFileLoader):
            raise ValueError(f"reference projection requires Python source: {fullname}")
        projection = self

        class Loader(SourceFileLoader):
            def get_code(self, name):
                # Deliberately bypass .pyc reads/writes; the transformed source
                # is valid only for this individual compiler invocation.
                source = self.get_source(name)
                if name == FEATURES:
                    transformed = project_features(source, projection.columns)
                elif name == TACTICAL:
                    transformed = project_tactical(source, projection.columns)
                else:
                    transformed = project_generator(source)
                return compile(transformed, self.path, "exec", dont_inherit=True)

            def exec_module(self, module):
                if fullname == GENERATOR:
                    module._catalog_project_subtypes = projection.mask
                super().exec_module(module)
                projection.loaded.add(fullname)

        spec.loader = Loader(fullname, spec.origin)
        return spec


def install(columns):
    if PROJECTED_MODULES.intersection(sys.modules):
        raise ValueError("reference feature modules imported before subtype projection")
    projection = Projection(columns)
    sys.meta_path.insert(0, projection)
    return projection
