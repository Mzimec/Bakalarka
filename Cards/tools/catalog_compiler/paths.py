"""Resolve the single legacy authoring batch independently of its layout."""
from pathlib import Path


def legacy_definitions_path(tools_root):
    root = Path(tools_root)
    # Authoring batches may be grouped with other set catalogs. Never search
    # artifacts or silently pick one of two conflicting source files.
    roots = (root / "catalog_batches", root / "set_batches", root / "set_catalogs")
    matches = sorted({
        p.resolve()
        for directory in roots if directory.is_dir()
        for p in directory.rglob("legacy.json") if p.is_file()
    })
    if len(matches) != 1:
        detail = ", ".join(map(str, matches)) or "none"
        raise ValueError(f"Expected exactly one legacy.json authoring batch under "
                         f"{root}; found {detail}")
    return matches[0]
