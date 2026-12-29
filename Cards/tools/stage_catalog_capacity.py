"""Generate a disposable large-catalog fixture. Never install these artificial rules."""
import argparse
import json
from pathlib import Path
import tempfile

from build_catalogs import read_catalogs
from catalog_manifest import identity_rows
from stage_native_catalog import compile_catalog, encode_json, fresh, publish, require_model_family


def probes(count):
    # Three fixed names at the end of the catalog permit native checks of
    # real gameplay and neural encoding for IDs beyond the one-hot width.
    if not 3 <= count <= 4096:
        raise ValueError("capacity fixture requires 3..4096 additional definitions")
    rows = [
        dict(id=f'c50_capacity_{i:04d}', name=f'C50 Capacity Fixture {i:04d}',
             kind='CREATURE', mana='{1}{U}', power=1 + (i % 5),
             toughness=1 + (i % 7), subtypes=['WIZARD'])
        for i in range(count - 3)
    ]
    rows += [
        dict(id='c50_probe_high_token', name='C50 High-ID Token', kind='CREATURE',
             mana='{0}', token=True, token_color='BLUE', power=7, toughness=7,
             subtypes=['WIZARD'], keywords=[]),
        dict(id='c50_probe_high_creature', name='C50 High-ID Creature', kind='CREATURE',
             mana='{1}{U}', power=7, toughness=7, subtypes=['WIZARD'],
             triggers=[{'event':'SELF_ENTERS','program':{'commands':[{'op':'GAIN_LIFE','amount':4}]}}]),
        dict(id='c50_probe_high_spell', name='C50 High-ID Spell', kind='SORCERY',
             mana='{1}{U}', program={'commands':[{'op':'CREATE_TOKENS','token':'c50_probe_high_token','amount':2}]}),
    ]
    return {'schema_version':9,'batch':'C50_SYNTHETIC_CAPACITY_DO_NOT_INSTALL','cards':rows}


def stage_capacity(native, paths, output, target_count=1024):
    native, output = fresh(native, output)
    if type(target_count) is not int or not 512 <= target_count <= 4096:
        raise ValueError("capacity test target must be 512..4096")
    paths = tuple(paths)
    installed = identity_rows(native, read_catalogs(native/'generated'))
    existing_count = len(installed) + sum(len(json.loads(Path(p).read_text(encoding='utf-8-sig'))['cards']) for p in paths)
    extra = probes(max(3, target_count - existing_count))
    with tempfile.TemporaryDirectory(prefix='c50-capacity-') as scratch:
        batch = Path(scratch)/'capacity.json'
        batch.write_text(encode_json(extra), encoding='utf-8')
        generated, report = compile_catalog(native, (*paths,batch))
    require_model_family(report, 'semantic')
    if report["generated_count"] < target_count or report["identity_only_supported"]:
        raise ValueError("capacity fixture did not exceed the one-hot identity width")
    report.update({
        'mode':'synthetic_capacity_fixture_only',
        'synthetic_probe_count':len(extra['cards']),
        'stress_target':target_count,
        'definition_inputs':[str(p) for p in paths]+['capacity_definitions.json (synthetic)'],
        'installable':False,
        'installation_note':'Synthetic regression catalog. NEVER install or train on this fixture.',
    })
    publish(output,{**{'generated/'+key:text for key,text in generated.items()},
                    'summary.json':encode_json(report),
                    'capacity_definitions.json':encode_json(extra)})
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--native', type=Path, default=Path(__file__).resolve().parents[1]/'native')
    parser.add_argument('--definitions', action='append', type=Path, default=[])
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--target-count', type=int, default=1024)
    args = parser.parse_args()
    try:
        stage_capacity(args.native, args.definitions, args.output, args.target_count)
    except (OSError,ValueError,TypeError,KeyError) as error:
        parser.exit(1,f"Capacity probe error: {error}\n")
    print(args.output/'summary.json')


if __name__ == '__main__':
    main()
