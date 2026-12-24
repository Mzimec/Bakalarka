"""Inventory a paper Magic set against the compiled native card-name catalog."""
import argparse
import collections
import datetime
import json
import re
import subprocess
import time
import urllib.parse
import urllib.request
from pathlib import Path


def native_names(root):
    native = root / 'Cards/native'
    header = (native / 'rules/card_rules.hpp').read_text(encoding='utf-8')
    generated = (native / 'generated/rule_definitions.inc').read_text(encoding='utf-8')
    order = (native / 'generated/rule_card_order.inc').read_text(encoding='utf-8')
    body = header.split('inline constexpr std::array<std::string_view, catalog.size()> names{', 1)[1].split('};', 1)[0]
    constants = dict(re.findall(r'\b(rule_\w+_name)\s*=\s*("(?:\\.|[^"\\])*")', header + '\n' + generated))
    body = body.split('#define CARDS_SHARED_CARD', 1)[0]
    tokens = re.findall(r'"(?:\\.|[^"\\])*"|\brule_\w+_name\b', body)
    tokens += ['rule_' + x + '_name' for x in re.findall(r'^CARDS_SHARED_CARD\((\w+)\)', order, re.M)]
    names = [json.loads(x if x.startswith('"') else constants[x]) for x in tokens]
    if len(names) < 80 or len(set(names)) != len(names):
        raise ValueError('Unexpected native catalog layout or duplicate names')
    return names


def fetch_cards(code):
    query = urllib.parse.urlencode({'q': f'set:{code} game:paper', 'unique': 'cards', 'order': 'name'})
    url = 'https://api.scryfall.com/cards/search?' + query
    cards = []
    total = None
    while url:
        req = urllib.request.Request(url, headers={'User-Agent': 'BakalarkaCardInventory/1.0', 'Accept': 'application/json'})
        with urllib.request.urlopen(req, timeout=60) as response:
            page = json.load(response)
        if page.get('object') != 'list':
            raise ValueError('Unexpected Scryfall response')
        total = page['total_cards'] if total is None else total
        cards.extend(page['data'])
        url = page['next_page'] if page['has_more'] else None
        if url:
            time.sleep(0.6)
    if len(cards) != total:
        raise ValueError('Incomplete Scryfall result')
    return cards


def inventory(cards, names):
    known = {n.casefold() for n in names}
    result = []
    seen = set()
    for c in cards:
        oid = c['oracle_id']
        if oid in seen:
            raise ValueError('Duplicate Oracle ID: ' + oid)
        seen.add(oid)
        row = {k: c.get(k) for k in ('oracle_id','name','collector_number','layout','mana_cost','type_line','power','toughness','loyalty','colors','keywords','oracle_text','card_faces','scryfall_uri')}
        row['standard_legality'] = c['legalities']['standard']
        row['status'] = 'catalogued_unverified' if c['name'].casefold() in known else 'missing'
        text = re.sub(r'\([^()]*\)', '', c.get('oracle_text','')).strip()
        creature = c['layout'] == 'normal' and 'Creature' in c['type_line'] and str(c.get('power','')).isdigit() and str(c.get('toughness','')).isdigit()
        simple = {'flying','first strike','double strike','deathtouch','haste','hexproof','indestructible','lifelink','menace','reach','trample','vigilance','defender','flash'}
        words = {x.strip().casefold() for x in re.split(r'[,\n]', text) if x.strip()}
        row['candidate_group'] = ('vanilla' if not text else 'keyword_only') if creature and words <= simple else 'manual_review'
        result.append(row)
    return sorted(result, key=lambda x:x['name'].casefold())


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--set', default='fdn')
    p.add_argument('--root', type=Path, default=Path.cwd())
    p.add_argument('--input', type=Path, help='Offline Scryfall card array')
    args = p.parse_args()
    root = args.root.resolve()
    names = native_names(root)
    cards = json.loads(args.input.read_text(encoding='utf-8')) if args.input else fetch_cards(args.set)
    rows = inventory(cards, names)
    out = root / 'Cards/artifacts' / (args.set + '-inventory-' + datetime.datetime.now().strftime('%Y%m%d-%H%M%S'))
    out.mkdir(parents=True, exist_ok=False)
    report = {'set':args.set,'commit':subprocess.check_output(['git','rev-parse','HEAD'],cwd=root,text=True).strip(),'native_catalog_count':len(names),'total':len(rows),'counts':dict(collections.Counter(r['status'] for r in rows)), 'missing_candidates':dict(collections.Counter(r['candidate_group'] for r in rows if r['status']=='missing' and r['standard_legality']=='legal')),'cards':rows}
    (out/'summary.json').write_text(json.dumps(report,indent=2,ensure_ascii=False)+'\n',encoding='utf-8')
    print(json.dumps({k:v for k,v in report.items() if k!='cards'},indent=2))
    print(out/'summary.json')

if __name__ == '__main__':
    main()
