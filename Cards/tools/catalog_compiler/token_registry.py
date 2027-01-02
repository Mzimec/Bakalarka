"""Link CREATE_TOKENS operands to declared, immutable native definitions.

The registry is authoring data only. The runtime command retains a CardKind,
so resolution, replacement/entry, storage, hashing and undo use existing code.
"""
from dataclasses import asdict, replace
from enum import Enum
import json
from pathlib import Path

from catalog_input import CARD_ID, COLOR_NAMES, decode_card, reject_duplicate_keys
from .paths import legacy_definitions_path
from . import ir
from .lower import compile_card
from .neural_tables import classify
from .vocabulary import native_enums

CREATION_OPS={'CREATE_TOKENS','CREATE_TOKENS_FROM_GRAVEYARD_COUNT','CREATE_ATTACKING_TOKENS','COUNTER_OR_TOKEN'}
LEGACY={f'{kind.name.lower()}_token':kind for kind in ir.TokenKind}


def is_token_draft(raw):
    return isinstance(raw,dict) and (raw.get('token') is True or (
        'token' not in raw and isinstance(raw.get('id'),str) and raw['id'].isupper()
        and isinstance(raw.get('colors'),list) and raw.get('mana') in (None,'')))


def draft_token(raw):
    """Translate only literal token data, never infer a missing token's stats."""
    card=dict(raw)
    if is_token_draft(card):card['token']=True
    if card.get('token') is not True:
        raise ValueError('not a token definition')
    if 'activated' in card:
        if 'activations' in card:raise ValueError('conflicting token activation declarations')
        card['activations']=card.pop('activated')
    if 'colors' in card:
        colors=card.pop('colors')
        if not isinstance(colors,list) or not (1<=len(colors)<=5 or colors==[] and card.get('kind')=='ARTIFACT') or not all(isinstance(c,str) for c in colors):
            raise ValueError('fixed creature token requires printed colors')
        colors=[COLOR_NAMES.get(c.upper(),c.upper()) for c in colors]
        if len(set(colors))!=len(colors):raise ValueError('duplicate token colors')
        if not colors:colors=['COLORLESS']
        if len(colors)==1:
            if 'token_colors' in card or 'token_color' in card and card['token_color']!=colors[0]:
                raise ValueError('conflicting token colors')
            card['token_color']=colors[0]
        else:
            if 'token_color' in card or 'token_colors' in card:raise ValueError('conflicting token colors')
            card['token_colors']=colors
    if card.get('mana') in (None,''):
        card['mana']='{0}'
    if isinstance(card.get('keywords'),list):
        aliases={'cant_block':"can't block",'first_strike':'first strike','double_strike':'double strike'}
        card['keywords']=[aliases.get(k,k) if isinstance(k,str) else k for k in card['keywords']]
    # Draft uppercase identity labels are not C++ identifiers. Distinct,
    # same-named token variants must also have distinct catalog labels.
    if isinstance(card.get('id'),str) and card['id']!=card['id'].lower():
        card['id']=card['id'].lower()
        if isinstance(card.get('name'),str):
            card['name']+=f" [{card['id']}]"
    return card


def token_shape(card):
    # Native subtype enums are constructed from the header afresh for each
    # compiler invocation; compare labels, not Python Enum class identities.
    def comparable(value):
        if isinstance(value,Enum):return value.name
        if isinstance(value,dict):return {k:comparable(v) for k,v in value.items()}
        if isinstance(value,(tuple,list)):return tuple(comparable(v) for v in value)
        return value
    return comparable(asdict(replace(card,id='',name='',oracle='',subtypes=tuple(sorted(card.subtypes,key=lambda s:s.name)),
                                    keywords=tuple(sorted(card.keywords)))))


def decode_token(raw,enums, *, require_neural=True):
    card=decode_card(draft_token(raw),'token registry',ir,enums,version=9)
    if not card.token:
        raise ValueError('reference must name a token, not a deck card')
    compile_card(card)
    if require_neural: classify(card)
    return card


class TokenRegistry:
    def __init__(self, *, require_neural=True):
        self.require_neural=require_neural
        self.by_id={}
        self.raw={}
        self.aliases={}
        self.blocked=set()
        self.source_aliases={}

    def add(self,raw,enums):
        canonical=draft_token(raw)
        card=decode_token(canonical,enums,require_neural=self.require_neural)
        if card.id in self.by_id:
            if token_shape(self.by_id[card.id])!=token_shape(card) or self.by_id[card.id].name!=card.name:
                raise ValueError('conflicting token definition: '+card.id)
        else:
            if any(other.name.casefold()==card.name.casefold() for other in self.by_id.values()):
                raise ValueError('ambiguous token display name: '+card.name)
            self.by_id[card.id]=card
            self.raw[card.id]=canonical
        return card

    def alias(self,alias,identity):
        if not isinstance(alias,str) or not CARD_ID.fullmatch(alias.lower()) or identity not in self.by_id:
            raise ValueError('invalid token alias')
        alias=alias.lower()
        if alias in self.by_id and alias!=identity or alias in self.aliases and self.aliases[alias]!=identity:
            raise ValueError('conflicting token alias: '+alias)
        # Legacy short names remain reserved for the installed identities.
        if alias.upper() in ir.TokenKind.__members__ and identity!=alias+'_token':
            raise ValueError('cannot reassign legacy token '+alias)
        self.aliases[alias]=identity

    def identity(self,key):
        return self.source_aliases.get(key,self.aliases.get(key,key))

    def bind(self,card,*,admitted=None):
        def command(step):
            ref=step.token
            if not isinstance(ref,ir.TokenReference):
                return step
            identity=self.identity(ref.id)
            token=self.by_id.get(identity)
            if identity in self.blocked or token is None or (admitted is not None and identity not in admitted):
                raise ValueError('unresolved token reference: '+ref.id)
            if identity in LEGACY:
                return replace(step,token=LEGACY[identity])
            return replace(step,token=ir.TokenReference(identity,token))
        def program(p):
            return replace(p,commands=tuple(command(c) for c in p.commands)) if p else None
        return replace(card,program=program(card.program),
                       triggers=tuple(replace(t,program=program(t.program)) for t in card.triggers),
                       activations=tuple(replace(a,program=program(a.program)) for a in card.activations),
                       modes=tuple(replace(m,program=program(m.program)) for m in card.modes))

    def canonicalize(self,raw):
        # Only rewrite a token operand in supported creation instructions,
        # not arbitrary strings, token definitions, or unrecognized commands.
        if isinstance(raw,list):
            return [self.canonicalize(v) for v in raw]
        if isinstance(raw,dict):
            row={k:self.canonicalize(v) for k,v in raw.items()}
            if row.get('op') in CREATION_OPS and isinstance(row.get('token'),str):
                key=row['token'].lower()
                if key in self.aliases or key in self.source_aliases:
                    identity=self.identity(key)
                    if identity in self.blocked:
                        raise ValueError('conflicting token declaration: '+key)
                    row['token']=LEGACY[identity].name if identity in LEGACY else identity
            return row
        return raw


def dependencies(card):
    for program in (card.program,*(t.program for t in card.triggers),
                    *(a.program for a in card.activations),*(m.program for m in card.modes)):
        if program:
            for cmd in program.commands:
                if isinstance(cmd.token,ir.TokenReference):
                    yield cmd.token.id


def library(native, *, require_neural=True):
    registry=TokenRegistry(require_neural=require_neural)
    path=Path(native).parent/'tools/catalog_batches/tokens.json'
    if not path.exists():
        return registry
    data=json.loads(path.read_text(encoding='utf-8-sig'),object_pairs_hook=reject_duplicate_keys)
    if set(data)!={'schema_version','cards','aliases'} or data['schema_version']!=9:
        raise ValueError('invalid shared token library')
    enums=native_enums(native)
    for row in data['cards']:
        registry.add(row,enums)
    for alias,identity in data['aliases'].items():
        registry.alias(alias,identity)
    return registry


def installed_tokens(native,registry,installed_ids):
    result=set()
    generated=(Path(native)/'generated/rule_definitions.inc').read_text(encoding='utf-8')
    original={}
    if LEGACY.keys() & registry.by_id.keys() & installed_ids:
        path=legacy_definitions_path(Path(native).parent/'tools')
        data=json.loads(path.read_text(encoding='utf-8-sig'),object_pairs_hook=reject_duplicate_keys)
        enums=native_enums(native)
        original={row['id']:decode_token(row,enums,require_neural=registry.require_neural) for row in data['cards']
                  if row.get('id') in LEGACY}
    for identity,card in registry.by_id.items():
        if identity not in installed_ids:
            continue
        if identity in LEGACY:
            old=original.get(identity)
            if old is None or old.name!=card.name or token_shape(old)!=token_shape(card):
                raise ValueError('legacy token declaration disagrees with authoring library: '+identity)
        elif compile_card(card) not in generated:
            raise ValueError('installed token declaration disagrees with authoring library: '+identity)
        result.add(identity)
    return result


def link_batch(native,cards,installed_ids, *, require_neural=True):
    """Stage accepts only dependencies included in this batch or verified installed."""
    registry=library(native,require_neural=require_neural)
    installed=installed_tokens(native,registry,set(installed_ids))
    admitted=set(installed)
    for card in cards:
        if not card.token:
            continue
        if card.id in registry.by_id and (token_shape(registry.by_id[card.id])!=token_shape(card) or registry.by_id[card.id].name!=card.name):
            raise ValueError('token definition disagrees with shared library: '+card.id)
        registry.by_id[card.id]=card
        admitted.add(card.id)
    return tuple(registry.bind(card,admitted=admitted) for card in cards)


def screen_registry(native,rows,version,installed_ids, *, require_neural=True):
    """A bad draft token must not silently resolve to a different token."""
    registry=library(native,require_neural=require_neural)
    installed=installed_tokens(native,registry,set(installed_ids))
    status={}
    enums=native_enums(native)
    for i,raw in enumerate(rows):
        if version<9 or not is_token_draft(raw):
            continue
        try:
            card=decode_token(raw,enums,require_neural=require_neural)
            identity=registry.identity(card.id)
            # A source declaration may shadow a legacy shorthand (e.g. the
            # plain CAT and a lifelink CAT are distinct). Require an exact
            # match to the explicit shape before resolving that source alias.
            matches=[k for k,v in registry.by_id.items() if token_shape(v)==token_shape(card)]
            if identity in matches:
                selected=identity
            elif card.id in registry.by_id:
                raise ValueError('token draft disagrees with registry: '+card.id)
            elif len(matches)==1:
                selected=matches[0]
            elif len(matches)>1:
                raise ValueError('ambiguous identical token identities: '+card.id)
            else:
                registry.add(raw,enums)
                selected=card.id
            if card.id in registry.source_aliases and registry.source_aliases[card.id]!=selected:
                raise ValueError('conflicting token declaration: '+card.id)
            registry.source_aliases[card.id]=selected
            status[i]=('declared_token',selected)
        except (ValueError,TypeError,KeyError) as error:
            if isinstance(raw.get('id'),str):
                registry.blocked.add(registry.identity(raw['id'].lower()))
            status[i]=('unresolved',str(error))
    return registry,installed,status
