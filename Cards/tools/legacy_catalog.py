"""Audit/migrate installed rule definitions without importing legacy gameplay.

Snapshot values come from the compiled native catalog. Generated schema-9 rows
may only enter the reviewed fixture after decode -> C++ lower -> native
serialization -> equality. This tool is intentionally not an installer.
"""
from __future__ import annotations

import argparse
from collections import Counter
from copy import deepcopy
import json
from pathlib import Path
import re
import subprocess
import sys

from build_catalogs import read_catalogs, native_subtype_names
from catalog_compiler import ir
from catalog_compiler.lower import compile_card
from catalog_compiler.vocabulary import native_enums
from catalog_input import decode_card, reject_duplicate_keys
from catalog_manifest import identity_rows, identity_sha256
from dataclasses import replace

TOOLS = Path(__file__).resolve().parent
LIMIT = 113
COLORS = ('WHITE','BLUE','BLACK','RED','GREEN')
KEYWORDS = ('flying','reach','vigilance','haste','first strike','double strike',
            'deathtouch','trample','lifelink','defender','unblockable','indestructible',
            'hexproof',"can't block",'must be blocked by all','prowess')
FIELDS = ('minimum_power','maximum_power','minimum_toughness','maximum_toughness')
UNBOUNDED = (-2147483648,2147483647,-2147483648,2147483647)


class Unsupported(ValueError):
    pass


def require(condition, reason):
    if not condition:
        raise Unsupported(reason)


def enum_table(native, enum):
    if enum == 'Subtype':
        return ['NONE',*[s.upper() for s in native_subtype_names(native)],'COUNT']
    for path in (native/'rules/card_rules.hpp', native/'api/priority.hpp'):
        text=path.read_text(encoding='utf-8')
        match=re.search(r'enum class '+enum+r'\b[^\{]*\{([^}]+)\}',text,re.S)
        if match:
            body=re.sub(r'//[^\n]*|/\*.*?\*/','',match.group(1),flags=re.S)
            values=[item.strip() for item in body.split(',') if item.strip()]
            if any(not re.fullmatch(r'[a-z][a-z0-9_]*',v) for v in values):
                raise ValueError(f'unsupported enum layout: {enum}')
            return [x.upper() for x in values]
    raise ValueError('unknown enum: '+enum)


# Describe typed fields of native structs. Integer scalars and arrays not
# listed here are preserved unchanged. The C++ serializer writes every field.
TYPED = {
 'Definition': {'color':'Color','effect':'Effect','target':'TargetSpec','keywords':'keywords',
     'triggers':['Trigger'],'activations':['Activation'],'continuous':['StaticRule'],
     'spell_commands':['Command'],'immediate':'Command','subtype':'Subtype','aura':'AuraRule',
     'second_target':'TargetSpec','payments':['PaymentForm'],'modes':['SpellMode'],
     'additional_subtypes':'subtype_mask','cast_zones':'zones','cast_discounts':['CastDiscount'],'entry_rules':['EntryRule']},
 'TargetSpec': {'type':'Target','relation':'Relation','zone':'Zone','creature_filter':'CreatureFilter','card_filter':'CardTargetFilter'},
 'CardTargetFilter': {'any_subtypes':['Subtype'],'excluded_subtypes':['Subtype']},
 'CreatureFilter': {'subtype':'Subtype','excluded_keywords':'keywords','required_keywords':'keywords'},
 'CreatureGroup': {'player':'PlayerSelector','members':'CreatureFilter','unless_controls':'Subtype'},
 'Command': {'op':'Op','token':'identity','group':'CreatureGroup','granted_keywords':'keywords',
             'destination':'Zone','source_amount':'SourceCharacteristic','layers':'LayerProgram','condition':'RulePredicate','player':'PlayerSelector','amount_expr':'ScalarExpr','toughness_expr':'ScalarExpr'},
 'ScalarExpr': {'kind':'ScalarKind','count':'CountSelector','condition':'RulePredicate'},
 'AuraRule': {'modifier':'Command','grant':'GrantedTrigger'},
 'TriggerFilter': {'controller':'Relation','active_player':'Relation','subtype':'Subtype','excluded_subtype':'Subtype'},
 'Trigger': {'event':'Event','command':'Command','binding':'EventBinding','required_event_keywords':'keywords',
             'continuation':['Command'],'target':'TargetSpec','filter':'TriggerFilter','condition':'RulePredicate'},
 'ManaCost': {'color':'Color'},
 'PaymentForm': {'mana':'ManaCost'},
 'SpellTargets': {'first':'TargetSpec','second':'TargetSpec'},
 'SpellMode': {'targets':'SpellTargets','commands':['Command'],'condition':'RulePredicate'},
 'ManaProduction': {'color':'Color'},
 'Activation': {'cost':'ManaCost','command':'Command','zones':'zones','target':'TargetSpec',
                'mana':'ManaProduction','sacrifice_subtype':'Subtype','payments':['PaymentForm'],'sacrifice_kind':'SacrificeKind','continuation':['Command']},
 'StaticRule': {'recipient':'StaticRecipient','required_keywords':'keywords','per_basic_land':'Color','required_subtype':'Subtype','any_subtypes':['Subtype'],'granted_keywords':'keywords','condition':'RulePredicate'},
 'CastDiscount': {'condition':'RulePredicate','selectors':['CountSelector']},
 'EntryRule': {'condition':'RulePredicate'},
 'CountSelector': {'zone':'Zone','relation':'Relation','subtype':'Subtype'},
 'RulePredicate': {'op':'PredicateOp','field':'PredicateField','comparison':'Comparison','children':['RulePredicate'],'count':'CountSelector'},
 'LayerProgram': {'changes':['LayerChange'],'selector':'TypeSelector'},
 'LayerChange': {'layer':'CharacteristicLayer'},
 'TypeSelector': {'controller':'Relation'},
}


class Vocabulary:
    def __init__(self,native,identities):
        self.native=native
        self.ids=['NONE',*(row['id'] for row in identities)]
        self.cache={}

    def enum(self,name):
        if name not in self.cache:
            self.cache[name]=enum_table(self.native,name)
        return self.cache[name]

    def named(self,kind,value):
        if value is None:
            return None
        if isinstance(kind,list):
            return [self.named(kind[0],x) for x in value]
        if kind in TYPED:
            return {key:self.named(TYPED[kind][key],v) if key in TYPED[kind] else v for key,v in value.items()}
        if kind in ('keywords','zones'):
            names=KEYWORDS if kind=='keywords' else self.enum('Zone')
            require(value>>len(names)==0,'unknown '+kind+' bit')
            return [n for i,n in enumerate(names) if value & (1<<i)]
        if kind=='subtype_mask':
            names=self.enum('Subtype')
            require(all(not word or (i*64+word.bit_length()<=len(names))
                        for i,word in enumerate(value)), 'unknown subtype bit')
            return [n for i,n in enumerate(names) if value[i//64] & (1<<(i%64))]
        if kind=='identity':
            return self.ids[value]
        return self.enum(kind)[value]


def native_rows(native, numeric):
    ids=identity_rows(native,read_catalogs(native/'generated'))
    if len(numeric)!=len(ids):
        raise ValueError('native snapshot count disagrees with catalog identity tables')
    v=Vocabulary(native,ids)
    rows=[]
    for identity,record in zip(ids,numeric):
        if record['native_id']!=identity['native_id'] or record['name']!=identity['name']:
            raise ValueError('native snapshot identity mismatch')
        if identity['native_id']<=LIMIT:
            rows.append({**identity,'rule':v.named('Definition',record['rule'])})
    if len(rows)!=LIMIT:
        raise ValueError(f'expected original {LIMIT} installed identities')
    return rows,v


def mana_text(color,colored,generic,extra,per_x=0):
    counts=list(extra)
    counts[COLORS.index(color)]+=colored
    return ('{X}'*per_x+('{' +str(generic)+'}' if generic else '')+
            ''.join(('{'+c+'}')*n for c,n in zip('WUBRG',counts))) or '{0}'


def command_program(target,commands,*,adds_x=False):
    types={'PLAYER_OR_CREATURE':'ANY_DAMAGEABLE','CREATURE':'CREATURE','SPELL':'SPELL',
           'ARTIFACT':'ARTIFACT','ENCHANTMENT':'ENCHANTMENT','PLAYER':'PLAYER'}
    program={}
    if target['type']!='NONE':
        if target['type']=='CARD' and target['zone']=='GRAVEYARD':
            program['target']='GRAVEYARD_CARD'
        elif target['type']=='CARD' and target['zone']=='BATTLEFIELD':
            program['target']='BATTLEFIELD_PERMANENT'
        else:
            require(target['type'] in types,'target kind '+target['type'])
            program['target']=types[target['type']]
        if target['relation']!='ANY':
            program['target_relation']=target['relation']
    if target.get("optional"):program["target_optional"]=True
    if target["blocking_or_blocked"]:program["blocking_or_blocked"]=True
    filters=creature_filter(target['creature_filter']) if target['creature_filter'] else {}
    if target['maximum_power']>=0:
        filters['maximum_power']=min(filters.get('maximum_power',32767),target['maximum_power'])
    for field,key in (("any_types","kinds"),("excluded_types","excluded_kinds")):
        if target[field]:
            filters[key]=[n for i,n in enumerate(('CREATURE','LAND','ARTIFACT','ENCHANTMENT','INSTANT','SORCERY')) if target[field]&(1<<i)]
    extra=target.get("card_filter")
    if extra:
        for key in ("exclude_source","attacking_or_blocking"):
            if extra[key]:filters[key]=True
        for key in ("minimum_mana_value","maximum_mana_value"):
            if extra[key]>=0:filters[key]=extra[key]
        for key in ("any_subtypes","excluded_subtypes"):
            if extra[key]:filters[key]=extra[key]
    if filters:program['target_filter']=filters
    program['commands']=[command_definition(c,adds_x=adds_x) for c in commands]
    return program


def creature_filter(f):
    result={name:f[name] for name,default in zip(FIELDS,UNBOUNDED) if f[name]!=default}
    for key in ('excluded_keywords','required_keywords'):
        if f[key]:result[key]=f[key]
    if f['subtype']!='NONE':result['subtype']=f['subtype']
    return result


def group_definition(g):
    player={'OPPONENT':'OPPOSING','CONTROLLER':'OWN','BOTH':'ANY','BOUND_PLAYER':'ANY'}
    require(g['player'] in player,'bound player creature group')
    result={'controller':player[g['player']],**creature_filter(g['members'])}
    if g['player']=='BOUND_PLAYER':result['bound_player']=True
    if g['unless_controls']!='NONE':result['unless_controls']=g['unless_controls']
    for flag in ('exclude_source','same_definition','skip_next_untap','declared_attackers_only','attacking'):
        if g[flag]:result[flag]=True
    return result


def command_definition(c,*,adds_x=False):
    require(not c.get('amount_expr') and not c.get('toughness_expr'),'dynamic scalar needs authored definition')
    op=c['op']
    require(not c['use_second_target'],'second target operand')
    if op in ('GAIN_LIFE','DRAW','DAMAGE','SCRY','PLUS_COUNTER','PLUS_COUNTER_TARGET','MILL','LOSE_LIFE','DRAIN_LIFE',
              'FORCE_DISCARD','BOTH_LOSE_LIFE','COUNTER_AND_UNTAP','DAMAGE_EVENT_SUBJECT','FORCE_SACRIFICE'):
        result={'op':'PLUS_COUNTER' if op=='PLUS_COUNTER_TARGET' else op,'amount':c['amount']}
        if adds_x:result['adds_x']=True
    elif op=='DISCARD_CARDS':
        result={'op':'DISCARD','amount':c['amount']}
    elif op=='SURVEIL':
        result={'op':'SURVEIL','amount':c['amount']}
    elif op=='SHUFFLE_LIBRARY':
        result={'op':'SHUFFLE_LIBRARY'}
    elif op in ('DESTROY','DESTROY_PERMANENT'):
        result={'op':'DESTROY'}
    elif op=='MOVE_TARGET':
        require(c['destination'] in ('HAND','EXILE'),'move destination '+c['destination'])
        result={'op':'RETURN_TO_HAND' if c['destination']=='HAND' else 'EXILE'}
    elif op in ('MODIFY_SELF','MODIFY_TARGET','MODIFY_GROUP','MODIFY_TARGET_BY_GRAVEYARD_COUNT','MODIFY_SELF_BY_LAND_COUNT','MODIFY_EVENT_CREATURE'):
        result={'op':'ADJUST_STATS' if op in ('MODIFY_SELF','MODIFY_TARGET') else op,
                'amount':c['amount'],'toughness':c['toughness_delta'],'duration':'UNTIL_CLEANUP'}
        if c['granted_keywords']:result['grant_keywords']=c['granted_keywords']
        if op=='MODIFY_GROUP':result['group']=group_definition(c['group'])
    elif op in ('DESTROY_GROUP','TAP_GROUP','COUNTER_GROUP','DAMAGE_GROUP','UNTAP_GROUP'):
        result={'op':op,'group':group_definition(c['group'])}
        if op in ('COUNTER_GROUP','DAMAGE_GROUP'):result['amount']=c['amount']
    elif op in ('CREATE_TOKENS','CREATE_TOKENS_FROM_GRAVEYARD_COUNT','CREATE_ATTACKING_TOKENS'):
        require(c['token'].endswith('_token'),'unrecognized token reference')
        result={'op':op,'token':c['token'][:-6].upper(),'amount':c['amount']}
    elif op in ('RETURN_LANDS','RETURN_DEAD_SOURCE','RETURN_SELF','RETURN_BATTLEFIELD_SOURCE','SACRIFICE_SOURCE','FIGHT_TARGET','DAMAGE_BY_LAND_COUNT','CREATURE_DEALS_DAMAGE','TAP_ATTACHED','TAP','UNTAP'):
        result={'op':op}
    elif op=='APPLY_LAYERS':
        layer=c['layers']
        require(layer and layer['until_cleanup'],'unsupported layer duration')
        changes=[]
        def bit_names(mask,names):
            require(mask>>len(names)==0,'unknown layer bit')
            return [n for i,n in enumerate(names) if mask & (1<<i)]
        types=('CREATURE','LAND','ARTIFACT','ENCHANTMENT')
        for change in layer['changes']:
            row={'layer':change['layer']}
            for key in ('power','toughness'):
                if change[key]:row[key]=change[key]
            if change['layer']=='TYPE':
                for key,alias in (('grant','add_types'),('remove','remove_types')):
                    if change[key]:row[alias]=bit_names(change[key],types)
            else:
                for key in ('grant','remove'):
                    if change[key]:row[key]=bit_names(change[key],KEYWORDS)
            if change['tag']:
                require(change['tag']&(change['tag']-1)==0,'layer tag must have one bit')
                row['tag']=change['tag'].bit_length()
            if change['dependencies']:row['depends_on']=[i+1 for i in range(32) if change['dependencies']&(1<<i)]
            changes.append(row)
        result={'op':'APPLY_LAYERS','layers':changes,'duration':'UNTIL_CLEANUP'}
        if layer['selector']:
            selector=layer['selector']
            result['type_selector']={'controller':selector['controller'],
                                     'required':bit_names(selector['required'],types),'excluded':bit_names(selector['excluded'],types)}
    else:
        raise Unsupported('operation '+op)
    if c.get('player','AUTOMATIC')!='AUTOMATIC':
        recipients={'CONTROLLER':'CONTROLLER','OPPONENT':'OPPONENT','BOUND_PLAYER':'TARGET_PLAYER',
                    'BOTH':'ALL_PLAYERS','ACTIVE_PLAYER':'ACTIVE_PLAYER'}
        require(op in ('DRAW','MILL','GAIN_LIFE','LOSE_LIFE','DAMAGE','DISCARD_CARDS') and c['player'] in recipients,
                'unsupported player recipient on '+op)
        result['recipient']=recipients[c['player']]
    if c['condition']:result['condition']=predicate_definition(c['condition'])
    if c['source_amount']!='NONE':
        require(op=='GAIN_LIFE','source characteristic on '+op)
        result.pop('amount',None)
        result['source_amount']=c['source_amount']
    return result


def predicate_definition(p):
    if p['op']=='COMPARE' and p['field']=='CARD_COUNT':
        q=p['count'];f={}
        if q['types']:f['kinds']=[name for i,name in enumerate(('CREATURE','LAND','ARTIFACT','ENCHANTMENT','INSTANT','SORCERY')) if q['types']&(1<<i)]
        if q['subtype']!='NONE':f['subtype']=q['subtype']
        if q['minimum_power']!=-2**31:f['minimum_power']=q['minimum_power']
        if q['has_counter']:f['has_any_counter']=True
        if q['exclude_source']:f['exclude_source']=True
        if q.get('any_colors'):f['colors']=[c for i,c in enumerate(('WHITE','BLUE','BLACK','RED','GREEN')) if q['any_colors']&(1<<i)]
        if q.get('token'):f['token']=q['token']>0
        if q.get('excluded_types'):f['excluded_kinds']=[name for i,name in enumerate(('CREATURE','LAND','ARTIFACT','ENCHANTMENT','INSTANT','SORCERY')) if q['excluded_types']&(1<<i)]
        if q.get('attacking'):f['attacking']=True
        return {'op':'COUNT','zone':q['zone'],'relation':q['relation'],'comparison':p['comparison'],'value':p['value'],'filter':f}
    if p['op']=='COMPARE':
        return {key:p[key] for key in ('op','field','comparison','value')}
    return {'op':p['op'],'children':[predicate_definition(c) for c in p['children']]}


def payment_definitions(payments):
    result=[]
    for p in payments:
        c=p['mana']
        require(not p['generic_per_x'],'X in explicit payment alternative')
        row={'mana':mana_text(c['color'],c['colored'],c['generic'],c['extra'])}
        if p['life']:row['life']=p['life']
        if p['effect_bonus']:row['effect_bonus']=p['effect_bonus']
        result.append(row)
    return result


def authored(row):
    d=row['rule']
    result={key:row[key] for key in ('id','name')}
    require(not d.get('cast_discounts') and not d.get('entry_rules'),'intrinsic cost/entry rules require authored definition')
    if d.get("legendary"):result["legendary"]=True
    require(not d.get('printed_color_mask',0),'hybrid cost needs authored definition')
    if d['token']:
        result.update(kind='CREATURE',mana='{0}',token=True,token_color=d['color'])
    if d['effect']=='NONE':
        require(not d['activations'],'explicit land needs review')
        result.update(kind='LAND',basic_land=d['color'])
    elif d['effect']=='CREATURE':
        result.update(kind='CREATURE',mana=mana_text(d['color'],d['colored_cost'],d['generic_cost'],d['extra_mana']),
                      power=d['power'],toughness=d['toughness'])
        if d['artifact']:result['artifact']=True
    elif d['effect']=='AURA':
        a=d['aura']
        modifier=a['modifier']
        aura={'target':'CREATURE'}
        for key,alias in (('amount','power'),('toughness_delta','toughness'),('granted_keywords','grant_keywords')):
            if modifier[key]:aura[alias]=modifier[key]
        for key in ('restrict_combat','skip_untap'):
            if a[key]:aura[key]=True
        if a['grant']!='NONE':aura['granted_trigger']=a['grant']
        result.update(kind='ENCHANTMENT',mana=mana_text(d['color'],d['colored_cost'],d['generic_cost'],d['extra_mana']),aura=aura)
        if d['instant']:result['flash']=True
    elif d['effect']=='PERMANENT':
        result.update(kind='ARTIFACT' if d['artifact'] else 'ENCHANTMENT',
                      mana=mana_text(d['color'],d['colored_cost'],d['generic_cost'],d['extra_mana']))
    elif d['effect'] in ('COMMAND','PROGRAM','COUNTER','MODAL'):
        result.update(kind='INSTANT' if d['instant'] else 'SORCERY',
                      mana=mana_text(d['color'],d['colored_cost'],d['generic_cost'],d['extra_mana'],
                                     per_x=d['payments'][0]['generic_per_x'] if d['payments'] else 0))
        if d['effect']=='COUNTER':
            result['program']={'target':'SPELL','commands':[{'op':'COUNTER'}]}
        elif d['effect']=='MODAL':
            modes=[]
            for mode in d['modes']:
                require(mode['targets']['second']['type']=='NONE' and not mode['targets']['distinct'],'mode targets')
                entry={'label':mode['name'],'program':command_program(mode['targets']['first'],mode['commands'])}
                if mode['condition']:entry['condition']=predicate_definition(mode['condition'])
                modes.append(entry)
            result['modes']=modes
            if d['mode_combinations']:result['mode_combinations']=d['mode_combinations']
        else:
            result['program']=command_program(d['target'],d['spell_commands'] if d['effect']=='PROGRAM' else [d['immediate']],
                                              adds_x=d['add_x_to_immediate'])
            if d['second_target']['type']!='NONE':result['program']['second_target']={'target':d['second_target']['type'],'target_relation':d['second_target']['relation']}
            if d['maximum_targets']:
                result['program']['target_range']=[d['minimum_targets'],d['maximum_targets']]
                if d['target_maximum_is_x']:result['program']['target_maximum_is_x']=True
    else:
        raise Unsupported('attachment/aura')
    for key in ('gain_replacement_bonus','requires_attacker','own_flying_discount','discard_cost'):
        if d[key]:result[key]=d[key]
    if d['cast_zones']!=['HAND']:result['cast_zones']=d['cast_zones']
    if d['payments']:
        payments=d['payments']
        if len(payments)>1:result['payment_options']=payment_definitions(payments)
        else:require(payments[0]['generic_per_x'] and not payments[0]['life'] and not payments[0]['effect_bonus'],'unexpected single payment')
    subtypes=list(dict.fromkeys(([d['subtype']] if d['subtype']!='NONE' else [])+d['additional_subtypes']))
    if subtypes and d['effect']!='NONE':result['subtypes']=subtypes
    if d['effect']!='NONE' and not d['token'] and (d['colored_cost'] or any(d['extra_mana'])):
        result['primary_color']=d['color']
    keywords=d['keywords']+(['can\'t be countered'] if d['uncounterable'] else [])
    if keywords:result['keywords']=keywords
    if d['enters_tapped']:result['enters_tapped']=True
    if d['triggers']:
        triggers=[]
        for t in d['triggers']:
            trigger={'event':t['event'],'program':command_program(t['target'],[t['command'],*t['continuation']])}
            if t['binding']!='NONE':trigger['binding']=t['binding']
            for key,default in (('maximum_event_power',-1),('required_event_keywords',[]),('allow_own_entry',False),
                                ('own_creature_minimum_power',0),('requires_opponent_life_loss',False),('optional',False)):
                if t[key]!=default:trigger[key]=t[key]
            if t.get('once_per_turn'):trigger['frequency']='ONCE_PER_TURN'
            f=t.get('filter')
            if f:
                out={}
                for key,default in (('controller','OWN'),('active_player','ANY'),('subtype','NONE'),('minimum_power',-1)):
                    if f[key]!=default:out[key]=f[key]
                if f['excluded_subtype']!='NONE':out['excluded_subtypes']=[f['excluded_subtype']]
                for native,json_key in (('any_types','kinds'),('excluded_types','excluded_kinds')):
                    if f[native]:
                        require(f[native] <64,'unknown event type filter bits')
                        out[json_key]=[n for i,n in enumerate(('CREATURE','LAND','ARTIFACT','ENCHANTMENT','INSTANT','SORCERY')) if f[native]&(1<<i)]
                if f['nontoken']:out['token']=False
                if f.get('occurrence'):out['occurrence_this_turn']=f['occurrence']
                if out and t['event'] in ('UPKEEP','END_STEP','BEGIN_COMBAT'):
                    require(set(out)=={'controller'},'unsupported phase event filter')
                    out={'active_player':out['controller']}
                if out:trigger['filter']=out
            if t['condition']:trigger['condition']=predicate_definition(t['condition'])
            triggers.append(trigger)
        result['triggers']=triggers
    if d['activations']:
        activations=[]; productions=[]
        for a in d['activations']:
            if a['mana']['color']!='COUNT':
                prod={'color':a['mana']['color']}
                for key,default in (('amount',1),('power_threshold',0),('enhanced_amount',0)):
                    if a['mana'][key]!=default:prod[key]=a['mana'][key]
                if a['sacrifice_kind']=='SELF':prod['sacrifice_self']=True
                else:require(a['sacrifice_kind']=='NONE' and a['sacrifice_subtype']=='NONE','unsupported mana sacrifice cost')
                productions.append(prod)
                continue
            require(not a['add_x_to_command'],'X activation')
            c=a['cost']
            ability={'mana':mana_text(c['color'],c['colored'],c['generic'],c['extra']),
                     'program':command_program(a['target'],[a['command'],*a.get('continuation',[])])}
            if a['payments']:ability['payment_options']=payment_definitions(a['payments'])
            if a.get('sorcery'):ability['sorcery']=True
            if a.get('exile_self'):ability['exile_self']=True
            if a['tap']:ability['tap']=True
            if a['zones']!=['BATTLEFIELD']:ability['active_zones']=a['zones']
            if a['sacrifice_subtype']!='NONE':ability['sacrifice_subtype']=a['sacrifice_subtype']
            if a['sacrifice_kind']!='NONE':ability['sacrifice']=a['sacrifice_kind']
            activations.append(ability)
        if activations:result['activations']=activations
        if productions:result['mana_abilities']=productions
    if d['continuous']:
        modifiers=[]
        for s in d['continuous']:
            modifier={'recipient':s['recipient']}
            for key,alias,default in (('power_delta','power',0),('toughness_delta','toughness',0),
                                      ('minimum_life','minimum_life',0),('required_subtype','subtype','NONE'),
                                      ('generic_discount','generic_discount',0),('required_keywords','required_keywords',[]),('per_basic_land','per_basic_land','COUNT'),('characteristic_defining','characteristic_defining',False)):
                if s[key]!=default:modifier[alias]=s[key]
            if s["any_subtypes"]:modifier["any_subtypes"]=s["any_subtypes"]
            if s.get("any_colors"):modifier["colors"]=[c for i,c in enumerate(("WHITE","BLUE","BLACK","RED","GREEN")) if s["any_colors"]&(1<<i)]
            if s["condition"]:modifier["condition"]=predicate_definition(s["condition"])
            modifiers.append(modifier)
        result['continuous']=modifiers
    return result


def canonical(rule):
    """Normalize storage variants with the same effective subtype membership
    and same fixed creature power predicate. Keep all other values exact.
    """
    r=deepcopy(rule)
    sub=set(r.pop('additional_subtypes'))
    primary=r.pop('subtype')
    if primary!='NONE':sub.add(primary)
    r['subtypes']=sorted(sub)
    def visit(value):
        if isinstance(value,dict):
            if set(value)=={'color','colored','generic','extra'} and value['colored']==0:
                value['color']='WHITE'
            if 'creature_filter' in value and value['type']=='CREATURE':
                # Both checks are conjuncts on evaluated power, not printed power.
                limit=value['maximum_power']
                f=value['creature_filter']
                if limit>=0:
                    if f is None:f={'subtype':'NONE','excluded_keywords':[],'required_keywords':[],**dict(zip(FIELDS,UNBOUNDED))}
                    f['maximum_power']=min(f['maximum_power'],limit)
                    value['creature_filter']=f
                    value['maximum_power']=-1
            for item in value.values():visit(item)
        elif isinstance(value,list):
            for item in value:visit(item)
    visit(r)
    return r


def differences(a,b,path=''):
    if type(a)!=type(b):
        return [path]
    if isinstance(a,dict):
        return [item for key in sorted(a.keys()|b.keys()) for item in differences(a.get(key),b.get(key),f'{path}.{key}' if path else key)]
    if isinstance(a,list):
        if len(a)!=len(b):return [path+'.length']
        return [item for i,(l,r) in enumerate(zip(a,b)) for item in differences(l,r,f'{path}[{i}]')]
    return [] if a==b else [path]


def prepare(native,rows,header,definitions=None):
    rows_out=[]; statuses=[]
    enums=native_enums(native)
    declarations=[]
    if definitions is not None:
        data=json.loads(definitions.read_text(encoding="utf-8-sig"),object_pairs_hook=reject_duplicate_keys)
        if (not isinstance(data,dict) or set(data)-{"schema_version","batch","cards"} or data.get("schema_version")!=9
                or not isinstance(data.get("cards"),list) or
                any(not isinstance(c,dict) for c in data["cards"])):
            raise ValueError("invalid legacy schema-9 definition batch")
        candidates=data["cards"]
        if [(c.get("id"),c.get("name")) for c in candidates]!=[(r["id"],r["name"]) for r in rows]:
            raise ValueError("legacy JSON must preserve all 113 identities in original native ID order")
    else:
        candidates=None
    for index,row in enumerate(rows):
        try:
            candidate=authored(row) if candidates is None else candidates[index]
            decoded=decode_card(candidate,row['id'],ir,enums,version=9)
            # Avoid any collision with the installed declaration, including helper tables.
            alias='c39_check_'+decoded.id
            declarations.append(compile_card(replace(decoded,id=alias)))
            rows_out.append((row['native_id'],candidate,alias))
        except (ValueError,KeyError) as error:
            statuses.append({'native_id':row['native_id'],'id':row['id'],'status':'blocked','reason':str(error)})
    declarations.append('struct LegacyRoundtripRow { int id; const Definition* definition; };')
    entries=',\n'.join(f'{{{i}, &rule_{alias}}}' for i,_,alias in rows_out)
    declarations.append(f'inline constexpr std::array<LegacyRoundtripRow,{len(rows_out)}> legacy_roundtrip_rows{{{{\n{entries}\n}}}};')
    header.write_text('\n\n'.join(declarations)+'\n',encoding='utf-8')
    return rows_out,statuses


def dump(path,document):
    path.write_text(json.dumps(document,ensure_ascii=True,indent=2)+'\n',encoding='utf-8')


def compact(path,metadata,key,rows):
    # One physical line per definition: reviewable, stable diffs.
    prefix=json.dumps(metadata,ensure_ascii=True,indent=2)[:-2]
    items=',\n'.join('    '+json.dumps(row,ensure_ascii=True,separators=(',',':')) for row in rows)
    path.write_text(prefix+',\n  '+json.dumps(key)+': [\n'+items+'\n  ]\n}\n',encoding='utf-8')


def run(cmd,log):
    with log.open('wb') as file:
        subprocess.run([str(x) for x in cmd],stdout=file,stderr=subprocess.STDOUT,check=True)


def executable(build,name):
    for path in (build/'Release'/(name+'.exe'),build/(name+'.exe'),build/name):
        if path.is_file():return path
    raise FileNotFoundError(name)


def read_probe(path):
    return json.loads(subprocess.check_output([str(path)]),object_pairs_hook=reject_duplicate_keys)


def audit(native,output,*,cxx=None,definitions=None):
    if output.exists() or native in output.parents or output in native.parents:
        raise ValueError('choose a fresh output directory outside native')
    output.mkdir(parents=True)
    build=output/'build'
    build.mkdir()
    probe=TOOLS/'catalog_compiler/legacy_probe'
    def compile_probe(name,roundtrip=False):
        if cxx:
            cmd=[cxx,'-std=c++20','-O0','-I',native,'-I',native/'api','-I',build]
            if roundtrip:cmd+=['-DLEGACY_ROUNDTRIP=1']
            cmd+=[probe/'snapshot.cpp','-o',build/name]
        else:
            cmd=['cmake','--build',build,'--config','Release','--target',name]
        run(cmd,output/(name+'.log'))
        return executable(build,name)
    if not cxx:
        run(['cmake','-S',probe,'-B',build,'-DCARDS_NATIVE='+str(native),'-DCMAKE_BUILD_TYPE=Release'],output/'configure.log')
    rows,v=native_rows(native,read_probe(compile_probe('cards_legacy_snapshot')))
    identities=[{k:r[k] for k in ('id','name','native_id')} for r in rows]
    identity_hash=identity_sha256(identities)
    compact(output/'legacy_native_reference.json',
            {'format':'native_rule_snapshot_v1','count':len(rows),'identity_sha256':identity_hash},'cards',rows)
    proposed,statuses=prepare(native,rows,build/'roundtrip_rows.inc',definitions)
    compiled=read_probe(compile_probe('cards_legacy_roundtrip',True))
    if [r['native_id'] for r in compiled]!=[n for n,_,_ in proposed]:
        raise ValueError('roundtrip output identities/order disagree')
    exact=[]
    for (n,candidate,_),generated in zip(proposed,compiled):
        native_row=rows[n-1]
        if generated['name']!=native_row['name']:raise ValueError('roundtrip name changed')
        original=canonical(native_row['rule'])
        new=canonical(v.named('Definition',generated['rule']))
        delta=differences(original,new)
        if delta:
            statuses.append({'native_id':n,'id':native_row['id'],'status':'mismatch','fields':delta})
        else:
            exact.append(candidate)
            statuses.append({'native_id':n,'id':native_row['id'],'status':'verified'})
    statuses.sort(key=lambda r:r['native_id'])
    compact(output/'legacy.json',{'schema_version':9,'batch':'legacy_verified_native_roundtrip'},'cards',exact)
    compact(output/'legacy_candidates.json',{'schema_version':9,'batch':'legacy_roundtrip_candidates_not_installable'},'cards',[r[1] for r in proposed])
    summary={'status':'passed' if len(exact)==len(rows) else 'incomplete','mode':'legacy_reference_audit',
             'authored_input':str(definitions) if definitions is not None else 'native_migration','original_count':len(rows),'identity_sha256':identity_hash,
             'counts':dict(Counter(r['status'] for r in statuses)),
             'verified_count':len(exact),'normalizations':['subtype membership rather than storage','equivalent maximum-power conjunct','zero main-color mana cost representation'],
             'runtime_semantics':'native_fields_compared; gameplay parity not independently tested',
             'neural_tables_modified':False,'installable':False,'records':statuses}
    dump(output/'summary.json',summary)
    return summary


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--native',type=Path,default=TOOLS.parent/'native')
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--definitions',type=Path,help='verify committed schema-9 legacy JSON instead of deriving candidates')
    parser.add_argument('--cxx',help='optional direct C++20 compiler (GCC/Clang); default CMake')
    args=parser.parse_args()
    summary=audit(args.native.resolve(),args.output.resolve(),cxx=args.cxx,definitions=args.definitions)
    print(summary['counts'])
    print(args.output/'summary.json')
    if summary['status']!='passed':return 1
    return 0


if __name__=='__main__':
    sys.exit(main())
