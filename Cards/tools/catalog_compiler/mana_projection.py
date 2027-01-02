"""Compose existing tap-mana and self-entry recipe components from authored IR.

Each alternative has its own entity action recipe in activation order. Color,
amount and root nesting are encoded explicitly; no card-specific runtime path.
"""
from copy import deepcopy
from math import log1p

from . import ir
from .lower import mana_forms, COLORS, needs_choice_template
from .vocabulary import CardType, ManaType, ZoneType
from .semantic_rows import KINDS, DEPTH, POSITION, KEYWORDS, CATEGORIES, NUMBERS, rows, printed_facts, node
from .neural_tables import kind, SCHEMAS, PASSIVE, GAIN_FOUR, DRAW_ONE
from build_catalogs import NEURAL_SUBTYPE_COLUMNS

LAND_WITNESSES = dict(zip(COLORS,('Plains','Island','Swamp','Mountain','Forest')))
MANA_CREATURE = 'Woodland Mystic'
AMOUNT = DEPTH + 3 + 2*NUMBERS.index('amount')
ATTR_COLOR = DEPTH + 3 + 2*len(NUMBERS) + sum(len(CATEGORIES[k])+1 for k in ('value','destination','origin','recipient','operation'))


def classify_mana(card):
    land = card.kind is CardType.LAND
    if not land and not card.mana_abilities:
        return None
    if card.kind in (CardType.ARTIFACT,CardType.ENCHANTMENT):
        if (card.program or card.modes or card.choice or card.kicker or card.continuous
                or card.triggers or card.aura or card.flash or card.enters_tapped or card.entry_rules
                or card.cast_discounts or card.payment_options or card.keywords
                or card.cast_zones != (ZoneType.HAND,) or needs_choice_template(card)
                or not card.mana_abilities or any(m.color not in LAND_WITNESSES or not 1<=m.amount<=8
                    or m.power_threshold or m.enhanced_amount for m in card.mana_abilities)):
            raise ValueError('fixed noncreature mana sources require simple unconditional tap production')
        from .program_projection import fixed_form,activation_trees
        for ability in card.activations:activation_trees(card,ability)
        return 'composed_permanent',fixed_form(card)
    if (card.kind not in (CardType.LAND,CardType.CREATURE) or card.artifact
            or card.program or card.modes or card.choice or card.kicker or card.continuous
            or card.cast_zones != (ZoneType.HAND,) or not (card.mana_abilities or land and card.activations)
            or any(m.color not in LAND_WITNESSES or m.amount != 1 or m.power_threshold or m.enhanced_amount or m.sacrifice_self
                   for m in card.mana_abilities)):
        raise ValueError('C37 requires unconditional single colored mana per tap')
    if land:
        if card.keywords or card.printed_colors or any(s.name!='GATE' for s in card.subtypes):
            raise ValueError('C37 supports only explicit lands and Gates')
        if card.triggers:
            if len(card.triggers)!=1:
                raise ValueError('C37 land supports at most one simple entry trigger')
            t,=card.triggers
            if (t.event is not ir.Event.SELF_ENTERS or t.program.target is not None
                    or t.program.target_filter or t.program.target_range or t.program.target_maximum_is_x
                    or len(t.program.commands)!=1):
                raise ValueError('C37 requires untargeted SELF_ENTERS')
            cmd,=t.program.commands
            if (cmd.op not in (ir.Op.GAIN_LIFE,ir.Op.DRAW,ir.Op.SCRY) or not 1<=cmd.amount<=(4 if cmd.op is ir.Op.SCRY else 127)
                    or cmd!=ir.Command(cmd.op,amount=cmd.amount)):
                raise ValueError('requires a plain positive draw, gain-life or scry amount')
        from .program_projection import activation_trees
        if len(card.activations)>8:raise ValueError('ordinary land activation count exceeds semantic capacity')
        for ability in card.activations:activation_trees(card,ability)
        return 'explicit_land',None
    # The first mana creature family has no additional printed mechanics.
    if (card.triggers or card.enters_tapped or needs_choice_template(card)
            or any(k not in KEYWORDS or k in ("can't attack","lifelink") for k in card.keywords)):
        raise ValueError('C37 mana creature requires fixed cast and no additional mechanics')
    from .program_projection import activation_trees
    for ability in card.activations:activation_trees(card,ability)
    form=mana_forms(card.mana,ManaType.WHITE if card.color is ManaType.COLORLESS else card.color)[0]
    if max(card.power,card.toughness,sum(form.colored)+form.generic)>127:
        raise ValueError('printed fields exceed pooled int8 contract')
    return 'mana_creature',form


def roots(data):
    out=[]
    for row in data:
        if row[DEPTH]==0:
            out.append([])
        if not out:
            raise ValueError('missing semantic root')
        out[-1].append(row)
    return out


def root_ability(data, child_kind):
    matches = [part for part in roots(data) if kind(part[0])=='ability'
               and any(kind(r)==child_kind for r in part)]
    if len(matches)!=1:
        raise ValueError('ambiguous mechanical witness: '+child_kind)
    return matches[0]


def change_amount(data, operation, amount):
    result=[]
    found=False
    for row in data:
        if kind(row)==operation:
            row=list(row)
            if row[AMOUNT+1]!=log1p(1):
                raise ValueError('missing witness amount')
            row[AMOUNT]=log1p(amount)
            row=tuple(row)
            found=True
        result.append(row)
    if not found: raise ValueError('missing amount operation')
    return result


def embed(data,parent,slot,depth):
    result=[]
    from math import expm1
    for row in data:
        current=round(expm1(row[DEPTH]))
        row=list(row)
        row[DEPTH]=log1p(current+depth)
        if current==0:
            row[len(KINDS):2*len(KINDS)]=[log1p(1) if k==parent else 0. for k in KINDS]
            row[POSITION]=log1p(slot)
        result.append(tuple(row))
    return result


def spell_part(pool,entry):
    return root_ability(pool.decode(entry[1][0]),'move_zone')


def trigger_part(compiler,trigger,schema):
    command=trigger.program.commands[0]
    if command.op is ir.Op.SCRY:
        from .program_projection import trigger_trees, bundle
        ability,commands=trigger_trees(trigger)
        return ('scry',None,rows(ability),bundle(compiler.pool,commands))
    witness=GAIN_FOUR if command.op is ir.Op.GAIN_LIFE else DRAW_ONE
    op='gain_life' if command.op is ir.Op.GAIN_LIFE else 'draw'
    index=compiler.ids[witness]
    entry=compiler.base[f'cards_v{schema}'][index]
    return (op,index,
            change_amount(root_ability(compiler.pool.decode(entry[1][0]),op),op,command.amount),
            compiler.pool.add(change_amount(compiler.pool.decode(entry[3][0]),op,command.amount)))


def mana_part(compiler,color,schema):
    index=compiler.ids[LAND_WITNESSES[color]]
    entry=compiler.base[f'cards_v{schema}'][index]
    ability=root_ability(compiler.pool.decode(entry[1][0]),'add_mana')
    mana_rows=[r for r in ability if kind(r)=='add_mana']
    if (len(mana_rows)!=1 or mana_rows[0][AMOUNT]!=log1p(1)
            or mana_rows[0][ATTR_COLOR+CATEGORIES['color'].index(color.name)]!=log1p(1)):
        raise ValueError('mana witness color or amount changed')
    recipe,=compiler.base[f'mana_v{schema}'][index]
    if not recipe[0]:
        raise ValueError('missing native mana action recipe')
    # The action and distinct stack recipe both carry the same production.
    for bundle in (recipe[1],recipe[4]):
        for row in compiler.pool.decode(bundle):
            if kind(row)=='add_mana' and row[ATTR_COLOR+CATEGORIES['color'].index(color.name)]!=log1p(1):
                raise ValueError('mana action recipe color mismatch')
    return ability,recipe


def profile_rows(compiler,schema,index,granted):
    row=deepcopy(compiler.base[f'profiles_{schema}'][index][granted])
    a,b=row[0]
    return row,deepcopy(compiler.base['live_abilities'][a:b])


def append_profile(compiler,schema,base_index,card,land):
    profiles=[]
    n=len(card.mana_abilities)
    for granted in (0,1):
        profile,abilities=profile_rows(compiler,schema,base_index,granted)
        mana_index=next(i for i,row in enumerate(abilities) if row[4]==16 and row[7])
        prototype=abilities[mana_index]
        first_bit=1 if land else 2
        if prototype[3]!=(0 if land else 2):
            raise ValueError('native mana profile witness changed')
        added=[]
        ordinary=len(card.activations)
        if ordinary:
            from .program_projection import append_range
            empty=append_range(compiler,"mechanic_signals",[])
            unknown=next(i for i,r in enumerate(compiler.base["req_templates"]) if r[0]==16 and r[5][0]==r[5][1])
            for i,a in enumerate(card.activations):
                added.append([empty,empty,8,first_bit<<i,0,unknown,[0,0],a.tap,[0,-1,-1,-1,-1,-1]])
            profile[2]+=ordinary
        for i in range(n):
            row=deepcopy(prototype)
            row[3]=first_bit<<(i+ordinary)
            added.append(row)
        tail=abilities[mana_index+1:]
        trigger=card.triggers[0].program.commands[0] if card.triggers else None
        if trigger:
            if trigger.op is ir.Op.SCRY:
                # The frozen tactical vocabulary has no Scry producer.
                # Preserve a distinct trigger, with no fictitious draw signal.
                from .program_projection import append_range
                empty=append_range(compiler,'mechanic_signals',[])
                unknown=next(i for i,r in enumerate(compiler.base['req_templates']) if r[0]==16 and r[5][0]==r[5][1])
                t=[empty,empty,8,first_bit<<(n+ordinary),0,unknown,[0,0],False,[0,-1,-1,-1,-1,-1]]
                added.append(t)
            else:
                name=GAIN_FOUR if trigger.op is ir.Op.GAIN_LIFE else DRAW_ONE
                trigger_profile,trigger_rows=profile_rows(compiler,schema,compiler.ids[name],granted)
                t,=[r for r in trigger_rows if r[3]==2 and r[8][0]==1]
                t[3]=first_bit<<(n+ordinary)
                added.append(t)
                profile[1]=[a+b for a,b in zip(profile[1],trigger_profile[1])]
        for row in tail:
            if row[3]:
                row[3] <<= n+ordinary+(1 if trigger else 0) if land else n-1+ordinary
        data=abilities[:mana_index]+added+tail
        profile[1][0]=n
        start=len(compiler.base['live_abilities'])+len(compiler.rows['live_abilities'])
        compiler.rows['live_abilities'].extend(data)
        profile[0]=[start,start+len(data)]
        profiles.append(profile)
    return profiles


def append_groups(compiler,base_index,card,land,trigger_data,ordinary_trees=()):
    groups=[]
    for slot,(a,b) in enumerate(compiler.base['ability_groups'][base_index]):
        members=compiler.members[a:b]
        # All witnesses use standalone semantic ability trees. Preserve the
        # cast / play-land / granted-ability bundles; replace only tap-mana.
        retained=[m for m in members if not any(kind(r)=='add_mana' for r in compiler.ability_pool.decode(m))]
        added=[]
        for production in card.mana_abilities:
            index=compiler.ids[LAND_WITNESSES[production.color]]
            start,end=compiler.base['ability_groups'][index][slot]
            matches=[m for m in compiler.members[start:end] if any(kind(r)=='add_mana' for r in compiler.ability_pool.decode(m))]
            match,=matches
            added.append(match)
        if trigger_data:
            op,index,ability_rows,_=trigger_data
            if op=='scry':
                added.append(compiler.ability_pool.add(ability_rows))
            else:
                start,end=compiler.base['ability_groups'][index][slot]
                match,=[m for m in compiler.members[start:end] if any(kind(r)==op and r[DEPTH]>0 for r in compiler.ability_pool.decode(m))]
                added.append(compiler.ability_pool.add(change_amount(compiler.ability_pool.decode(match),op,card.triggers[0].program.commands[0].amount)))
        # Retain deterministic bundle order comparable to reference grouping.
        values=sorted(retained+added+[compiler.ability_pool.add(rows(tree[0])) for tree in ordinary_trees])
        start=len(compiler.members)
        compiler.members.extend(values)
        groups.append([start,start+len(values)])
    return groups


def append_mana_card(compiler,card,family,form):
    land=family=='explicit_land'
    base_index=compiler.ids['Forest' if land else MANA_CREATURE]
    count=len(card.mana_abilities)
    fields,effects,continuous,replacements=deepcopy(compiler.base['card_templates'][base_index])
    fields[16]+=count-1+len(card.activations)
    fields[17]=len(card.triggers)
    effects[8]=count
    effects[10]=count+sum(t.program.commands[0].op is ir.Op.SCRY for t in card.triggers)+sum(len(a.program.commands) for a in card.activations)
    if land:
        if fields[28]!=1 or any(fields[32:38]):
            raise ValueError('baseline land field contract changed')
    else:
        fields[9:14]=[card.power,1,card.toughness,1,sum(form.colored)+form.generic]
        fields[32:38]=[int(c.name in {p.name for p in card.printed_colors}) for c in (*COLORS,ManaType.COLORLESS)]
        fields[38:52]=[int(k in card.keywords) for k in KEYWORDS]
    mask=sum(1<<NEURAL_SUBTYPE_COLUMNS.index(s.name) for s in card.subtypes if s.name in NEURAL_SUBTYPE_COLUMNS)
    compiler.rows['template_names'].append(card.name)
    compiler.rows['card_templates'].append([fields,effects,continuous,replacements])
    compiler.rows['spell_templates'].append(compiler.base['spell_templates'][base_index])
    if card.activations:
        from .program_projection import append_activations
        ordinary_trees,ordinary_recipe=append_activations(compiler,card)
    else:
        compiler.rows['activation_templates'].append(compiler.base['activation_templates'][base_index])
        ordinary_trees,ordinary_recipe=[],None
    ordinary_parts=[rows(tree[0]) for tree in ordinary_trees]
    for schema in SCHEMAS:
        entry=deepcopy(compiler.base[f'cards_v{schema}'][base_index])
        parts=[mana_part(compiler,m.color,schema) for m in card.mana_abilities]
        mana_parts,recipes=zip(*parts) if parts else ((),())
        primary=compiler.pool.decode(entry[1][0])
        retained=[part for part in roots(primary) if not any(kind(r)=='add_mana' for r in part)]
        trigger_data=trigger_part(compiler,card.triggers[0],schema) if card.triggers else None
        printed_abilities=([*ordinary_parts,*mana_parts] if land else [*retained,*ordinary_parts,*mana_parts])
        trigger_parts=[trigger_data[2]] if trigger_data else []
        # The land play action is a separate special action, not a spell.
        context=[*ordinary_parts,*mana_parts,*retained] if land else printed_abilities
        context=[r for part in (*context,*trigger_parts) for r in part]
        entity_context=compiler.pool.add(context)
        entry[0]=mask
        entry[1]=[entity_context]*5
        if entry[2]:
            granted=[part for part in roots(compiler.pool.decode(entry[2]))
                     if not any(kind(r)=='add_mana' or kind(r)=='move_zone' for r in part)]
            entry[2]=compiler.pool.add([*context,*(r for part in granted for r in part)])
        entry[3]=[trigger_data[3]] if trigger_data else []
        compiler.rows[f'cards_v{schema}'].append(entry)
        compiler.rows[f'mana_v{schema}'].append(list(recipes))
        compiler.rows[f'spell_v{schema}'].append(compiler.base[f'spell_v{schema}'][base_index])
        a=deepcopy(ordinary_recipe) if ordinary_recipe else compiler.base[f'activation_v{schema}'][base_index]
        if ordinary_recipe and schema<4:a[6]=[0,0];a[7]=False
        compiler.rows[f'activation_v{schema}'].append(a)
        if schema>=3:
            compiler.rows[f'profiles_{schema}'].append(append_profile(compiler,schema,base_index,card,land))
            head=list(rows(printed_facts(card,form)))
            pos=sum(r[DEPTH]==log1p(1) for r in head)
            head.extend(embed(rows(node('abilities')),'card',pos,1))
            for i,part in enumerate(printed_abilities):
                head.extend(embed(part,'abilities',i,2))
            head.extend(embed(rows(node('triggers')),'card',pos+1,1))
            for i,part in enumerate(trigger_parts):
                head.extend(embed(part,'triggers',i,2))
            compiler.printed[schema-3].append(compiler.pool.add(head))
    compiler.rows['ability_groups'].append(append_groups(compiler,base_index,card,land,trigger_data,ordinary_trees))
    return {'recipe_family':family,'lifelink':False,
            'mana_colors':[m.color.name for m in card.mana_abilities],
            **({'tactical_projection':'explicit_unknown_scry'} if any(t.program.commands[0].op is ir.Op.SCRY for t in card.triggers) else {}),
            'projected_subtypes':[s.name for s in card.subtypes if s.name not in NEURAL_SUBTYPE_COLUMNS],
            **({'tactical_projection':'explicit_unknown_activation_requirements'} if card.activations else {})}

def composed_mana_ability(compiler,card,production):
    """Fixed tap production, with an explicit optional source-consuming cost."""
    from .program_projection import append_range, bundle, TYPES
    tap=node('tap',recipient='source')
    costs=[tap]
    target=node('target',[node('self_target')],minimum=1,maximum=1,repeatable=False)
    if production.sacrifice_self:
        costs.append(node('sacrifice',[target],recipient='source'))
    cost_sub=[node('sequence',[node('binding',[c,*([node('slot_reference',index=0)] if c.kind=='sacrifice' else [])]) for c in costs])]
    if production.sacrifice_self:cost_sub.append(node('slot',[target],index=0))
    produce=node('add_mana',color=production.color.name,amount=production.amount,recipient='controller')
    ability=node('ability',[node('cost',[node('subability',cost_sub)]),
        node('resolution',[node('subability',[node('sequence',[node('binding',[produce])])])]),
        node('allowed_zone',value='BATTLEFIELD')],spell=False,uses_stack=False,sorcery_speed=False,mana_ability=True,triggered=False)
    action=[ability,*[node('cost',[c],index=i) for i,c in enumerate(costs)],node('resolution',[produce],index=0)]
    bind=append_range(compiler,'argument_templates',[[0,0,0,2,bundle(compiler.pool,[target])]] if production.sacrifice_self else [])
    signals=append_range(compiler,'mechanic_signals',[(4,1,-1,-1,TYPES.index(card.kind.name),-1)])
    tap_req=next(i for i,r in enumerate(compiler.base['req_templates']) if r[0]==7 and r[5][0]==r[5][1])
    tactics=[[2,0,1,-1,tap_req,signals,0,False]]
    if production.sacrifice_self:
        unknown=next(i for i,r in enumerate(compiler.base['req_templates']) if r[0]==16 and r[5][0]==r[5][1])
        moved=append_range(compiler,'mechanic_signals',[(2,1,3,5,TYPES.index(card.kind.name),-1)])
        tactics.append([3,0,7,5,unknown,moved,4,False])
    recipe=[True,bundle(compiler.pool,action),bind,[1,1],bundle(compiler.pool,[produce]),[-1,-1],
            append_range(compiler,'tactical_effects',tactics),True]
    return ability,recipe
