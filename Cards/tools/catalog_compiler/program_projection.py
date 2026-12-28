"""Compositional fixed-program feature lowering.

The rule compiler remains the authority for gameplay. This module projects
the same validated IR to the frozen neural ABI. No per-card recipe selection:
a program is a sequence of primitive operations and one optional binding.
The legacy tactical vocabulary is deliberately lossy; missing tactical
requirements are marked unknown, never fabricated from another card.
"""
from copy import deepcopy
from . import ir
from .lower import COLORS, mana_forms, needs_choice_template
from .vocabulary import CardType, ManaType, ZoneType
from .semantic_rows import node, rows, printed_facts, KEYWORDS, TYPES, KINDS
from .neural_tables import SCHEMAS, table
from .keywords import TRIGGERED_KEYWORDS
from build_catalogs import NEURAL_SUBTYPE_COLUMNS

# Each operation has one semantic lowering. These are shared by casts,
# and can also be called from activation and trigger lowering.
CONTROLLER_OPS = {ir.Op.DRAW, ir.Op.GAIN_LIFE, ir.Op.SCRY, ir.Op.CREATE_TOKENS}
GROUP_OPS = {ir.Op.MODIFY_GROUP, ir.Op.DESTROY_GROUP, ir.Op.DESTROY_ALL_CREATURES}


def selector(program):
    target = program.target
    if target is None:
        return None
    if target is ir.Target.ANY_DAMAGEABLE:
        shape = node('any_damage_target', [node('types', value='CREATURE'),
                     node('types', value='PLANESWALKER')], includes_players=True)
    elif target is ir.Target.SPELL:
        shape = node('spell_target', excludes_source=True)
    elif target is ir.Target.PLAYER:
        shape = node('player_target',controlled_only=program.target_relation is ir.RecipientController.OWN,
                     children=[node('unknown',value=program.target_relation.name)] if program.target_relation is not ir.RecipientController.ANY else [])
    else:
        kinds = {ir.Target.CREATURE:'CREATURE', ir.Target.ARTIFACT:'ARTIFACT',
                 ir.Target.ENCHANTMENT:'ENCHANTMENT'}
        children = []
        if target in kinds:
            children.append(node('equals', [node('query_value', value=kinds[target])], field='type'))
        children.append(node('equals', [node('query_value', value='GRAVEYARD' if target is ir.Target.GRAVEYARD_CARD else 'BATTLEFIELD')], field='zone'))
        if program.target_relation is not ir.RecipientController.ANY:
            # There is no controller query in the frozen semantic dictionary.
            children.append(node('unknown', value=program.target_relation.name,controlled_only=program.target_relation is ir.RecipientController.OWN))
        if program.target_filter:
            children.extend(filter_nodes(program.target_filter))
        shape = node('card_target', [node('and_query', children)])
    return node('target', [shape], minimum=1, maximum=1, repeatable=False)


def filter_nodes(f):
    result=[]
    if f.subtype:
        result.append(node('equals',[node('query_value',value=f.subtype.name)],field='subtype'))
    for word in f.required_keywords:
        result.append(node('equals',[node('query_value',value=word)],field='keywords'))
    for word in f.excluded_keywords:
        result.append(node('unknown', [node('query_value',value=word)],field='keywords'))
    for field in ('power','toughness'):
        lo,hi=getattr(f,'minimum_'+field),getattr(f,'maximum_'+field)
        if lo is not None or hi is not None:
            result.append(node('unknown',field=field,minimum=lo,maximum=hi))
    return result


def group_nodes(group):
    if group is None:
        return ()
    out = list(filter_nodes(group))
    if group.controller is not ir.RecipientController.ANY:
        out.append(node('unknown', value=group.controller.name,controlled_only=group.controller is ir.RecipientController.OWN))
    if group.exclude_source:
        out.append(node('unknown',excludes_source=True))
    return tuple(out)


def command_node(command, target):
    op=command.op
    if command.condition or command.source_amount or command.adds_x or command.layers or command.type_selector:
        raise ValueError('conditional, dynamic amount or layer projection not yet implemented')
    if op in (ir.Op.DRAW,ir.Op.GAIN_LIFE):
        return node(op.name.lower(), amount=command.amount, recipient='controller')
    if op is ir.Op.SCRY:
        return node('unknown', amount=command.amount, recipient='controller')
    if op is ir.Op.DAMAGE:
        return node('damage', amount=command.amount, recipient='target')
    if op is ir.Op.COUNTER:
        return node('counter',recipient='spell')
    if op is ir.Op.DESTROY:
        return node('destroy',recipient='target')
    if op in (ir.Op.RETURN_TO_HAND,ir.Op.EXILE):
        return node('move_zone',recipient='target',destination='HAND' if op is ir.Op.RETURN_TO_HAND else 'EXILE')
    if op is ir.Op.PLUS_COUNTER:
        return node('put_counter',[node('counter_type',value='PLUS_ONE')],amount=command.amount,recipient='target' if target else 'source')
    if op is ir.Op.CREATE_TOKENS:
        # Token identity is not a categorical feature in this schema; retain
        # its known subtype as a child (unknown category if absent).
        return node('create_token',[node('subtypes',value=command.token.name)],amount=command.amount,attacking=False)
    if op in (ir.Op.DESTROY_ALL_CREATURES,ir.Op.DESTROY_GROUP):
        return node('destroy',group_nodes(command.group),simultaneous=True,scope='all_creatures' if not command.group else 'query_at_resolution')
    if op in (ir.Op.ADJUST_STATS,ir.Op.MODIFY_GROUP):
        children=[]
        for field,amount in (('power',command.amount),('toughness',command.toughness)):
            if amount:
                children.append(node('modifier',amount=amount,operation='add',field=field))
        for kw in command.grant_keywords:
            children.append(node('modifier',[node('query_value',value=kw)],operation='add',field='keywords'))
        children.extend(group_nodes(command.group))
        return node('modify_stat',children,recipient='target' if target else 'source' if not command.group else None,
                    fallback_source=not command.group,duration='cleanup',
                    scope='query_at_resolution' if command.group else None)
    raise ValueError('no semantic primitive for '+op.name)


def spell_trees(card):
    p=card.program
    target=selector(p)
    commands=[command_node(c,p.target) for c in p.commands]
    move_stack=node('move_zone',recipient='source',destination='STACK')
    move_grave=node('move_zone',recipient='source',destination='GRAVEYARD')
    # A binding belongs to the command rather than the whole sequence:
    # independent draw/gain operations do not inherit target references.
    bindings=[]
    for cmd,tree in zip(p.commands,commands):
        children=[tree]
        if target and cmd.op not in CONTROLLER_OPS | GROUP_OPS:
            children.append(node('slot_reference',index=0))
        bindings.append(node('binding',children))
    bindings.append(node('binding',[move_grave]))
    sub=[node('sequence',bindings)]
    if target: sub.append(node('slot',[target],index=0))
    ability=node('ability',[
        node('cost',[node('subability',[node('sequence',[node('binding',[move_stack])])])]),
        node('resolution',[node('subability',sub)]),
        node('allowed_zone',value='HAND')],
        spell=True,uses_stack=True,sorcery_speed=card.kind is CardType.SORCERY,mana_ability=False,triggered=False)
    actions=[ability,node('cost',[move_stack],index=0)]
    actions.extend(node('resolution',[cmd],index=i) for i,cmd in enumerate([*commands,move_grave]))
    printed=printed_facts(card, fixed_form(card))
    printed=node('card',(*printed.children,node('abilities',[ability]),node('triggers')),
                 **dict(printed.attributes))
    return ability,actions,[*commands,move_grave],target,printed


def fixed_form(card):
    return mana_forms(card.mana,ManaType.WHITE if card.color is ManaType.COLORLESS else card.color)[0]


def classify_program(card):
    if card.kind not in (CardType.INSTANT,CardType.SORCERY):
        return None
    if (card.program is None or card.modes or card.choice or card.kicker or card.activations or
        card.triggers or card.continuous or card.mana_abilities or card.cast_zones!=(ZoneType.HAND,)
        or card.enters_tapped or needs_choice_template(card)):
        raise ValueError('compositional compiler requires a fixed spell program')
    if card.program.target_range is not None or card.program.target_maximum_is_x:
        raise ValueError('variable binding count is not supported by fixed projection')
    form=fixed_form(card)
    if sum(form.colored)+form.generic>127 or len(card.program.commands)>32:
        raise ValueError('fixed program exceeds pooled limits')
    for command in card.program.commands:
        command_node(command,card.program.target)
        if not -127<=command.amount<=127 or not -127<=command.toughness<=127:
            raise ValueError('operation amount exceeds pooled int8 contract')
    pooled(card,form)
    return 'composed_spell', form


def bundle(pool,trees):
    return pool.add([row for tree in trees for row in rows(tree)])


def append_range(compiler,key,values):
    start=len(compiler.base[key])+len(compiler.rows[key])
    compiler.rows[key].extend(deepcopy(values))
    return [start,start+len(values)]


def pooled(card,form):
    # Frozen pooled schema: effect counts are coarse; unsupported operations
    # occupy the unknown-operation channel. All exact operands remain in the
    # entity semantic representation and the executable rule program.
    fields=[0]*52
    fields[:3]=[1,1,1]
    fields[13]=sum(form.colored)+form.generic
    fields[16]=1
    fields[19]=len(card.keywords)
    fields[29 if card.kind is CardType.INSTANT else 30]=1
    fields[32:38]=[int(c in card.printed_colors) for c in (*COLORS,ManaType.COLORLESS)]
    cost=[0]*18; cost[0]=cost[7]=cost[14]=1
    effects=[0]*18
    effects[7]=1;effects[10]=1;effects[15]=1  # move source to graveyard
    bound=[0]*18
    # The operation-count and magnitude channels observed in the frozen
    # baseline. Do not equate stat adjustments, token creation or scry with
    # damage; these operations share the existing unknown channel.
    for command in card.program.commands:
        row=[0]*18
        if command.op is ir.Op.DAMAGE: row[1]=1;row[11]=command.amount
        elif command.op is ir.Op.COUNTER: row[3]=1
        elif command.op is ir.Op.DESTROY_ALL_CREATURES: row[4]=1
        else: row[10]=1
        row[14 if card.program.target and command.op not in CONTROLLER_OPS|GROUP_OPS else 15]=1
        effects=[a+b for a,b in zip(effects,row)]
        if card.program.target and command.op not in CONTROLLER_OPS|GROUP_OPS:
            bound=[a+b for a,b in zip(bound,row)]
    total=[a+b for a,b in zip(cost,effects)]
    if any(not -128<=v<=127 for v in total+bound):
        raise ValueError('pooled operation totals exceed int8 contract')
    return [fields,total,[0]*5,[0]*5],[True,[2 if card.program.target else 0,0,0],[cost,effects,bound,[],[]]]


def append_spell(compiler,card,form):
    ability,action,stack,target,printed=spell_trees(card)
    card_row, action_row=pooled(card,form)
    compiler.rows['template_names'].append(card.name)
    compiler.rows['card_templates'].append(card_row)
    compiler.rows['spell_templates'].append(action_row)
    compiler.rows['activation_templates'].append([])
    intrinsic=bundle(compiler.pool,[ability])
    action_id=bundle(compiler.pool,action)
    stack_id=bundle(compiler.pool,stack)
    target_id=bundle(compiler.pool,[target]) if target else 0
    arguments=append_range(compiler,'argument_templates',[[1,0,0,0,target_id]] if target else [])
    # Generic cast, resolution and spell-cast event edges, not copied from a
    # card. Effect signals are a conservative projection: known operation
    # kinds and bindings only; no invented conditional prerequisites.
    type_index=TYPES.index(card.kind.name)
    tactical=[]
    def signal_range(values):
        return append_range(compiler,'mechanic_signals',values)
    def effect(kind,role,recipient,destination,signals=(),binding=0,protection=False,requirement=-1):
        return [kind,role,recipient,destination,requirement,signal_range(signals),binding,protection]
    tactical.append(effect(1,0,1,4,[(2,1,-1,4,type_index,-1)],requirement=19))
    operation_signals=[]
    for command in card.program.commands:
        op=command.op
        targeted=bool(target and op not in CONTROLLER_OPS|GROUP_OPS)
        sig=[]
        if op is ir.Op.DRAW: sig=[(1,6,-1,-1,-1,-1)]
        elif op is ir.Op.GAIN_LIFE: sig=[(0,6,-1,-1,-1,-1)]
        elif op is ir.Op.DAMAGE: sig=[(5,7,-1,-1,-1,-1)]
        elif op is ir.Op.CREATE_TOKENS: sig=[(2,5,-1,3,1,-1)]
        elif op is ir.Op.PLUS_COUNTER: sig=[(3,7,-1,-1,1,-1)]
        operation_signals.extend(sig)
        kind={ir.Op.DAMAGE:4,ir.Op.DESTROY:5,ir.Op.DESTROY_ALL_CREATURES:5,
              ir.Op.DESTROY_GROUP:5,ir.Op.COUNTER:6,ir.Op.ADJUST_STATS:7,
              ir.Op.MODIFY_GROUP:7,ir.Op.RETURN_TO_HAND:1,ir.Op.EXILE:1}.get(op,0)
        dest={ir.Op.RETURN_TO_HAND:2,ir.Op.EXILE:6}.get(op,-1)
        if op in (ir.Op.RETURN_TO_HAND,ir.Op.EXILE):
            sig=[(2,7,-1,dest,-1,-1)]
            operation_signals.extend(sig)
        tactical.append(effect(kind,1,7 if targeted else 6 if op in CONTROLLER_OPS else -1,dest,sig,int(targeted),
                               bool(set(command.grant_keywords)&{'hexproof','indestructible'})))
    tactical.append(effect(1,1,1,5,[(2,1,4,5,type_index,-1)]))
    tactical.append(effect(8,2,1,-1,[(6,1,-1,-1,type_index,-1)]))
    tactics=append_range(compiler,'tactical_effects',tactical)
    # Live requirements beyond the frozen vocabulary are unknown, not
    # automatically satisfied. Use a valid existing unknown recipe ID.
    unknown=next(i for i,r in enumerate(compiler.base['req_templates']) if r[0]==16 and r[5][0]==r[5][1])
    for schema in SCHEMAS:
        compiler.rows[f'cards_v{schema}'].append([0,[intrinsic]*5,0,[],0])
        compiler.rows[f'spell_v{schema}'].append([True,action_id,arguments,[1,1],stack_id,
                  [0 if target else -1,-1],tactics if schema==4 else [0,0], schema==4])
        compiler.rows[f'activation_v{schema}'].append([])
        compiler.rows[f'mana_v{schema}'].append([])
        if schema>=3:
            # Requirement/tactical detail is an explicit lossy projection.
            # Both schema 3 and schema 4 get the real signals; schema 4
            # uses the unknown requirement instead of a different card's rule.
            produce=signal_range(sorted(set([*operation_signals,(2,1,-1,4,type_index,-1),(2,1,4,5,type_index,-1)])))
            cast=signal_range([(6,1,-1,-1,type_index,-1)])
            empty=signal_range([])
            live=append_range(compiler,'live_abilities',[
                [produce,empty,4,1,20,unknown,[0,0],False,[0,-1,-1,-1,-1,-1]],
                [cast,empty,4,2,4,unknown,[0,0],False,[0,-1,-1,-1,-1,-1]]])
            roles=[0]*12
            roles[2]=int(any(c.op is ir.Op.DRAW for c in card.program.commands))
            roles[8]=int(any(c.op is ir.Op.COUNTER or set(c.grant_keywords)&{'hexproof','indestructible'} for c in card.program.commands))
            profile=[live,roles,1,1<<type_index]
            compiler.rows[f'profiles_{schema}'].append([profile,deepcopy(profile)])
            compiler.printed[schema-3].append(bundle(compiler.pool,[printed]))
    member=bundle(compiler.ability_pool,[ability])
    groups=[]
    for _ in range(7):
        start=len(compiler.members);compiler.members.append(member);groups.append([start,start+1])
    compiler.rows['ability_groups'].append(groups)
    return {'recipe_family':'composed_spell','operations':[c.op.name for c in card.program.commands],
            'tactical_projection':'explicit_unknown_requirements','projected_subtypes':[]}

# Event subscriptions are independent of their effect sequences.
# Events not precisely expressible in the frozen neural vocabulary are
# represented by unknown nodes, never substituted with unrelated events.
EVENTS = {
    ir.Event.SELF_ENTERS: dict(event='card_moved',destination='BATTLEFIELD',source_only=True,another=False,controlled_only=False),
    ir.Event.SELF_DIES: dict(event='card_moved',origin='BATTLEFIELD',destination='GRAVEYARD',source_only=True,another=False,controlled_only=False),
    ir.Event.LIFE_GAINED: dict(event='life_gained',controlled_only=True),
    ir.Event.NONCREATURE_CAST: dict(event='spell_cast',controlled_only=True),
    ir.Event.ATTACKS: dict(event='attacker_declared',source_only=True),
    ir.Event.OWN_CREATURE_ATTACKS: dict(event='attacker_declared',controlled_only=True),
    ir.Event.ANY_CREATURE_ATTACKS: dict(event='attacker_declared'),
    ir.Event.OTHER_CREATURE_ENTERS: dict(event='card_moved',destination='BATTLEFIELD',another=True,controlled_only=True,card_type='CREATURE'),
    ir.Event.OTHER_OWN_CREATURE_DIES: dict(event='card_moved',origin='BATTLEFIELD',destination='GRAVEYARD',another=True,controlled_only=True,card_type='CREATURE'),
    ir.Event.OTHER_CREATURE_DIES: dict(event='card_moved',origin='BATTLEFIELD',destination='GRAVEYARD',another=True,card_type='CREATURE'),
}


def trigger_trees(trigger):
    p=trigger.program
    commands=[command_node(c,None) for c in p.commands]
    event=EVENTS.get(trigger.event)
    event_tree=node('trigger' if event else 'unknown',
        [node('unknown', value='NONCREATURE_SPELL')] if trigger.event is ir.Event.NONCREATURE_CAST else [],
        **(event or {'event':trigger.event.name}))
    ability=node('ability',[
        node('cost'),node('resolution',[node('subability',[node('sequence',[node('binding',[c]) for c in commands])])]),
        node('allowed_zone',value='BATTLEFIELD'),event_tree],
        spell=False,uses_stack=True,sorcery_speed=False,mana_ability=False,triggered=True)
    return ability,commands


def activation_trees(card, activation):
    p=activation.program
    target=selector(p)
    commands=[command_node(c,p.target) for c in p.commands]
    cost=[]
    if activation.tap:
        cost.append(node('tap',recipient='source'))
    # As in existing recipes, payment is supplied by the live action and
    # excluded from the command tree. Printed ability cost still carries
    # a separate mana requirement for arbitrary activated costs.
    form=mana_forms(activation.mana,ManaType.WHITE if card.color is ManaType.COLORLESS else card.color)[0]
    mana_children=[node('colored_mana',[node('color',value=c.name)],amount=n) for c,n in zip(COLORS,form.colored) if n]
    if form.generic: mana_children.append(node('generic_mana',amount=form.generic))
    mana_cost=node('mana_requirement',mana_children)
    # A stable semantic shape: fixed mana plus tap, and resolution bindings.
    cost_nodes=([mana_cost] if mana_children else []) + cost
    bound=[node('binding',[cmd,*([node('slot_reference',index=0)] if target else [])]) for cmd in commands]
    sub=[node('sequence',bound)]
    if target: sub.append(node('slot',[target],index=0))
    ability=node('ability',[
        node('cost',[node('subability',[node('sequence',[node('binding',[c]) for c in cost_nodes])])]) if cost_nodes else node('cost'),
        node('resolution',[node('subability',sub)]),node('allowed_zone',value='BATTLEFIELD')],
        spell=False,uses_stack=True,sorcery_speed=False,mana_ability=False,triggered=False)
    action=[ability,*[node('cost',[c],index=i) for i,c in enumerate(cost)],
            *[node('resolution',[c],index=i) for i,c in enumerate(commands)]]
    return ability,action,commands,target


def static_node(modifier):
    children=[]
    for field,amount in (('power',modifier.power),('toughness',modifier.toughness)):
        if amount: children.append(node('modifier',field=field,amount=amount,operation='add'))
    if modifier.generic_discount:
        children.append(node('unknown',amount=modifier.generic_discount,field='cmc'))
    if modifier.subtype: children.append(node('subtypes',value=modifier.subtype.name))
    children.extend(node('keywords',value=k) for k in modifier.required_keywords)
    if modifier.minimum_life: children.append(node('unknown',minimum=modifier.minimum_life))
    # Static selector vocabulary is not fully represented by schema 4.
    return node('unknown',children,value=modifier.recipient.name,
                controlled_only=modifier.recipient is not ir.StaticRecipient.SELF)


def classify_triggers(card):
    if not (card.triggers or card.activations or card.continuous or card.flash) or card.kind is not CardType.CREATURE or card.mana_abilities:
        return None
    if (card.program or card.modes or card.choice or card.kicker
        or card.cast_zones!=(ZoneType.HAND,) or needs_choice_template(card)
        or any(k not in KEYWORDS and k not in TRIGGERED_KEYWORDS or k in ("can't attack","lifelink") for k in card.keywords)
        or len(card.triggers)>4
        or any(t.program.target is not None or t.program.target_range is not None for t in card.triggers)):
        raise ValueError('composed trigger currently requires fixed untargeted creature programs')
    form=fixed_form(card)
    if max(card.power,card.toughness,sum(form.colored)+form.generic)>127:
        raise ValueError('printed fields exceed pooled int8 contract')
    if len(card.activations)>1 or any(a.sacrifice_kind or a.sacrifice_subtype for a in card.activations):
        raise ValueError('fixed ordinary activation requires mana/tap costs without sacrifice')
    for activation in card.activations:
        activation_trees(card,activation)
    for trigger in card.triggers:
        trigger_trees(trigger)
    if sum(len(t.program.commands) for t in card.triggers)+len(card.activations)+len(card.continuous)>100:
        raise ValueError('too many operations for pooled trigger features')
    return 'composed_permanent',form


def flash_rows(data):
    from .semantic_rows import NUMBERS
    from math import log1p
    spell = 2*len(KINDS)+3+2*NUMBERS.index('spell')
    sorcery = 2*len(KINDS)+3+2*NUMBERS.index('sorcery_speed')
    result=[]
    for row in data:
        if row[KINDS.index('ability')]==log1p(1) and row[spell]==log1p(1):
            row=list(row)
            row[sorcery]=0.
            row[sorcery+1]=log1p(1)
            row=tuple(row)
        result.append(row)
    return result


def append_triggers(compiler,card,form):
    from .neural_tables import PASSIVE,ARTIFACT
    from .mana_projection import embed
    base=compiler.ids[ARTIFACT if card.artifact else PASSIVE]
    fields,effects,continuous,replacements=deepcopy(compiler.base['card_templates'][base])
    fields[9:14]=[card.power,1,card.toughness,1,sum(form.colored)+form.generic]
    fields[16]+=len(card.activations)
    fields[17]=len(card.triggers)
    fields[18]+=len(card.continuous)
    fields[19]+=sum(k not in KEYWORDS for k in card.keywords)+int(card.flash)
    fields[32:38]=[int(c in card.printed_colors) for c in (*COLORS,ManaType.COLORLESS)]
    fields[38:52]=[int(k in card.keywords) for k in KEYWORDS]
    # The pooled schema does not distinguish most trigger operations. Use
    # its existing unknown count, while the entity trees encode each command.
    effects[10]+=sum(len(t.program.commands) for t in card.triggers)
    effects[16]+=len(card.triggers)
    if max(effects)>127: raise ValueError('pooled trigger count exceeds int8 contract')
    compiler.rows['template_names'].append(card.name)
    effects[10]+=len(card.activations)+len(card.continuous)
    compiler.rows['card_templates'].append([fields,effects,continuous,replacements])
    compiler.rows['spell_templates'].append(compiler.base['spell_templates'][base])
    activation=card.activations[0] if card.activations else None
    activation_tree=activation_trees(card,activation) if activation else None
    activation_data=None
    if activation:
        ab,action,commands,target=activation_tree
        act_id=bundle(compiler.pool,action)
        stack_id=bundle(compiler.pool,commands)
        targets=append_range(compiler,'argument_templates',[[1,0,0,0,bundle(compiler.pool,[target])]] if target else [])
        cost=[0]*18;res=[0]*18;bound=[0]*18
        if activation.tap: cost[0]=cost[8]=cost[14]=1
        res[10]=1
        if target: bound[10]=1
        compiler.rows['activation_templates'].append([True,[2 if target else 0,0,0],[cost,res,bound,[],[]]])
        tactical=[]
        if activation.tap:
            rg=append_range(compiler,'mechanic_signals',[(4,1,-1,-1,1,-1)])
            # A native tap cost recipe is shared by all sources.
            req=next(i for i,r in enumerate(compiler.base['req_templates']) if r[0]==7 and r[5][0]==r[5][1])
            tactical.append([2,0,1,-1,req,rg,0,False])
        empty=append_range(compiler,'mechanic_signals',[])
        tactical.append([0,1,7 if target else -1,-1,-1,empty,int(bool(target)),False])
        activation_data=[True,act_id,targets,[1,1],stack_id,[0 if target else -1,-1],append_range(compiler,'tactical_effects',tactical),True]
    else:
        compiler.rows['activation_templates'].append([])
    trigger_parts=[trigger_trees(t) for t in card.triggers]
    trees=[t[0] for t in trigger_parts]
    static_trees=[static_node(m) for m in card.continuous]
    ability_trees=([activation_tree[0]] if activation_tree else [])
    extra_trees=[*ability_trees,*trees,*static_trees]
    trigger_rows=[r for tree in extra_trees for r in rows(tree)]
    mask=sum(1<<NEURAL_SUBTYPE_COLUMNS.index(s.name) for s in card.subtypes if s.name in NEURAL_SUBTYPE_COLUMNS)
    # A generic trigger keeps the exact trigger-stack resolution bundle.
    for schema in SCHEMAS:
        entry=deepcopy(compiler.base[f'cards_v{schema}'][base])
        entry[0]=mask
        transform=flash_rows if card.flash else list
        entry[1]=[compiler.pool.add([*transform(compiler.pool.decode(b)),*trigger_rows]) for b in entry[1]]
        if entry[2]: entry[2]=compiler.pool.add([*transform(compiler.pool.decode(entry[2])),*trigger_rows])
        entry[3]=[bundle(compiler.pool,commands) for _,commands in trigger_parts]
        compiler.rows[f'cards_v{schema}'].append(entry)
        for family in ('spell','mana'):
            recipe=deepcopy(compiler.base[f'{family}_v{schema}'][base])
            if card.flash and family=='spell':
                # The action and resolving-spell semantic bundles describe
                # the same spell with instant-speed availability.
                for column in (1,4):
                    if recipe[column]:
                        recipe[column]=compiler.pool.add(flash_rows(compiler.pool.decode(recipe[column])))
            compiler.rows[f'{family}_v{schema}'].append(recipe)
        if activation_data:
            recipe=deepcopy(activation_data)
            if schema<4: recipe[6]=[0,0];recipe[7]=False
            compiler.rows[f'activation_v{schema}'].append(recipe)
        else: compiler.rows[f'activation_v{schema}'].append([])
        if schema>=3:
            # Preserve generic base cast / intrinsic / granted profiles,
            # shifting printed indices to make space for the actual triggers.
            profiles=[]
            unknown=next(i for i,r in enumerate(compiler.base['req_templates']) if r[0]==16 and r[5][0]==r[5][1])
            for variant in compiler.profile(schema,base,card):
                a,b=variant[0]
                all_abilities=compiler.base['live_abilities']+compiler.rows['live_abilities']
                existing=deepcopy(all_abilities[a:b])
                for ability in existing:
                    if ability[3]>=2: ability[3]<<=(len(trees)+len(ability_trees))
                extra=[]
                if activation:
                    empty=append_range(compiler,'mechanic_signals',[])
                    extra.append([empty,empty,8,2,0,unknown,[0,0],activation.tap,[0,-1,-1,-1,-1,-1]])
                for idx,trigger in enumerate(card.triggers):
                    empty=append_range(compiler,'mechanic_signals',[])
                    produce=[]
                    for cmd in trigger.program.commands:
                        if cmd.op is ir.Op.DRAW: produce.append((1,6,-1,-1,-1,-1))
                        elif cmd.op is ir.Op.GAIN_LIFE: produce.append((0,6,-1,-1,-1,-1))
                        elif cmd.op is ir.Op.CREATE_TOKENS: produce.append((2,5,-1,3,1,-1))
                        elif cmd.op is ir.Op.PLUS_COUNTER: produce.append((3,1,-1,-1,1,-1))
                    produces=append_range(compiler,'mechanic_signals',sorted(set(produce)))
                    # Do not advertise a trigger-event relation without its
                    # exact tactical prerequisite and event filtering.
                    extra.append([produces,empty,8,2<<(idx+len(ability_trees)),0,unknown,[0,0],False,[0,-1,-1,-1,-1,-1]])
                variant=deepcopy(variant)
                variant[0]=append_range(compiler,'live_abilities',existing[:1]+extra+existing[1:])
                variant[2]+=len(extra_trees)
                profiles.append(variant)
            compiler.rows[f'profiles_{schema}'].append(profiles)
            head=list(rows(printed_facts(card,form)))
            from .neural_tables import tail_for
            printed=list(tail_for(compiler.pool,compiler.printed[schema-3][base],head))
            if card.flash: printed=flash_rows(printed)
            if ability_trees:
                from .neural_tables import kind
                from .semantic_rows import DEPTH
                from math import log1p
                insert=next(i for i,r in enumerate(printed) if r[DEPTH]==log1p(1) and kind(r)=='triggers')
                printed[insert:insert]=embed(rows(ability_trees[0]),'abilities',1,2)
            for idx,tree in enumerate(trees):
                printed.extend(embed(rows(tree),'triggers',idx,2))
            if static_trees:
                from .semantic_rows import DEPTH
                from math import log1p
                pos=sum(r[DEPTH]==log1p(1) for r in printed)
                for idx,tree in enumerate(static_trees):
                    printed.extend(embed(rows(tree),'card',pos+idx,1))
            compiler.printed[schema-3].append(compiler.pool.add(printed))
    groups=[]
    for a,b in compiler.base['ability_groups'][base]:
        inherited=compiler.members[a:b]
        if card.flash:
            inherited=[compiler.ability_pool.add(flash_rows(compiler.ability_pool.decode(value))) for value in inherited]
        values=sorted([*inherited,*(bundle(compiler.ability_pool,[tree]) for tree in extra_trees)])
        start=len(compiler.members);compiler.members.extend(values);groups.append([start,start+len(values)])
    compiler.rows['ability_groups'].append(groups)
    return {'recipe_family':'composed_permanent','operations':[c.op.name for t in (*card.activations,*card.triggers) for c in t.program.commands],
            'tactical_projection':'explicit_unknown_trigger_prerequisites',
            'projected_subtypes':[s.name for s in card.subtypes if s.name not in NEURAL_SUBTYPE_COLUMNS]}
