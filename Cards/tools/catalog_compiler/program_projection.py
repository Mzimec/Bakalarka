"""Compositional fixed-program feature lowering.

The rule compiler remains the authority for gameplay. This module projects
the same validated IR to the frozen neural ABI. No per-card recipe selection:
a program is a sequence of primitive operations and fixed target bindings.
The legacy tactical vocabulary is deliberately lossy; missing tactical
requirements are marked unknown, never fabricated from another card.
"""
from copy import deepcopy
from dataclasses import replace
from . import ir
from .lower import COLORS, mana_forms, needs_choice_template
from .vocabulary import CardType, ManaType, ZoneType
from .semantic_rows import node, rows, printed_facts, KEYWORDS, TYPES, KINDS
from .neural_tables import SCHEMAS, table
from .keywords import TRIGGERED_KEYWORDS
from build_catalogs import NEURAL_SUBTYPE_COLUMNS

# Each operation has one semantic lowering. These are shared by casts,
# and can also be called from activation and trigger lowering.
CONTROLLER_OPS = {ir.Op.DRAW, ir.Op.GAIN_LIFE, ir.Op.SCRY, ir.Op.SURVEIL,ir.Op.DISCARD,ir.Op.SHUFFLE_LIBRARY,ir.Op.CREATE_TOKENS,ir.Op.STORE_SCALAR,ir.Op.SEARCH_LIBRARY}
GROUP_OPS = {ir.Op.MODIFY_GROUP, ir.Op.DESTROY_GROUP, ir.Op.DESTROY_ALL_CREATURES,ir.Op.COUNTER_GROUP,ir.Op.TAP_GROUP,ir.Op.UNTAP_GROUP,ir.Op.DAMAGE_GROUP}

def consumes_target(command, target):
    if target is None:
        return False
    if ir.is_player_command(command):
        return ir.player_recipient(command,target) is ir.PlayerRecipient.BOUND_PLAYER
    if command.op in GROUP_OPS:return bool(command.group and command.group.bound_player)
    return command.op not in CONTROLLER_OPS


def player_semantics(command, target):
    recipient=ir.player_recipient(command,target)
    if recipient is ir.PlayerRecipient.CONTROLLER:
        return 'controller', ()
    if recipient is ir.PlayerRecipient.BOUND_PLAYER:
        return 'target', ()
    # The frozen feature categories have no opponent, all, or active-player
    # recipient. Preserve explicit unknown markers rather than claim SELF.
    return 'unspecified', (node('unknown',value=recipient.name),)


def own_player_effect(command,target):
    return ir.player_recipient(command,target) is ir.PlayerRecipient.CONTROLLER



def selector(program):
    target = program.target
    if target is None:
        return None
    type_nodes=[]
    if program.target_alternatives:
        type_nodes.append(node('or_query',[
            node('and_query',[node('or_query',[node('types',value=k.name) for k in a.kinds]),
                              *(filter_nodes(a.creature_filter) if a.creature_filter else [])])
            for a in program.target_alternatives]))
    if program.target_any_colors:
        type_nodes.append(node('unknown', [node('color',value=c.name) for c in program.target_any_colors],value='ANY_COLORS'))
    if program.target_kinds:
        type_nodes.append(node('or_query',[node('types',value=k.name) for k in program.target_kinds]))
    for k in program.target_excluded_kinds:
        type_nodes.append(node('unknown',[node('types',value=k.name)],value='EXCLUDED_KIND'))
    if program.target_exclude_source:type_nodes.append(node('unknown',value='EXCLUDE_SOURCE'))
    if program.target_attacking_or_blocking:type_nodes.append(node('unknown',value='ATTACKING_OR_BLOCKING'))
    if program.target_minimum_mana_value is not None or program.target_maximum_mana_value is not None:
        bounds={k:v for k,v in (('minimum',program.target_minimum_mana_value),('maximum',program.target_maximum_mana_value)) if v is not None}
        type_nodes.append(node('unknown',field='mana_value',**bounds))
    if program.target_any_subtypes:
        type_nodes.append(node('or_query',[node('equals',[node('query_value',value=s.name)],field='subtype') for s in program.target_any_subtypes]))
    for s in program.target_excluded_subtypes:
        type_nodes.append(node('unknown',[node('query_value',value=s.name)],value='EXCLUDED_SUBTYPE'))
    if target is ir.Target.ANY_DAMAGEABLE:
        shape = node('any_damage_target', [node('types', value='CREATURE'),
                     node('types', value='PLANESWALKER')], includes_players=True)
    elif target is ir.Target.SPELL:
        shape = node('spell_target',type_nodes, excludes_source=True)
    elif target is ir.Target.PLAYER:
        shape = node('player_target',controlled_only=program.target_relation is ir.RecipientController.OWN,
                     children=[node('unknown',value=program.target_relation.name)] if program.target_relation is not ir.RecipientController.ANY else [])
    else:
        kinds = {ir.Target.CREATURE:'CREATURE', ir.Target.ARTIFACT:'ARTIFACT',
                 ir.Target.ENCHANTMENT:'ENCHANTMENT'}
        children = list(type_nodes)
        if target in kinds:
            children.append(node('equals', [node('query_value', value=kinds[target])], field='type'))
        children.append(node('equals', [node('query_value', value='GRAVEYARD' if target is ir.Target.GRAVEYARD_CARD else 'BATTLEFIELD')], field='zone'))
        if program.target_relation is not ir.RecipientController.ANY:
            # There is no controller query in the frozen semantic dictionary.
            children.append(node('unknown', value=program.target_relation.name,controlled_only=program.target_relation is ir.RecipientController.OWN))
        if program.target_filter:
            children.extend(filter_nodes(program.target_filter))
        shape = node('card_target', [node('and_query', children)])
    return node('target', [shape], minimum=0 if program.target_optional else 1, maximum=1, repeatable=False)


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
    if group.attacking:out.append(node("unknown",value="ATTACKING"))
    return tuple(out)


def predicate_node(p):
    children=[predicate_node(child) for child in p.children]
    if p.count:
        q=p.count
        children.extend(node('types',value=k.name) for k in q.kinds)
        if q.subtype:children.append(node('subtypes',value=q.subtype.name))
        children.append(node('unknown',value=q.zone.name,controlled_only=q.relation is ir.RecipientController.OWN,excludes_source=q.exclude_source))
        if q.minimum_power is not None:children.append(node('unknown',field='power',minimum=q.minimum_power))
        if q.has_counter:children.append(node('unknown',value='HAS_COUNTER'))
        if q.colors:children.append(node('or_query',[node('colors',value=c.name) for c in q.colors]))
        if q.token is not None:children.append(node('unknown',field='is_token',amount=int(q.token)))
        if q.excluded_kinds:children.append(node('unknown',[node('types',value=k.name) for k in q.excluded_kinds],value='EXCLUDED_TYPES'))
        if q.attacking:children.append(node('unknown',value='ATTACKING'))
    return node('unknown',children,value=p.field.name if p.op is ir.PredicateOp.COMPARE else p.op.name,amount=p.value)

def command_node(command, target):
    op=command.op
    if command.condition:
        return node('unknown',[predicate_node(command.condition),command_node(replace(command,condition=None),target)],value='CONDITIONAL_COMMAND')
    if command.amount_expr or command.toughness_expr:
        base=(node('unknown',value='STORE_SCALAR',index=command.result_slot) if op is ir.Op.STORE_SCALAR else
              command_node(replace(command,amount_expr=None,toughness_expr=None),target))
        if command.amount_expr:
            base=replace(base,attributes=tuple((k,v) for k,v in base.attributes if k!="amount"))
        children=[base]
        for field,expr in (("amount",command.amount_expr),("toughness",command.toughness_expr)):
            if not expr:continue
            operands=[]
            if expr.count:
                query=predicate_node(ir.Predicate.compare(ir.PredicateField.CARD_COUNT,ir.Comparison.EQUAL,0,count=expr.count))
                operands.append(replace(query,attributes=tuple((k,v) for k,v in query.attributes if k!='amount')))
            if expr.condition:
                operands.extend((predicate_node(expr.condition),node('unknown',amount=expr.when_true,value='THEN'),node('unknown',amount=expr.when_false,value='ELSE')))
            children.append(node('unknown',operands,value=expr.kind.upper(),field=field,amount=expr.multiplier,**({'minimum':0} if expr.minimum_zero else {}),**({'index':expr.slot} if expr.kind=='result' else {})))
        return node('unknown',children,value='DYNAMIC_OPERAND')
    if command.source_amount or command.adds_x or command.layers or command.type_selector:
        raise ValueError('conditional, dynamic amount or layer projection not yet implemented')
    if ir.is_player_command(command):
        recipient, children = player_semantics(command,target)
        if op in (ir.Op.DRAW,ir.Op.GAIN_LIFE,ir.Op.DAMAGE):
            return node(op.name.lower(), children, amount=command.amount, recipient=recipient)
        if op is ir.Op.MILL:
            return node('move_zone',[node('unknown',value='TOP_OF_LIBRARY'),*children],amount=command.amount,
                        recipient=recipient,origin='DECK',destination='GRAVEYARD')
        # Life loss is not damage. Retain its magnitude and recipient, without
        # pretending there is a known damage operation in the frozen schema.
        return node('unknown',children,value='LOSE_LIFE',amount=command.amount,recipient=recipient)
    if op is ir.Op.SCRY:
        return node('unknown', amount=command.amount, recipient='controller')
    if op is ir.Op.TAP_ATTACHED:
        return node('tap',[node('unknown',value='ATTACHED_CREATURE')],recipient='unspecified')
    if op is ir.Op.SURVEIL:
        return node('unknown',value='SURVEIL',amount=command.amount,recipient='controller',destination='GRAVEYARD')
    if op is ir.Op.DISCARD:
        return node('unknown',value='DISCARD',amount=command.amount,recipient='controller' if command.player is ir.PlayerRecipient.CONTROLLER else 'unspecified',origin='HAND',destination='GRAVEYARD')
    if op is ir.Op.SEARCH_LIBRARY:
        q=command.search
        operands=[node('unknown',[node('types',value=k.name) for k in q.kinds],value='TYPE_FILTER')] if q.kinds else []
        if q.subtypes:operands.append(node('or_query',[node('subtypes',value=v.name) for v in q.subtypes]))
        if q.basic:operands.append(node('unknown',value='BASIC_OR_SUBTYPE' if q.basic_or_subtype else 'BASIC'))
        if q.minimum_mana_value>=0:operands.append(node('unknown',field='cmc',minimum=q.minimum_mana_value))
        if q.maximum_mana_value>=0:operands.append(node('unknown',field='cmc',maximum=q.maximum_mana_value))
        if q.reveal:operands.append(node('unknown',value='REVEAL'))
        if q.tapped:operands.append(node('tap',recipient='target'))
        if q.optional:operands.append(node('unknown',value='MAY_SEARCH'))
        if q.look_count:
            if q.types_or_subtypes:operands=[node('or_query',operands)]
            return node('unknown',[node('target',operands,minimum=q.minimum,maximum=q.maximum),
                node('unknown',value='RANDOM_BOTTOM' if q.remaining_bottom_random else 'MOVE_REMAINDER',destination=q.remaining_destination)],
                value='SELECT_LIBRARY_PREFIX',amount=q.look_count,recipient='controller',origin='DECK',destination=q.destination)
        return node('unknown',[node('target',operands,minimum=q.minimum,maximum=q.maximum),node('unknown',value='SHUFFLE_LIBRARY')],
                    value='SEARCH_LIBRARY',recipient='controller',origin='DECK',destination=q.destination)
    if op is ir.Op.SHUFFLE_LIBRARY:
        return node('unknown',value='SHUFFLE_LIBRARY',recipient='controller')
    if op is ir.Op.DAMAGE:
        return node('damage', amount=command.amount, recipient='target')
    if op is ir.Op.CREATURE_DEALS_DAMAGE:
        return node('damage',[node('unknown',[node('slot_reference',index=0)],field='power',**({'amount':command.amount} if command.amount else {})),node('slot_reference',index=1)],recipient='target')
    if op is ir.Op.COUNTER:
        return node('counter',recipient='spell')
    if op is ir.Op.DESTROY:
        return node('destroy',recipient='target')
    if op is ir.Op.SACRIFICE_SOURCE:
        return node("sacrifice",recipient="source",origin="BATTLEFIELD",destination="GRAVEYARD")
    if op is ir.Op.RETURN_BATTLEFIELD_SOURCE:
        return node("move_zone",recipient="source",origin="BATTLEFIELD",destination="HAND")
    if op is ir.Op.RETURN_CREATURE_TO_BATTLEFIELD:
        return node("move_zone",recipient="target",origin="GRAVEYARD",destination="BATTLEFIELD")
    if op in (ir.Op.RETURN_TO_HAND,ir.Op.EXILE):
        return node('move_zone',recipient='target',origin='GRAVEYARD' if target is ir.Target.GRAVEYARD_CARD else 'BATTLEFIELD',destination='HAND' if op is ir.Op.RETURN_TO_HAND else 'EXILE')
    if op is ir.Op.COUNTER_GROUP:
        return node('put_counter',[node('counter_type',value='PLUS_ONE'),*group_nodes(command.group)],amount=command.amount)
    if op in (ir.Op.TAP,ir.Op.UNTAP,ir.Op.TAP_GROUP,ir.Op.UNTAP_GROUP):
        return node('tap' if op in (ir.Op.TAP,ir.Op.TAP_GROUP) else 'unknown',group_nodes(command.group),
                    recipient='target' if target else 'source' if not command.group else None,value=op.name)
    if op is ir.Op.DAMAGE_GROUP:
        return node('damage',group_nodes(command.group),amount=command.amount,scope='query_at_resolution')
    if op is ir.Op.PLUS_COUNTER:
        return node('put_counter',[node('counter_type',value='PLUS_ONE')],amount=command.amount,recipient='target' if target else 'source')
    if op is ir.Op.COUNTER_OR_TOKEN:
        if not isinstance(command.token,ir.TokenReference) or command.token.definition is None:
            raise ValueError("unresolved counter-or-token dependency")
        return node('unknown',[
            node('put_counter',[node('counter_type',value='PLUS_ONE')],amount=command.amount,recipient='source'),
            node('create_token',[printed_facts(command.token.definition,fixed_form(command.token.definition))],amount=1,recipient='controller')],
            value='CONTROLLER_CHOICE_COUNTER_OR_TOKEN')
    if op in (ir.Op.CREATE_TOKENS,ir.Op.CREATE_ATTACKING_TOKENS):
        # Token identity is not a categorical feature in this schema; retain
        # its known subtype as a child (unknown category if absent).
        if isinstance(command.token,ir.TokenReference):
            token=command.token.definition
            if token is None:
                raise ValueError("unresolved token reference in semantic projection")
            children=[printed_facts(token,fixed_form(token))]
        else:
            children=[node('subtypes',value=command.token.name)]
        if command.delay:
            # Unknown timing operand is intentionally retained alongside
            # the ordinary creation, not projected as immediate sacrifice.
            children.append(node('unknown',value='NEXT_END_STEP_'+command.delay))
        return node('create_token',children,amount=command.amount,recipient='controller',
                    attacking=op is ir.Op.CREATE_ATTACKING_TOKENS)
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
    second=selector(ir.Program('second',(),target=p.second_target,target_relation=p.second_target_relation)) if p.second_target else None
    commands=[command_node(c,p.target) for c in p.commands]
    move_stack=node('move_zone',recipient='source',destination='STACK')
    move_grave=node('move_zone',recipient='source',destination='GRAVEYARD')
    # A binding belongs to the command rather than the whole sequence:
    # independent draw/gain operations do not inherit target references.
    bindings=[]
    for cmd,tree in zip(p.commands,commands):
        children=[tree]
        if consumes_target(cmd,p.target):
            children.append(node('slot_reference',index=0))
            if cmd.op is ir.Op.CREATURE_DEALS_DAMAGE:children.append(node('slot_reference',index=1))
        bindings.append(node('binding',children))
    bindings.append(node('binding',[move_grave]))
    sub=[node('sequence',bindings)]
    if target: sub.append(node('slot',[target],index=0))
    if second:sub.append(node('slot',[second],index=1))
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
    return ability,actions,[*commands,move_grave],target,second,printed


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
        if command.condition or command.amount_expr or command.toughness_expr: row[10]=1
        elif command.op is ir.Op.DAMAGE: row[1]=1;row[11]=command.amount
        elif command.op is ir.Op.COUNTER: row[3]=1
        elif command.op is ir.Op.DESTROY_ALL_CREATURES: row[4]=1
        else: row[10]=1
        row[14 if consumes_target(command,card.program.target) else 15]=1
        effects=[a+b for a,b in zip(effects,row)]
        if consumes_target(command,card.program.target):
            bound=[a+b for a,b in zip(bound,row)]
    total=[a+b for a,b in zip(cost,effects)]
    if any(not -128<=v<=127 for v in total+bound):
        raise ValueError('pooled operation totals exceed int8 contract')
    return [fields,total,[0]*5,[0]*5],[True,[2 if card.program.target else 0,2 if card.program.second_target else 0,0],[cost,effects,bound,bound if card.program.second_target else [],[]]]


def append_spell(compiler,card,form):
    ability,action,stack,target,second,printed=spell_trees(card)
    card_row, action_row=pooled(card,form)
    compiler.rows['template_names'].append(card.name)
    compiler.rows['card_templates'].append(card_row)
    compiler.rows['spell_templates'].append(action_row)
    compiler.rows['activation_templates'].append([])
    intrinsic=bundle(compiler.pool,[ability])
    action_id=bundle(compiler.pool,action)
    stack_id=bundle(compiler.pool,stack)
    target_id=bundle(compiler.pool,[target]) if target else 0
    bindings=[[1,0,0,0,target_id]] if target else []
    if second:bindings.append([1,1,0,1,bundle(compiler.pool,[second])])
    arguments=append_range(compiler,'argument_templates',bindings)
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
        if op is ir.Op.CREATURE_DEALS_DAMAGE:
            # Exact two-slot semantic tree above; frozen tactical effect
            # rows cannot express damage whose source is another target.
            tactical.append(effect(0,1,-1,-1))
            continue
        targeted=consumes_target(command,card.program.target)
        sig=[]
        if op is ir.Op.DRAW and own_player_effect(command,card.program.target): sig=[(1,6,-1,-1,-1,-1)]
        elif op is ir.Op.GAIN_LIFE and own_player_effect(command,card.program.target): sig=[(0,6,-1,-1,-1,-1)]
        elif op is ir.Op.DAMAGE and targeted: sig=[(5,7,-1,-1,-1,-1)]
        elif op is ir.Op.CREATE_TOKENS: sig=[(2,5,-1,3,token_type(command),-1)]
        elif op is ir.Op.PLUS_COUNTER: sig=[(3,7,-1,-1,1,-1)]
        if command.condition:sig=[]
        operation_signals.extend(sig)
        kind={ir.Op.DAMAGE:4,ir.Op.DESTROY:5,ir.Op.DESTROY_ALL_CREATURES:5,
              ir.Op.DESTROY_GROUP:5,ir.Op.COUNTER:6,ir.Op.ADJUST_STATS:7,
              ir.Op.MODIFY_GROUP:7,ir.Op.RETURN_CREATURE_TO_BATTLEFIELD:1,ir.Op.RETURN_TO_HAND:1,ir.Op.EXILE:1}.get(op,0)
        dest={ir.Op.RETURN_CREATURE_TO_BATTLEFIELD:5,ir.Op.RETURN_TO_HAND:2,ir.Op.EXILE:6}.get(op,-1)
        if not command.condition and op in (ir.Op.RETURN_CREATURE_TO_BATTLEFIELD,ir.Op.RETURN_TO_HAND,ir.Op.EXILE):
            sig=[(2,7,-1,dest,-1,-1)]
            operation_signals.extend(sig)
        if command.condition:kind=0;dest=-1
        tactical.append(effect(kind,1,7 if targeted else 6 if (ir.is_player_command(command) and own_player_effect(command,card.program.target)) or op in (ir.Op.SCRY,ir.Op.CREATE_TOKENS) else -1,dest,sig,int(targeted),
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
                  [0 if target else -1,1 if second else -1],tactics if schema==4 else [0,0], schema==4])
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
    ir.Event.CARD_DRAWN: dict(event='card_drawn',controlled_only=True),
    ir.Event.NONCREATURE_CAST: dict(event='spell_cast',controlled_only=True),
    ir.Event.SPELL_CAST: dict(event='spell_cast',controlled_only=True),
    ir.Event.LAND_ENTERS: dict(event='card_moved',destination='BATTLEFIELD',card_type='LAND',controlled_only=True),
    ir.Event.BEGIN_COMBAT: dict(event='begin_step',controlled_only=True),
    ir.Event.COMBAT_DAMAGE_PLAYER: dict(event='damage_dealt',source_only=True),
    ir.Event.ATTACKS: dict(event='attacker_declared',source_only=True),
    ir.Event.OWN_CREATURE_ATTACKS: dict(event='attacker_declared',controlled_only=True),
    ir.Event.ANY_CREATURE_ATTACKS: dict(event='attacker_declared'),
    ir.Event.OTHER_CREATURE_ENTERS: dict(event='card_moved',destination='BATTLEFIELD',another=True,controlled_only=True,card_type='CREATURE'),
    ir.Event.OTHER_OWN_CREATURE_DIES: dict(event='card_moved',origin='BATTLEFIELD',destination='GRAVEYARD',another=True,controlled_only=True,card_type='CREATURE'),
    ir.Event.OTHER_CREATURE_DIES: dict(event='card_moved',origin='BATTLEFIELD',destination='GRAVEYARD',another=True,card_type='CREATURE'),
    ir.Event.DAMAGED_CREATURE_DIES: dict(event='card_moved',origin='BATTLEFIELD',destination='GRAVEYARD',card_type='CREATURE'),
}


def trigger_trees(trigger):
    p=trigger.program
    target=selector(p)
    commands=[command_node(c,p.target) for c in p.commands]
    event=EVENTS.get(trigger.event)
    children=[]
    if trigger.event is ir.Event.DAMAGED_CREATURE_DIES:
        children.append(node('unknown',value='DAMAGED_BY_SOURCE_THIS_TURN'))
    if trigger.event is ir.Event.SELF_TAPPED:
        children.append(node('unknown',value='BECOMES_TAPPED'))
    if trigger.event is ir.Event.NONCREATURE_CAST:
        children.append(node('unknown',value='NONCREATURE_SPELL'))
    if trigger.event is ir.Event.COMBAT_DAMAGE_PLAYER:
        children.append(node('unknown',value='COMBAT_DAMAGE_TO_PLAYER'))
    if trigger.allow_own_entry and event:
        event={**event,'another':False}
    if trigger.event is ir.Event.BEGIN_COMBAT:
        children.append(node('unknown',value='BEGIN_COMBAT'))
    if trigger.optional:
        children.append(node('unknown',value='OPTIONAL_RESOLUTION'))
    if trigger.once_per_turn:children.append(node('unknown',value='ONCE_PER_TURN'))
    if trigger.filter and trigger.filter.occurrence:children.append(node("unknown",value="CAST_OCCURRENCE" if trigger.event is ir.Event.SPELL_CAST else "DRAW_OCCURRENCE",amount=trigger.filter.occurrence))
    if trigger.condition:children.append(predicate_node(trigger.condition))
    if trigger.filter:
        f=trigger.filter
        if event and trigger.event not in (ir.Event.SELF_DIES,ir.Event.OTHER_OWN_CREATURE_DIES,ir.Event.OTHER_CREATURE_DIES,ir.Event.OPPOSING_CREATURE_DIES,ir.Event.DAMAGED_CREATURE_DIES,ir.Event.ATTACKS,ir.Event.OWN_CREATURE_ATTACKS,ir.Event.ANY_CREATURE_ATTACKS,ir.Event.OWN_ATTACK_GROUP):event={**event,'controlled_only':f.controller is ir.RecipientController.OWN}
        if f.controller is not ir.RecipientController.OWN:
            children.append(node('unknown',value=f.controller.name))
        if f.active_player is not ir.RecipientController.ANY:
            children.append(node('unknown',value='ACTIVE_'+f.active_player.name))
        if f.kinds:children.append(node('or_query',[node('types',value=k.name) for k in f.kinds]))
        for k in f.excluded_kinds:children.append(node('unknown',[node('types',value=k.name)],value='EXCLUDED_KIND'))
        if f.subtype:children.append(node('subtypes',value=f.subtype.name))
        if f.excluded_subtype:children.append(node('unknown',[node('subtypes',value=f.excluded_subtype.name)],value='EXCLUDED_SUBTYPE'))
        if f.minimum_power!=-1:children.append(node('unknown',field='power',minimum=f.minimum_power))
        if f.nontoken:children.append(node('unknown',value='NONTOKEN'))
        if f.any_colors:children.append(node('or_query',[node('colors',value=c.name) for c in f.any_colors]))
        if f.minimum_count:children.append(node('unknown',value='DECLARED_ATTACKERS_MINIMUM',minimum=f.minimum_count))
    if trigger.maximum_event_power!=-1:
        children.append(node('unknown',field='power',maximum=trigger.maximum_event_power))
    for keyword in trigger.required_event_keywords:
        children.append(node('equals',[node('query_value',value=keyword)],field='keywords'))
    event_tree=node('trigger' if event else 'unknown',children,
        **(event or {'event':trigger.event.name}))
    bindings=[node('binding',[tree,*([node('slot_reference',index=0)] if consumes_target(c,p.target) else [])]) for c,tree in zip(p.commands,commands)]
    sub=[node('sequence',bindings)]
    if target:sub.append(node('slot',[target],index=0))
    ability=node('ability',[
        node('cost'),node('resolution',[node('subability',sub)]),
        node('allowed_zone',value='BATTLEFIELD'),event_tree],
        spell=False,uses_stack=True,sorcery_speed=False,mana_ability=False,triggered=True)
    return ability,commands


def sacrifice_selector(activation):
    if not (activation.sacrifice_kind or activation.sacrifice_subtype):
        return None
    if activation.sacrifice_kind is ir.SacrificeKind.SELF:
        return node('target',[node('self_target')],minimum=1,maximum=1,repeatable=False)
    children=[node('equals',[node('query_value',value='CREATURE')],field='type'),
              node('equals',[node('query_value',value='BATTLEFIELD')],field='zone')]
    if activation.sacrifice_subtype:
        children.append(node('equals',[node('query_value',value=activation.sacrifice_subtype.name)],field='subtype'))
    return node('target',[node('card_target',[node('and_query',children)],controlled_only=True,
        excludes_source=activation.sacrifice_kind is ir.SacrificeKind.OTHER_CREATURE)],minimum=1,maximum=1,repeatable=False)


def activation_trees(card, activation):
    p=activation.program
    target=selector(p)
    commands=[command_node(c,p.target) for c in p.commands]
    cost=[]
    if activation.tap:
        cost.append(node('tap',recipient='source'))
    if activation.life_cost:cost.append(node('unknown',value='PAY_LIFE',amount=activation.life_cost))
    if activation.exile_self:cost.append(node('unknown',value='EXILE_SOURCE_FROM_GRAVEYARD'))
    sacrifice=sacrifice_selector(activation)
    if sacrifice:
        cost.append(node('sacrifice',[sacrifice],recipient='source' if activation.sacrifice_kind is ir.SacrificeKind.SELF else 'target'))
    # As in existing recipes, payment is supplied by the live action and
    # excluded from the command tree. Printed ability cost still carries
    # a separate mana requirement for arbitrary activated costs.
    forms=mana_forms(activation.mana,ManaType.WHITE if card.color is ManaType.COLORLESS else card.color)
    mana_nodes=[]
    for form in forms:
        children=[node('colored_mana',[node('color',value=c.name)],amount=n) for c,n in zip(COLORS,form.colored) if n]
        if form.generic:children.append(node('generic_mana',amount=form.generic))
        mana_nodes.append(node('mana_requirement',children))
    cost_nodes=([node('one_of',mana_nodes)] if len(forms)>1 else mana_nodes if forms[0].generic or any(forms[0].colored) else []) + cost
    bound=[node('binding',[tree,*([node('slot_reference',index=0)] if consumes_target(c,p.target) else [])]) for c,tree in zip(p.commands,commands)]
    sub=[node('sequence',bound)]
    if target: sub.append(node('slot',[target],index=0))
    cost_sub=[node('sequence',[node('binding',[c,*([node('slot_reference',index=0)] if c.kind=='sacrifice' else [])]) for c in cost_nodes])]
    if sacrifice:cost_sub.append(node('slot',[sacrifice],index=0))
    ability=node('ability',[
        node('cost',[node('subability',cost_sub)]) if cost_nodes else node('cost'),
        node('resolution',[node('subability',sub)]),node('allowed_zone',value=activation.active_zones[0].name)],
        spell=False,uses_stack=True,sorcery_speed=activation.sorcery,mana_ability=False,triggered=False)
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
    children.extend(node('modifier',[node('query_value',value=k)],field='keywords',operation='add') for k in modifier.grant_keywords)
    if modifier.minimum_life: children.append(node('unknown',minimum=modifier.minimum_life))
    if modifier.any_colors:children.append(node('or_query',[node('colors',value=c.name) for c in modifier.any_colors]))
    if modifier.any_subtypes:children.append(node('unknown',[node('subtypes',value=s.name) for s in modifier.any_subtypes],value='ANY_SUBTYPE'))
    if modifier.condition:children.append(predicate_node(modifier.condition))
    # Static selector vocabulary is not fully represented by schema 4.
    return node('unknown',children,value=modifier.recipient.name,
                controlled_only=modifier.recipient in (ir.StaticRecipient.OWN_CREATURES,ir.StaticRecipient.OTHER_OWN_CREATURES,ir.StaticRecipient.OWN_SPELLS,ir.StaticRecipient.OWN_CREATURE_SPELLS,ir.StaticRecipient.OWN_ARTIFACT_SPELLS,ir.StaticRecipient.OWN_INSTANT_SORCERY_SPELLS))


def classify_triggers(card):
    if card.kind not in (CardType.CREATURE,CardType.ENCHANTMENT,CardType.ARTIFACT) or card.mana_abilities:
        return None
    if card.kind is CardType.CREATURE and not (card.triggers or card.activations or card.continuous or card.flash):
        return None
    if (card.program or card.modes or card.choice or card.kicker
        or card.cast_zones!=(ZoneType.HAND,) or needs_choice_template(card)
        or any(k not in KEYWORDS and k not in TRIGGERED_KEYWORDS or k=="can't attack" for k in card.keywords)
        or len(card.triggers)>4
        or any(t.program.target_range is not None for t in card.triggers)):
        raise ValueError('composed triggers require fixed creature programs and one synchronous selected target')
    form=fixed_form(card)
    if max(card.power,card.toughness,sum(form.colored)+form.generic)>127:
        raise ValueError('printed fields exceed pooled int8 contract')
    if len(card.activations)>8:
        raise ValueError('ordinary activation count exceeds semantic capacity')
    if card.aura and (card.aura.granted_trigger or card.activations or card.continuous):
        raise ValueError('aura projection requires fixed attached modifiers and ordinary entry triggers')
    for activation in card.activations:
        activation_trees(card,activation)
    for trigger in card.triggers:
        trigger_trees(trigger)
    if sum(len(t.program.commands) for t in (*card.triggers,*card.activations))+len(card.continuous)>100:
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


def activation_recipe(compiler,card,activation):
    activation_tree=activation_trees(card,activation)
    ab,action,commands,target=activation_tree
    act_id=bundle(compiler.pool,action)
    stack_id=bundle(compiler.pool,commands)
    sacrifice=sacrifice_selector(activation)
    bindings=([[0,0,0,2,bundle(compiler.pool,[sacrifice])]] if sacrifice else [])+([[1,0,0,0,bundle(compiler.pool,[target])]] if target else [])
    targets=append_range(compiler,'argument_templates',bindings)
    cost=[0]*18;res=[0]*18;bound=[0]*18
    if activation.tap: cost[0]=cost[8]=cost[14]=1
    res[10]=len(commands)
    if target: bound[10]=sum(consumes_target(c,activation.program.target) for c in activation.program.commands)
    if activation.life_cost or activation.exile_self:cost[10]+=int(bool(activation.life_cost))+int(activation.exile_self)
    cost_bound=[0]*18
    if sacrifice: cost[2]=cost[14]=cost_bound[2]=1
    pooled=[True,[2 if target else 0,0,1 if sacrifice else 0],[cost,res,bound,[],cost_bound]]
    tactical=[]
    if activation.tap:
        rg=append_range(compiler,'mechanic_signals',[(4,1,-1,-1,TYPES.index(card.kind.name),-1)])
        # A native tap cost recipe is shared by all sources.
        req=next(i for i,r in enumerate(compiler.base['req_templates']) if r[0]==7 and r[5][0]==r[5][1])
        tactical.append([2,0,1,-1,req,rg,0,False])
    empty=append_range(compiler,'mechanic_signals',[])
    if sacrifice:
        # Cost object comes from the actual legal menu (selector 2).
        # Do not invent exact subtype requirements in the frozen schema.
        unknown=next(i for i,r in enumerate(compiler.base['req_templates']) if r[0]==16 and r[5][0]==r[5][1])
        tactical.append([3,0,7,5,unknown,empty,4,False])
    if activation.life_cost or activation.exile_self:
        unknown=next(i for i,r in enumerate(compiler.base['req_templates']) if r[0]==16 and r[5][0]==r[5][1])
        tactical.append([0,0,-1,-1,unknown,empty,0,False])
    for command in activation.program.commands:
        bound_command=bool(target and consumes_target(command,activation.program.target))
        tactical.append([0,1,7 if bound_command else -1,-1,-1,empty,int(bound_command),False])
    activation_data=[True,act_id,targets,[1,1],stack_id,[0 if target else -1,-1],append_range(compiler,'tactical_effects',tactical),True]
    return activation_tree,activation_data,pooled


def append_activations(compiler,card):
    recipes=[activation_recipe(compiler,card,a) for a in card.activations]
    compiler.rows["activation_templates"].append(recipes[0][2] if recipes else [])
    # template_names has already been appended for this definition.
    definition=len(compiler.ids)+len(compiler.rows["template_names"])
    for index,(_,entity,pooled) in enumerate(recipes[1:],1):
        compiler.rows["extra_activation_pooled"].append([definition,index,pooled])
        for schema in SCHEMAS:
            recipe=deepcopy(entity)
            if schema<4:recipe[6]=[0,0];recipe[7]=False
            compiler.rows[f"extra_activation_v{schema}"].append([definition,index,recipe])
    return [tree for tree,_,_ in recipes],recipes[0][1] if recipes else None


def append_triggers(compiler,card,form):
    if card.kind is not CardType.CREATURE:
        return append_noncreature_permanent(compiler,card,form)
    from .neural_tables import PASSIVE,ARTIFACT
    from .mana_projection import embed
    base=compiler.ids[("Cat" if "lifelink" in card.keywords else "Goblin") if card.token else
                      ARTIFACT if card.artifact else PASSIVE]
    first_bit=1 if card.token else 2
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
    effects[10]+=sum(len(a.program.commands) for a in card.activations)+len(card.continuous)
    compiler.rows['card_templates'].append([fields,effects,continuous,replacements])
    compiler.rows['spell_templates'].append(compiler.base['spell_templates'][base])
    activation_trees_list,activation_data=append_activations(compiler,card)
    trigger_parts=[trigger_trees(t) for t in card.triggers]
    trees=[t[0] for t in trigger_parts]
    static_trees=[static_node(m) for m in card.continuous]
    ability_trees=[tree[0] for tree in activation_trees_list]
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
            for variant in compiler.profile(schema,base,replace(card,triggers=(),activations=())):
                a,b=variant[0]
                all_abilities=compiler.base['live_abilities']+compiler.rows['live_abilities']
                existing=deepcopy(all_abilities[a:b])
                for ability in existing:
                    if ability[3]>=first_bit: ability[3]<<=(len(trees)+len(ability_trees))
                extra=[]
                for idx,activation in enumerate(card.activations):
                    empty=append_range(compiler,'mechanic_signals',[])
                    extra.append([empty,empty,8,first_bit<<idx,0,unknown,[0,0],activation.tap,[0,-1,-1,-1,-1,-1]])
                for idx,trigger in enumerate(card.triggers):
                    empty=append_range(compiler,'mechanic_signals',[])
                    produce=[]
                    for cmd in (() if trigger.optional or trigger.condition or trigger.once_per_turn else trigger.program.commands):
                        if cmd.condition:continue
                        if cmd.op is ir.Op.DRAW and own_player_effect(cmd,trigger.program.target): produce.append((1,6,-1,-1,-1,-1))
                        elif cmd.op is ir.Op.GAIN_LIFE and own_player_effect(cmd,trigger.program.target): produce.append((0,6,-1,-1,-1,-1))
                        elif cmd.op is ir.Op.CREATE_TOKENS: produce.append((2,5,-1,3,token_type(cmd),-1))
                        elif cmd.op is ir.Op.PLUS_COUNTER and trigger.program.target is None: produce.append((3,1,-1,-1,1,-1))
                    produces=append_range(compiler,'mechanic_signals',sorted(set(produce)))
                    # Do not advertise a trigger-event relation without its
                    # exact tactical prerequisite and event filtering.
                    extra.append([produces,empty,8,first_bit<<(idx+len(ability_trees)),0,unknown,[0,0],False,[0,-1,-1,-1,-1,-1]])
                variant=deepcopy(variant)
                insertion=0 if card.token else 1
                variant[0]=append_range(compiler,'live_abilities',existing[:insertion]+extra+existing[insertion:])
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
                printed[insert:insert]=[r for idx,tree in enumerate(ability_trees,1) for r in embed(rows(tree),'abilities',idx,2)]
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
    return {'recipe_family':'composed_permanent','auxiliary':card.token,'operations':[c.op.name for t in (*card.activations,*card.triggers) for c in t.program.commands],
            'tactical_projection':'explicit_unknown_trigger_prerequisites',
            'projected_subtypes':[s.name for s in card.subtypes if s.name not in NEURAL_SUBTYPE_COLUMNS]}


def permanent_cast_trees(card):
    """One cast/entry program for unbound permanents and fixed creature auras."""
    target=None
    if card.aura:
        target=node('target',[node('card_target',[node('and_query',[
            node('equals',[node('query_value',value='CREATURE')],field='type'),
            node('equals',[node('query_value',value='BATTLEFIELD')],field='zone')])])],
            minimum=1,maximum=1,repeatable=False)
    cast=node('move_zone',recipient='source',destination='STACK')
    enter=node('move_zone',recipient='source',origin='STACK',destination='BATTLEFIELD',entering=True)
    results=[enter]
    bindings=[node('binding',[enter])]
    if target:
        attach=node('attach',recipient='target')
        results.append(attach)
        bindings.append(node('binding',[attach,node('slot_reference',index=0)]))
    sub=[node('sequence',bindings)]
    if target:sub.append(node('slot',[target],index=0))
    ability=node('ability',[
        node('cost',[node('subability',[node('sequence',[node('binding',[cast])])])]),
        node('resolution',[node('subability',sub)]),node('allowed_zone',value='HAND')],
        spell=True,uses_stack=True,sorcery_speed=not card.flash,mana_ability=False,triggered=False)
    return ability,[ability,node('cost',[cast],index=0),*(node('resolution',[c],index=i) for i,c in enumerate(results))],results,target


def aura_node(aura):
    children=[node('unknown',value='ATTACHED_CREATURE')]
    for field,amount in (('power',aura.power),('toughness',aura.toughness)):
        if amount:children.append(node('modifier',field=field,amount=amount,operation='add'))
    children.extend(node('modifier',[node('query_value',value=k)],field='keywords',operation='add') for k in aura.grant_keywords)
    if aura.restrict_combat:children.append(node('unknown',value='CANNOT_ATTACK_OR_BLOCK'))
    if aura.skip_untap:children.append(node('unknown',value='SKIP_UNTAP'))
    return node('unknown',children,value='AURA_ATTACHMENT_MODIFIERS')


def token_type(command):
    token=command.token
    return TYPES.index(token.definition.kind.name) if isinstance(token,ir.TokenReference) and token.definition else TYPES.index('CREATURE')


def append_noncreature_permanent(compiler,card,form):
    """Project the actual native permanent cast recipe, not a creature witness
    or a named enchantment's unrelated triggered abilities.
    """
    cast,action,result,target=(None,[],[],None) if card.token else permanent_cast_trees(card)
    ability=None
    fields=[0]*52
    fields[:3]=[1,1,1]
    fields[13]=sum(form.colored)+form.generic
    fields[5]=int(card.token)
    fields[16]=int(not card.token)+len(card.activations)+len(card.mana_abilities)
    fields[17]=len(card.triggers)
    fields[18]=len(card.continuous)
    fields[19]=len(card.keywords)+int(card.flash)
    type_index=TYPES.index(card.kind.name)
    fields[25+type_index]=1
    fields[32:38]=[int(c in card.printed_colors) for c in (*COLORS,ManaType.COLORLESS)]
    effects=[0]*18
    if not card.token:effects[7]=2;effects[13]=effects[14]=1
    effects[8]=len(card.mana_abilities)
    effects[10]=len(card.mana_abilities)+len(card.activations)+len(card.continuous)+sum(len(t.program.commands) for t in card.triggers)+int(bool(card.aura))
    compiler.rows['template_names'].append(card.name)
    compiler.rows['card_templates'].append([fields,effects,[0]*5,[0]*5])
    cost=[0]*18;cost[0]=cost[7]=cost[14]=1
    res=[0]*18;res[7]=res[13]=1
    target_effect=[0]*18
    if target:res[10]=res[15]=target_effect[10]=1
    compiler.rows['spell_templates'].append([] if card.token else [True,[2 if target else 0,0,0],[cost,res,target_effect,[],[]]])
    activation_trees_list,activation_data=append_activations(compiler,card)
    from .mana_projection import composed_mana_ability,profile_rows
    mana_parts=[composed_mana_ability(compiler,card,m) for m in card.mana_abilities]
    ability_trees=[tree[0] for tree in activation_trees_list]+[tree for tree,_ in mana_parts]
    trigger_parts=[trigger_trees(t) for t in card.triggers]
    triggers=[a for a,_ in trigger_parts]
    static=[static_node(m) for m in card.continuous]
    if card.aura:static.append(aura_node(card.aura))
    abilities=([cast] if cast else [])+ability_trees
    all_trees=[*abilities,*triggers,*static]
    intrinsic=bundle(compiler.pool,all_trees)
    action_id=bundle(compiler.pool,action)
    stack_id=bundle(compiler.pool,result)
    targets=append_range(compiler,'argument_templates',[[1,0,0,0,bundle(compiler.pool,[target])]] if target else [])
    def signals(rows):return append_range(compiler,'mechanic_signals',rows)
    # Exact generic cast/zone events; attachment and general static
    # relationships use the explicit unknown tactical requirement.
    enter_signal=(2,1,4,3,type_index,-1)
    cast_signal=(2,1,-1,4,type_index,-1)
    spell_signal=(6,1,-1,-1,type_index,-1)
    unknown=next(i for i,r in enumerate(compiler.base['req_templates']) if r[0]==16 and r[5][0]==r[5][1])
    tactics=[[1,0,1,4,19,signals([cast_signal]),0,False],
             [1,1,1,3,-1,signals([enter_signal]),0,False],
             [8,2,1,-1,-1,signals([spell_signal]),0,False]]
    if card.token:tactics=[]
    if target:tactics.append([0,1,7,-1,unknown,signals([]),1,False])
    tactic_range=append_range(compiler,'tactical_effects',tactics)
    mask=sum(1<<NEURAL_SUBTYPE_COLUMNS.index(s.name) for s in card.subtypes if s.name in NEURAL_SUBTYPE_COLUMNS)
    for schema in SCHEMAS:
        compiler.rows[f'cards_v{schema}'].append([mask,[intrinsic]*5,0,[bundle(compiler.pool,c) for _,c in trigger_parts],0])
        compiler.rows[f'spell_v{schema}'].append([] if card.token else [True,action_id,targets,[1,1],stack_id,
            [0 if target else -1,-1],tactic_range if schema==4 else [0,0],schema==4])
        mana_recipes=deepcopy([recipe for _,recipe in mana_parts])
        if schema<4:
            for recipe in mana_recipes:recipe[6]=[0,0];recipe[7]=False
        compiler.rows[f'mana_v{schema}'].append(mana_recipes)
        a=deepcopy(activation_data) if activation_data else []
        if a and schema<4:a[6]=[0,0];a[7]=False
        compiler.rows[f'activation_v{schema}'].append(a)
        if schema>=3:
            empty=signals([])
            live=[[signals([cast_signal,enter_signal]),empty,4,1,20,unknown,[0,0],False,[0,-1,-1,-1,-1,-1]],
                  [signals([spell_signal]),empty,4,1,4,unknown,[0,0],False,[0,-1,-1,-1,-1,-1]]]
            if card.token:live=[]
            for idx,activation in enumerate(card.activations,int(not card.token)):live.append([empty,empty,8,1<<idx,0,unknown,[0,0],activation.tap,[0,-1,-1,-1,-1,-1]])
            if mana_parts:
                _,witness=profile_rows(compiler,schema,compiler.ids["Forest"],0)
                prototype=next(r for r in witness if r[4]==16 and r[7])
                for i,_ in enumerate(mana_parts,int(not card.token)+len(card.activations)):
                    row=deepcopy(prototype);row[3]=1<<i;live.append(row)
            for i,t in enumerate(card.triggers):
                live.append([empty,empty,8,1<<(len(abilities)+i),0,unknown,[0,0],False,[0,-1,-1,-1,-1,-1]])
            profile=[append_range(compiler,'live_abilities',live),[0]*12,len(triggers)+len(static)+len(card.activations),1<<type_index]
            profile[1][0]=len(mana_parts)
            compiler.rows[f'profiles_{schema}'].append([profile,deepcopy(profile)])
            printed=printed_facts(card,form)
            tree=node('card',(*printed.children,node('abilities',abilities),node('triggers',triggers),*static),**dict(printed.attributes))
            compiler.printed[schema-3].append(bundle(compiler.pool,[tree]))
    members=sorted(bundle(compiler.ability_pool,[tree]) for tree in all_trees)
    groups=[]
    for _ in range(7):
        a=len(compiler.members);compiler.members.extend(members);groups.append([a,a+len(members)])
    compiler.rows['ability_groups'].append(groups)
    return {'recipe_family':'composed_permanent','auxiliary':card.token,
        'operations':[c.op.name for t in (*card.activations,*card.triggers) for c in t.program.commands],
        'tactical_projection':'explicit_unknown_permanent_requirements',
        'projected_subtypes':[s.name for s in card.subtypes if s.name not in NEURAL_SUBTYPE_COLUMNS]}
