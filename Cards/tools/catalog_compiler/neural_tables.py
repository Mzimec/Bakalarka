"""Append-only projection of reviewed fixed creature rule families.

The baseline numeric recipes are reusable immutable mechanical descriptions.
This module regenerates printed facts, chooses only structurally equivalent
ability recipes, and never changes installed semantic rows or bundle IDs.
No Python gameplay objects are imported or executed.
"""
from __future__ import annotations

import ast
from copy import deepcopy
from math import log1p
import re
from collections import defaultdict

from build_catalogs import NEURAL_SUBTYPE_COLUMNS, array_body, names, feature_width_contract
from .ir import Event, Op, Command, PredicateField, Predicate, CountSelector, LibrarySearch, Program, ScalarExpr, SCALAR_RESULT_OPS
from dataclasses import fields, is_dataclass
from .keywords import projected_card, TRIGGERED_KEYWORDS
from .lower import mana_forms, COLORS, needs_choice_template
from .vocabulary import CardType, ZoneType, ManaType
from .semantic_rows import WIDTH, DEPTH, POSITION, KINDS, KEYWORDS, printed_facts, rows

# Existing generic native recipes validated on the installed baseline.
# A witness is a source of numeric feature recipes, not a rule definition or
# choice of card identity. Selection is based only on reviewed IR structure.
PASSIVE = "Sworn Guardian"
ARTIFACT = "Ornithopter"
DRAW_ONE = "Elvish Visionary"
GAIN_FOUR = "Spiritual Guardian"
LIFELINK = "Cat"   # supplies only the generic conditional lifelink signal
SCHEMAS = (2, 3, 4)
WIDTHS = (("122", "336"), (("42", "122", "8", "11"),
                           ("72", "139", "20", "11"), ("72", "139", "305", "296")))


def aggregate(value):
    """Restricted parser of generator-emitted numeric/bool C++ aggregates."""
    return ast.literal_eval(re.sub(r'(?<=\d)U(?:LL)?\b', '', value)
                            .replace('{', '[').replace('}', ']')
                            .replace('true', 'True').replace('false', 'False'))


def cpp(value):
    if isinstance(value, (tuple, list)):
        return '{' + ', '.join(map(cpp, value)) + '}'
    if type(value) is bool:
        return 'true' if value else 'false'
    return str(value)


def table(source, name):
    return [aggregate(line.split('//')[0].strip().rstrip(','))
            for line in array_body(source, name).splitlines() if line.strip()]


def flat(source, name):
    return aggregate('{' + array_body(source, name) + '}')


def append(source, name, lines):
    body = array_body(source, name)
    # Use the exact located array; identical bodies of different arrays are
    # common. Replace only the named declaration.
    pattern = rf'(?m)^constexpr[^\n]*\b{re.escape(name)}\s*(?:\[[^\]\n]*\])+\s*=\s*\{{\s*\n'
    match = re.search(pattern, source)
    if not match or source[match.end():match.end()+len(body)] != body:
        raise ValueError(f'cannot locate {name}')
    end = match.end() + len(body)
    return source[:end] + ''.join(line + '\n' for line in lines) + source[end:]


PRINTED = re.compile(r'(?m)^constexpr int printed_semantics\[\]\[static_cast<int>\(CardKind::count\)\] = (\{[^\n]+\});$')


class SparsePool:
    """Preserve old backing arrays and append/deduplicate semantic bundles."""
    def __init__(self, source, prefix='semantic_'):
        self.prefix = prefix
        self.entries = table(source, prefix+'entries')
        self.ranges = table(source, prefix+'rows')
        self.bundles = table(source, prefix+'bundles')
        self.members = flat(source, prefix+'members')
        self.start = tuple(map(len, (self.entries, self.ranges, self.bundles, self.members)))
        self.dense = []
        self.row_ids = {}
        for index, (a, b) in enumerate(self.ranges):
            if not 0 <= a <= b <= len(self.entries):
                raise ValueError("invalid semantic row range")
            row = [0.] * WIDTH
            for col, value in self.entries[a:b]:
                if not 0 <= col < WIDTH or row[col] != 0:
                    raise ValueError("invalid semantic feature index")
                row[col] = float(value)
            self.dense.append(tuple(row))
            self.row_ids.setdefault(tuple(row), index)
        self.bundle_ids = {}
        for index, (a, b) in enumerate(self.bundles):
            if not 0 <= a <= b <= len(self.members) or any(
                    not 0 <= item < len(self.dense) for item in self.members[a:b]):
                raise ValueError("invalid semantic bundle range")
            self.bundle_ids.setdefault(tuple(self.members[a:b]), index)

    def decode(self, index):
        start, end = self.bundles[index]
        return tuple(self.dense[i] for i in self.members[start:end])

    def add(self, data):
        ids = []
        for row in data:
            row = tuple(row)
            if len(row) != WIDTH:
                raise ValueError("semantic width mismatch")
            if row not in self.row_ids:
                self.row_ids[row] = len(self.ranges)
                start = len(self.entries)
                self.entries.extend((i, value) for i, value in enumerate(row) if value)
                self.ranges.append((start, len(self.entries)))
                self.dense.append(row)
            ids.append(self.row_ids[row])
        key = tuple(ids)
        if key not in self.bundle_ids:
            self.bundle_ids[key] = len(self.bundles)
            start = len(self.members)
            self.members.extend(ids)
            self.bundles.append((start, len(self.members)))
        return self.bundle_ids[key]

    def export(self, source):
        for name, values, n in zip(
                (self.prefix+'entries',self.prefix+'rows',self.prefix+'bundles',self.prefix+'members'),
                (self.entries,self.ranges,self.bundles,self.members), self.start):
            if name == self.prefix+'members':
                new = values[n:]
                lines = ['    ' + ', '.join(map(str,new[i:i+24])) + ',' for i in range(0,len(new),24)]
            else:
                lines = ['    ' + cpp(row) + ',' for row in values[n:]]
            source = append(source, name, lines)
        return source


def kind(row):
    return KINDS[row[:len(KINDS)].index(log1p(1))]


def tail_for(pool, bundle, head):
    """Use only the intrinsic ability/trigger subtrees of a verified recipe.

    Reposition their top-level siblings after the newly encoded printed facts.
    All other nodes preserve parent/depth/phase/local sibling position.
    """
    original = pool.decode(bundle)
    start = next((i for i, r in enumerate(original)
                  if r[DEPTH] == log1p(1) and kind(r) == 'abilities'), None)
    if start is None:
        raise ValueError("witness lacks intrinsic ability tree")
    tail = []
    position = len([r for r in head if r[DEPTH] == log1p(1)])
    top = []
    for row in original[start:]:
        if row[DEPTH] == log1p(1):
            top.append(kind(row))
            row = list(row)
            row[POSITION] = log1p(position)
            position += 1
            row = tuple(row)
        tail.append(row)
    if top != ['abilities','triggers']:
        raise ValueError("unexpected additional printed mechanics in witness")
    return (*head, *tail)


def classify(card):
    def has_unprojected_result(value):
        if isinstance(value, Program) and (value.target_alternatives or value.target_any_colors
            or (value.second_target is not None and (len(value.commands)!=1 or value.commands[0].op is not Op.CREATURE_DEALS_DAMAGE
                or value.second_target_optional or value.distinct_targets or value.target_relation.name!="OWN" or value.second_target_relation.name!="OPPOSING"))):
            return True
        if isinstance(value, ScalarExpr) and value.kind=="payment_x":
            return True
        if isinstance(value, Command) and value.op in SCALAR_RESULT_OPS and value.result_slot != -1:
            return True
        if isinstance(value, Predicate) and value.field is PredicateField.SCALAR_RESULT:
            return True
        if isinstance(value, CountSelector) and value.any_subtypes:
            return True
        if isinstance(value, LibrarySearch) and value.post_untap_minimum_lands:
            return True
        if is_dataclass(value):
            return any(has_unprojected_result(getattr(value, f.name)) for f in fields(value))
        if isinstance(value, (tuple, list)):
            return any(has_unprojected_result(v) for v in value)
        return False

    if card.aura and card.activations:
        raise ValueError("native rule supported; legacy neural projection for mixed aura abilities not implemented")
    if any(m.program.target_filter or m.program.target_kinds or m.program.target_excluded_kinds
            or m.program.target_alternatives or m.program.target_any_colors
            or m.program.target_relation.name != "ANY" or getattr(m.program.target, "name", "") == "PLAYER"
            or m.program.blocking_or_blocked or m.program.target_attacking_or_blocking
            or m.program.target_minimum_mana_value is not None or m.program.target_maximum_mana_value is not None
            or m.program.target_any_subtypes or m.program.target_excluded_subtypes or m.program.target_exclude_source
            for m in card.modes):
        raise ValueError("native rule supported; legacy neural projection for filtered modal bindings not implemented")
    if has_unprojected_result(card):
        raise ValueError("native rule supported; legacy neural projection for bound results not implemented")
    if card.token and card.kind is CardType.ARTIFACT:
        if (card.printed_colors or card.artifact or card.mana!="{0}" or card.power or card.toughness
                or card.triggers or card.continuous or card.keywords or card.flash
                or card.enters_tapped or card.aura or card.cast_discounts or card.entry_rules
                or card.payment_options or card.gain_replacement_bonus or card.requires_attacker
                or card.own_flying_discount or card.discard_cost or card.basic_land or card.legendary
                or card.cast_zones!=(ZoneType.HAND,) or card.program or card.modes or card.choice or card.kicker
                or any(a.payment_options or a.active_zones!=(ZoneType.BATTLEFIELD,) for a in card.activations)):
            raise ValueError("fixed artifact token requires colorless printed facts and ordinary battlefield abilities")
        if card.mana_abilities:
            from .mana_projection import classify_mana
            return classify_mana(card)
        from .program_projection import classify_triggers
        return classify_triggers(card)
    if card.token:
        if (card.kind is not CardType.CREATURE or card.artifact or card.mana!="{0}"
                or not 1<=len(card.printed_colors)<=5 or card.triggers or card.activations or card.continuous
                or card.mana_abilities or card.flash or card.enters_tapped or card.aura or card.cast_discounts or card.entry_rules
                or card.payment_options or card.gain_replacement_bonus or card.requires_attacker
                or card.own_flying_discount or card.discard_cost or card.basic_land or card.cast_zones!=(ZoneType.HAND,)
                or card.program or card.modes or card.choice or card.kicker
                or any(k not in KEYWORDS and k not in TRIGGERED_KEYWORDS or k=="can't attack" for k in card.keywords)
                or max(card.power,card.toughness)>127):
            raise ValueError("fixed creature token requires one printed color, supported keywords and no explicit abilities")
        form,=mana_forms(card.mana,card.color)
        return ("composed_permanent" if any(k in TRIGGERED_KEYWORDS for k in card.keywords)
                else "token_creature"),form
    card = projected_card(card)
    from .lower import NATIVE_EXTENSION_OPS
    programs=[p for p in (card.program,*(a.program for a in card.activations),
                           *(t.program for t in card.triggers),*(m.program for m in card.modes)) if p]
    if (card.token or card.basic_land or card.payment_options or card.gain_replacement_bonus
        or card.requires_attacker or card.own_flying_discount or card.discard_cost
        or any(m.characteristic_defining or m.per_basic_land for m in card.continuous)
        or any(a.payment_options or (a.active_zones!=(ZoneType.BATTLEFIELD,) and not a.exile_self) for a in card.activations)
        or any(t.own_creature_minimum_power or t.requires_opponent_life_loss or (t.binding.name!="NONE" and not (t.binding.name=="PLAYER"
                   and all(c.op is Op.CREATE_ATTACKING_TOKENS for c in t.program.commands)))
               or any(c.op is Op.DESTROY_GROUP for c in t.program.commands) for t in card.triggers)
        or any(p.blocking_or_blocked or (p.second_target and tuple(c.op for c in p.commands)!=(Op.CREATURE_DEALS_DAMAGE,)) or any((c.op in NATIVE_EXTENSION_OPS and c.op not in (Op.RETURN_CREATURE_TO_BATTLEFIELD,Op.MILL,Op.LOSE_LIFE,Op.TAP,Op.UNTAP,Op.TAP_GROUP,Op.UNTAP_GROUP,Op.COUNTER_GROUP,Op.DAMAGE_GROUP,Op.SURVEIL,Op.DISCARD,Op.SHUFFLE_LIBRARY,Op.TAP_ATTACHED,Op.RETURN_BATTLEFIELD_SOURCE,Op.SACRIFICE_SOURCE,Op.CREATURE_DEALS_DAMAGE,Op.STORE_SCALAR,Op.SEARCH_LIBRARY,Op.COUNTER_OR_TOKEN,Op.CREATE_ATTACKING_TOKENS))
                  or (c.group and (c.group.same_definition or c.group.declared_attackers_only
                                  or c.group.skip_next_untap or c.group.bound_player or c.group.unless_controls))
                  for c in p.commands) for p in programs)):
        raise ValueError("native rule supported; neural projection for additional primitive not yet implemented")
    from .program_projection import classify_program
    program = classify_program(card)
    if program:
        return program
    from .mana_projection import classify_mana
    family = classify_mana(card)
    if family:
        return family
    # Keep exact old witnesses for the two original intrinsic profiles.
    if (card.activations or card.continuous or card.triggers or card.flash or card.kind in (CardType.ENCHANTMENT,CardType.ARTIFACT)) and not (card.kind is CardType.CREATURE and not card.flash and not card.activations and not card.continuous and len(card.triggers)==1 and card.triggers[0].event is Event.SELF_ENTERS
            and not card.triggers[0].optional and not card.triggers[0].once_per_turn and card.triggers[0].filter is None and card.triggers[0].condition is None and card.triggers[0].program.target is None and card.triggers[0].program.commands in
            ((Command(Op.DRAW,amount=1),),(Command(Op.GAIN_LIFE,amount=4),))):
        from .program_projection import classify_triggers
        family=classify_triggers(card)
        if family:
            return family
    if (card.kind is not CardType.CREATURE or card.program or card.modes or card.choice
            or card.kicker or card.activations or card.mana_abilities or card.continuous
            or card.cast_zones != (ZoneType.HAND,)
            or needs_choice_template(card)):
        raise ValueError("no complete C36 recipe for this mechanic family")
    if any(k not in KEYWORDS or k == "can't attack" for k in card.keywords):
        raise ValueError("keyword outside C36 reviewed fixed vocabulary")
    if card.triggers:
        if card.artifact or len(card.triggers) != 1:
            raise ValueError("no C36 recipe for this trigger combination")
        t = card.triggers[0]
        if (t.event is not Event.SELF_ENTERS or t.program.target is not None
                or t.program.target_filter or t.program.target_range or t.program.target_maximum_is_x):
            raise ValueError("no C36 recipe for this trigger binding")
        if t.program.commands == (Command(Op.DRAW, amount=1),):
            witness = DRAW_ONE
        elif t.program.commands == (Command(Op.GAIN_LIFE, amount=4),):
            witness = GAIN_FOUR
        else:
            raise ValueError("no C36 recipe for this trigger operation/amount")
    else:
        witness = ARTIFACT if card.artifact else PASSIVE
    preferred = ManaType.WHITE if card.color is ManaType.COLORLESS else card.color
    form = mana_forms(card.mana, preferred)[0]
    if max(card.power, card.toughness, sum(form.colored)+form.generic) > 127:
        raise ValueError("printed fields exceed pooled int8 contract")
    return witness, form


class NeuralCompiler:
    def __init__(self, catalogs):
        self.catalogs = catalogs
        self.encoder = catalogs['encoder_catalog.inc']
        self.entity = catalogs['entity_catalog.inc']
        self.ability = catalogs['ability_bundles.inc']
        if WIDTH != 336 or feature_width_contract(self.entity) != WIDTHS:
            raise ValueError("unsupported installed feature contract")
        self.ids = {label: i for i,label in enumerate(names(self.encoder),1)}
        self.rows = defaultdict(list)
        self.pool = SparsePool(self.entity)
        existing = re.search(r'(?m)^#define CARDS_PROWESS_STACK_BUNDLE (\d+)$', self.entity)
        self.prowess_stack = int(existing[1]) if existing else None
        self.ability_pool = SparsePool(self.ability,'ability_semantic_')
        self.members = flat(self.ability,'ability_group_members')
        self.member_start = len(self.members)
        match = PRINTED.search(self.entity)
        if not match:
            raise ValueError("missing printed semantic table")
        self.printed = aggregate(match.group(1))
        if len(self.printed) != 2 or any(len(row) != len(self.ids)+1 for row in self.printed):
            raise ValueError("printed semantic table misaligned")
        self.base = {}
        for source, keys in (
                (self.encoder, ('card_templates','spell_templates','activation_templates')),
                (self.entity, tuple(f'{f}_v{v}' for v in SCHEMAS for f in ('cards','spell','activation','mana'))
                 + ('profiles_3','profiles_4','live_abilities','mechanic_signals','event_guards','argument_templates','tactical_effects','req_templates')),
                (self.ability, ('ability_groups',))):
            for key in keys:
                self.base[key] = table(source,key)
        self.verify_witnesses()

    def verify_witnesses(self):
        for name, trigger_count, artifact in ((PASSIVE,0,False),(ARTIFACT,0,True),
                                              (DRAW_ONE,1,False),(GAIN_FOUR,1,False)):
            i = self.ids[name]
            fields, _, continuous, replacements = self.base['card_templates'][i]
            if (fields[16:19] != [1,trigger_count,0] or fields[25:32] != [int(artifact),1,0,0,0,0,0]
                    or fields[43] or fields[5] or any(continuous) or any(replacements)):
                raise ValueError(f"baseline witness contract changed: {name}")
            for schema in SCHEMAS:
                if not self.base[f'spell_v{schema}'][i][0] or self.base[f'activation_v{schema}'][i] or self.base[f'mana_v{schema}'][i]:
                    raise ValueError(f"baseline action witness changed: {name}")
                triggers = self.base[f'cards_v{schema}'][i][3]
                if len(triggers) != trigger_count:
                    raise ValueError(f"baseline trigger witness changed: {name}")
                if triggers:
                    operation, amount = ('draw', 1) if name == DRAW_ONE else ('gain_life', 4)
                    command, = self.pool.decode(triggers[0])
                    if kind(command) != operation or command[DEPTH+3:DEPTH+5] != (log1p(amount),log1p(1)):
                        raise ValueError(f"baseline trigger operation witness changed: {name}")
        # The lifelink recipe is a conditional producer (never a life amount).
        for schema in (3,4):
            self.lifelink_ability(schema)

    def lifelink_ability(self, schema):
        i = self.ids[LIFELINK]
        (a,b), *_ = self.base[f'profiles_{schema}'][i][0]
        candidates = []
        for row in self.base['live_abilities'][a:b]:
            first,last = row[0]
            if self.base['mechanic_signals'][first:last] == [[0,6,-1,-1,-1,-1]] and row[1][0] == row[1][1]:
                candidates.append(row)
        if len(candidates) != 1 or candidates[0][2] != 8 or candidates[0][3] != 1:
            raise ValueError("lifelink witness contract changed")
        return candidates[0]

    def profile(self, schema, i, card):
        key = f'profiles_{schema}'
        variants = deepcopy(self.base[key][i])
        if card.token or 'lifelink' not in card.keywords:
            return variants
        bit = 1 << (1 + len(card.triggers))
        extra = self.lifelink_ability(schema)
        for profile in variants:
            a,b = profile[0]
            abilities = deepcopy(self.base['live_abilities'][a:b])
            # The extended-profile witness has a fallback for granted
            # lifelink. A printed lifelink producer replaces that fallback,
            # just as in the installed intrinsically-lifelink profiles.
            abilities = [row for row in abilities if not
                         (row[3] == 0 and row[4] == 32
                          and self.base['mechanic_signals'][row[0][0]:row[0][1]] == [[0,6,-1,-1,-1,-1]])]
            insertion = next((n for n, row in enumerate(abilities) if row[3] >= bit), None)
            if insertion is None:
                raise ValueError("missing native enter/cast ability in witness")
            for row in abilities:
                if row[3] >= bit:
                    row[3] <<= 1
            ability = deepcopy(extra)
            ability[3] = bit
            abilities.insert(insertion, ability)
            start = len(self.base['live_abilities']) + len(self.rows['live_abilities'])
            self.rows['live_abilities'].extend(abilities)
            profile[0] = [start,start+len(abilities)]
        return variants

    def add(self, card):
        result = self._add(card)
        self.rows['card_templates'][-1][0][6] = int(card.legendary)
        if card.cast_discounts or card.entry_rules:
            # Frozen schema: project unrepresented intrinsic rules explicitly,
            # while the native action supplies the actual live payment.
            from .semantic_rows import intrinsic_rule_nodes
            data=[r for tree in intrinsic_rule_nodes(card) for r in rows(tree)]
            count=len(card.cast_discounts)+len(card.entry_rules)
            row=self.rows['card_templates'][-1]
            row[1][10]+=count
            if row[1][10]>127:raise ValueError("pooled intrinsic rule count overflow")
            for schema in SCHEMAS:
                entity=self.rows[f'cards_v{schema}'][-1]
                entity[1]=[self.pool.add([*self.pool.decode(b),*data]) for b in entity[1]]
                if entity[2]:entity[2]=self.pool.add([*self.pool.decode(entity[2]),*data])
                spell=deepcopy(self.rows[f'spell_v{schema}'][-1])
                if spell and spell[0]:
                    for col in (1,4):
                        if spell[col]:spell[col]=self.pool.add([*self.pool.decode(spell[col]),*data])
                    self.rows[f'spell_v{schema}'][-1]=spell
            spell=deepcopy(self.rows['spell_templates'][-1])
            if spell and card.cast_discounts:
                spell[2][0][10]+=len(card.cast_discounts)
                if spell[2][0][10]>127:raise ValueError("pooled cost rule count overflow")
                self.rows['spell_templates'][-1]=spell
            result['intrinsic_rule_projection']='explicit_unknown_conditions_and_costs'
        return result

    def _add(self, card):
        witness, form = classify(card)
        card = projected_card(card)
        if 'prowess' in card.keywords:
            from .program_projection import trigger_trees, bundle
            _, commands = trigger_trees(TRIGGERED_KEYWORDS['prowess']('intrinsic'))
            self.prowess_stack = bundle(self.pool, commands)
        if witness == 'composed_permanent':
            from .program_projection import append_triggers
            return append_triggers(self,card,form)
        if witness == 'composed_spell':
            from .program_projection import append_spell
            return append_spell(self,card,form)
        if witness in ('explicit_land','mana_creature'):
            from .mana_projection import append_mana_card
            return append_mana_card(self,card,witness,form)
        if witness=='token_creature':
            return self.add_token(card,form)
        i = self.ids[witness]
        fields, effects, continuous, replacements = deepcopy(self.base['card_templates'][i])
        fields[9:14] = [card.power,1,card.toughness,1,sum(form.colored)+form.generic]
        fields[32:38] = [int(c.name in {p.name for p in card.printed_colors}) for c in (*COLORS,ManaType.COLORLESS)]
        fields[38:52] = [int(k in card.keywords) for k in KEYWORDS]
        self.rows['template_names'].append(card.name)
        self.rows['card_templates'].append([fields,effects,continuous,replacements])
        for key in ('spell_templates','activation_templates','ability_groups'):
            self.rows[key].append(self.base[key][i])
        mask = sum(1 << NEURAL_SUBTYPE_COLUMNS.index(s.name) for s in card.subtypes if s.name in NEURAL_SUBTYPE_COLUMNS)
        head = rows(printed_facts(card,form))
        for schema in SCHEMAS:
            key = f'cards_v{schema}'
            entity = deepcopy(self.base[key][i])
            entity[0] = mask
            self.rows[key].append(entity)
            for f in ('spell','activation','mana'):
                key = f'{f}_v{schema}'
                self.rows[key].append(self.base[key][i])
            if schema >= 3:
                self.rows[f'profiles_{schema}'].append(self.profile(schema,i,card))
                original = self.printed[schema-3][i]
                self.printed[schema-3].append(self.pool.add(tail_for(self.pool,original,head)))
        return {"recipe_family": {"Sworn Guardian":"passive_creature","Ornithopter":"passive_artifact_creature",
                                  "Elvish Visionary":"enter_draw_one","Spiritual Guardian":"enter_gain_four"}[witness],
                "lifelink": 'lifelink' in card.keywords,
                "projected_subtypes": [s.name for s in card.subtypes if s.name not in NEURAL_SUBTYPE_COLUMNS]}

    def add_token(self,card,form):
        i=self.ids["Cat" if "lifelink" in card.keywords else "Goblin"]
        fields,effects,continuous,replacements=deepcopy(self.base['card_templates'][i])
        fields[9:14]=[card.power,1,card.toughness,1,0]
        fields[32:38]=[int(c in card.printed_colors) for c in (*COLORS,ManaType.COLORLESS)]
        fields[38:52]=[int(k in card.keywords) for k in KEYWORDS]
        if fields[5]!=1 or any(fields[16:19]) or self.base['spell_templates'][i]:
            raise ValueError("token witness has a cast or non-token contract")
        self.rows['template_names'].append(card.name)
        self.rows['card_templates'].append([fields,effects,continuous,replacements])
        for key in ('spell_templates','activation_templates','ability_groups'):
            self.rows[key].append(self.base[key][i])
        mask=sum(1<<NEURAL_SUBTYPE_COLUMNS.index(s.name) for s in card.subtypes if s.name in NEURAL_SUBTYPE_COLUMNS)
        head=rows(printed_facts(card,form))
        for schema in SCHEMAS:
            entry=deepcopy(self.base[f'cards_v{schema}'][i]);entry[0]=mask
            self.rows[f'cards_v{schema}'].append(entry)
            for family in ('spell','activation','mana'):
                self.rows[f'{family}_v{schema}'].append(self.base[f'{family}_v{schema}'][i])
            if schema>=3:
                self.rows[f'profiles_{schema}'].append(self.base[f'profiles_{schema}'][i])
                self.printed[schema-3].append(self.pool.add(tail_for(self.pool,self.printed[schema-3][i],head)))
        return {'recipe_family':'token_creature','auxiliary':True,
                'projected_subtypes':[s.name for s in card.subtypes if s.name not in NEURAL_SUBTYPE_COLUMNS]}

    def export(self):
        labels = self.rows['template_names']
        import json
        self.encoder = append(self.encoder,'template_names',['    '+json.dumps(label)+',' for label in labels])
        for key in ('card_templates','spell_templates','activation_templates'):
            self.encoder = append(self.encoder,key,[f'    {cpp(row)}, // {label}' for row,label in zip(self.rows[key],labels)])
        for schema in SCHEMAS:
            for family in ('cards','spell','activation','mana'):
                key = f'{family}_v{schema}'
                rendered = []
                for row,label in zip(self.rows[key],labels):
                    value = cpp(row)
                    if family == 'cards':
                        value = value.replace('{' + str(row[0]) + ',', '{' + str(row[0]) + 'ULL,', 1)
                    rendered.append(f'    {value}, // {label}')
                self.entity = append(self.entity,key,rendered)
        for key in ('profiles_3','profiles_4','live_abilities','mechanic_signals','argument_templates','tactical_effects'):
            self.entity = append(self.entity,key,['    '+cpp(row)+',' for row in self.rows[key]])
        self.entity = PRINTED.sub(lambda match: match.group(0)[:match.start(1)-match.start()] + cpp(self.printed)+';',self.entity)
        # Index 0 remains the historical dense table. Higher indices are
        # sorted by (native definition, activation index); old rows never move.
        def extra_table(source,key,ctype,marker):
            values=self.rows[key]
            if not values:return source
            lines=['    '+cpp(row)+',' for row in values]
            if re.search(r'(?m)^constexpr '+ctype+r' '+key+r'\[\]',source):
                return append(source,key,lines)
            return source+('\n#define '+marker+' 1\n' if '#define '+marker+' 1' not in source else '\n')+'constexpr '+ctype+' '+key+'[] = {\n'+'\n'.join(lines)+'\n};\n'
        self.encoder=extra_table(self.encoder,'extra_activation_pooled','ExtraPooledActivation','CARDS_EXTRA_POOLED_ACTIVATIONS')
        for schema in SCHEMAS:
            self.entity=extra_table(self.entity,f'extra_activation_v{schema}','ExtraEntityActivation','CARDS_EXTRA_ENTITY_ACTIVATIONS')
        self.entity = self.pool.export(self.entity)
        if self.prowess_stack is not None:
            marker = f'#define CARDS_PROWESS_STACK_BUNDLE {self.prowess_stack}'
            existing = re.search(r'(?m)^#define CARDS_PROWESS_STACK_BUNDLE (\d+)$', self.entity)
            if existing and existing[0] != marker:
                raise ValueError("installed keyword stack recipe changed")
            if not existing: self.entity += '\n' + marker + '\n'
        self.ability = append(self.ability,'ability_groups',[f'    {cpp(row)}, // {label}' for row,label in zip(self.rows['ability_groups'],labels)])
        members = self.members[self.member_start:]
        self.ability = append(self.ability,'ability_group_members',
            ['    '+', '.join(map(str,members[i:i+24]))+',' for i in range(0,len(members),24)])
        self.ability = self.ability_pool.export(self.ability)
        return {'encoder_catalog.inc': self.encoder,'entity_catalog.inc': self.entity,'ability_bundles.inc': self.ability}
