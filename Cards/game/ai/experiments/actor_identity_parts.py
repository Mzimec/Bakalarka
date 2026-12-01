"""Named immutable components of the existing canonical observation identity.

No new hash format: names/parts are the exact children of DigestNode.mapping.
Sections are requested lazily, not materialized as another observation tree.
"""
from dataclasses import dataclass


SECTIONS = {
    'cards': ('hand', 'battlefield', 'graveyard', 'exile', 'stack'),
    'players': ('self', 'players'),
    'knowledge': ('knowledge', 'initial_search_evidence'),
    'effects': ('pending_abilities', 'continuous_effects', 'replacement_effects'),
    'clock': ('turn', 'phase', 'active', 'priority', 'passed_players', 'combat'),
    'context': ('decision_context',),
    'material': ('self', 'players', 'battlefield'),
}


@dataclass(frozen=True)
class IdentityParts:
    names: tuple
    parts: tuple
    digest: bytes

    def section(self, name):
        return tuple((key, self.parts[self.names.index(key)]) for key in SECTIONS[name] if key in self.names)

    def material_key(self):
        # All three are mandatory in the native observation schema.
        return tuple(self.parts[self.names.index(key)] for key in SECTIONS['material'])


def capture(node, previous=None):
    if not isinstance(node.shape, tuple) or node.shape[0] != 'object':
        raise TypeError('Identity components require a completed object digest')
    names = node.shape[1]
    if (previous is not None and previous.names == names and previous.parts == node.parts
            and previous.digest == node.digest):
        return previous
    return IdentityParts(names, node.parts, node.digest)
