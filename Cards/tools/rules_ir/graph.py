"""Lossless semantic graph projection for a future graph-based neural encoder.

Contains no card identity, runtime opcode, ABI width, or textual rules. Lexical
references are explicit edges to declarations. Ordered structural relations
preserve sequence, branch, and operand roles. Alpha-renaming is invariant.
"""
from .bindings import analyze_bindings


def semantic_graph(program):
    plan = analyze_bindings(program)
    nodes, edges, indexes = [], [], {}

    def walk(n, path):
        index = len(nodes)
        row = {"op": n.op, "type": n.type.value}
        if n.op not in ("let", "query_bind", "live_bind", "choose_binary", "local") and n.value is not None:
            row["value"] = n.value
        nodes.append(row)
        indexes[path] = index
        for i, arg in enumerate(n.args):
            child = walk(arg, path + (i,))
            # Structural position is semantic, not node traversal ID.
            edges.append({"from": index, "to": child, "role": "operand", "index": i})
        return index

    root = walk(program.body, ())
    references = sorted((reader, b.declaration) for b in plan.bindings for reader in b.readers)
    for reader, declaration in references:
        edges.append({"from": indexes[reader], "to": indexes[declaration], "role": "binding"})
    return {"graph_version": 3, "target_binding": program.target, "event_binding":program.event, "second_target_binding":program.second_target, "root": root, "nodes": nodes, "edges": edges}
