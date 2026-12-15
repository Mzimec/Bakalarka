"""Diagnostic record shared by strict bounded neural match and collection."""
import ctypes as c


FIELDS = (
    "kind", "status", "turn", "phase", "decision", "viewer", "actor", "root_id",
    "root_turn", "root_phase", "root_decision", "menu_size", "neural_priors", "neural_values",
)
KINDS = ("none", "policy", "value")
STATUSES = (
    "ok", "projection_rejected", "forward_rejected", "nonfinite_output", "unsupported_request",
    "partial_discard", "layer_change", "draft_spell", "extended_stack", "temporary_effect", "skipped_untap",
)


class NativeNeuralFailure(c.Structure):
    _fields_ = [(name, c.c_int32) for name in FIELDS]


def failure_details(failure):
    row = {name: int(getattr(failure, name)) for name in FIELDS}
    if row["kind"] == 0:
        return None
    if not 0 < row["kind"] < len(KINDS) or not 0 < row["status"] < len(STATUSES):
        raise ValueError(f"Invalid native failure record: {row}")
    row["kind_name"] = KINDS[row["kind"]]
    row["status_name"] = STATUSES[row["status"]]
    return row
