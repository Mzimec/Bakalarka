"""Experimental, program-bound continuation metadata; not installed VM state."""
from dataclasses import asdict, dataclass
import hashlib
import json

from .bindings import analyze_bindings
from .bytecode import MAX_CODE, SuspensionOffset, compile_program, validate_suspension_offsets
from .result_layout import FrameSite, ResultLayout, emit_result_layout_cpp, plan_result_layout


@dataclass(frozen=True, slots=True)
class ContinuationSite:
    offset: SuspensionOffset
    frame: FrameSite


@dataclass(frozen=True, slots=True)
class ContinuationPlan:
    identity: tuple[int, int]
    main_size: int
    layout: ResultLayout
    sites: tuple[ContinuationSite, ...]


def plan_continuations(program, **layout_options):
    """Join verified bytecode offsets to their frame layouts.

    Deliberately uses the installed compiler's current admission checks. No
    new suspended object or collection programs are accepted by this API.
    """
    code = compile_program(program)
    main_size = validate_suspension_offsets(code, analyze_bindings(program))
    layout = plan_result_layout(program, **layout_options)
    if tuple(s.path for s in code.suspensions) != tuple(s.path for s in layout.sites):
        raise ValueError("frame sites do not match emitted suspensions")
    sites = tuple(ContinuationSite(offset, frame)
                  for offset, frame in zip(code.suspensions, layout.sites))

    # Version-tagged canonical content ID. Include all instruction and side
    # table data, and the frame schema; never rely solely on a source name/mask.
    data = json.dumps({
        "format": 1, "code": asdict(code), "layout": asdict(layout),
    }, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False)
    digest = hashlib.sha256(data.encode("ascii")).digest()
    identity = (int.from_bytes(digest[:8], "big"), int.from_bytes(digest[8:16], "big"))
    if identity == (0, 0):
        raise ValueError("reserved continuation identity")
    return ContinuationPlan(identity, main_size, layout, sites)


def emit_continuation_cpp(program, **layout_options):
    """Emit isolated descriptors, while keeping production emit_cpp unchanged."""
    plan = plan_continuations(program, **layout_options)
    name = program.id
    output = [emit_result_layout_cpp(plan.layout, name).rstrip()]
    ns = "cards::r1::results"
    base = "r1_result_" + name
    output.append(f"static_assert({ns}::max_program_instructions == {MAX_CODE});")
    output.append(f"inline constexpr std::array<{ns}::ResumeSite, {len(plan.sites)}> {base}_resume_sites{{{{")
    for i, site in enumerate(plan.sites):
        output.append(f"    {{{site.offset.choice_pc}, {site.offset.resume_pc}, {base}_sites[{i}]}},")
    output.append("}};")
    low, high = plan.identity
    output.extend([
        f"inline constexpr {ns}::ProgramSites {base}_program{{",
        f"    {{{low}ull, {high}ull}}, {base}.fingerprint(), {plan.main_size}, {base}_resume_sites",
        "};",
        f"static_assert({base}_program.valid_for({base}));",
    ])
    return "\n".join(output) + "\n"
