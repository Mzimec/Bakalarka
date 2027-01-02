"""Experimental schema-10 semantic ability IR; no dependency on gameplay or model ABI."""
from .semantic import DecodeError, decode_module
from .bytecode import compile_program, emit_cpp
from .graph import semantic_graph
from .bindings import BindingError, analyze_bindings
from .result_layout import plan_result_layout, emit_result_layout_cpp
from .continuations import plan_continuations, emit_continuation_cpp
