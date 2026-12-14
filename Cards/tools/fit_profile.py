"""Opt-in fitting telemetry. Nested stages report inclusive and exclusive time."""

from collections import defaultdict
from contextlib import contextmanager
import ctypes
from functools import lru_cache
import json
import os
import sys
from threading import Event, Thread
from time import perf_counter_ns, process_time_ns


def unmeasured(_stage, function, /, *args, **kwargs):
    return function(*args, **kwargs)


@lru_cache(maxsize=1)
def windows_memory_reader():
    from ctypes import wintypes

    class Counters(ctypes.Structure):
        _fields_ = [("size", wintypes.DWORD), ("faults", wintypes.DWORD)] + [
            (name, ctypes.c_size_t) for name in
            ("peak_working_set", "working_set", "peak_paged", "paged", "peak_nonpaged", "nonpaged", "pagefile", "peak_pagefile")
        ]

    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.GetCurrentProcess.restype = wintypes.HANDLE
    process = kernel.GetCurrentProcess()
    read = ctypes.WinDLL("psapi", use_last_error=True).GetProcessMemoryInfo
    read.argtypes = (wintypes.HANDLE, ctypes.POINTER(Counters), wintypes.DWORD)
    read.restype = wintypes.BOOL

    def query():
        stats = Counters(ctypes.sizeof(Counters))
        if read(process, ctypes.byref(stats), stats.size):
            return stats.working_set, stats.peak_working_set
        return None, None

    return query


def peak_rss_bytes():
    if sys.platform == "win32":
        return windows_memory_reader()()[1]
    import resource

    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return peak if sys.platform == "darwin" else peak * 1024


def current_rss_bytes():
    if sys.platform == "win32":
        return windows_memory_reader()()[0]
    if sys.platform == "linux":
        with open("/proc/self/statm", encoding="ascii") as stream:
            return int(stream.read().split()[1]) * os.sysconf("SC_PAGE_SIZE")
    return None


def measured_memory(function, /, *args, **kwargs):
    """Measure a phase and sample its resident set on the process doing the work."""
    initial = current_rss_bytes()
    peak, samples = initial, int(initial is not None)
    stop = Event()

    def sample():
        nonlocal peak, samples
        while not stop.wait(.005):
            current = current_rss_bytes()
            if current is not None:
                peak = max(peak, current)
                samples += 1

    sampler = Thread(target=sample) if initial is not None else None
    if sampler:
        sampler.start()
    start_wall, start_cpu = perf_counter_ns(), process_time_ns()
    try:
        result = function(*args, **kwargs)
    finally:
        wall, cpu = perf_counter_ns() - start_wall, process_time_ns() - start_cpu
        final = current_rss_bytes()
        stop.set()
        if sampler:
            sampler.join()
    if final is not None:
        peak = max(peak if peak is not None else final, final)
        samples += 1
    return result, dict(wall_seconds=wall / 1e9, cpu_seconds=cpu / 1e9, start_rss_bytes=initial, end_rss_bytes=final,
                        sampled_peak_rss_bytes=peak, sampled_peak_delta_bytes=peak - initial if initial is not None else None,
                        rss_samples=samples, process_peak_rss_bytes=peak_rss_bytes())


class FitProfile:
    def __init__(self, path, **settings):
        logical_cpus = getattr(os, "process_cpu_count", os.cpu_count)()
        self.path = path
        self.logical_cpus = logical_cpus
        self.report = dict(settings={**settings, "logical_cpus": logical_cpus,
                                     "thread_environment": {key: os.environ.get(key) for key in
                                                            ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS",
                                                             "MKL_NUM_THREADS", "BLIS_NUM_THREADS")}},
                           intervals=[])
        self.stages = defaultdict(lambda: [0, 0, 0, 0, 0])
        self.stack = []
        self.begin = perf_counter_ns(), process_time_ns()
        self.device_memory = None

    def restore(self, completed_epoch):
        if not self.path.exists():
            return
        intervals = json.loads(self.path.read_text(encoding="utf-8"))["intervals"]
        marker = f"epoch-{completed_epoch:03}" if completed_epoch else "validation-000"
        for index, interval in enumerate(intervals):
            if interval["name"] == marker:
                self.report["intervals"] = intervals[:index + 1]
                break

    @contextmanager
    def scope(self, name):
        started = perf_counter_ns(), process_time_ns()
        frame = (*self.stack[-1][0], name) if self.stack else (name,)
        children = [0, 0]
        self.stack.append((frame, children))
        try:
            yield
        finally:
            wall, cpu = perf_counter_ns() - started[0], process_time_ns() - started[1]
            self.stack.pop()
            totals = self.stages["/".join(frame)]
            for i, count in enumerate((wall, cpu, wall - children[0], cpu - children[1], 1)):
                totals[i] += count
            if self.stack:
                parent = self.stack[-1][1]
                parent[0] += wall
                parent[1] += cpu

    def measure(self, name, function, /, *args, **kwargs):
        with self.scope(name):
            return function(*args, **kwargs)

    def instrument_model(self, model):
        # Instance wrappers leave the Python reference checkout untouched.
        def wrap(name, stage):
            method = getattr(model, name, None)
            if method is not None:
                setattr(model, name, lambda *args, **kw: self.measure(stage, method, *args, **kw))

        wrap("_forward", "forward")
        wrap("_argument_hidden", "argument_forward")
        wrap("_argument_backward", "argument_backward")
        wrap("_transition_gradients", "transition_backward")
        wrap("loss_gradients", "loss_and_backward")

    def publish(self, name, *, training_positions=0, validation_positions=0, updates=0, feature_rows=None,
                shard_cache=None):
        end = perf_counter_ns(), process_time_ns()
        wall, cpu = (current - start for current, start in zip(end, self.begin))
        seconds = wall / 1e9
        rows = {}
        for stage, (inclusive, process, exclusive, exclusive_process, calls) in sorted(self.stages.items()):
            rows[stage] = dict(calls=calls, wall_seconds=inclusive / 1e9, cpu_seconds=process / 1e9,
                               exclusive_wall_seconds=exclusive / 1e9, exclusive_cpu_seconds=exclusive_process / 1e9,
                               wall_fraction=inclusive / wall if wall else None)
        self.report["intervals"].append(dict(name=name, wall_seconds=seconds, cpu_seconds=cpu / 1e9,
            cpu_core_equivalents=cpu / wall if wall else None,
            available_cpu_fraction=cpu / (wall * self.logical_cpus) if wall and self.logical_cpus else None,
            process_peak_rss_bytes=peak_rss_bytes(), training_positions=training_positions,
            device_memory=self.device_memory() if self.device_memory else None,
            validation_positions=validation_positions, optimizer_updates=updates,
            training_positions_per_second=training_positions / seconds if seconds else None,
            feature_rows=feature_rows, shard_cache=shard_cache, stages=rows))
        temporary = self.path.with_name(self.path.name + ".tmp")
        temporary.write_text(json.dumps(self.report, indent=2) + "\n", encoding="utf-8")
        temporary.replace(self.path)
        self.stages.clear()
        self.begin = perf_counter_ns(), process_time_ns()
