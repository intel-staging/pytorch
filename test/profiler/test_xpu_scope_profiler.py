# Owner(s): ["oncall: profiler"]

import json
import os
import subprocess
import sys
import tempfile
import unittest
from collections import defaultdict
from pathlib import Path

import torch
from torch.autograd import DeviceType
from torch.profiler import PerformanceMetricsConfig, ProfilerActivityConfig
from torch.testing._internal.common_utils import (
    lazy_skip_if,
    preserves_unittest_skip_marks,
    run_tests,
    TEST_XPU,
    TestCase,
)
from torch.testing._internal.common_xpu import _pti_version, _pti_version_at_least


Verbose = False


# Profiles a matmul with time-based sampling, writes the trace to argv[1] and
# prints the device and the device types of the samples.
_PM_SAMPLING_SCRIPT = """
import json
import sys
import time

import torch
from torch.profiler import PerformanceMetricsConfig, ProfilerActivityConfig

a = torch.rand([100, 200]).to("xpu")
b = torch.rand([200, 300]).to("xpu")
with torch.profiler.profile(
    activities=[
        torch.profiler.ProfilerActivity.CPU,
        {
            torch.profiler.ProfilerActivity.XPU: ProfilerActivityConfig(
                profiler_configs=[
                    PerformanceMetricsConfig(
                        metric_names=["GpuTime", "XVE_ACTIVE"],
                        sampling_interval_ms=0.1,
                    )
                ]
            )
        },
    ],
) as p:
    torch.matmul(a, b)
    torch.xpu.synchronize()
    # The first sample arrives a few milliseconds after collection starts; a
    # matmul alone ends sooner than that.
    time.sleep(0.05)
p.export_chrome_trace(sys.argv[1])
device_types = {str(e.device_type) for e in p.events() if e.name == "XPUPTI PM Sampling"}
print(json.dumps({"device": torch.xpu.current_device(), "device_types": sorted(device_types)}))
"""


@preserves_unittest_skip_marks()
class XpuScopeProfilerTest(TestCase):
    def __init__(self, arg):
        super().__init__(arg)

        self.metrics_names = [
            "GpuTime",
            "GpuCoreClocks",
            "AvgGpuCoreFrequencyMHz",
            "XVE_INST_EXECUTED_ALU0_ALL_UTILIZATION",
            "XVE_ACTIVE",
            "XVE_STALL",
        ]

    def count_metrics(self, event, counter):
        self.assertTrue("args" in event)
        self.assertTrue(isinstance(event["args"], dict))

        for arg in event["args"]:
            counter[arg] += 1

    def check_metrics(self, counter):
        rev_counter = defaultdict(int)

        for metric_name_in_json in counter:
            # Kineto emits the metric either bare (counter "C" events) or with a
            # unit suffix. The scope profiler's per-kernel metadata uses
            # "<name>::<unit>" (e.g. "GpuTime::ns"); some loggers use "<name> [..]".
            metric_name_in_json_valid = sum(
                metric_name_in_json == metric_name
                or metric_name_in_json.startswith(
                    (metric_name + "::", metric_name + " [")
                )
                for metric_name in self.metrics_names
            )
            self.assertTrue(metric_name_in_json_valid <= 1)
            if metric_name_in_json_valid == 1:
                rev_counter[counter[metric_name_in_json]] += 1

        if Verbose:
            print(f"{rev_counter=}")

        # keys are amounts of certain metrics
        # only one dict element means all metrics have the same amount
        self.assertEqual(len(rev_counter), 1)
        first_value = next(iter(rev_counter.values()))
        self.assertEqual(first_value, len(self.metrics_names))

    def gen_and_check_json(self, p, json_file):
        p.export_chrome_trace(json_file)

        with open(json_file) as f:
            data = json.load(f)
            self.assertTrue("traceEvents" in data)

            trace_events = data["traceEvents"]
            self.assertTrue(isinstance(trace_events, list))
            self.assertTrue(len(trace_events) > 0)

            count_names = defaultdict(int)
            count_cats = defaultdict(int)
            count_x_metrics = defaultdict(int)
            count_c_metrics = defaultdict(int)
            for event in trace_events:
                self.assertTrue("ph" in event)
                self.assertTrue("name" in event)

                if event["ph"] == "X":
                    self.assertTrue("cat" in event)
                    count_names[event["name"]] += 1
                    count_cats[event["cat"]] += 1

                    if event["name"].startswith("metrics: "):
                        self.count_metrics(event, count_x_metrics)

                elif event["ph"] == "C":
                    self.count_metrics(event, count_c_metrics)

            if Verbose:
                print(f"{count_names=}")
                print(f"{count_cats=}")
                print(f"{count_x_metrics=}")
                print(f"{count_c_metrics=}")

            metric_name_in_json_valid = sum(
                name.startswith("metrics: ") for name in count_names
            )
            self.assertTrue(metric_name_in_json_valid > 0)

            self.assertTrue("xpu_runtime" in count_cats)
            self.assertTrue("kernel" in count_cats)

            self.check_metrics(count_x_metrics)
            self.check_metrics(count_c_metrics)

    def required_paranoid_setting(self, paranoid_path):
        try:
            paranoid_content = Path(paranoid_path).read_text().strip()
            if Verbose:
                print(f"{paranoid_path} contains: {paranoid_content}")
            return paranoid_content == "0"

        except FileNotFoundError:
            if Verbose:
                print(f"{paranoid_path} doesn't exists")
            return False

    def required_paranoid_settings(self):
        return any(
            self.required_paranoid_setting(paranoid)
            for paranoid in [
                "/proc/sys/dev/xe/observation_paranoid",
                "/proc/sys/dev/i915/perf_stream_paranoid",
            ]
        )

    @unittest.skipIf(not TEST_XPU, "test requires XPU")
    @lazy_skip_if(
        lambda: TEST_XPU
        and os.environ.get("ZET_ENABLE_METRICS") != "1"
        and not _pti_version_at_least(1, 2, 0),
        "ZET_ENABLE_METRICS=1 required for PTI version < 1.2.0",
    )
    def test_scope_profiler(self):
        if not self.required_paranoid_settings():
            self.skipTest("paranoid settings missing")

        a = torch.rand([100, 200]).to("xpu")
        b = torch.rand([200, 300]).to("xpu")
        # Hardware metrics are requested through the fine-grained activity dict:
        # {ProfilerActivity.XPU: [<metric names>]} enables the XPUPTI scope
        # profiler and forwards the metric names to it. The dict collects only
        # what it lists, so XPU_RUNTIME is listed for the check below.
        with torch.profiler.profile(
            activities=[
                torch.profiler.ProfilerActivity.CPU,
                {
                    torch.profiler.ProfilerActivity.XPU: [
                        "XPU_RUNTIME",
                        *self.metrics_names,
                    ]
                },
            ],
        ) as p:
            r1 = torch.matmul(a, b)
            r2 = torch.add(r1, 1.0)
            result = torch.abs(r2)

        self.assertTrue(result.numel() > 0)

        json_file = os.environ.get("JSON_FILE")

        if json_file:
            self.gen_and_check_json(p, json_file)
        else:
            with tempfile.NamedTemporaryFile(mode="w+", delete=True) as tmp:
                self.gen_and_check_json(p, tmp.name)

        if Verbose:
            print(p.key_averages().table())

        count_metrics = sum(
            event.key.startswith("metrics: ") for event in p.key_averages()
        )
        self.assertTrue(count_metrics > 0)

    @unittest.skipIf(not TEST_XPU, "test requires XPU")
    def test_activity_type_filter_does_not_enable_scope_profiler(self):
        """A fine-grained XPU dict that lists only activity type names (no
        hardware metric names) filters activities as in #176351 and must not
        turn on the per-kernel scope profiler. Needs no metrics hardware."""
        a = torch.rand([100, 200]).to("xpu")
        b = torch.rand([200, 300]).to("xpu")
        with torch.profiler.profile(
            activities=[
                torch.profiler.ProfilerActivity.CPU,
                {torch.profiler.ProfilerActivity.XPU: ["CONCURRENT_KERNEL"]},
            ],
        ) as p:
            result = torch.matmul(a, b)

        self.assertTrue(result.numel() > 0)
        count_metrics = sum(
            event.key.startswith("metrics: ") for event in p.key_averages()
        )
        self.assertEqual(count_metrics, 0)

    @unittest.skipIf(not TEST_XPU, "test requires XPU")
    def test_performance_metrics_sampling(self):
        """PerformanceMetricsConfig samples counters over time, as on CUDA: one
        counter track for the device, next to the default XPU activities."""
        version = _pti_version()
        if version is None:
            self.skipTest("the trace does not say which PTI is loaded")

        # Drivers that cannot enable metrics while the process runs need
        # ZET_ENABLE_METRICS=1 before Level Zero starts, so the profile runs in
        # a process of its own.
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "trace.json")
            child = subprocess.run(
                [sys.executable, "-c", _PM_SAMPLING_SCRIPT, path],
                env={**os.environ, "ZET_ENABLE_METRICS": "1"},
                capture_output=True,
                text=True,
                timeout=600,
            )
            self.assertEqual(child.returncode, 0, child.stderr)
            with open(path) as f:
                trace = json.load(f)
        # Kineto built against PTI older than 1.2 refuses whatever PTI it loads.
        can_sample = (
            version >= (1, 3, 0)
            and "built against PTI older than 1.2" not in child.stderr
        )
        if can_sample and not self.required_paranoid_settings():
            self.skipTest("paranoid settings missing")
        summary = json.loads(child.stdout.strip().splitlines()[-1])

        events = trace["traceEvents"]
        categories = {event.get("cat") for event in events}
        self.assertIn("kernel", categories)
        if not can_sample:
            # Older PTI reports samples on the GPU timer, so sampling is
            # refused before any counter is touched; the rest is traced.
            self.assertNotIn("hardware_counters", categories)
            return
        counters = [
            event
            for event in events
            if event.get("ph") == "C" and event.get("cat") == "hardware_counters"
        ]
        # About 500 samples fit the window at 0.1 ms; samples mapped to the
        # wrong time would mostly be trimmed away.
        samples = [event for event in counters if event["name"] == "GpuTime"]
        self.assertGreaterEqual(len(samples), 100)
        self.assertEqual(
            {event["name"] for event in counters}, {"GpuTime", "XVE_ACTIVE"}
        )
        for event in counters:
            self.assertEqual(event["pid"], f"GPU {summary['device']} Counters")
        self.assertIn("xpu_runtime", categories)
        self.assertEqual(summary["device_types"], [str(DeviceType.XPU)])

    @unittest.skipIf(not TEST_XPU, "test requires XPU")
    def test_per_kernel_and_time_based_metrics_are_exclusive(self):
        """Both collections use the same hardware, and the per-kernel results
        would come back empty, so asking for both fails. Needs no metrics
        hardware."""
        with self.assertRaisesRegex(
            ValueError, "cannot be combined with PerformanceMetricsConfig.*GpuTime"
        ):
            with torch.profiler.profile(
                activities=[
                    {
                        torch.profiler.ProfilerActivity.XPU: ProfilerActivityConfig(
                            activity_types=["GpuTime"],
                            profiler_configs=[
                                PerformanceMetricsConfig(metric_names=["GpuTime"])
                            ],
                        )
                    }
                ]
            ):
                pass


if __name__ == "__main__":
    run_tests()
