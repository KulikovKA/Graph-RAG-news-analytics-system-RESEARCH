"""Сэмплирование счётчиков Radeon по PID дерева эксперимента."""

import json
import re
import subprocess
import sys
from threading import Thread

import psutil


COUNTERS = """
$ErrorActionPreference = 'Stop'
[Console]::OutputEncoding = [Text.UTF8Encoding]::new($false)
while ($true) {
    $memory = @(Get-CimInstance Win32_PerfFormattedData_GPUPerformanceCounters_GPUProcessMemory |
        Select-Object Name,DedicatedUsage,SharedUsage)
    $engine = @(Get-CimInstance Win32_PerfFormattedData_GPUPerformanceCounters_GPUEngine |
        Select-Object Name,UtilizationPercentage)
    [ordered]@{memory=$memory; engine=$engine} | ConvertTo-Json -Compress -Depth 4
    Start-Sleep -Seconds 1
}
"""
GPU_PID = re.compile(r"pid_(\d+)_luid_(0x[0-9a-f]+_0x[0-9a-f]+)", re.I)


def gpu_sample(payload, pids, luids):
    def matching(rows):
        for row in rows:
            match = GPU_PID.match(row["Name"])
            if match and int(match[1]) in pids and match[2].lower() in luids:
                yield row

    memory = list(matching(payload["memory"]))
    engines = [int(row["UtilizationPercentage"]) for row in matching(payload["engine"])
               if row["UtilizationPercentage"] is not None]
    return dict(gpu_dedicated_bytes=sum(int(row["DedicatedUsage"]) for row in memory) if memory else None,
                gpu_shared_bytes=sum(int(row["SharedUsage"]) for row in memory) if memory else None,
                gpu_busiest_engine_percent=max(engines) if engines else None)


class GpuSampler:
    def __init__(self, process, luids):
        self.process, self.luids = process, luids
        self.stage_peak = {}
        self.sample_count = 0
        self.child = None
        self.reset()

    def reset(self):
        self.request_peak = {}

    def __enter__(self):
        if self.luids and sys.platform == "win32":
            try:
                self.child = subprocess.Popen(
                    ["powershell", "-NoProfile", "-NonInteractive", "-Command", COUNTERS],
                    stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, encoding="utf-8",
                    creationflags=subprocess.CREATE_NO_WINDOW,
                )
            except OSError:
                return self
            self.reader = Thread(target=self.read, daemon=True)
            self.reader.start()
        return self

    def read(self):
        for line in self.child.stdout:
            try:
                pids = {self.process.pid, *(p.pid for p in self.process.children(recursive=True))}
                data = gpu_sample(json.loads(line), pids, self.luids)
            except (OSError, ValueError, KeyError, psutil.Error):
                continue
            seen = False
            for key, value in data.items():
                if value is not None:
                    seen = True
                    recent = self.request_peak
                    recent[key] = max(recent.get(key, 0), value)
                    self.stage_peak[key] = max(self.stage_peak.get(key, 0), value)
            self.sample_count += int(seen)

    def __exit__(self, *_):
        if self.child is not None:
            if self.child.poll() is None:
                self.child.kill()
            self.child.wait()
            self.reader.join(timeout=5)
            self.child.stdout.close()
