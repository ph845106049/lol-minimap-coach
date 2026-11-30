"""进程资源监控：CPU / 内存 / GPU，纯标准库实现，无新依赖。

- CPU / RSS：ctypes 调 Win32 ``GetProcessTimes`` / ``GetProcessMemoryInfo``，
  只读**本进程**计数器；
- GPU：周期调用 ``nvidia-smi``（整机利用率 + 本进程显存），没有 N 卡时
  自动降级为不采样；
- 采样线程只追加 JSONL，主循环零阻塞。

合规说明：全部数据源都是操作系统对**本进程**的只读计数器与显卡驱动
公开接口，不打开、不读写任何其他进程。
"""
from __future__ import annotations

import ctypes
import json
import shutil
import subprocess
import threading
import time
from ctypes import wintypes
from pathlib import Path
from typing import Optional

kernel32 = ctypes.WinDLL("kernel32", use_last_error=True) \
    if hasattr(ctypes, "WinDLL") else None
psapi = ctypes.WinDLL("psapi", use_last_error=True) \
    if hasattr(ctypes, "WinDLL") else None


class _FILETIME(ctypes.Structure):
    _fields_ = [("dwLowDateTime", wintypes.DWORD),
                ("dwHighDateTime", wintypes.DWORD)]


class _PROCESS_MEMORY_COUNTERS(ctypes.Structure):
    _fields_ = [("cb", wintypes.DWORD),
                ("PageFaultCount", wintypes.DWORD),
                ("PeakWorkingSetSize", ctypes.c_size_t),
                ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t),
                ("PeakPagefileUsage", ctypes.c_size_t)]


def _ft_to_int(ft: _FILETIME) -> int:
    return (ft.dwHighDateTime << 32) | ft.dwLowDateTime


if kernel32 is not None:
    # 伪句柄是 0xFFFFFFFF（64 位为 0xFFFFFFFFFFFFFFFF），不声明原型会被截断成
    # 32 位负整数，GetProcessTimes 直接返回 ERROR_INVALID_HANDLE。
    kernel32.GetCurrentProcess.restype = wintypes.HANDLE
    kernel32.GetCurrentProcess.argtypes = []
    kernel32.GetProcessTimes.restype = wintypes.BOOL
    kernel32.GetProcessTimes.argtypes = [
        wintypes.HANDLE,
        ctypes.POINTER(_FILETIME), ctypes.POINTER(_FILETIME),
        ctypes.POINTER(_FILETIME), ctypes.POINTER(_FILETIME)]
if psapi is not None:
    psapi.GetProcessMemoryInfo.restype = wintypes.BOOL
    psapi.GetProcessMemoryInfo.argtypes = [
        wintypes.HANDLE, ctypes.c_void_p, wintypes.DWORD]


class ProcessMeter:
    """本进程 CPU 占用率（% of whole machine）与工作集内存（MB）。"""

    def __init__(self) -> None:
        self._proc = kernel32.GetCurrentProcess() if kernel32 is not None else None
        self._cpu_count = os_cpu_count()
        self._last_wall: Optional[float] = None
        self._last_proc: Optional[int] = None

    def _proc_time_100ns(self) -> int:
        create, exit_, kern, user = (_FILETIME(), _FILETIME(),
                                     _FILETIME(), _FILETIME())
        if not kernel32.GetProcessTimes(
                self._proc, ctypes.byref(create), ctypes.byref(exit_),
                ctypes.byref(kern), ctypes.byref(user)):
            raise ctypes.WinError(ctypes.get_last_error())
        return _ft_to_int(kern) + _ft_to_int(user)

    def sample(self) -> dict:
        if self._proc is None:
            return {"cpu_pct": 0.0, "rss_mb": 0.0, "peak_rss_mb": 0.0}
        wall = time.monotonic()
        proc = self._proc_time_100ns()
        cpu_pct = 0.0
        if self._last_wall is not None:
            dt_wall = wall - self._last_wall
            dt_proc = (proc - self._last_proc) / 1e7  # 100ns -> s
            if dt_wall > 0:
                # 占总机 CPU 的百分比（所有核合计 = 100%）
                cpu_pct = max(0.0, dt_proc / dt_wall / self._cpu_count * 100.0)
        self._last_wall, self._last_proc = wall, proc

        rss_mb = peak_mb = 0.0
        counters = _PROCESS_MEMORY_COUNTERS()
        counters_size = ctypes.sizeof(_PROCESS_MEMORY_COUNTERS)
        counters.cb = counters_size
        if psapi is not None and psapi.GetProcessMemoryInfo(
                self._proc, ctypes.byref(counters), counters_size):
            rss_mb = counters.WorkingSetSize / 1048576.0
            peak_mb = counters.PeakWorkingSetSize / 1048576.0
        return {"cpu_pct": round(cpu_pct, 2), "rss_mb": round(rss_mb, 1),
                "peak_rss_mb": round(peak_mb, 1)}


def os_cpu_count() -> int:
    import os
    return max(1, os.cpu_count() or 1)


# ------------------------------------------------------------------ GPU

def _gpu_sample(pid: int) -> Optional[dict]:
    """整机 GPU 利用率 + 本进程显存；无 nvidia-smi 时返回 None。"""
    exe = shutil.which("nvidia-smi")
    if exe is None:
        return None
    try:
        out = subprocess.run(
            [exe, "--query-gpu=utilization.gpu,memory.used,memory.total",
             "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=10)
        if out.returncode != 0:
            return None
        util, used, total = (float(v.strip()) for v in
                             out.stdout.strip().split(",")[:3])
        proc_mem = None
        out2 = subprocess.run(
            [exe, "--query-compute-apps=pid,used_memory",
             "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=10)
        if out2.returncode == 0:
            for line in out2.stdout.strip().splitlines():
                parts = [p.strip() for p in line.split(",")]
                if len(parts) == 2 and int(parts[0]) == pid:
                    proc_mem = float(parts[1])
                    break
        return {"gpu_util_pct": util,
                "gpu_mem_mb": used, "gpu_mem_total_mb": total,
                "gpu_proc_mem_mb": proc_mem}
    except (OSError, subprocess.SubprocessError, ValueError):
        return None


class ResourceMonitor:
    """后台采样线程：进程 CPU/RSS + GPU，追加写 JSONL。"""

    def __init__(self, path: str | Path, interval: float = 5.0,
                 gpu: bool = True):
        self.path = Path(path)
        self.interval = max(1.0, float(interval))
        self.gpu_enabled = gpu and shutil.which("nvidia-smi") is not None
        self.meter = ProcessMeter()
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self.samples = 0

    def start(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._thread = threading.Thread(target=self._run, daemon=True,
                                        name="resource-monitor")
        self._thread.start()

    def _run(self) -> None:
        import os
        pid = os.getpid()
        t0 = time.monotonic()
        with open(self.path, "a", encoding="utf-8") as f:
            while not self._thread_stop():
                rec = {"t": round(time.monotonic() - t0, 1),
                       **self.meter.sample()}
                if self.gpu_enabled:
                    gpu = _gpu_sample(pid)
                    if gpu:
                        rec.update(gpu)
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                f.flush()
                self.samples += 1
                self._stop.wait(self.interval)

    _thread_stop = lambda self: self._stop.is_set()  # noqa: E731

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=15)
            self._thread = None

    def summary(self) -> dict:
        """汇总 JSONL：均值/峰值。"""
        if not self.path.exists():
            return {}
        keys = ("cpu_pct", "rss_mb", "gpu_util_pct", "gpu_mem_mb",
                "gpu_proc_mem_mb")
        acc = {k: [] for k in keys}
        with open(self.path, encoding="utf-8") as f:
            for line in f:
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError:
                    continue
                for k in keys:
                    if rec.get(k) is not None:
                        acc[k].append(float(rec[k]))
        out = {"samples": self.samples,
               "interval_s": self.interval,
               "gpu_monitored": self.gpu_enabled}
        for k, vals in acc.items():
            if vals:
                out[k] = {"mean": round(sum(vals) / len(vals), 2),
                          "max": round(max(vals), 2),
                          "min": round(min(vals), 2)}
        return out
