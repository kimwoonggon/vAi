#!/usr/bin/env python3
"""Written by   (contributor)

Samples the Gradle test worker (the JVM running the JNI smoke tests, with vAi inside it)
once a second until killed: time, resident MiB, CPU %, and the machine's GPU utilization
when ioreg reports it (Apple GPUs: "Device Utilization %"). On Apple silicon the GPU's
buffers live in the same unified memory, so they show in the process's footprint.

  sample_resources.py OUT.csv
"""

import re
import subprocess
import sys
import time


def worker_pid():
    out = subprocess.run(["pgrep", "-f", "Gradle Test Executor|GradleWorkerMain"], capture_output=True, text=True).stdout
    pids = [int(p) for p in out.split()]
    return max(pids) if pids else None


def gpu_util():
    try:
        out = subprocess.run(["ioreg", "-r", "-d", "1", "-c", "IOAccelerator"], capture_output=True, text=True,
                             timeout=2).stdout
        m = re.search(r'"Device Utilization %"=(\d+)', out)
        return int(m.group(1)) if m else ""
    except Exception:
        return ""


def footprint_mib(pid):
    try:
        out = subprocess.run(["footprint", "-p", str(pid)], capture_output=True, text=True, timeout=3).stdout
        m = re.search(r"Footprint:\s*([\d.]+)\s*([KMG])B", out)
        if not m:
            return ""
        v = float(m.group(1))
        return round(v / 1024 if m.group(2) == "K" else v * 1024 if m.group(2) == "G" else v, 1)
    except Exception:
        return ""


def main():
    t0 = time.time()
    with open(sys.argv[1], "w") as f:
        f.write("seconds,pid,rss_mib,footprint_mib,cpu_percent,gpu_util_percent\n")
        while True:
            pid = worker_pid()
            if pid:
                ps = subprocess.run(["ps", "-o", "rss=,%cpu=", "-p", str(pid)], capture_output=True, text=True).stdout.split()
                if len(ps) == 2:
                    f.write(f"{time.time() - t0:.1f},{pid},{int(ps[0]) / 1024:.1f},{footprint_mib(pid)},{ps[1]},{gpu_util()}\n")
                    f.flush()
            time.sleep(1)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        pass
