"""Tuning sweep for one CPU: prefetch rows x lines of the copy, the counting weight, the block size, on Fat (one MSP
round, both views) or K562 (OVR, OVO). Settings run in turns (round 1: every setting, round 2: every setting, ...)
so that drift of the node hits them alike; prints one JSON line per setting and task with all times.
usage: tune.py <fat|k562> <data dir> <threads> <rounds>"""

import json
import os
import platform
import statistics
import sys
import time

sys.path.insert(0, os.environ.get("ECA_DEG_SRC", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")))
import numpy as np  # noqa: E402
import scipy.sparse as sp  # noqa: E402

import eca_deg  # noqa: E402

kind, d, T, rounds = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
if kind == "fat":
    meta = json.load(open(f"{d}/meta.json"))
    k = meta["keys"][0]
    codes = np.load(f"{d}/codes-{k['key']}.npy")
    tasks = {"fat-both": [(g, None) for g, _ in k["globals"]] + [(g, tuple(r)) for g, r in k["locals"]]}
else:
    meta = json.load(open(f"{d}/meta.json"))
    codes = np.load(f"{d}/codes.npy")
    ic = meta["cats"].index("control")
    tasks = {"k562-ovr": None, "k562-ovo": [(g, ic) for g in range(len(meta["cats"])) if g != ic]}
X = sp.csr_matrix(tuple(np.load(f"{d}/{n}.npy") for n in ("data", "indices", "indptr")), shape=meta["shape"])
n = X.shape[0]
default_block = None  # the engine's default for this build

settings = [dict(ECA_DEG_PF=pf, ECA_DEG_PL=pl) for pf in (4, 8, 16) for pl in (4, 8, 16)]
settings += [dict(ECA_DEG_CW=cw) for cw in (1, 2, 3, 4, 6)]
settings += [dict(block=b) for b in (1 << 25, 1 << 26, 1 << 27, 1 << 28)]
cpu = next((ln.split(":", 1)[1].strip() for ln in open("/proc/cpuinfo") if ln.startswith("model name")), platform.processor())
times = {(t, i): [] for t in tasks for i in range(len(settings))}
eca_deg.wilcoxon(X, codes, next(iter(tasks.values())), n_threads=T)  # warm: page in, thread pool
for r in range(rounds):
    for task, cmps in tasks.items():
        for i, s in enumerate(settings):
            for v in ("ECA_DEG_PF", "ECA_DEG_PL", "ECA_DEG_CW"):
                os.environ.pop(v, None)
            os.environ.update({key: str(val) for key, val in s.items() if key != "block"})
            t0 = time.perf_counter()
            eca_deg.wilcoxon(X, codes, cmps, n_threads=T, block_entries=s.get("block", default_block))
            times[(task, i)].append(time.perf_counter() - t0)
for (task, i), ts in times.items():
    print(json.dumps(dict(cpu=cpu, engine=eca_deg.engine_name(), host=os.uname().nodename, task=task, threads=T,
                          setting=settings[i], median=round(statistics.median(ts), 4), times=[round(x, 4) for x in ts])),
          flush=True)
