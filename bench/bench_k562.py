"""One contender, one task, one thread count; prints a JSON line.
usage: bench_k562.py <data dir> <tool> <task> <fmt> <threads> <reps>
  tool: ecadeg | illico (Rust kernel) | scanpy (1.13 method="wilcoxon_illico", pts=True) | current (eca-rsi today)
  task: ovr (every group against the rest) | ovo (every group against the control)
  fmt: csr | dense
Times are per repeat after loading; the memory is the peak RSS above the loaded input, sampled every 5 ms."""

import time

T0 = time.perf_counter()
import json  # noqa: E402
import os  # noqa: E402
import sys  # noqa: E402
import threading  # noqa: E402

d, tool, task, fmt, T, reps = (
    sys.argv[1],
    sys.argv[2],
    sys.argv[3],
    sys.argv[4],
    int(sys.argv[5]),
    int(sys.argv[6]),
)
for v in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMBA_NUM_THREADS",
):
    os.environ[v] = str(T)
if tool == "ecadeg":
    sys.path.insert(
        0, os.environ.get("ECA_DEG_SRC", os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
    )
    import eca_deg
elif tool == "illico":
    from illico import asymptotic_wilcoxon
elif tool == "scanpy":
    import scanpy as sc
elif tool == "current":
    import scanpy as sc

    from msp.deg_logging import rank_genes_groups as current_rgg
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import scipy.sparse as sp  # noqa: E402

t_import = time.perf_counter() - T0
meta = json.load(open(f"{d}/meta.json"))
X = sp.csr_matrix(
    tuple(np.load(f"{d}/{n}.npy") for n in ("data", "indices", "indptr")),
    shape=meta["shape"],
)
if fmt == "dense":
    X = X.toarray()
codes = np.load(f"{d}/codes.npy")
cats = meta["cats"]
ctrl = next(
    c for c in cats if c.lower() in ("control", "non-targeting", "non_targeting")
)
ictrl = cats.index(ctrl)


def rss():
    with open("/proc/self/statm") as f:
        return int(f.read().split()[1]) * 4096


class Peak:
    def __enter__(self):
        self.base, self.peak, self.run = rss(), 0, True
        self.t = threading.Thread(target=self.sample, daemon=True)
        self.t.start()
        return self

    def sample(self):
        while self.run:
            self.peak = max(self.peak, rss())
            time.sleep(0.005)

    def __exit__(self, *a):
        self.run = False
        self.t.join()
        self.peak = max(self.peak, rss())


if tool in ("illico", "scanpy", "current"):
    import anndata as ad

    adata = ad.AnnData(
        X=X,
        obs=pd.DataFrame(
            {"group": pd.Categorical.from_codes(codes, cats)},
            index=pd.RangeIndex(len(codes)).astype(str),
        ),
        var=pd.DataFrame(index=meta["var_names"]),
    )
if tool in ("scanpy", "current"):
    sc.settings.n_jobs = T


def once():
    if tool == "ecadeg":
        cmps = (
            None
            if task == "ovr"
            else [(g, ictrl) for g in range(len(cats)) if g != ictrl]
        )
        res = eca_deg.wilcoxon(X, codes, cmps, n_threads=T)
        res.table(top_n=50, n_threads=T)
    elif tool == "illico":
        asymptotic_wilcoxon(
            adata,
            is_log1p=True,
            group_keys="group",
            reference=None if task == "ovr" else ctrl,
            n_threads=T,
            use_continuity=False,
            tie_correct=True,
            use_rust=True,
            return_as_scanpy=False,
        )
    elif tool == "scanpy":
        sc.tl.rank_genes_groups(
            adata,
            "group",
            method="wilcoxon_illico",
            reference="rest" if task == "ovr" else ctrl,
            pts=True,
            tie_correct=True,
            use_raw=False,
            n_genes=50,
        )
    elif tool == "current":
        current_rgg(
            adata,
            "group",
            method="wilcoxon",
            reference="rest" if task == "ovr" else ctrl,
            pts=True,
            use_raw=False,
            n_genes=50,
        )


runs = []
for _ in range(reps):
    with Peak() as pk:
        t, c = time.perf_counter(), time.process_time()
        once()
        runs.append(
            dict(
                wall=time.perf_counter() - t,
                cpu=time.process_time() - c,
                mem=(pk.peak - pk.base) / 2**20,
            )
        )
first = runs[0]["wall"]
rest = sorted(r["wall"] for r in runs[1:]) or [first]
print(
    json.dumps(
        dict(
            tool=tool,
            engine=eca_deg.engine_name() if tool == "ecadeg" else None,
            task=task,
            fmt=fmt,
            threads=T,
            import_s=round(t_import, 2),
            first_s=round(first, 3),
            median_s=round(float(np.median(rest)), 3), min_s=round(rest[0], 3),
            cpu_s=round(sorted(r["cpu"] for r in runs)[len(runs) // 2], 2),
            mem_mb=round(max(r["mem"] for r in runs)),
            cells=X.shape[0],
            genes=X.shape[1],
            groups=len(cats),
            host=os.uname().nodename,
        )
    ),
    flush=True,
)
