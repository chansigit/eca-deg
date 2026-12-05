"""One contender on one MSP round of Fat (bench/save_fat.py buffers): per clustering, every group vs the rest
(globals) and every group vs the union of its 3 PAGA neighbours (locals). Prints a JSON line.
usage: bench_fat.py <fat dir> <tool ecadeg|illico|scanpy> <key 0|1> <globals|locals|both> <threads> <reps>
illico and scanpy take one reference group, so each local comparison is a call on the subset of its cells, the
neighbours relabelled as one reference (what eca-rsi does today). Times per repeat after loading; memory = peak RSS
above the loaded input, sampled every 5 ms."""

import time

T0 = time.perf_counter()
import json  # noqa: E402
import os  # noqa: E402
import sys  # noqa: E402
import threading  # noqa: E402

d, tool, key, view, T, reps = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4], int(sys.argv[5]), int(sys.argv[6])
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[v] = str(T)
if tool == "ecadeg":
    sys.path.insert(0, os.environ.get("ECA_DEG_SRC", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")))
    import eca_deg
elif tool == "illico":
    from illico import asymptotic_wilcoxon
elif tool == "scanpy":
    import scanpy as sc
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import scipy.sparse as sp  # noqa: E402

t_import = time.perf_counter() - T0
meta = json.load(open(f"{d}/meta.json"))
X = sp.csr_matrix(tuple(np.load(f"{d}/{n}.npy") for n in ("data", "indices", "indptr")), shape=meta["shape"])
k = meta["keys"][key]
codes = np.load(f"{d}/codes-{k['key']}.npy")
cats = [str(c) for c in k["cats"]]
glob = [g for g, _ in k["globals"]] if view in ("globals", "both") else []
loc = [(g, list(r)) for g, r in k["locals"]] if view in ("locals", "both") else []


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


if tool in ("illico", "scanpy"):
    import anndata as ad

    names = pd.Index(meta["var_names"]).astype(str)
    adata = ad.AnnData(X=X, obs=pd.DataFrame({"group": pd.Categorical.from_codes(codes, cats)},
                                             index=pd.RangeIndex(len(codes)).astype(str)), var=pd.DataFrame(index=names))
    subs = []  # (target, subset AnnData with labels t / ref), built outside the timing as eca-rsi's buffers are
    for g, refs in loc:
        mask = np.isin(codes, [g] + refs)
        lab = np.where(codes[mask] == g, "t", "ref")
        subs.append(ad.AnnData(X=X[mask], obs=pd.DataFrame({"lab": pd.Categorical(lab, ["t", "ref"])},
                                                            index=pd.RangeIndex(int(mask.sum())).astype(str)),
                               var=pd.DataFrame(index=names)))
if tool == "scanpy":
    sc.settings.n_jobs = T


def once():
    if tool == "ecadeg":
        res = eca_deg.wilcoxon(X, codes, [(g, None) for g in glob] + [(g, tuple(r)) for g, r in loc], n_threads=T)
        res.table(top_n=50, n_threads=T)
        return
    if glob:
        sel = [cats[g] for g in glob]
        if tool == "illico":
            asymptotic_wilcoxon(adata, is_log1p=True, group_keys="group", reference=None, groups=sel, n_threads=T,
                                use_continuity=False, tie_correct=True, use_rust=True, return_as_scanpy=False)
        else:
            sc.tl.rank_genes_groups(adata, "group", groups=sel, reference="rest", method="wilcoxon_illico", pts=True,
                                    tie_correct=True, use_raw=False, n_genes=50)
    for sub in subs:
        if tool == "illico":
            asymptotic_wilcoxon(sub, is_log1p=True, group_keys="lab", reference="ref", n_threads=T,
                                use_continuity=False, tie_correct=True, use_rust=True, return_as_scanpy=False)
        else:
            sc.tl.rank_genes_groups(sub, "lab", groups=["t"], reference="ref", method="wilcoxon_illico", pts=True,
                                    tie_correct=True, use_raw=False, n_genes=50)


runs = []
for _ in range(reps):
    with Peak() as pk:
        t, c = time.perf_counter(), time.process_time()
        once()
        runs.append(dict(wall=time.perf_counter() - t, cpu=time.process_time() - c, mem=(pk.peak - pk.base) / 2**20))
first = runs[0]["wall"]
rest = sorted(r["wall"] for r in runs[1:]) or [first]
print(json.dumps(dict(tool=tool, engine=eca_deg.engine_name() if tool == "ecadeg" else None, data="fat", key=k["key"], view=view, threads=T, comparisons=len(glob) + len(loc),
                      import_s=round(t_import, 2), first_s=round(first, 3), median_s=round(float(np.median(rest)), 3), min_s=round(rest[0], 3),
                      cpu_s=round(sorted(r["cpu"] for r in runs)[len(runs) // 2], 2),
                      mem_mb=round(max(r["mem"] for r in runs)), cells=X.shape[0], genes=X.shape[1],
                      host=os.uname().nodename)), flush=True)
