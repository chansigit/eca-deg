# Benchmark and accuracy harness

The scripts behind the numbers in [../docs/experiments.md](../docs/experiments.md). Paths to data are arguments or
environment variables, except where a script records how its data was made on the ECA deployment (noted below).

| Script | What it does |
|---|---|
| `proto_count.py` | the first prototype: counting levels against eca-rsi's sort-based rank sums on Fat (needs eca-rsi and its pool request; provenance) |
| `save_fat.py` | writes the Fat buffers (CSR parts, codes, comparisons of both clusterings) as npy from an eca-rsi pool request (provenance; FAT_REF, FAT_REF_SHA256, FAT_OUT) |
| `drive.py` | engine-only runs on those buffers: `FAT=<dir> drive.py <key 0\|1> <globals\|locals\|both> <threads> <reps> [tie]`; `SAVE=out.npz` keeps the result |
| `groupings.py` | `FAT=<dir> groupings.py <threads> <rounds>`: both Fat clusterings in two calls against one call with a two-column `codes`, alternated; checks the bytes agree |
| `cmp_ref.py` | `cmp_ref.py ref.npz new.npz`: are two saved results byte-identical |
| `prep_k562.py` | K562 essential (scPerturb h5ad) to normalize_total(1e4) + log1p float32 CSR npy parts and labels |
| `bench_k562.py` | one contender (eca-deg, illico, scanpy 1.13 `wilcoxon_illico`, eca-rsi's current engine), one task (OVR, OVO), one thread count; prints a JSON line with times and peak memory above the input |
| `bench_fat.py` | one contender on one MSP round of Fat (globals + locals; illico and scanpy call each local comparison on its subset) |
| `job_bench.sh` | the Slurm job that runs the whole comparison (K562 and Fat) on one node from a frozen snapshot (paths from R, BUILD and SNAP) |
| `acc_k562.py` | exact (unquantized) z of every perturbation vs control by searchsorted, against eca-deg, ties corrected and not |
| `tbl_time.py` | times `Result.table` at one thread and saves it, for before/after comparisons |
| `tune.py`, `job_tune.sh` | per-CPU tuning sweep (prefetch rows x lines, counting weight, block size) and its Slurm job |
| `table_sort.cpp` | microbenchmark: radix + insertion sort of \|z\| against `std::sort` |
