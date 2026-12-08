# Experiments

Every optimization tried on the engine, kept or not, with the measurement and the reason. A change that did not
work is recorded as carefully as one that did: it saves the next person the experiment, or tells them what would
have to be different for it to work.

Commit hashes are this repository's. Times are wall seconds of one call, from `ECA_DEG_PROFILE=1` (phases: pass 0
= counting entries per gene, copy = levels into the gene-major stream, count = the per-gene kernel) unless stated.

## How to measure

- **A quiet node, A/B alternated.** The first round of timings (12-03, before 20:15) ran while other processes
  had the shared node at load 130-150 and are void. Compare two builds by alternating them in one command
  (`old new old new`), never against a number from an earlier hour.
- **The dev partition's Zen 4 node (EPYC 8224P) is quiet**: three alternated rounds agree within 1 %, good for
  A/B runs that fit 4 cores and 16 GB (`srun -p dev`).
- **Noise.** On the shared plane node a 1-thread K562 copy phase moved between 5.6 and 6.9 s within minutes while
  other work ran; effects under about 10 % need a dedicated node (all cores of it requested).
- **Same bytes.** Every kept change was checked against saved outputs (`cmp_ref.py` on Fat both clusterings,
  `DataFrame.equals` for tables) and the test suite. All kept changes gave identical bytes.
- **Experiment copies.** Try changes in a copy of `src/` (the scratch `exp/` folder, imported through
  `ECA_DEG_SRC`), not in the checkout a running benchmark imports. Set an experiment's `#define` inside the
  source: `CFLAGS=-DEXP=n` is not passed to the variant objects by `setup.py`, and one whole round of
  experiments silently measured the same build three times.
- **perf does not resolve source lines** of the variant objects here (84 % of samples at `engine.cpp:0`, also
  with `ECA_DEG_DEBUG=-g`); phase timers and knock-out builds (below) were used instead.
- **Slurm on Sherlock:** `--exclusive` is ignored in `normal`; ask for every core of the node with `-c`
  (Rome: `-c 32`). The `dev` partition allows 4 CPUs and 16 GB per user, enough for tests on a Zen 4 node,
  not for K562.

## Data

| Name | Cells | Genes | Stored values | Comparisons |
|---|---|---|---|---|
| Fat | 79,933 | 42,128 | 242 M | TS-clean Fat round 1: `msp_leiden_r1.0` 28 groups, `r2.0` 45 groups; each vs rest and vs its 3 PAGA neighbours (56 / 90) |
| K562 | 310,385 | 8,563 | 1.12 G (42 % dense) | Replogle 2022 K562 essential (scPerturb copy), normalize_total 1e4 + log1p: 2,057 perturbations vs rest (OVR) or vs control (OVO) |

## The method

| Experiment | Result | Verdict | Why |
|---|---|---|---|
| Prototype (`proto_count.py`): values to levels of 0.01, ranks by counting levels, all comparisons from one histogram per gene | Fat r1.0 vs rest, 1 core: 1.24 s with pct and means, against 33.9 s for sorting; top 50 of every group identical to exact, max \|Δz\| 0.019 (r1.0), 0.032 (r2.0) | basis of the engine | levels of one gene fit in an L1 histogram (Fat: at most 888 levels); counting replaces the sort and serves every comparison |
| 2-byte fixed-point levels instead of fp16 | design choice, not timed | kept | same size, but uniform 0.01 steps: about 922 levels to 9.21 against about 19,000 fp16 values (a 74 KB histogram, L2 instead of L1) |

## Copy phase (levels into the stream)

| Experiment | Result | Verdict | Why |
|---|---|---|---|
| Knock-outs, Fat r1.0 vs rest, 1 thread: (1) no level computation (store `x != 0`), (2) stores to a cache-resident slot instead of the scatter, (3) both | copy 1.22 s full; 1.07 / 0.90 / 0.63 s | diagnosis | of 1.22 s: levels about 0.15 s, scattered stores about 0.33 s, reading the rows about 0.63 s. The rows are read in group order (random starts), so the row reads dominate |
| Split loop: find the block's end in the row, levels in a vector loop over a segment, then scatter | 2.13 s scalar; 1.62 s once the levels loop vectorized | dropped | the extra pass over each row segment costs more than vector levels save |
| `-fno-trapping-math` | the levels loop vectorizes (it did not: "unsupported control flow"); no value changes | kept | lets GCC if-convert the comparisons; no traps are enabled anyway |
| Fused loop + software prefetch of the row `PF` positions ahead, `PL` lines of indices and values | no prefetch 1.20 s; PF 8 PL 1: 1.22-1.24 s; PF 4/8/16/32 PL 4: 1.13/1.13/1.13/1.15 s; PF 8 PL 8: 1.09 s | kept, PF 8 PL 8 | the next rows' starts are random addresses. One line per row gains nothing (the hardware prefetcher finds the second line anyway); several lines do. The distance hardly matters between 4 and 16 rows |
| Block size (genes per pass, `block_entries`), Fat, 1 thread | copy 4.25 s (2^20, 235 blocks), 1.81 (2^22), 1.20 (2^24), 1.13 (2^26), 2.13 (2^28, 1 block) | — | every block visits every row, so small blocks pay many row starts; one block writes to 42,128 places at once (TLB and cache misses on the stores) |
| Block size, K562 | 1 thread: copy 8.72 s (2^24, 68 blocks), 6.83 (2^25), 5.80 (2^26), 5.64 (2^27), 5.55 (2^28); 8 threads: 1.78 (2^24), 1.66 (2^26), 0.98 (2^27) | — | K562 has 4x the rows and 1/5 the genes: row starts matter more, the store fan-out less |
| Block size from the row count: 256 values per row, clamped to 2^24..2^27 (7198d3d) | Fat 12 blocks (copy ~1.08 s); K562 15 blocks: OVR 1 thread copy 8.72 → 5.9 s | kept | follows both sweeps; the stream buffer stays 32-256 MB |
| Binary search for the block's end in the row, then levels of segments of 512 into a stack buffer, then the scatter (12-03 evening) | Fat copy 1.09 s against 1.08 s (alternated) | dropped | the search and the second pass cost what the vector levels save; the scatter and the row reads are the cost |
| 2 MB pages for the stream (`madvise(MADV_HUGEPAGE)`, THP is `madvise` here) | Fat copy 1.05 against 1.08 s; K562 OVR copy 6.5-7.2 against 5.9 s | dropped | slightly helps the 42k-gene matrix, clearly hurts K562; the node's THP defrag is `always`, so faulting huge pages may compact memory. Not robust |
| Matrix in anonymous memory (`np.load`) instead of a page-cache mapping (`mmap_mode="r"`), one run | copy 1.64 against 1.22 s | not understood | one measurement on a shared node; the benchmarks load matrices into memory as callers do |
| Prefetch depth from the expected length of the row's part in this block ((row end − cursor) × the block's share of the remaining entries, 1-32 lines) plus each row's end stored in processing order (one random `indptr` read less per row visit) | Fat copy 1.09-1.11 s both ways; K562 OVR copy 6.7 s against 5.6-5.9 s (alternated twice) | dropped | deeper prefetch hurts K562: up to 8 rows × 15+ lines × 2 arrays in flight compete with the scattered stores for L1 and the miss buffers (likely; not measured with counters) |
| The row-end array alone, prefetch back to 8 lines | plane node: inside ±10 % noise. Zen 4 dev node, 3 rounds alternated: Fat copy 0.90-0.92 against 0.90-0.91 s, K562 4.29-4.36 against 4.29-4.35 s | dropped | no effect: the `indptr` prefetch of the row 8 ahead already hides that read |
| Software write-combining: each gene's levels collect in a 64-byte line buffer (bg x 64 B per thread), a full line goes to the stream with one non-temporal store (no read-for-ownership, one TLB access per 32 values), partial first and last lines with plain stores | same bytes (Fat, 1 and 3 threads). Zen 4 dev node, 1 thread, 3 rounds alternated: Fat copy 0.90-0.91 → 0.96 s, K562 OVR copy 4.37-4.43 → 4.66-4.71 s; count phase unchanged | dropped | 6 % slower: the scattered stores are not where the copy waits (the write heads, 570-3,500 lines, stay in L1/L2); the buffer adds a load, a store and a branch that mispredicts once per line. Not tried at a full node, where memory bandwidth could change the picture; a full node's copy is likely not bandwidth-bound either (Rome, K562 OVR at 32 threads: 0.43 s in all; at the copy's 1-thread share of 63 % that is about 33 GB/s of reads, against 204 GB/s peak of the node's 8 channels) |
| 2 MB pages for the stream again, on the quiet Zen 4 dev node (`posix_memalign` 2 MB + `madvise(MADV_HUGEPAGE)`; THP `madvise`, defrag `always` there too) | 1 thread, 3 rounds alternated: Fat copy 0.90-0.91 → 0.87-0.88 s (−3.5 %, total −2 %), K562 OVR copy 4.29-4.36 → 4.26-4.34 s (no change) | dropped | the plane-node result holds on a quiet node: a small gain where a block has thousands of write heads (Fat, 3,500 genes per block), none with 570 (K562). Under 2 % of a run, for code that asks the kernel for huge pages on nodes whose defrag setting compacts memory in the page fault |
| The input on 2 MB pages (12-05): numpy's own `madvise(MADV_HUGEPAGE)` for its arrays of 4 MB and more, which numpy leaves off on kernels before 4.6 (Sherlock runs 3.10; `NUMPY_MADVISE_HUGEPAGE=1` turns it on), so the loaded CSR and the results sit on huge pages; the engine's own buffers on 2 MB pages too (`ECA_DEG_THP`) (`thp/one_thp.py`, one setting per process, 2 rounds alternated) | same bytes. Milan dev node (huge pages available: 0 fallbacks, 8.95 GB of the process on them): 1 thread copy 3.63-3.94 → 2.57-2.61 s, pass 0 0.87-1.19 → 0.73-0.74, count 1.78-1.82 → 1.72-1.73, call 6.49-6.95 → 5.03-5.09 s; 4 threads copy 1.09-1.16 → 0.93, call 1.86-1.91 → 1.63-1.64 s; freeing the results 14-28 → 1 ms; much steadier. The engine's buffers alone: no change. Two Zen 4 nodes could not give huge pages (memory fragmented: 275-289 fallbacks, 8-138 MB on huge pages): timings as without | left to the caller (as for the full table) | the copy and pass 0 enter a new 4 KB page at every row they visit (each row's part in a block starts 14 KB from the last); with 2 MB pages those translations hit. Deeper row prefetch did not help on 4 KB pages, so a prefetch that misses the TLB likely waits for or loses its page walk (not measured with counters). A node gives huge pages only while it has free 2 MB blocks; when it has none the kernel falls back silently |
| Bigger blocks with the stream and `goff` on 2 MB pages (12-05): fewer row visits (each costs a page walk on 4 KB pages), and the many write heads of a big block on huge pages (`ECA_DEG_BE` log2 block entries, `ECA_DEG_THP`; `thp3/ab_be.sh`, `ab_be_fat.sh`, one input copy on 4 KB pages, settings alternated in one process, Milan dev node, same hash everywhere) | K562 OVR (310 k rows; 2^24 = 15 blocks, 2^28-2^31 = 5 blocks, the 2,037-gene cap): 1 thread copy 3.40-3.81 → 2.36-2.46 s, call 6.10-6.66 → 5.11-5.26 s; 4 threads call 1.84-1.91 → 1.55-1.59 s. Big blocks without huge pages: 1 thread copy 2.86-3.11 s, 4 threads call 1.63-1.71 s. Fat (12 blocks at 2^24): 2^26 = 4 blocks with THP 1 thread copy 0.69-0.75 → 0.535-0.574 s, 4 threads call 0.506-0.531 → 0.482-0.496 s; 2^28 = 2 blocks worse (copy 0.76-0.83 s with THP, 1.23-1.28 s without) | on branch cpu-blocks, then measured against main (next two rows): default `block_entries` = 768 per row, between 2^24 and 2^28 (K562 stream ~450 MB instead of ~150 MB); stream and `goff` asked for 2 MB pages | the best size is about 750 values per row per block in both (K562 5 blocks: 722, Fat 4 blocks: 757); fewer blocks with 20 k write heads each (Fat 2 blocks) lose. The huge-page request matters only with big blocks: 4 KB pages under them lose half the gain. On a node without free 2 MB blocks the kernel falls back silently |
| cpu-blocks against main ae224e7 as builds (`p-blk/ab.sh`: one process per build and task, alternated twice, Milan dev node, the input on 4 KB pages) | K562 OVR 1 thread 6.55-6.58 → 5.35-5.70 s, 4 threads 1.88-1.94 → 1.56-1.66 s; K562 OVO 4 threads 2.07-2.12 → 1.77-1.88 s; Fat 1 thread 1.76-2.02 → 1.64-1.79 s, 4 threads 0.52-0.54 → 0.49-0.51 s; same hashes; peak RSS above the loaded input K562 1,220 → 1,211-1,215 MB, Fat 425 → 420 MB (the process peak is not the copy buffer) | not merged: see the SPR row below | the gain is all in the copy (K562 1 thread 3.66-3.75 → 2.59-2.99 s) |
| The same on SPR, 64 threads (bigmem sh04-01n16, Xeon 8462Y+, 2 sockets as 4 NUMA nodes, 120 MB L3, `numactl --interleave=all`; job 54847850, `thp3/job_spr4.sh`, settings alternated in one process, 3 rounds) | K562 OVR call: main 0.188-0.191 s; row prefetch 16 (`ECA_DEG_PL`) 0.171-0.176 (copy 0.110 → 0.093); stream on 2 MB pages at 15 blocks 0.198-0.209 (copy 0.133-0.138); 5 blocks with huge pages 0.24-0.26 (copy 0.18-0.19), also at 32 threads (copy 0.162 → 0.216); input and results on 2 MB pages (numpy madvise) 0.28-0.30 (copy unchanged, count 0.036 → 0.145; largest gene first brings count back to 0.054); copy of block b+1 during the count of block b 0.194-0.200; same hashes | big blocks and huge pages dropped for many threads; PL 16 kept for SPR at 32-64 threads (the thread rule pending a sweep, job 54855636) | at 64 threads the copy is not short of page walks: the input on huge pages changes nothing there. A likely cause (not measured with counters): main's ~150 MB stream largely stays in the 120 MB of L3 between the copy and the count, the 450 MB one goes to memory and back. Results on huge pages: 64 threads fault on the same 2 MB page at once and wait while the kernel clears it, so `NUMPY_MADVISE_HUGEPAGE=1` must stay off on many-thread runs |
| Block size x threads on SPR (job 54855636, `thp3/job_spr5.sh`, K562 OVR, 4 to 64 threads, interleaved, 3 rounds alternated, same hashes) | copy at 4 / 8 / 16 / 32 / 64 threads: main (15 blocks, PL 8) 1.14-1.17 / 0.58 / 0.29-0.30 / 0.166-0.169 / 0.109-0.112 s; PL 16 1.00 / 0.51 / 0.26 / 0.145 / 0.093-0.095; 34 blocks (2^25) at PL 8 1.00 / 0.51 / 0.26-0.27 / 0.154-0.160 / 0.097-0.099, at PL 16 worse (1.21 / 0.62 / 0.33 / 0.21 / 0.123); 5 blocks on 4 KB pages 1.16 / 0.57 / 0.29 / 0.169 / 0.103-0.121; on 2 MB pages 1.18-1.19 / 0.59 / 0.33-0.34 / 0.223-0.226 / 0.182-0.184. Call minus engine phases at 64 threads: 4 KB stream of 67 / 159 / 268 / 537 MB 12.5 / 20 / 29 / 50 ms, a 2 MB-page stream 5-6 ms | on SPR big blocks help at no thread count; PL 16 helps at every one | Sapphire Rapids wants a row's whole part of a block prefetched (15 lines at 15 blocks, or 7 at 34 blocks with PL 8), not fewer row visits; Milan wants fewer row visits. Consistent with AMD dropping software prefetches that miss the TLB (not measured with counters). Unmapping a 4 KB stream costs about 0.09 ms per MB after the call, serially |
| Huge pages first touched one thread per 2 MB page (design review 12-05: the SPR loss of a 2 MB-page stream grows with its page count, 0.3 ms a page, about the node's write bandwidth for 64 clears of 2 MB, so the threads collide on each page's fault). `ECA_DEG_PREFAULT` 1 = stream and `goff`, 2 = and the five result arrays; SPR, job 54858455 (`thp4/job_spr6.sh`), interleaved, PL 16, 3 rounds alternated | 64 threads call: 4 KB 0.172-0.176 s; stream on 2 MB pages 0.185-0.189; the same first touched 0.153-0.158 (copy 0.093 → 0.088, call minus phases 20 → 5 ms); + 5 blocks 0.147-0.151; results first touched on 4 KB pages: count 0.036 → 0.025 but the touch costs as much (call 0.163-0.170); input and results on 2 MB pages as well (numpy madvise) with every first touch 0.142-0.143 (count 0.026, freeing the results 0.035 → 0.002 s). 32 threads 0.251-0.255 → 0.235-0.237 (all on huge pages 0.217); 8 threads 0.830-0.836 → 0.811 (5 blocks 0.86: worse; all on huge pages 0.734); same hashes | kept: stream, `goff` and the results on 2 MB pages, each first touched by one thread | the collision was the cause, not L3: first touched, the 2 MB-page stream beats the 4 KB one at 8, 32 and 64 threads |
| All-core clock and two sockets at once (same job) | a dependent multiply-add chain: 1.116 ns a step at 1 thread, 1.120 at 64 (no clock drop). One 32-thread process per socket (`numactl --cpunodebind --membind`, own input copy): copy 0.203 s alone and 0.204-0.205 with the other socket busy; 32 threads spread over both sockets, interleaved: 0.145 | dropped: a team of threads per socket on alternate blocks (review idea) | the sockets do not slow each other, but one socket's 32 threads copy slower than 32 spread over both, so two teams would copy in about 0.10 s against 0.088 now |
| The write prefetch as a real PREFETCHW in the avx512 build (design review 12-05: `-march=x86-64-v4` does not enable PRFCHW, so `__builtin_prefetch(p, 1)` compiled to `prefetcht0` there and in the avx2 build; znver2/znver4 had `prefetchw`). `-mprfchw` on the avx512 build (every AVX-512 CPU has it); SPR, job 54858614 (`thp5/job_pw.sh`), builds alternated as processes, 2 rounds x 3 calls | 64 threads copy PL 8 0.111 → 0.109-0.113, PL 16 0.094-0.095 → 0.091-0.093 s; 1 thread PL 8 4.09-4.10 → 3.99-4.04, PL 16 3.95-3.99 → 3.945-3.949 s; same hashes | kept (avx512 build) | small, one flag. The avx2 build also runs on Haswell, which lacks PRFCHW; Skylake-SP uses the avx2 build too, so it is left as it is |
| The same on Rome (EPYC 7502, normal partition, 16 of 32 cores, job 54858504, `thp4/job_prod.sh`, one input copy on 4 KB pages, settings alternated, huge pages available: no THP fallback in vmstat) | K562 OVR call at 1 / 4 / 16 threads: main 6.38-6.51 / 1.68-1.76 / 0.581-0.587 s; 5 blocks, stream on 2 MB pages first touched 5.62-5.71 / 1.56-1.61 / 0.545-0.551 (copy 3.22-3.39 → 2.48-2.58 at 1 thread); 15 blocks, the same pages 6.22-6.27 / 1.61-1.65 / 0.572-0.577; 5 blocks on 4 KB pages 6.52-6.74 / 1.80-1.89 / 0.572-0.590; PL 16 worse at every count (6.76-6.89 / 1.76-1.82 / 0.595-0.609). Fat (4 blocks) at 4 threads 0.562-0.572 → 0.515-0.525 s; 16 threads noisy (shared node) | AMD: big blocks with the first-touched 2 MB-page stream | Rome behaves as Milan (fewer row visits pay, deeper row prefetch costs), SPR the other way |
| The same on Zen 4 (EPYC 8224P Siena, normal partition, 16 of 24 cores, job 54858506): the node had no free 2 MB blocks (6,641 THP fallbacks), so every setting ran on 4 KB pages | K562 OVR call at 1 / 4 / 16 threads: main 5.76-5.80 / 1.50-1.51 / 0.420-0.424 s; 5 blocks 5.37-5.39 / 1.44-1.61 / 0.459-0.467; 5 blocks first touched 5.38-5.39 / 1.55-1.59 / 0.450-0.453; 15 blocks first touched 5.80 / 1.50-1.51 / 0.419-0.421; PL 16 worse (5.89-5.92 / 1.53-1.55 / 0.428-0.432). Fat at 16 threads 0.172-0.174 → 0.157 (15 blocks first touched) | Zen 4 build: blocks of 256 per row, first touch | without huge pages big blocks pay only at 1 thread; Zen 4 dev and normal nodes were short of 2 MB blocks every time we looked, so the build keeps small blocks |
| The same on Skylake-SP (Xeon Gold 5118, avx2 build, normal partition, 16 of 24 cores, shared node, job 54858518; huge pages available) | K562 OVR call at 1 / 4 threads: main 9.08-9.34 / 2.45-2.83 s; 5 blocks, 2 MB stream first touched 8.12-8.16 / 2.26-2.35; without the touch 8.01-8.11 / 2.26-2.37; PL 16 8.80-8.86 / 2.43-2.50; 16 threads noisy (0.74-0.81 first touched, main 0.84-2.23). Fat noisy at 4 and 16 threads (all settings overlap) | avx2 build (Milan, Skylake-SP): big blocks, first touch | Skylake-SP goes with Rome and Milan |
| Defaults per build (12-05): `ED_BPR` values per row per block (between 2^24 and 2^`ED_BMAX`) and `ED_PL` row lines set in setup.py's flags: avx512 (Sapphire Rapids class) 256 / 2^27 / PL 16 / `-mprfchw`; znver4 256 / 2^27 / PL 8; avx2, znver2, sse2 768 / 2^28 / PL 8. `block_entries` None in the wrapper passes 0, the engine applies its build's rule | — | kept | one source, the tuning where it was measured |
| All of it against main ae224e7 (12-05: per-build blocks and row lines, PREFETCHW in the avx512 build, stream, `goff` and results on 2 MB pages first touched one thread per page, the z conversion), builds alternated as processes, 2 rounds (`p-cand/ab_final.sh`; the input on 4 KB pages; `candouthp0` = the candidate with the results on 4 KB pages, a snapshot-only switch) | SPR 64 threads (interleaved, jobs 54871735): K562 OVR 0.188-0.191 → 0.141-0.144 s, OVO 0.196-0.199 → 0.153-0.155, Fat 0.155-0.159 → 0.065-0.067 (0.096-0.098 with 4 KB results: count 0.048 → 0.016); 8 threads 0.892-0.903 → 0.780-0.788; 1 thread 6.40-6.42 → 6.10-6.11. Rome (16 of 32 cores, 54871737) K562 1 / 4 / 16 threads 6.52-6.85 / 1.62-1.74 / 0.580-0.592 → 6.07-6.11 / 1.54-1.58 / 0.559-0.562, Fat 16 threads 0.212-0.219 → 0.185-0.191. Milan dev node 6.52-6.87 / 1.90-1.95 → 5.05-5.47 / 1.54-1.59, Fat 4 threads 0.507-0.540 → 0.482-0.507. Skylake-SP (shared, 54871738) 4 threads 2.49-2.65 → 2.36-2.46, Fat 0.895-0.976 → 0.857-0.907. Zen 4 (no free 2 MB blocks on the node, 54871740) K562 the same, Fat 16 threads 0.171-0.176 → 0.157-0.158. Freeing the results 20-35 → 1-2 ms where huge pages were there; peak RSS above the input unchanged (1,213-1,221 MB K562, 421-442 MB Fat); same hashes everywhere | kept (merged 12-05) | against the L40S GPU engine (0.18-0.21 s from device memory), a whole SPR node now takes 0.141-0.144 s for K562 vs the rest |
| Deeper prefetch again, on the quiet Zen 4 node: every line of the row's expected part in this block (row length left x the block's share of the remaining entries, up to 32 lines), the first 8 lines into L1 and the rest (a) into L1 too or (b) into L2 only (`prefetcht2`) | 1 thread, 3 rounds alternated: (a) Fat copy 0.90 → 0.95-0.96 s, K562 OVR 4.30 → 4.58 s; (b) 0.90 / 4.29-4.30 s, no change | dropped | (a) repeats the plane-node finding, so deep L1 prefetch hurts; (b) changes nothing, so the reads are not waiting for lack of prefetch either |
| Hardware counters (the plane node's Rome has them; the dev node's perf does not): cycles and instructions per function, Fat, 1 thread | copy: 30 instructions per stored value at 1.95 per cycle; count: 2.70 per cycle; pass 0: 1.66 | diagnosis | the copy is limited by its instruction count as much as by memory: the level alone took about 16 instructions with two range branches and a flag-based fix-up for small nonzero values |
| Branch-free level with SSE2 intrinsics (`level_fast`): x·lpu + 0.5 (same two roundings), max with 1.0 masked by x ≠ 0, one `cvttsd2si`; the checks become the running minimum of x and the highest level (NaN and infinity convert to 2^63); if either is out of range, the exact `level_of` re-reads the included rows to name the error | same bytes (Fat, tests incl. the NaN, negative and too-large errors, every CPU build). Rome counters, 2 runs each: copy instructions 14.6 → 10.85 G (−26 %), cycles 7.53 → 6.29 G (−16 %). Zen 4 dev node, 3 rounds alternated: Fat copy 0.90 → 0.87-0.88 s, K562 OVR copy 4.29-4.31 → 4.16-4.17 s (−3 %). Rome plane node, 1 thread, 3 rounds alternated: Fat copy 1.11-1.15 → 0.93-0.94 s (−17 %, total 2.13-2.19 → 1.95 s), K562 OVR copy 6.4-7.6 → 4.9-5.3 s (total 9.7-10.8 → 8.2-8.5 s) | kept | written in plain C++ the same function compiled to branches (GCC keeps `?:` on doubles as branches without fast-math); the intrinsics pin the instructions. Zen 4's wider core ran the old code better, so its gain is smaller |
| Levels of 8 values at once, in GCC generic vectors of 8 doubles (64 bytes) on every build: while the 8th value of the row is still in the block, convert, scale, clamp (NaN and +inf to MAX_LEVEL + 2, so the highest level still catches them) and truncate 8 levels in vectors, then store them one by one; the row's last values in the block go one by one as before | same bytes. Zen 4 dev node, 1 thread, 3 rounds alternated: Fat copy 0.87 → 0.71-0.72 s (total 1.58 → 1.42-1.43 s), K562 OVR copy 4.23 → 3.51-3.52 s (total 6.86 → 6.14-6.17 s). Rome plane node: Fat copy 0.90-0.91 → 1.66-1.68 s, K562 OVR copy 5.0-5.5 → 8.4-8.9 s | changed (next row) | Rome has no 512-bit vectors: GCC turned each 8-double operation into scalar ones (`vmaxsd`, `vucomisd` + `cmov`), wrote the halves to the stack with 8-byte stores and read them back as 32-byte loads, a store-forwarding stall per vector |
| The same with the CPU's own vector width: 8 doubles with AVX-512 (skx, znver4, x86-64-v4), two steps of 4 with AVX (znver2, x86-64-v3); the baseline build keeps the one-by-one loop | same bytes (Fat; tests on Rome, every runnable build). Zen 4 dev node, 3 rounds alternated: Fat copy 0.87 → 0.72 s (total 1.58 → 1.43 s, −10 %), K562 OVR copy 4.16-4.19 → 3.44-3.49 s (total 6.71-6.74 → 5.98-6.04 s, −11 %). Rome plane node, 3 rounds alternated: Fat copy 0.90-0.92 → 0.81 s (total 1.88-1.92 → 1.80-1.81 s); K562 OVR too noisy there (4.75-5.63 against 4.27-6.19 s), so counters, 2 runs each: K562 OVR copy instructions 25.3-25.4 → 14.6-14.7 G (−42 %), cycles 15.0-15.2 → 13.0-13.1 G (−13 %) | kept | the level of a value now costs about 2 instructions instead of 9; what is left per value is the store into the stream (load the index, load and bump the gene's write head, store) and the loop. At 13 instructions per value and 1.1 per cycle on Rome the copy now waits on memory more than on instructions |
| Ablation, timing only (wrong output): every store into the stream goes to the same 4 KB (`s[f & 2047]`, stream zeroed so counting stays in range) | 1 thread, 2 rounds alternated. Zen 4 dev node: Fat copy 0.71-0.72 → 0.43 s (−40 %), K562 OVR 3.55 → 2.36-2.39 s (−33 %). Rome plane node: Fat 0.82 → 0.47-0.49 s (−42 %), K562 5.05-5.12 → 2.9-3.6 s | diagnosis | a third to 40 % of the copy is the stores: a block has 600 (K562) to 3,600 (Fat) write heads, one 64-byte line each, more than the 32 KB L1 holds next to the read streams, so a store often finds its line gone to L2. Smaller blocks would fit the heads only at about 18 values per row and block on Fat |
| Prefetch for writing (`prefetchw`) the stream lines of the 8 values D positions ahead, when those 8 are still in the row's block (else none) | same bytes (Fat; tests). Zen 4 dev node, 1 thread, 2 + 2 rounds alternated: Fat copy 0.71-0.72 → D 8: 0.70-0.71, D 16: 0.67-0.68, D 32: 0.645-0.658, D 48: 0.654-0.665, D 64: 0.67 s; K562 OVR copy 3.42-3.50 → 3.37-3.42 / 3.27 / 3.13-3.20 / 3.23 / 3.26 s. Rome wall times too noisy that hour (load 18; one K562 run 21.5 s); Rome counters, 2 runs each, K562 OVR copy: cycles 12.9-13.0 → D 32: 11.8-12.0 G, D 64: 11.9 G (−8 %), instructions 14.5-14.7 → 18.8 / 18.3 G | kept, D = 32 (`ED_PW`) | the stores' L2 trips now overlap; 27 % more instructions are free while the loop waits on memory. It wins back about a quarter of what the ablation above showed. A segment's last 32 values get no prefetch |

| Sub-blocks within a block (12-05, `cpu-subblock`, `ECA_DEG_SBG`/`ECA_DEG_RB`): batches of RB rows taken through the block's genes in SBG-gene parts in turn, so a part's write heads (143 of K562's 570 at SBG 143) stay in L1 while the batch's segments stay in L2 (the row data still read once) | same bytes (every setting; tests with SBG 3/5/17). Milan dev node (EPYC 7543P), K562 OVR, 1 thread, one process, 3 rounds alternated: copy off 4.22-4.78 s; 2 parts (SBG 285) 4.19-4.74; 4 parts 4.48-5.15 (RB 32), 4.63-4.82 (RB 64), 4.65-4.83 (RB 16); 8 parts 5.22-5.38 | dropped | no gain with 2 parts, losses with more: fewer write heads in L1 do not make the stores cheaper. What the store ablation removed was likely the stream's new lines (the block's stream is 150 MB, so each head's next line is a read-for-ownership from memory whatever the number of heads); each extra part adds a row segment start (cursor, bounds, a short vector loop) |
| Prefetch for writing from the store itself (12-05, `ECA_DEG_PWX`): each store prefetches its gene's stream `ED_PW` = 32 values on (the line after the one just written), instead of the lookahead that loaded the index and the write head of the value 32 positions ahead | same bytes (K562 OVR and OVO, Fat; every setting). Milan dev node, 3 rounds alternated: K562 OVR copy 1 thread 3.98-4.38 → 3.39-3.97 s, 4 threads 1.16-1.28 → 1.07-1.10; Fat 0.79-0.87 → 0.72-0.79 and 0.25-0.28 → 0.22-0.26 (a second job: K562 OVR 1 thread 4.63 → 3.72, 3 threads 1.65 → 1.42, OVO 4 threads 1.29 → 1.12). Zen 4 dev node (quiet): K562 OVR 3.209 → 3.108 s and 0.834 → 0.805; Fat 0.678 → 0.666 and 0.185 → 0.180. Two lines on (64 values): no better. No write prefetch at all: 3.50 / 0.914 s. Rome (16 cores of a shared node, job 54841344): K562 OVR copy 1 thread 3.56 → 3.19-3.21 s (call 6.65 → 6.29), 8 threads 0.51 → 0.445-0.450, 16 threads 0.316-0.322 → 0.283-0.297; Fat 8 threads 0.117-0.124 → 0.107-0.114. Sapphire Rapids, 64 threads: 0.116-0.118 → 0.109-0.112 s, with the row prefetch at 16 lines 0.106-0.110 → 0.095-0.098. The committed build against main (`ED_PW` a constant; separate processes alternated, Zen 4 dev node, `psm/ab_build.sh`): K562 OVR copy 1 thread 3.149-3.152 → 2.988-2.992 s (call 5.83 → 5.67), 4 threads 0.825 → 0.775-0.778 (1.53 → 1.48); tests pass, z the same bytes at both thread counts | kept | the lookahead took four instructions per value (an index load, a write-head load, the address, the prefetch) and a branch per 8; the store's own address is already there, so the prefetch is one instruction, and it asks for each line about as early (32 values of that gene ahead) |
| Each thread copying into a region of its own (12-05, `ECA_DEG_TM`): gene-major within the region, first touched by its thread and so on its NUMA node; the count gathers a gene's pieces, one per thread, into a buffer first | same bytes (K562 OVR 1/3/4 threads, OVO 4, Fat 3/4). Milan dev node (one NUMA node): copy unchanged, count +1-3 % (the gather). Sapphire Rapids, 64 threads over two sockets: 0.199-0.200 → 0.206-0.208 s; with both prefetches 0.176 → 0.184-0.190 s | dropped | the copy does not wait on remote writes (32 threads on one socket copy as fast as 32 over two, below); the gather only adds |
Cost of the copy at 1 thread before the branch-free level: about 5 ns per stored value on the shared plane node
(K562 5.9 s for 1.12 G), 3.8 ns on the quiet Zen 4 node (4.3 s). A timer-sampled perf profile (Zen 4 dev node, no
hardware counters there) puts 43 % of the copy loop's samples just after the store into the stream and 10 % on the
row prefetch, which first suggested memory waits. Write-combining, huge pages and deeper prefetch then changed
little or nothing, and the Rome counters showed 30 instructions per value at 1.95 per cycle: the loop is limited by
its instruction count about as much as by memory. The branch-free level (last row of the table) took the copy to
about 22 instructions per value, and the vector levels (the two rows after it) to about 13. Pass 0, which only
counts indices, takes 0.8 ns per value against the copy's 3.6 ns before the vector levels and 3.1 ns after (Zen 4).

## Pass 0 (entries per chunk and gene)

| Experiment | Result | Verdict | Why |
|---|---|---|---|
| Each row checked strictly increasing in one vector loop first, then only its first and last index against the range; the counting loop has no checks (9ede070) | K562 1 thread: 1.46 → 1.34 s (alternated twice); Fat 0.30 → 0.25 s | kept | the per-value range and order branches leave the counting loop |
| Pass 0's counts in 16-bit counters (half the table: K562's 8,563 genes in 17 KB, inside L1 next to the index stream; added to the 32-bit counts every 65,534 rows) and/or the row PF positions ahead prefetched as in the copy (`ECA_DEG_P0`, 12-05) | same bytes (K562 OVR, Fat round, 1 and 4 threads; tests). Milan dev node, 3 rounds alternated, pass 0: K562 1 thread off 0.88-1.19 s, u16 0.96-1.02, prefetch 0.81-0.97, both 0.82-0.88; 4 threads 0.26-0.27 / 0.26-0.31 / 0.24-0.27 / 0.24-0.26; Fat 1 thread 0.20-0.24 / 0.20-0.24 / 0.19-0.23 / 0.19-0.23 | dropped | inside the noise: the counts already stay in L1 enough, and each 14 KB row is long enough for the hardware prefetcher; at most 0.05-0.1 s of K562's 6.5-7.5 s |

## Count phase (the per-gene kernel)

| Experiment | Result | Verdict | Why |
|---|---|---|---|
| Two kernels per gene: walk the entries, or one histogram per group and loops over levels (vectorize); chosen by estimated cost; `ECA_DEG_MODE` forces one (d80ec31) | Fat r1.0 both views, 1 thread: count 1.84 → 0.77 s; same bytes in every mode | kept | dense genes (Fat: 7,958 genes with ≥ 10k values hold 205 M of 242 M) do better per level than per entry; sparse genes the other way |
| Weight of a level step against an entry step in the choice, `COUNT_WEIGHT`/8 | count (r1.0 / r2.0): 1/8 0.86/1.27 s, 2/8 0.77/1.11, 4/8 0.82/1.19, 8/8 1.13/1.81, 16/8 2.01/2.38 | kept 2/8 | a vectorized level step is about a quarter of a scalar entry step; tuned on Rome only |
| Reference-set jobs: one walk over the target's entries adds U, nonzero count, level sum and its level histogram; tie term updated from that histogram with int64 differences when N < 2^21 (7198d3d) | K562 OVO 1 thread: count about 8.0 → 3.7 s (total 18.3 → 12.6 s together with the block-size change) | kept | was two walks plus 128-bit tie arithmetic per comparison; 2,057 comparisons against one control repeat this per gene |
| Tie term added while walking: a level's t^3 - t grows by 3x(x + 1) when its pooled count goes from x to x + 1, so the second walk only clears the target's counts (no cubes per value); N < 2^21 | Zen 4 dev node, 1 thread, 3 rounds alternated: K562 OVO count 4.58 → 2.87 s (total 9.87 → 8.15 s); Fat locals count 0.45/0.64 → 0.45/0.63 s | kept | an integer identity, same bytes; Fat's locals mostly take the counting kernel, which this does not touch |
| Epoch-tagged level counts for the reference-set walks (12-05, `ECA_DEG_EPOCH`): each level's count carries the job number in its upper 32 bits (`hs[l] = ep << 32 \| count`, reset only when the number wraps), a count from an older job reads as 0, so the clearing walk goes | same bytes (K562 OVO hash identical). Milan dev node (EPYC 7543P), K562 OVO, one process, 3 rounds alternated: 1 thread count 2.49-2.50 → 4.84-5.08 s, 4 threads 0.64-0.65 → 1.24-1.25 s | dropped | twice as slow: the clearing walk is a cheap store per entry, while the epoch adds to every walking step a 64-bit load, a compare and a select on a table twice as wide; the walk is bound by that dependent read-modify-write, not by the number of passes |
| Profile of the count phase, Rome counters (cycles sampled per instruction), K562 OVR, 1 thread: 6.2 G cycles in all | 39 % the comparisons' walks (`u2 += w[l]` per entry), 29 % the gene's histogram (`h[s[e]]++`), 16 % on the z-score's divisions and square root, 6.5 % the gene's highest level (a pass over the stream) | diagnosis | about 5.5 cycles per stored value over all steps; no single step is large |
| z-scores of a gene in one loop after its comparisons: `put` keeps the numerator, n_a n_r q and 3N(N−1) per comparison, then one (vectorized) loop divides, takes the roots and divides, so the chains of different comparisons overlap; same operations, same bytes | same bytes (Fat; tests). Zen 4 dev node, 1 thread, 3 rounds alternated: K562 OVR count 1.657-1.662 → 1.680-1.688 s (+1.4 %), Fat count 0.508-0.516 → 0.510-0.517 s. Rome counters, 2 runs each, K562 OVR count cycles 6.29-6.30 → 7.32 / 6.18 G | dropped | no gain: the 16 % on the divisions was sampling skid, or the out-of-order core already overlapped one comparison's z with the next comparison's walk; the extra stores of three doubles per comparison cost a little |
| Two histograms in turn for the gene's histogram (`h[s[e]]++`, `h2[s[e+1]]++`, added at the end), so a run of equal levels does not wait on one counter | same bytes (Fat; tests). Zen 4 dev node, 1 thread, 3 rounds alternated: K562 OVR count 1.656-1.663 → 1.661-1.662 s, Fat 0.511-0.517 → 0.512-0.522 s. Rome counters, 2 runs each: K562 OVR count cycles 6.30-6.32 → 6.19 G (−2 %), instructions −10 % | dropped | runs of equal levels are rare in a gene's stream (groups of cells in turn, values spread by the library sizes), so there was little waiting to remove |
| Feasibility of a bucketed stream before rewriting (the copy would write 32 genes per bucket into one stream, entry = level << 5 \| gene in bucket, so a block has 20-110 write heads that stay in L1; counting would then work per bucket with 128 KB tables indexed by the entry). Stand-alone benchmark (`mb/bucket.cpp` in the run directory), K562-like data: 310k cells in 2,000 groups, 32 genes, 34 % nonzero | per gene (today's kernels) against per bucket, histogram + weights + walk of every group: Rome 1.51-1.56 → 2.38 ns per value (histogram 0.93 of it); Zen 4 1.54 → 2.11-2.14 ns. With gene << 10 \| level the bucket histogram took 3.4 ns per value | not built | counting gets 0.6-0.8 ns per value slower (32 accumulators updated through memory, tables in L2), about what the copy could gain (≤ 0.7 ns on Zen 4 and ~1.2 ns on Rome per the store ablation, less the write prefetch already kept). The gene << 10 packing put a row's consecutive values 4 KB apart in the table: 4K aliasing between their loads and stores tripled the histogram's cost |
| Profile of the count phase on an MSP round (Fat both clusterings, globals and locals, one call), Rome counters, 1 thread: 6.16 G cycles; inner loops of `gene` | the counting mode's per-cluster histograms 22 %, the prefix weights 23 % (a scalar loop carrying the running count, with an `imul` for the level sum), the tie sums 20 % and the dot products about 15 % (both int64 products: AVX2 has no 64-bit multiply, so GCC builds each from three `vpmuludq` and shifts) | diagnosis | the locals make this profile: every reference set (a cluster's neighbours) gets its own weights, tie sum and dot product over all levels of every dense gene |
| Dot products as products of two 32-bit values (`mulw`: one `vpmuludq` a lane), and the cube of the tie sums from 32-bit halves | Rome, Fat both, 1 thread, 2 runs each: count cycles 6.16 → 6.56 G, instructions 16.4 → 17.6 G | changed (next row) | the dot product did get one multiply, but the level sum `l * hh[l]` did not (the level index is a 64-bit induction variable, GCC kept the full product), and the cube came out worse: GCC did not see the high halves were zero |
| One-multiply dot products, each cluster's level sum added while its histogram is built (no `l * hh[l]` per comparison); tie sums as before | same bytes (Fat at 1 and 3 threads; tests with every build forced). Count cycles 6.16 → 5.32-5.38 G, instructions 16.4 → 14.9 G | kept | — |
| Prefix weights four levels at a time in SSE2 (every build): the prefix of four in two shifted adds, then the running total; level sums of the reference sets and the universe come from the walks or the clusters' sums, so the weights loop has no multiply | same bytes. Count cycles 5.37 → 4.32-4.38 G (−19 %), instructions 14.9 → 12.1 G | kept | the running count was a one-add-per-level chain through a 9-instruction loop; now one add and one shuffle per four levels |
| Tie sums in doubles when N < 2^17 (`#pragma omp simd reduction`, so they vectorize): every cube and every partial sum is an integer below 2^51, exact in any order; int64 as before from 2^17 to 2^21 cells, 128-bit above | same bytes. Count cycles 4.33 → 3.78-3.80 G (−13 %), instructions 12.1 → 10.6 G | kept | two `vmulpd` per four levels instead of about fifteen integer instructions |
| The three rows above together, Rome wall times, 3 rounds alternated with 2ed096a | Fat both: 1 thread count 1.95-1.96 → 1.23-1.24 s, total 3.13-3.19 → 2.42-2.45 s (−23 %); 4 threads (one L3) count 0.49-0.50 → 0.31 s, total 0.79-0.81 → 0.62 s (−22 %). K562 OVR and OVO count cycles unchanged (6.37 / 10.53 G): 2,058 groups put most genes in the walking mode and N = 310,385 is above 2^17. K562 OVR and OVO outputs identical at 4 threads | kept | the gain is where eca-rsi spends its DEG time: MSP and zoom-in rounds with globals and locals on tens of clusters |
| The same on the other CPUs, Fat both, 3 rounds alternated with 2ed096a | Skylake-SP (skx; quiet session node, threads on one socket): 1 thread count 2.26-2.28 → 1.74-1.76 s, total 3.80-3.96 → 3.29-3.41 s (−13 %); 4 threads total 1.01-1.04 → 0.87-0.89 s. Zen 4 (dev node): 1 thread count 1.33-1.35 → 1.12-1.13 s, total 2.21-2.23 → 1.98-2.00 s (−10 %); 4 threads 0.58 → 0.53 s | kept | AVX-512 has a 64-bit multiply (`vpmullq`), so the products gained less there; the prefix weights and the double cubes gain everywhere. What is left of the count phase on Skylake: the per-cluster histograms (`hh[l]++`) about 40 % of `gene`, everything over levels 25 % |
| The z's u128 → double without libgcc's `__floatuntidf` (12-05, proposed by the design review): `u128d(q)` converts through uint64 when the high half is 0 (N < 2.6 M rows), the libgcc call stays for larger q. Both conversions round correctly, so the same double. Milan dev node, builds alternated as processes (`p-z/ab.sh`), on cpu-blocks | count K562 OVR 1 thread 1.790-1.798 → 1.570-1.578 s (−12 %), OVO 1 thread 2.52-2.54 → 2.41-2.47, OVO 4 threads 0.638-0.649 → 0.609-0.625 s; same hashes | kept | the call sat in `put` for every comparison (17.6 M for K562 OVR) and made the compiler spill around it; OVR spends more of its count in `put` than OVO |

## Result table

| Experiment | Result | Verdict | Why |
|---|---|---|---|
| Tiles of 8 comparisons copied to contiguous columns before sorting (z is gene-major) | K562 OVR, 2,057 comparisons, 1 thread: 1.49 → 1.43 s | kept (small) | the strided reads were not the main cost |
| Microbenchmark per comparison (8,563 genes) | partial_sort top 50: 0.04 ms; full sort of \|z\| for BH: 0.51 ms; erfc + suffix minimum: 0.13 ms | diagnosis | the BH sort dominates |
| \|z\| sorted by LSD radix on the double's bit pattern (non-negative: bit order = value order), 11-bit digits, digits equal for all values skipped | 6 passes: 0.15 ms; 3 passes (top 33 bits) + insertion finish: 0.08-0.10 ms; against 0.46 ms std::sort; same order | kept, 4 passes (bits 20-63) + insertion finish (4b4c4e3) | insertion finishes any input correctly; after 44 sorted bits it only moves values that agree to 2^-32 relative without being equal, so its work grows only with such near-ties, which z values do not have in numbers |
| erfc skipped at z = 0 (p = 1) and inside tie blocks of \|z\| | part of 4b4c4e3 | kept | neither can lower the running BH minimum |
| All of the above | table 1.43 → 0.52 s, identical | | |

## Per-CPU tuning

The copy's prefetch rows and lines and the counting weight are run-time settings (`ECA_DEG_PF`, `ECA_DEG_PL`,
`ECA_DEG_CW`; 0 = the build's value `ED_PF`, `ED_PL`, `COUNT_WEIGHT`), so one build can be swept on every CPU
(`bench/tune.py`, `bench/job_tune.sh`): PF 4/8/16 x PL 4/8/16, CW 1/2/3/4/6, block 2^25..2^28, on Fat (one MSP round)
and K562 (OVR, OVO), at 1 thread and every core, 3 rounds in turns, on a whole node. Values that differ from
Rome's go into `setup.py` as per-build macros.

**Rome (EPYC 7502, 32 cores, znver2; job 54648642, 12-04):** medians of 3.

| | Fat MSP round | K562 OVR | K562 OVO |
|---|---|---|---|
| defaults, 1 thread | 2.13 s | 8.51 s | 10.27 s |
| defaults, 32 threads | 0.12 s (17.6x) | 0.43 s (19.8x) | 0.49 s (21x) |
| prefetch PF 4/8/16 x PL 4/8 | within 1 % | within 1 % | within 1 % |
| PL 16 | +3 % | +4 % | +3 % |
| CW 1 / 2-4 / 6 (1 thread) | +4 % / best / +5 % | +9 % / best / same | +9 % / best / same |
| block 2^25 / 2^26 / 2^27 / 2^28 (1 thread) | 2.10 / 2.17 / 2.53 / 3.21 s | 9.25 / 8.55 / 8.32 / 8.40 s | 11.01 / 10.32 / 10.09 / 10.16 s |

The defaults (PF 8, PL 8, CW 2) are the best setting or within noise of it. The block optimum of both data sets
is about 420 values per row (Fat 2^25, K562 2^27) against the rule's 256: 2 % at 1 thread, nothing at 32
threads, for 50 % more copy buffer (K562 159 → 240 MB); the rule stays. Earlier "8 threads only 4.3x" on the
shared plane node was the node, not the engine.

**Skylake-SP (Xeon Gold 5118, 2 x 12 cores, skx; job 54648645, 12-04):** defaults 1 thread / 24 threads: Fat
2.32 / 0.20 s (11.5x), K562 OVR 9.9 / 0.70 s (14x), OVO 11.8 / 0.79 s (15x). The noise is about ±3 % ("CW 2" is
the default setting and came out −2.6 % to +0.4 % from it). Nothing beats the defaults beyond that: PL 4 is 2-3 %
faster on K562 but 5 % slower on Fat at 24 threads. The same settings lose as on Rome (PL 16, CW 1: 6-18 %), and
large blocks lose more (2^28: +70-90 % on Fat; 1 MB L2). Defaults kept. Per core the scaling is like Rome's
(about 60 % of linear).

**Which build on which CPU (12-04 night, `archab.sh` / `archab2.sh` in the run directory: one process per run, 1
thread, builds alternated).** The whole-node job on Skylake (54755753, with `ARCHES=avx2`) had the AVX2 build ahead
of the Skylake one (K562 OVR 1 thread 9.4-9.7 against 12.9-13.8 s, 24 threads 0.86 against 1.02 s); checked:

| CPU, data | Builds | 1 thread total (copy, count), s | Verdict | Why |
|---|---|---|---|---|
| Skylake-SP (Gold 5118, session node, loaded), K562 OVR, 3 rounds | skx / avx2 | 10.5-11.1 (6.4-6.8, 2.8-3.0) / 9.4-9.8 (5.6-5.7, 2.5-2.9) | — | the copy |
| same, 3 more rounds, with skx whose copy uses 4 doubles (`-DED_VW256`, `vw4/`) | skx / avx2 / skx 256-bit copy | 11.3-11.6 (6.9-7.1, 3.0-3.2) / 10.0-10.1 (5.9, 2.8-3.0) / 10.2-10.6 (5.9-6.1, 3.0-3.2) | skx build dropped, Skylake-SP gets the avx2 build | the 512-bit levels in the copy (8 doubles a step) cost 17-20 %: on this CPU 512-bit instructions lower the core clock (AVX-512 licence) for the whole loop, and the copy waits on memory anyway. With 256-bit vectors skx only equals avx2 (its count is about 5 % slower: `-march=skylake-avx512` uses AVX-512 elsewhere too), so a build of its own buys nothing |
| same, Fat both clusterings, 6 rounds | skx / avx2 / skx 256-bit copy | 3.1-3.4 / 3.0-3.4 / 3.2-3.3 | — | inside the noise of the loaded node |
| Zen 4 (EPYC 8224P, dev node), 2 rounds | znver4 / avx2 / avx512 | K562 OVR 5.90-5.91 (count 1.80) / 6.20 (2.06) / 5.89 (1.78); Fat 1.80 / 1.81-1.83 / 1.81 | znver4 kept | AVX-512 helps the count on Zen 4 (its 512-bit units do not lower the clock); znver4 and the generic AVX-512 build are equal |

**Zen 4 Siena (EPYC 8224P, 24 cores, znver4; job 54768633, 12-05, snapshot 2955af4):** the defaults (the "CW 2"
setting) at 1 thread / 24 threads: Fat 1.27 / 0.107 s (11.9x), K562 OVR 5.96 / 0.42 s (14.2x), OVO 7.09 / 0.47 s
(15x). Prefetch within 1.5 % (PL 4: 0.3-1.5 % faster at 1 thread, 1-2 % slower at 24; PL 16 3-4 % slower); CW 1 3.4 %
faster on OVO at 1 thread, 2-3 % slower elsewhere. Larger blocks help more than on Rome at 1 thread: Fat 2^26
1.21 s (−5 %), K562 OVR 2^28 5.48 s (−8 %, a 512 MB buffer against the rule's 159 MB), OVO 2^28 6.63 s (−6.6 %);
at 24 threads 2^25 / 2^27 are 1-3.5 % faster and 2^28 slower. Defaults kept: the block gain costs 2-3x the copy
buffer and shrinks with threads. (The first Siena job, 54648644 on sh04-01n27, measured nothing: its file system
stalled the test suite for 80 min.)

Whole-node benchmark of the same snapshot (job 54768631): K562 OVR 6.39 / 0.95 / 0.45 s at 1 / 8 / 24 threads,
OVO 7.52 / 1.10 / 0.50 s, 0.56 GB above the input; Fat r1.0 round 1.33 / 0.21 / 0.12 s, r2.0 1.52 / 0.25 / 0.13 s.
Both Fat clusterings in one call against two calls: 1.80 against 2.69 s at 1 thread, 0.29 against 0.43 s at 8,
0.14-0.17 against 0.22-0.28 s at 24; same bytes.

## Memory for speed

What extra memory could buy, measured where possible (Fat: 242 M stored values, CSR input 1.94 GB).

| Memory | Speed | Measurement | Verdict |
|---|---|---|---|
| Larger copy buffer (blocks) | Rome, 1 thread: Fat best at 2^25 (64 MB, 2.10 s against 2.13 s by the default rule), slower above (2^27: 2.53 s); K562 2^27 (256 MB) 2 % faster than the rule's 159 MB, 2^28 slower; at 32 threads no difference | tuning job 54648642 (Per-CPU tuning) | the rule stays: more buffer buys at most 2 % |
| A cache of the whole transposed matrix in cell order, any grouping: level (u16) + row (u32) per value, 6 bytes, 75 % of the CSR input (Fat 1.45 GB; peak 3.33 GB with the input) | a call from the cache: per gene a histogram pass and a pass of per-group sums, the group looked up per value. Rome, 1 thread, Fat every group against the rest: r1.0 1.25 → 0.93 s, r2.0 1.31 → 0.72 s (1.3-1.8x); building the cache (a plain transpose) 5.3 s | `mb/cache.cpp` in the run directory; z identical to the engine's for both clusterings | not built: a hit is not much faster than a whole call, because looking up each value's group costs about what the copy saves. A transposition shared by both clusterings in one call (no memory) does better: pass 0 + copy once, 0.25 + 0.74 + 0.26 + 0.31 = 1.56 s for both against 2.56 s in two calls |
| A cache of the engine's own stream for one grouping (2 bytes per value, 25 % of the input, Fat 0.48 GB) | a hit runs only the count phase: Fat 0.26-0.31 of 1.25-1.31 s (4-5x) | from the phase times | not built: eca-rsi puts all comparisons of a clustering into one call, so a second call with the same grouping is rare (check_deg runs in another process) |

## Several groupings in one call

An MSP round tests two clusterings of the same cells (globals and locals of each); zoom-in tests one clustering per
lineage. With `codes` as a cells x K array the engine reads the matrix once for all of them: rows are ordered by
their joint group (the distinct combination of their clusters, lexicographic), so each cluster of each grouping is
a set of runs in a gene's stream. Each result is the bytes of a call with its column alone (`tests/test_groupings.py`;
Fat both clusterings, `bench/groupings.py`). Fat's two clusterings make 116 joint groups (r1.0: 4.1 per cluster,
r2.0: 2.6).

| Experiment | Result | Verdict | Why |
|---|---|---|---|
| First design: each comparison tests a set of joint groups against the rest of its grouping's rows (a universe, a set of joint groups) or a set of joint groups; one walk-or-count choice per gene for all groupings; counting keeps one histogram per joint group and sums them per target, universe and reference | same bytes. Rome plane node (load 38-47), Fat both clusterings, 1 thread: two calls 4.0-4.3 s, one call 3.2-3.4 s; count phase 2.15-2.33 s against 0.76 + 1.09-1.15 s in the two calls | changed (next row) | pass 0 and the copy run once, but counting got 15-25 % dearer: per dense gene 116 histograms instead of 28 or 45, and each target and reference summed from several of them (about 2x the level steps of the two calls together) |
| Per grouping: its clusters are sets of joint groups; per gene and grouping the cheaper of walking and counting; counting builds one histogram per cluster of the grouping from its runs, so the reference and target sums are those of a single call; groupings of every included row share one whole-stream histogram per gene | same bytes. Rome plane node (load 6), 1 thread: count, two calls against one call: vs rest 0.26 + 0.31-0.33 → 0.56-0.59 s, vs neighbours 0.65-0.67 + 0.94 → 1.71 s, both 0.77 + 1.10-1.12 → 1.99-2.01 s | changed (next row) | the rest comparisons now gain from the shared histogram; the neighbour comparisons still cost 6 % more: a cluster is 2.6-4.1 runs, and each run costs a loop start in every walk (target, reference, clearing) |
| Adjacent joint groups merged into one run (a cluster is a list of group ranges) | same bytes. Rome plane node (load 4-5), 1 thread, 3 rounds alternated with the row above: count of one call: vs rest 0.56-0.59 → 0.54-0.55 s, vs neighbours 1.71 → 1.63-1.66 s, both 1.99-2.01 → 1.90-1.95 s, against 1.88-1.90 s for the two calls together | kept | in lexicographic order the first grouping's clusters are contiguous, so they are one run again as in a call of their own; the second grouping keeps 2.6 runs per cluster |
| Zen 4 dev node (quiet), the kept design so far: Fat both clusterings, 1 thread, 3 rounds | two calls 2.99-3.00 s, one call 2.18-2.21 s (−27 %); 4 threads 0.82 → 0.59-0.60 s (−28 %); count of one call 1.29-1.32 s against 0.52 + 0.74-0.75 s | — | pass 0 and the copy once; counting as in the two calls |
| The cost to a single grouping (the 1-D path now walks a cluster's run list): Zen 4, 1 thread, 3 rounds alternated with main (c3edd2c), count phase | Fat 0.513-0.519 → 0.531-0.537 s, K562 OVR 1.655-1.657 → 1.699-1.702 s, K562 OVO (2,057 comparisons against the control) 2.79 → 3.10-3.11 s (+11 %). Rome counters, OVO count: cycles 10.40-10.47 → 10.72-10.78 G, instructions 31.6 → 32.9 G | to fix (rows below) | — |
| A branch per cluster: a single run goes straight to its two group bounds (`lo`, `hi`) | Rome OVO count cycles 11.24 G (worse); Zen 4 OVO 3.08 s | dropped | the duplicated inner loop behind a runtime branch made the code worse, not better |
| The kernels as templates on "every cluster of this grouping is one run" (a single grouping, and the first of several), no runtime branch | Zen 4: Fat 0.525-0.530, OVR 1.664-1.666, OVO 3.05 s; Rome OVO instructions still 33.0 G | changed (next row) | the hot loop itself had changed: Rome disassembly showed the vs-reference walk reloading the stream's base from the stack for every value (an index plus a base, one register too many next to the lambda's accumulators): 2 more instructions per value, 1.1 G values |
| Walk the runs with a pointer (`for (; p != pe; ++p)`) instead of an index into the stream | same bytes; the Zen 4 walk loop is again main's 20 instructions with no stack access. Zen 4, 3 rounds alternated with main, count (total): Fat 0.521-0.526 against 0.513-0.523 s (1.376-1.381 against 1.369-1.378 s), K562 OVR 1.670-1.678 against 1.655-1.658 s (5.71-5.76 against 5.71-5.73 s), OVO 2.88-2.92 against 2.79-2.82 s (6.94-6.97 against 6.84-6.89 s). Rome OVO count: instructions 32.04-32.08 against 31.6 G, cycles 10.60-10.71 against 10.43-10.44 G | kept | a single grouping now costs +0.3 % (Fat, OVR) to +1.4 % (OVO) of a call, against −27 % for two groupings in one call |
| Each comparison keeps its cluster's run bounds (one lookup less per target and gene) | same bytes. Zen 4, 3 rounds alternated: OVO count 2.98-3.00 s against 2.88-2.91 s for the row above; Fat and OVR unchanged | dropped | slower, not faster: at this size the remaining differences are the compiler's code layout (a semantically equal rewrite of one line in the cost estimate changed 816 instructions of the Zen 4 build), which moves OVO by 3-7 % either way |

## Copy across L3 domains (threads)

K562's copy scales badly with threads while Fat's does not. Zen 4 dev node, 3 rounds: Fat copy 0.655 → 0.344 →
0.180 s at 1 / 2 / 4 threads, K562 OVR 3.18 → 2.25-2.43 → 1.21-1.27 s. An experiment build timed each thread's
copy per block (from its own start to its end; the block waits for the slowest).

| Experiment | Result | Verdict | Why |
|---|---|---|---|
| Per-thread copy times, Zen 4 dev node, job CPUs 4-5 and 8-9 (two L3s; one NUMA domain), K562 OVR | 1 thread 0.221 s per block; 2 threads: thread 0 0.112-0.124, thread 1 0.135-0.151 s; 4 threads (bound close): thread 2 0.077-0.085, the others 0.058-0.066 s | diagnosis | not the data: chunks hold equal entries, and the slow thread is the one whose chunk follows an L3 boundary |
| OpenMP places, same job, 2 threads | in one L3 ({4},{5} or {8},{9}): 0.115 / 0.120-0.124 s per block; across ({4},{8}, {8},{4}, {5},{9}, {9},{5}): the second chunk 0.140-0.165 against 0.113-0.119 s, copy 2.35-2.39 against 1.76 s | diagnosis | the second chunk is slow on whichever L3 it runs; with one NUMA domain memory placement is not it |
| 4 threads in one L3 (another Zen 4 job, CPUs 19-21 and 23) | copy 0.93 s against 1.21-1.27 s spread over two L3s | — | same effect |
| Rome plane node (4 cores per L3, two NUMA domains, CPUs 9-15 in NUMA 0) | 2 threads in one L3 ({12},{13}): copy 2.10 s; across ({12},{9}): 2.34 s, second chunk 0.140-0.154 against 0.137-0.139 s per block | diagnosis | the same effect, smaller: +5-10 % instead of +30-50 % |
| Chunks handed out in reverse (thread 0, the master, copies the last chunk), Rome {12},{9} | the master, now copying chunk 1, is the slow one: 0.142-0.155 against 0.134-0.147 s | diagnosis | the slowness follows the chunk, not the thread or its CPU |
| Each thread's write heads (`fill`, the per-gene positions bumped by every store) on cache lines of their own: base aligned to 64 bytes, each thread's array rounded to whole lines plus one spare line (before: `maxg` entries per thread from malloc's 16-byte alignment) | Rome, 3 rounds alternated: 6 threads over two L3s copy 0.84-0.89 → 0.79-0.83 s, the threads 0.051-0.054 s (before: chunk 3 0.056-0.060); 2 threads across 2.28-2.32 → 2.10-2.21 s; in one L3 2.14-2.20 → 2.06-2.14 s. Zen 4, 4 threads in one L3: 0.93 → 0.90 s | kept (rows below) | — |
| Which part of it matters, Rome, 2 threads across, 3 rounds alternated | copy: before 2.34-2.42 s; aligned + spare line 2.14-2.26; aligned, no spare line 2.17-2.34; spare line, malloc's alignment 2.23-2.24 | — | the spare line does most of it, though the layout alone explains nothing: in 14 of K562's 15 blocks a thread's heads (572-643 genes) end lines before the next thread's begin (`maxg` 660 apart), so the old layout shared no line either. Not the stream either: two chunks' write heads in it never share a line (every K562 gene has at least 14,586 values) |
| The spare-line layout in the engine (069494a), Rome, 3 rounds alternated with 3fc284f | same bytes (Fat at 1, 3, 4 threads; tests). Copy: 2 threads across 2.27 → 2.05-2.14 s; 4 threads across 1.18-1.27 → 1.16-1.17 s; 4 in one L3 1.12 → 1.07-1.10 s; 6 over two L3s 0.85 → 0.81-0.86 s (no change) | changed (rows below) | — |
| Counters per thread in the copy (Rome, 2 threads across; `perf record` per thread, `pthr.sh` in the run directory) | demand fills by source the same for both threads and builds (L2 about 110 M, own L3 11 M, DRAM 3 M, another CCX's cache almost none; PMCx043). L2 requests to make a shared line writable (PMCx060 umask 0x08, ChangeToX), samples: the chunk after the boundary 172-195 against 31-37 for the chunk before (3fc284f), 53-55 against 24-26 with the spare line; in one L3 189 against 42. Cycles in the copy 5.1 against 4.8 G | diagnosis | the chunk after a boundary keeps finding its write-head lines shared before it stores: the core of the chunk before reads them. Its own heads live in L2 more than L1 (600 heads and the stream lines push them out), and its hardware prefetcher, running up from them, crosses into the next thread's array. In one L3 the upgrade is cheap; across L3s it is a probe of the other CCX. Only the thread after a boundary pays, which is why the slowness followed the chunk. A spare line only shortens the prefetcher's reach |
| Each thread's write heads on 4 KB pages of their own (prefetchers do not cross a page): base aligned to 4 KB, each thread's array rounded up to whole pages | upgrades 22 against 18 samples, cycles equal (46.1 against 45.9 k samples). Rome, 3 rounds alternated, 3fc284f → spare line → pages: copy 2 threads across 2.27-2.31 → 2.09-2.16 → 1.99-2.01 s (total 3.91-3.94 → 3.63-3.65 s, −7 %); 4 across 1.15-1.20 → 1.11-1.13 → 1.08-1.10 s; 6 over two L3s 0.82-0.83 → 0.80-0.81 → 0.80 s. Same bytes (Fat at 1, 2, 3, 4, 6 threads; tests) | kept | under 4 KB per thread more (K562 2.6 → 4 KB, Fat 14 → 16 KB). The general lesson: arrays that different threads write hard belong on different pages, not just different lines |
| The same for pass 0's per-thread counts (`cnt`, one count per gene and thread, bumped by every value; K562 34 KB per thread): pages of their own | same bytes (Fat at 1, 3, 4 threads; tests). Rome, 3 rounds alternated with the row above: pass 0 at 2 threads across 0.595-0.623 → 0.570-0.572 s, 4 across 0.307-0.320 → 0.291-0.301 s, 6 over two L3s 0.215-0.217 → 0.205-0.206 s (one noisy run aside); copy and count unchanged | kept | the same prefetcher crossing, smaller: pass 0 is a fifth of the copy, and its counts stay in L1 more |
| Zen 4 dev node across two L3s (job CPUs 15 and 16 in one, 23 in the other), K562 OVR, 3 rounds alternated, 3fc284f → spare line → pages | 2 threads ({15},{23}): copy 2.28-2.39 → 1.92-2.14 → 1.61 s, total 3.63-3.74 → 2.95-2.96 s (−20 %); 4 threads ({15},{16},{23},{23}: the job had one CPU in the second L3, so two threads shared it) 1.96-1.99 → 1.87-1.93 → 1.78 s | kept | Zen 4 had the larger loss and gains most: across two L3s the two threads now copy faster than they did in one (1.76 s) |

## Memory placement on two NUMA domains (Rome)

Rome whole node (EPYC 7502, NUMA 0 = CPUs 0-15, NUMA 1 = 16-31, `numa_balancing` 1), K562 vs the rest, engine only,
6 calls in one process. Job 54796128 (`job_numa.sh`): thread binding against memory interleaving; job 54799927
(`job_numa2.sh`, `numa2.py`): which memory, placed with `set_mempolicy` around the load ("input": the matrix loaded
interleaved, the rest first touch; "engine": the matrix first touch, all later allocations interleaved, which are the
engine's buffers and the output arrays) or `numactl --interleave=all` ("all"). Median of 6 (first call).

| Placement | 32 threads | 16 threads | 8 threads |
|---|---|---|---|
| default (first touch) | 0.385 (0.607); 54796128: 0.535 | 0.772 (0.827); 0.694 | 0.956 (1.485); 1.274, single calls 0.93-1.65 |
| OMP_PROC_BIND close / spread, no interleave (54796128) | 0.522 / 0.550 | 0.633 / 0.745 | 1.104 (steady) / 1.268 |
| input interleaved | 0.343 (0.420) | 0.548-0.562, calls 0.51-0.75 | 1.09-1.10, calls 0.95-1.95 |
| engine allocations interleaved, the matrix on one domain | 0.466 (0.484) | 0.561-0.570 (0.60) | 0.939-0.942 (0.97) |
| all interleaved, threads free / spread | 0.343 / 0.343 (0.410 / 0.344) | 0.509 / 0.507 | 0.915 / 0.913 |

All interleaved is the fastest and the steadiest everywhere (1.1-1.6x the default's median, 1.5-1.6x its first
call); binding adds nothing to it. At 32 threads the matrix's placement decides (one domain: 0.466 s).
Input interleaved alone is noisy: NUMA balancing migrates the pages once the policy is back to default (an explicit
interleave policy is not migrated). The default speeds up over calls as the balancing moves the matrix's pages (16
threads: N0 0 -> 0.78 M pages).

The library interleaving its own memory (tried, owner's request 12-05; `numa-interleave-library.patch` in the run
directory): when the process's CPUs span two or more nodes, `mbind(MPOL_INTERLEAVE)` on the stream, the group
starts and the five result arrays before their first touch (numa_maps showed `interleave:0-1`). Job 54803677, the
same node type, off / on alternated twice, the matrix wherever the load put it:

| | 32 threads | 16 threads | 8 threads |
|---|---|---|---|
| off (2 rounds) | 0.481 / 0.517 | 0.673 / 0.759 (first 0.83-0.85) | 1.371 / 0.957 (first 1.48-1.56) |
| on (2 rounds) | 0.526 / 0.518 | 0.789 / 0.678 (first 0.88-0.91) | 0.982 / 0.970 (first 1.54-1.64) |
| `numactl --interleave=all` | 0.344 | 0.528 | 0.903 |
| process on node 0 (`taskset -c 0-15`; the library left it alone) | | | 0.993, steady |

Not kept: no difference. The "engine" row above was fast because a process-wide interleave policy also stops NUMA
balancing for the process (no hinting faults, no page or thread migration); `mbind` on the library's own buffers
leaves the process policy at default, and the balancing still moved 0.4-1 M pages of the matrix during the calls.
`numactl --interleave=all` around the process, or the process confined to one domain, stays the advice.

## A whole DDR5 node (Sapphire Rapids, 12-05)

Owner's question (12-05): can the CPU alone beat the GPU? bigmem node sh04-01n16, 2 x Xeon Platinum 8462Y+ (32 cores
each, two NUMA nodes per socket, 8 channels of DDR5-4800 per socket), the avx512 build, `numactl --interleave=all`,
K562, 5 calls per setting after loading (job 54839178, `big/bigcpu.py` in the run directory). Engine = the
`wilcoxon()` call; the table is `table(top_n=50)`.

| Threads | pass 0 | copy | count | engine | top-50 table | in all |
|---|---|---|---|---|---|---|
| 1 | 0.83 | 3.98 | 1.48 | 6.30 s | 0.31 | 6.62 s |
| 8 | 0.106 | 0.532 | 0.193 | 0.854 s | 0.042 | 0.896 s |
| 16 | 0.054 | 0.30 | 0.100 | 0.48 s | 0.022 | 0.50 s |
| 32 | 0.029 | 0.183 | 0.054 | 0.290 s | 0.012 | 0.302 s |
| 48 | 0.022 | 0.140 | 0.041 | 0.227 s | 0.009 | 0.236 s |
| 64 | 0.019 | 0.121 | 0.036 | 0.202 s | 0.007 | 0.209 s |

Vs the control at 64 threads 0.216 + 0.007 s. From 1 thread to 64, the count runs 41x faster, pass 0 44x, the copy
33x. About 0.02 s of a call is outside the engine's phases (the wrapper, freeing the 159 MB stream), at every thread
count. Why the copy scales least (jobs 54839441 and 54839800, `pwx/ab_env4.py`/`ab_env5.py`, 3 rounds alternated in
one process, same hashes throughout):

- Not the sockets: 32 threads on one socket with its own memory copy in 0.179-0.181 s, 32 over both sockets
  (interleaved) in 0.183 s.
- Not the 512-bit clock: the avx2 build (`ECA_DEG_ARCH=avx2`) copies in 0.123 s against 0.122 at 64 threads, 0.193
  against 0.186 at 32, and counts slower (0.040 against 0.037).
- Not load imbalance: per block, the slowest of 64 chunks holds 0.7 % more entries than the mean (from the counts,
  `imb/imb.py`).
- Deeper row prefetch helps here: 16 lines per row (`ECA_DEG_PL`) copy 0.122 → 0.106-0.110 s; 24 lines 0.117-0.119;
  rows further ahead (`ECA_DEG_PF` 16) and blocks of 2^26 change nothing; blocks of 2^28 copy in 0.105-0.108 but
  the call takes 0.211-0.217 s against 0.195-0.198 (a 512 MB stream faulted in and unmapped in every call).
- With the write prefetch from the store (copy table above) as well: 64 threads 0.202-0.204 → 0.177-0.180 s (copy
  0.095-0.098), vs the control 0.213 → 0.187-0.188, 32 threads 0.293-0.294 → 0.255-0.256.

So at a whole node the copy waits on memory latency under load, which more rows' lines in flight hide; at 1 and 4
threads the same depth costs (Zen 4 dev node, write prefetch on: K562 OVR copy 3.03 s at 8 lines, 3.10 at 12, 3.18
at 16; 4 threads 0.807 / 0.811 / 0.833; Fat 0.18 / 0.18 / 0.19. Milan: within its noise, Fat worse at 16. Rome,
16 cores of a shared node: K562 OVR copy at 8 / 12 / 16 lines 3.19-3.21 / 3.40-3.41 / 3.62-3.63 s at 1 thread,
0.445-0.450 / 0.48 / 0.51 at 8, 0.28-0.30 / 0.29-0.31 / 0.31-0.32 at 16; Fat at 8 threads 0.11 / 0.12 / 0.13).
A whole Rome node (EPYC 7502, 32 cores, exclusive, job 54841204, `pwx/job_rome_ps2.sh`, 2-3 rounds alternated) does not want 16 lines at any thread count: K562 OVR copy at 1 / 8 / 32
threads, write prefetch on, 8 lines 3.19-3.20 / 0.426 / 0.178 s, 12 lines 3.39-3.40 / 0.451 / 0.186-0.187, 16 lines
3.61-3.63 / 0.481 / 0.188-0.189 (without the write prefetch 3.54 / 0.484 / 0.200-0.201); Fat at 8 threads
0.106-0.107 / 0.114 / 0.121-0.123 s. Fat at 32 threads copies in either 0.047-0.048 or 0.071-0.079 s in every
setting (two modes, not the setting). So the default stays at 8 lines; 16 pays only on Sapphire Rapids at 32-64
threads.

Against the GPU (L40S node, K562 vs the rest, the same top-50 table): from device memory the engine takes 0.18 s,
0.20-0.23 s with the table; from host memory 0.6-0.9 s. This node at 64 threads with both prefetches: 0.18 s, with
the table 0.185 s.

## Count phase, second round (level ranges, per-group sums, two clusterings)

After the first round the count phase of an MSP round (Fat both clusterings, globals and locals, one call) was still
over half of the 1-thread time. Profiles: the counting mode's per-cluster histograms (`hh[l]++`) about a quarter,
the loops over levels (sums, weights, dot products, tie sums) another quarter, the walking mode (sparse genes) a
quarter, the rest per-comparison code. Counters below are Skylake (session node, `pcfat.sh`), cycles and
instructions of every engine function but `run_t` (pass 0 and the copy). The earlier rows' counters matched only
`gene`, `gene_walk` and `gene_count` and missed `tie_sum` where GCC did not inline it: main counts 4.39 G cycles and
10.7 G instructions, not 4.0 and 9.9. Wall times are 3 rounds alternated on a Zen 4 and a Milan dev node and in
4-CPU Rome jobs. Every row gave the same bytes as main (Fat both clusterings at 1 and 3 threads, ties on and off;
Fat r1.0 both views; K562 OVR and OVO) and the tests passed with every build forced.

| Experiment | Result | Verdict | Why |
|---|---|---|---|
| Each cluster's histogram only up to its own highest level: per-group highest levels from the pass that finds the gene's, per cluster from its groups; histogram clears, sums, dot products, weights and tie sums over that range (a job's weights up to its targets' highest level, its tie sum up to the references'; the target's part of the tie sum split from the references' part above it) | Fat: level steps 0.68 of before in the counting mode, 0.50 in the walking mode (mean cluster range 0.65 of the gene's). Skylake: instructions 10.7 → 9.4 G, cycles 4.39 → 4.39 G. Zen 4: count 1.13 → 1.10 s | kept, with the next rows | the steps saved were cheap vector steps; the cluster ranges came from nested loops over each cluster's runs of groups, whose exits mispredicted, about 4 % of the count cycles |
| Per-group level sums, nonzero and stored entries in the same pass as the highest levels (vectorized, 32-bit pieces); per cluster from a group → cluster table (`gcl`); the walks no longer add level sums and nonzero counts per entry | instructions 9.4 → 8.8 G, cycles 4.39 → 4.26 G | kept | the walks lose two adds per entry; the table's scatter waits on its own stores where consecutive groups belong to one cluster |
| Clusters that are one range of groups summed in registers (the scatter only for the others); the walk-or-count choice from per-cluster factors computed once per call | cycles 4.26 → 4.22 G, instructions 8.8 → 8.6 G | kept | — |
| A cluster with nothing stored skips its runs; a gene with nothing stored puts every comparison's zeros directly (Fat: 7,388 such genes) | cycles 4.22 → 3.96 G (−6 %), instructions 8.6 → 8.1 G. Zen 4: count 1.11-1.13 → 0.99 s, 4 threads 0.293 → 0.257 s. Rome: 1.18-1.19 → 1.09 s | kept | the walking mode's run lookups cost more than its increments: most clusters of a sparse gene are empty |
| Histogram loop variants, stand-alone benchmark on Fat's streams (`hb/hb.cpp` in the run directory: 233.5 M values of 12,609 genes in r1.0 cluster order), ns per value: plain / four at a time / each increment split into load, add, store (an empty `asm` keeps GCC from fusing them) / the address in a register first (`lea`, so the store address is simple) / two or four histograms in turn | Skylake 0.70 / 0.70 / 0.66 / 0.79-0.80 / 0.84-0.89; uniform random levels 0.67 for the plain loop. Zen 4 0.44 / 0.46 / 0.52 / 0.45-0.72 / 0.48. Milan 0.36 / 0.36 / 0.44 / 0.37-0.42 / 0.39. In the engine (Skylake cycles): four at a time 4.18 against 4.22 G, split 4.41 G | dropped | random levels are as fast as real ones, so a run of equal levels does not wait on one counter; on Zen 3 and Zen 4 the plain loop is about 1.3 cycles a value, near its two loads and a store. Skylake's 2.1 cycles a value is not Intel's split of an indexed increment into four uops: avoiding the indexed form was slower |
| Two clusterings both counting, stand-alone benchmark (`hb2/hb2.cpp`: all 34,740 genes with values, 242.3 M values in joint-group order), ns per value: two walks / one walk adding each value to both clusterings' histograms / one walk into each group's own histogram, added to its cluster in both | Skylake 1.95 / 1.52 / 1.58. Zen 4 1.26 / 0.98 / 0.98. Milan 1.01 / 0.97 / 0.81. Rome 1.34 / 0.98 / 1.10 | see the next rows | either saves the second walk's loads, loop and run lookups; which is faster depends on the CPU |
| In the engine, one walk adding each value to both clusterings' histograms | Skylake cycles 3.94 → 3.89 G | changed (next row) | — |
| In the engine, each group's own histogram (`S.ha`, cleared as it is added) added to both clusterings' clusters; a group with fewer values than a quarter of its levels adds each value to both | Skylake cycles 3.94 → 3.74 G (−5 %). Zen 4: count 0.99 → 0.92 s (1 thread), 0.271 → 0.253 s (4 threads). Milan: 0.874-0.883 → 0.820-0.824 s, 0.227-0.229 → 0.213-0.216 s. Rome: 1.11-1.13 → 1.03-1.07 s, 0.308-0.316 → 0.291-0.296 s | kept | Rome in the engine: one walk adding to both 1.042-1.051 s (4 threads 0.272-0.273), each group's histogram 1.043-1.050 s (0.268-0.273): equal there and on Zen 4, better on Skylake and Milan |
| The cost to one grouping: K562 (2,058 groups, about 64 values per group and gene) | Skylake, loaded node: OVR count cycles 7.90 → 8.60 G (+9 %), OVO 10.90 → 11.88 G (+9 %), instructions about equal | changed (next row) | the per-group pass costs about 46 cycles a group in the tails of its three reductions, plus 1.3 cycles a value; one grouping against the rest walks every value once anyway, so the sums it saves were nearly free there |
| The per-group pass only for several groupings or reference-set jobs (two or more in a grouping); otherwise one pass for the gene's highest level, and the walks add the sums as before (templates on that switch) | K562 OVR count cycles 8.02 → 8.15 G, OVO 11.00 → 11.14 G (one run each, loaded node); Zen 4: OVR count 1.879-1.886 → 1.920-1.929 s (+2 %), OVO 3.165-3.193 → 3.218-3.220 s | changed (next row) | the stored entries and the ranges were still written per cluster and summed per grouping, 2,058 of each per gene |
| Without the per-group pass no per-cluster table at all: the walks count stored entries as before, every range is the gene's, the walk-or-count choice from the run bounds as before | same bytes, also Fat r2.0 globals alone (that path with counting genes). Skylake: K562 OVR count cycles 7.90 → 8.00 G, OVO 10.95 → 10.90 G (one run each). Zen 4, 3 rounds alternated with main: OVR count 1.805-1.819 → 1.803-1.813 s, OVO 3.107-3.133 → 2.940-2.977 s (−5 %) | kept | — |
| COUNT_WEIGHT again (a level step against an entry step), Zen 4, Fat both, count, 3 rounds | 1: 0.923-0.930 s, 2: 0.915-0.931 s, 3: 0.958 s, 4: 1.023-1.025 s | kept 2 | — |
| All rows together, Fat both clusterings, count phase (total) | Zen 4, 3 rounds alternated with main: 1 thread 1.110-1.127 → 0.922-0.930 s (2.00-2.02 → 1.80-1.82 s, −10 %), 4 threads 0.291-0.293 → 0.237-0.240 s (0.535-0.543 → 0.478-0.489 s). Milan: 0.954-0.968 → 0.820-0.824 s (2.15-2.20 → 1.98-2.04 s), 4 threads 0.245 → 0.213-0.216 s. Rome: 1.21-1.25 → 1.03-1.07 s, 4 threads 0.333-0.345 → 0.291-0.296 s. Skylake cycles 4.34 → 3.59 G, instructions 10.7 → 7.2 G (Milan and Rome with the build before the last row, which leaves this call's path alone) | kept | — |

Scripts in the run directory: `pcfat.sh` (Fat counters), `percnt.sh` (K562 counters, `TASK=ovo`), `fatab.sh` and
`k562ab.sh` (phase times, alternated), `cwab.sh` (count weights), `hb/` and `hb2/` (the histogram benchmarks,
`mk.py` writes their data), `rome_ab*.sh` (4-CPU Rome jobs).

## Without a transpose (12-05, prototype, dropped)

Question (owner, 12-05): can the CPU leave the GPU behind? The copy is a transpose, so the idea was to drop it for
every group vs the rest, where a value's rank depends only on its gene and level. Pass H counts every (gene, level)
over the rows in storage order (a table of gene << 10 | level, 8,563 x 1,024 for K562, 35 MB), the counts give each
gene's rank weights and tie sum, and pass R reads the rows in group order and adds W[gene][level] to the group's
per-gene sums, with the level sum and the nonzero count packed in a second word; at a group's end the z of every
gene. No transpose, no stream, no pass 0. Standalone C++ (`gmds/gmds.cpp`, `gmds3.cpp` in the run directory), z
the same bytes as eca-deg's (checked against `wilcoxon()` at 4 threads; 1 and 4 threads, every block count alike).

Milan dev node (EPYC 7543P, 32 MB L3 per CCD), K562 vs the rest, two rounds each:

| | 1 thread | 4 threads |
|---|---|---|
| eca-deg (main), same node and day | 7.2-7.9 s (pass 0 0.9-1.2, copy 4.4-5.2, count 1.8) | 2.0-2.1 s |
| prototype, one table (35 MB) | 9.0-11.1 s (pass H 4.3-5.2, pass R 4.6-6.0) | 2.2-2.5 s |
| gene blocks of the table: 2 / 4 / 8 (17 / 9 / 4.4 MB) | 9.1-10.8 / 10.2-10.9 / 11.0-11.5 s (pass H 4.9-6.4 s, pass R 4.2-5.4 s) | 2.6-3.2 s |
| 4 threads each counting a slice of the genes into one table (no per-thread tables) | | 2.9-4.1 s |

Dropped. Each pass costs about what the copy does, 13-16 cycles per value: a scattered read-modify-write per value
into a table outside L1 is as dear as the copy's scattered store, and blocks that fit the table into L3 (4.4 MB)
did not make it cheaper, only added row visits. So the transpose stays: it pays one scattered pass to make every
later step work on L1-sized tables (a gene's histogram, its weights, the groups' walks).

Where a whole Rome node (EPYC 7502, 32 threads, input interleaved; job 54799927) spends K562 vs the rest: 0.32 s,
pass 0 0.048 s (4.5 GB of indices, 94 GB/s), copy 0.200 s (9 GB read and 2.2 GB written, 67 GB/s with the
write's read for ownership), count 0.071 s. Every phase runs 25-28 times faster than at 1 thread.

## Small inputs (zoom-in sized calls)

Fat's rows subsampled to n cells (seed 0), clustering r1.0's globals and locals (clusters with at least 3 cells:
52-56 comparisons), 1 thread, `wilcoxon` + `table(top_n=50)`, median of 15 calls; plane-like shared node (load
27-37), so rough (`small.py`, `small_lpu.py` in the run directory, 12-05).

| n cells (stored values) | wilcoxon | of it: pass 0 / copy / count | table |
|---|---|---|---|
| 1,000 (3.1 M) | 251 ms | 4 / 21 / 208 ms | 15 ms |
| 3,000 (9.1 M) | 378 ms | 11 / 72 / 303 ms | 13 ms |
| 10,000 (30 M) | 646 ms | 40 / 198 / 392 ms | 12 ms |
| 30,000 (91 M) | 1,246 ms | 115 / 476 / 810 ms | 26 ms |

At 1,000 cells the count costs 68 ns per stored value against 4.6 ns on the whole of Fat: a fixed cost per gene and
comparison. Diagnosis at n = 1,000 (24,790 genes with entries, median 40 entries): globals alone count 0.044 s, with
the 28 locals 0.205 s, so about 230 ns per gene and reference-set job. Fewer levels (`levels_per_unit` 10 instead of
100, walking forced) take the count 0.228 → 0.166 s: the per-job level loops (the references' weights, tie sum and
clearing, each over the gene's levels) are about a quarter of it, the rest is per-job and per-comparison overhead
(the walks' setup, `put`). Not pursued: a 1,000-cell lineage costs a quarter of a second, small against the agent
turns of the same round.

## Around the engine (Python)

At many threads the engine's time shrinks and what runs on one thread around it does not. Zen 4 dev node, K562,
one call split into the engine's phases, the rest of `wilcoxon()` and `table(top_n=50)` (`split.py` in the run
directory): OVR at 1 / 2 / 4 threads, engine 5.82 / 2.97 / 1.52 s, the rest of `wilcoxon()` 0.09-0.11 s at every
thread count, the table 0.45 / 0.23 / 0.12 s (it is threaded; its first call 0.30 at 4 threads). At 24 threads the
engine takes about 0.3 s, so a serial 0.1 s would be a quarter of the call.

| Experiment | Result | Verdict | Why |
|---|---|---|---|
| Where `wilcoxon()` spends it (cProfile, K562 OVR) | a Python loop over the 2,058 groups (each group's joint groups as ranges: `argsort` slices, `np.diff`, `np.r_`, `np.stack`), about 0.1 s; `np.unique` over the rows for the joint groups, 0.05 s | diagnosis | per-group numpy calls cost microseconds each |
| The ranges of every group at once (a range starts where the group changes or the joint index jumps; runs per group by `bincount`); one grouping's joint groups by a `bincount`-style renumbering instead of `np.unique` | `wilcoxon()` without the engine (`wraptime.py`: run_engine replaced by a no-op), session node, 2 x 5 runs alternated: K562 OVR 0.143-0.202 → 0.009-0.015 s, OVO 0.150-0.235 → 0.021 s; Fat both clusterings unchanged (0.020-0.022 s; two groupings keep `np.unique`). Same bytes: K562 OVR and OVO, Fat both and one clustering at 16 threads; tests | kept | — |
| Per comparison, Python ints instead of numpy scalars (`sizes` and the cluster ids as lists), and a reference's groups, cells and cluster ids worked out once per distinct reference (12-05) | `wilcoxon()` without the engine (`pyov/pyonly.py`), session node: K562 OVR 9.8-10.0 → 8.3-8.4 ms, vs the control (2,057 comparisons against one group) 21.1 → 8.7 ms; tests | kept | at 64 threads the engine takes 0.18 s (Sapphire Rapids, below), so 12 ms is 7 %; left: `_joint`, 4 ms of boolean indexing over the 310 k rows |
| The default comparisons (every group vs the rest) built from arrays, without a step per comparison; one grouping with no cell excluded and no group empty uses the codes as the joint groups (no remapping); group sizes counted without a mask when no cell is excluded (12-05) | same arguments to the engine (14 hashes on random data with and without excluded cells, an empty group, vs the rest, one reference, a reference set, two groupings; tests). Without the engine, K562's codes, session node, 3 rounds alternated: vs the rest 8.2-9.5 → 4.0-4.5 ms, vs the control 8.6-9.9 → 5.6-6.1 ms | kept | 2,058 comparisons were 8,000 list appends and a remapping of 310 k codes that was the identity; a call at 64 threads takes 0.18 s |

## Result table (src/table.cpp, Result.table)

K562 vs the rest (2,058 comparisons x 8,563 genes), standalone harness on dumped results (one thread, first 200
comparisons, best of 5, Milan dev node; every variant hashed: all give the 0.1.0 table's bytes).

| Step | Top 50, per comparison | Full table, per comparison | Kept? |
|---|---|---|---|
| 0.1.0: indirect `std::sort` by z (full) / `partial_sort` (top k), radix sort of \|z\| values, erfc at every tie block's end for BH, then per output gene a binary search for its block and erfc again | 207 us | 1,636 us | baseline |
| (key, gene) radix sorts: \|z\| order carries the genes (each gene's block and p come from its position, no search, no second erfc); full table: z order by the same radix sort (-0 as +0, stable: ties keep gene order) | 188 us | 778 us | yes |
| Top k: only the head of the \|z\| order whose p can still lower an output's q (a term p * m / rank is at least p, so blocks with p above every output's own term change nothing; mean head 2,653 of 8,563 genes) | (in the row above) | | yes |
| Block ends precomputed in the BH pass instead of walked per gene (quadratic in a tie block: thousands of genes at z = 0) | 190 us | 770 us | yes (worst case) |
| Radix on bits 31..63 in 3 passes instead of 20..63 in 4 (insertion sort settles the rest) | 166 us | 733 us | yes |
| Radix in 4 passes of 8 bits | 167 us | 742 us | no |
| z order read off the \|z\| order instead of sorted again: the positive z in it, the zeros (its tail, by gene), the negative z backwards with each run of equal z turned back to gene order; same session, alternated with the row above (166 / 738 us) | 140 us | 698 us with a branch on each gene's sign, 626 us without (stores unconditional, the count moves by the sign) | yes, without branches |
| The table's exp, expm1, log2 and erfc from FreeBSD msun (`src/emath.hpp`) instead of the system libm, for the same bytes on every machine and on the GPU (glibc picks FMA versions at run time; CUDA has its own). Against mpmath on the inputs where they and glibc 2.41 differ (7 M random inputs per function over the table's ranges): expm1 0.81 ulp at most (glibc 0.83), exp 0.85 (0.50), log2 0.82 (0.54), erfc 2.49 (2.92: the same fdlibm method). Bits differ from glibc for 0.08 % of expm1 inputs, 0.8 % of log2, 7 % of erfc, 9.5 % of exp | 147 us (140) | 666-670 us (623-628) | yes: msun's erfc and log2 are slower than glibc's (BH 67 -> 77 us, output rows 400 -> 445 us) |
| For a full table (k > m / 8): the tile's means and nonzero counts made contiguous with z (gene-major input: the output loop's reads were one cache line per gene and array) | 147 us | 599 us | yes (transpose 37 -> 96 us, output rows 445 -> 307 us) |
| The full table's log fold changes in 4-lane vectors: msun's expm1 and log2 as GCC vector extensions (`em::v4` in `emath.hpp`, compiled per build in `src/vmath.cpp`); a lane outside the vector code's range (tiny, huge or non-finite input) sends its 4 genes to the scalar code. Same bytes in every build | 147 us | Milan (AVX2) 600 -> 505 us; Zen 4 dev node 657 -> 543 (AVX2) / 509 us (AVX-512) | yes, AVX2 builds and up (output rows 307 -> 217 us) |
| The same vectors in the baseline (SSE2) build | | 1,125-1,192 us (scalar 597-600) | no: SSE2 has no 64-bit lane compares or shifts, GCC emulates them; the baseline keeps the scalar loop |
| Huge pages for the output arrays (`madvise(MADV_HUGEPAGE)` before `make_table`; these nodes give huge pages only on request, and numpy does not ask on kernels before 4.6). K562 OVR full table (17.6 M rows, 1.06 GB), Milan dev node, 4 threads, 3 rounds alternated | — | table + comparison/rank columns + dropping the frame: 0.47-0.50 → 0.33-0.37 s (`make_table` 0.34 → 0.31-0.34, release 0.08-0.11 → 0.006 s); minor faults 290-330 k → 6 k; same hash. `NUMPY_MADVISE_HUGEPAGE=1` gives the same (0.331 s) | not in the library: numpy leaves it off on these kernels on purpose (compaction before Linux 4.6 was slow, and `defrag` is `always` here), so it is the caller's switch (`tabpf.py` in the run directory) |
| Huge pages for the table's input (the engine's gene-major z, counts and means: the tile reads one line per gene 16 KB apart, a new 4 KB page each time). Harness with its inputs 2 MB aligned and madvised (412 MB in huge pages), Milan dev node, 1 thread, 2 rounds alternated | 146 → 143 us (transpose 14-17 → 10 us) | 515 → 495 us (transpose 96 → 80 us) | the caller's switch as the row above (`NUMPY_MADVISE_HUGEPAGE=1` covers the engine's output arrays too); the rest of the transpose is memory, not the TLB (`tabbenchh.cpp` in the run directory) |
| The comparison and rank columns written by the table's threads with the rows (they came from `np.repeat` / `np.tile`, serial: 2 x 70 MB on K562) | — | K562 OVR full table, Milan dev node, 4 threads, 2 rounds x 3 calls alternated: `table(full=True)` 0.372-0.403 → 0.347-0.378 s; dropping it 0.064-0.075 / 0.068-0.080 s; same hash | kept |

Where the full table's time goes now (Milan, AVX2 build): output rows 217 us, gathering and transposing the tile
97 us, \|z\| order 90 us, BH 77 us (erfc), z order 23 us. Before the z order row: output rows 405 us, z order 134 us,
\|z\| order 95 us, BH 67 us, gathering the comparison's column 37 us. With libm replaced by stand-ins (same loops,
wrong numbers, to time them): output rows without the two expm1 and the log2 of the log fold change 150 us, BH
without erfc 11 us: libm is 320 of 740 us (43 %). In Python,
`pd.DataFrame(dict)` copied every column: 1.0-1.3 s for K562's 17.6 M rows; `copy=False` 0.03-0.14 s. Gene names now
come as a categorical (one string object per row cost more than the table).

## GPU engine (src/gpu.cu)

Goal (owner 2026-12-04): faster than rapids-singlecell's Wilcoxon on the same card. The GPU engine computes the
same integers as the CPU engine (twice U, the tie sums, counts, level sums) and the same doubles from them
(`-fmad=false`, `-ffp-contract=off`), so its output has the same bytes; `tests/test_gpu.py` and `gpu/gpucmp.py`
compare every byte.

| Step | Result | Kept? |
|---|---|---|
| Layout by a device radix sort of (gene, group) keys, 12 bytes a value | K562 (1.12 G values) out of memory on an 11 GB RTX 2080 Ti | no |
| Layout by counting: the values of each group counted per gene, a column scan per gene, then every level to its place by atomic cursors; 6 bytes a value on the device (4 packed, 2 levels) | same bytes on K562 vs rest, K562 vs control and Fat (job 54774242, 2080 Ti) | yes |

First timings (job 54774242, RTX 2080 Ti, EPYC 7502P host, 8 threads; CPU engine on the same 8 threads):

| Case | CPU | GPU total | host pack | upload | layout | per-gene kernel | download |
|---|---|---|---|---|---|---|---|
| K562 vs rest | 1.17 s | 3.33-3.39 s | 1.77 s | 0.35 s | 0.59 s | 0.18 s | 0.14 s |
| K562 vs control | 1.26 s | 2.95-3.25 s | 1.73 s | 0.35 s | 0.59 s | 0.14 s | 0.13 s |
| Fat, two clusterings | 0.39 s | 0.97-1.04 s | 0.40 s | 0.08 s | 0.19 s | 0.26 s | 0.04-0.05 s |

The tests themselves take a fraction of the time; the data's way to the device is the cost: a serial zero fill of
the 4.5 GB packed array, two passes over the indices, no overlap of packing, upload and layout, and pageable
result copies that fault the caller's fresh pages one by one.

Second version (job 54777234, same node and threads): the host packs the rows chunk by chunk (16 M values) into
two pinned buffers, each chunk goes up asynchronously and is counted while the host packs the next; the layout
kernels take a tile of 8,192 values per block with global atomics (a group's counts stay in L2; a warp's values are
one row's, so different genes) instead of one block per group with a shared histogram; results come down through
the pinned buffers piece by piece, copied by the host threads.

| Case | CPU | GPU total | pack (+ upload + count, overlapped) | layout | per-gene kernel | download |
|---|---|---|---|---|---|---|
| K562 vs rest | 1.19 s | 1.26 s (1.89 s once: pack 1.32 s, a shared node) | 0.63 s | 0.117 s | 0.18 s | 0.16 s |
| K562 vs control | 1.18 s | 1.00-1.10 s | 0.59 s | 0.117 s | 0.14 s | 0.06-0.16 s |
| Fat, two clusterings | 0.55 s | 0.51 s | 0.13 s | 0.016 s | 0.26 s | 0.02 s |

Layout 0.59 s -> 0.12 s: tiles keep every SM busy (one block per group left most of them idle when a chunk held a
few large groups) and global atomics into L2 beat zeroing and flushing a whole gene histogram per group. The upload
now hides behind the packing, which is the cost left: 0.55 ns a value on 8 threads (4.4 ns per thread).

Third version (job 54777620, RTX 2080 Ti, EPYC 7502P): the packing as the CPU copy's branch-free level (one loop
the compiler vectorizes; a bad row, value or level only raises a flag, and the exact checks then name the error,
nothing of that chunk goes up), the pinned buffers kept between calls (their allocation was 0.03 s a call), the
caller's result pages touched by the host threads while the per-gene kernel runs.

| Case | Threads | CPU | GPU total (2nd run) | pack | layout | per-gene kernel | download |
|---|---|---|---|---|---|---|---|
| K562 vs rest | 8 | 1.23 s | 0.80 s | 0.40 s | 0.117 s | 0.18 s | 0.044 s |
| K562 vs control | 8 | 1.35 s | 0.71 s | 0.32 s | 0.117 s | 0.14 s | 0.044 s |
| Fat, two clusterings | 8 | 0.37 s | 0.42-0.44 s | 0.07-0.11 s | 0.016 s | 0.26 s | 0.018 s |
| K562 vs rest | 16 | 0.94 s | 0.82 s | 0.42 s | 0.117 s | 0.18 s | 0.045 s |
| K562 vs control | 16 | 0.81 s | 0.75 s | 0.31 s | 0.117 s | 0.14 s | 0.046 s |
| Fat, two clusterings | 16 | 0.44 s | 0.38-0.41 s | 0.065 s | 0.016 s | 0.26 s | 0.017 s |

Packing 0.63 -> 0.40 s at 8 threads, but 16 threads pack no faster: about 18 GB move per K562 call (8 bytes read,
4 written plus the write's read for ownership, per value) in 0.4 s, 45 GB/s, the memory of this node; download
0.16 -> 0.045 s (the faults were the cost). Fat's per-gene kernel (0.26 s, 42,128 genes) is now its largest part.

Matrix on the GPU (202ed41): a cupyx CSR matrix is packed where it is, a warp per row, and only indptr comes to the
host. H100 node (sh04-01n01, Xeon 8462Y+), K562 vs rest, `wilcoxon(device="gpu")` plus the full table (17.6 M
rows): from host memory 0.85-0.92 s at 8 threads; from device memory 0.36-0.39 s at 16 threads, of which the engine
0.115-0.127 s (pack, upload and count 0.013 s, layout 0.027 s, per-gene kernel 0.021 s, download 0.018 s) and the
table on the CPU the rest.

Against rapids-singlecell on the same card (job 54785660, L40S, Xeon Gold 6426Y, 16 CPUs; 202ed41, `gpu/job_gpu4.sh`
in the run directory). Median of three calls after the first; eca-deg's time is `wilcoxon()` plus `table(full=True)`
(every gene of every comparison with z, p, BH, logFC and both fractions), rapids' is `rsc.tl.rank_genes_groups` with
`tie_correct=True`, every gene, no fractions. Input in host memory (scipy CSR) or already on the card (cupyx CSR):

| Task | Input | eca-deg 16 threads (engine) | rsc 0.18.1 wilcoxon | rsc 0.19.0rc2 wilcoxon | rsc wilcoxon_binned (0.18.1 / 0.19.0rc2) |
|---|---|---|---|---|---|
| K562 vs rest | host | 0.77 s (0.52 s) | 1.83 s | 1.64 s | 15.6 / 15.0 s |
| | device | 0.45 s (0.21 s) | 1.50 s | 1.35 s | 11.0 / 11.0 s |
| K562 vs control | host | 0.71 s (0.46 s) | 2.03 s | 1.18 s | 54.0 / 54.2 s |
| | device | 0.45 s (0.20 s) | 1.49 s | 0.92 s | 43.8 / 44.0 s |

eca-deg is 2.0-3.3x faster than rapids' exact test on the same card (1.7-2.1x from host memory) and 24-97x faster
than its binned one; first calls 0.63-1.5 s against rapids' 1.0-9.2 s (it compiles kernels), imports 0.4-0.5 s
against 4.3-17 s. At 8 threads from host memory 0.88 / 0.92 s, from device memory 0.58 s. On the device path half
the time is now the table on the host (0.24-0.25 s at 16 threads): engine 0.17-0.20 s (layout 0.043 s, per-gene
kernel 0.055 s, pack and count 0.036 s, download 0.024 s).

The result table on the GPU (branch `gpu-table-experiment`, not kept). The engine kept its results on the device;
per batch of comparisons a kernel built both key sets (|z| and z, gene order for ties), `cub::DeviceSegmentedSort`
sorted them, one block per comparison did BH with a reverse block scan, and a kernel wrote the rows, which came down
through the pinned buffers while the host touched the caller's fresh pages. Same bytes as the CPU table on K562 vs
rest and vs control (tests on the L40S: 30 passed). L40S node (Xeon Gold 6426Y, 4 NUMA nodes, kernel 3.10), K562 vs
rest from device memory, full table (17.6 M rows), 16 threads, jobs 54802399 and 54803839:

| | GPU table | CPU table (this branch's CPU table: msun, transposed tile, vector logFC) |
|---|---|---|
| `table(full=True)`, numpy's default pages | 0.175-0.189 s (C++ 0.130-0.143 s: device work 0.014, touching the host pages 0.047, download 0.054-0.059, device frees 0.025) | 0.146-0.151 s |
| the same with `NUMPY_MADVISE_HUGEPAGE=1` | 0.130 s (touch 0.013-0.015, download 0.053, frees 0.026) | 0.106 s |
| batches of 2,058 / 512 / 128 comparisons | 0.189 / 0.180 / 0.175 s | — |
| 8 threads (job 54802399) | 0.262 s | 0.217-0.223 s |

Dropped: the device does its part in 14 ms; the rest is bringing 0.92 GB of rows to the host (52 bytes a row),
which the CPU table writes in place. The GPU engine's results now go to the CPU table: from device memory K562 vs
rest is the engine (0.205 s) plus 0.15 s.

With the CPU table (its columns now from C++; job 54804605, another L40S node of the same kind, 29 tests passed on
the card), K562 from device memory at 16 threads: vs rest 0.404 s (engine 0.215 + table 0.185), vs control 0.398 s,
against 0.45-0.47 s before and rapids' 1.35-1.50 s (3.4-3.7x); at 8 threads 0.47 s as before (the table 0.25 s).
From host memory 0.84-0.93 s at 16 threads, the engine 0.67-0.74 s against 0.52-0.60 s on the earlier node: the host
packing is bound by the node's memory, and the engine did not change.

A matrix on the device without a packed copy (12-05, branch `gpu-fused`): the count reads the CSR's indices in place
(a warp per row in group order, one more per (group, gene), the structure checks there), the scatter reads the CSR
again after the scan and puts each value's level at its place (the value checks and the highest level there). Per
value 4 + 8 bytes read and 2 written, against 8 + 4 + 4 read and 4 + 2 written through the 4-byte packed copy, and
no packed copy in device memory. Job 54835528 (L40S, Xeon Gold 6426Y, 16 CPUs), 37 tests passed on the card, K562
from device memory, 16 threads, median of 3, two rounds alternated: engine vs rest 0.210-0.214 → 0.179 s, vs control
0.207-0.208 → 0.171-0.192 s (whole call with the full table 0.389-0.399 → 0.352-0.373 s); pack, upload and count
0.035 → 0.010 s, the rest unchanged; the card's peak memory 15.5 → 11.7 GB. Kept.

Same job, two side measurements. The host path with `numactl --interleave=all` around the process: engine 0.609 /
0.614 s plain against 0.366 / 0.642 s interleaved (two rounds; no steady difference on this 4-NUMA-node machine).
`table(top_n=50)` instead of the full table on the device path: 0.024-0.025 s against 0.18 s, so a top-50 call
takes 0.23 s in all (engine 0.21 s).

## Ideas weighed and not tried

| Idea | Why not |
|---|---|
| Copy rows in storage order (sequential reads) instead of group order | the stream must be grouped per gene, so each value would go to its (gene, group) place: K562 has 570 genes x 2,058 groups = 1.2 M write heads per block instead of 570, each store to a cold line |
| Two-level transpose (partition all values by gene block first, then scatter within a block) | the partition pass needs a second copy of every value with its gene and group: about 9 GB more for K562, against "memory as small as possible" |
| Keep vs-rest reference statistics (pct2, mean2) implicit (total minus the group) | saves 8 of 24 output bytes per gene and comparison: 140 MB at K562's 2,057 comparisons, a few MB at an MSP round's 56-135; the mean would come from rounded floats instead of integer sums. Not worth an output-format change unless thousands of comparisons become a real use |
| AVX-512 conflict detection / scatter for the histograms | slow on Skylake-SP and Zen 4 (plan); the histograms are not the bottleneck |
| Pass 0 inside the copy (read each index once: pass 0 reads 4 bytes a value, 1.13 s of K562 OVR's 7.1 s at 1 thread, 0.05-0.07 s of 0.33-0.47 s at 32) | a scattered store needs its gene's offset, which needs every thread's count of that gene in the block first. Fused, each thread would stage its share of the block (level and gene, about 6 bytes a value) and scatter it after the counts: 12 bytes written and read again against 4 read. That stays in cache only for blocks of about a million values, and K562 would then take ~1,000 blocks, each visiting all 310 k rows (~3 x 10^8 row visits) |

## Head-to-head (illico, scanpy 1.13)

Rome whole node (EPYC 7502, 32 cores), job 54660879 (12-04), eca-deg 3800981 (before several groupings, the page
layout and the count-phase products), `bench/job_bench.sh`. Time = the slower of repeats 2 and 3 (the median bug
fixed in 6558714), memory = peak RSS above the loaded input; eca-deg includes the result table (top 50 with p, BH,
logFC and fractions). illico: Rust kernels, tie correction on, continuity off; scanpy 1.13 `wilcoxon_illico` with
`pts`. Fat: one MSP round (globals and locals; illico and scanpy call each local comparison on its subset).

| Task | Threads | eca-deg | illico | scanpy 1.13 |
|---|---|---|---|---|
| K562, every group vs the rest (2,058) | 1 | 11.0 s, 0.56 GB | 104 s, 1.2 GB | 231 s, 12.2 GB |
| | 8 | 2.4 s, 0.56 GB | 17.9 s, 2.4 GB | 71 s, 12.2 GB |
| | 32 | 0.74 s, 0.56 GB | 19.4 s, 5.0 GB | 55 s, 12.5 GB |
| K562, every group vs the control (2,057) | 1 | 12.6 s, 0.56 GB | 118 s, 1.2 GB | 182 s, 12.3 GB |
| | 8 | 1.9 s | 17.6 s, 1.2 GB | 62 s |
| | 32 | 0.80 s | 6.3 s, 1.3 GB | 52 s, 12.6 GB |
| Fat r1.0 round (56 comparisons) | 1 | 2.8 s, 0.10 GB | 113 s, 0.13 GB | 185 s, 2.6 GB |
| | 8 | 0.40 s | 18.5 s, 0.36 GB | 49 s |
| | 32 | 0.23 s, 0.17 GB | 7.8 s, 0.89 GB | 34 s, 3.2 GB |
| Fat r2.0 round (90 comparisons) | 1 | 3.4 s, 0.13 GB | 106 s, 0.18 GB | 183 s, 2.6 GB |
| | 32 | 0.21 s, 0.20 GB | 8.9 s, 0.89 GB | 37 s, 3.3 GB |

eca-deg wins every cell, 7.6x (K562 vs the rest, 8 threads) to 46x (Fat r1.0, 8 threads), with less memory in
every cell. Import: eca-deg 0.9-1.2 s, illico 2.8 s (7.3 s on first use), scanpy 3.5-4.5 s.

### Rome again with 0.1.2 (12-06)

Job 54922384 (sh03-01n02, the same CPU; the first try, 54921670, died on import: a snapshot made from the image
wheel without its `eca_deg.libs/`, the bundled libgomp). eca-deg 0.1.2 (ad305eb, image wheel, znver2 build) with
the same scripts; illico and scanpy are 12-04's (not rerun here; the Sapphire Rapids job runs illico again).

| Task | Threads | eca-deg 0.1.2 | eca-deg 3800981 | illico |
|---|---|---|---|---|
| K562, every group vs the rest | 1 | 6.5 s, 0.88 GB | 11.0 s, 0.56 GB | 104 s, 1.2 GB |
| | 8 | 1.30 s, 0.88 GB | 2.4 s, 0.56 GB | 17.9 s, 2.4 GB |
| | 32 | 0.455 s, 0.88 GB | 0.74 s, 0.56 GB | 19.4 s, 5.0 GB |
| K562, every group vs the control | 1 | 9.0 s (first call 7.5), 0.88 GB | 12.6 s, 0.56 GB | 118 s, 1.2 GB |
| | 8 | 1.35 s, 0.88 GB | 1.9 s | 17.6 s, 1.2 GB |
| | 32 | 0.51 s, 0.88 GB | 0.80 s | 6.3 s, 1.3 GB |
| Fat r1.0 round | 1 | 1.41 s, 0.18 GB | 2.8 s, 0.10 GB | 113 s, 0.13 GB |
| | 8 | 0.236 s, 0.18 GB | 0.40 s | 18.5 s, 0.36 GB |
| | 32 | 0.151 s, 0.19 GB | 0.23 s, 0.17 GB | 7.8 s, 0.89 GB |
| Fat r2.0 round | 1 | 1.80 s, 0.21 GB | 3.4 s, 0.13 GB | 106 s, 0.18 GB |
| | 8 | 0.282 s, 0.22 GB | 0.47 s | 18.2 s, 0.38 GB |
| | 32 | 0.141 s, 0.22 GB | 0.21 s, 0.20 GB | 8.9 s, 0.89 GB |

0.1.2 is 1.4-2.0x faster than 3800981 in every cell, 12x (K562 vs the control, 32 threads) to 80x (Fat r1.0, 1
thread) faster than illico. Both Fat clusterings in one call, 32 threads: 0.118-0.152 s against 0.28 s for two
calls. Memory: lower than illico's in every K562 cell, but no longer in Fat at 1 thread (0.18 against 0.13 GB,
0.21 against 0.18 GB): the znver2 build's copy blocks of 768 values per row (0.1.2) take 123 MB at Fat's 79,933
rows where 256 per row took 41 MB, the +81 MB measured. That is the trigger docs/future-work.md names for a block
rule from a byte budget.

### Sapphire Rapids, eca-deg 0.1.2 against illico (12-07)

Job 54921671 (bigmem, sh04-01n16, Xeon Platinum 8462Y+, 64 cores, the whole node; started 12-07 06:22 after 18 h
in the queue). eca-deg 0.1.2 (the snapshot of the Rome rerun, avx512 build) and illico with the same scripts; three
calls per cell, median (fastest), memory = peak RSS above the input. eca-deg includes the top-50 result table.

| Task | Threads | eca-deg 0.1.2 | illico |
|---|---|---|---|
| K562, every group vs the rest | 1 | 10.2 s (8.5), 0.57 GB | 91.6 s (88.4), 1.19 GB |
| | 8 | 1.28 s (0.91), 0.57 GB | 16.2 s (14.6), 2.38 GB |
| | 64 | 1.68 s (1.05), 0.57 GB | 18.0 s (10.3), 9.57 GB |
| K562, every group vs the control | 1 | 9.6 s (8.1), 0.57 GB | 100.9 s (99.8), 1.18 GB |
| | 8 | 1.33 s (1.00), 0.57 GB | 17.3 s (17.0), 1.19 GB |
| | 64 | 1.18 s (0.28), 0.57 GB | 4.19 s (3.45), 1.50 GB |
| Fat r1.0 round | 1 | 2.13 s (1.66), 0.10 GB | 75.0 s (73.9), 0.14 GB |
| | 8 | 0.316 s (0.303), 0.10 GB | 12.4 s (11.9), 0.37 GB |
| | 64 | 0.133 s (0.093), 0.12 GB | 12.2 s (9.5), 1.50 GB |
| Fat r2.0 round | 1 | 2.39 s (1.81), 0.13 GB | 71.0 s (69.0), 0.18 GB |
| | 8 | 0.358 s (0.330), 0.14 GB | 13.5 s (12.6), 0.41 GB |
| | 64 | 0.112 s (0.107), 0.16 GB | 12.4 s (11.3), 1.48 GB |

- eca-deg wins every cell: 3.6x (K562 vs the control, 64 threads, medians) to 110x (Fat r2.0, 64 threads), with
  less memory in every cell (illico 9.6 GB at 64 threads on K562 vs the rest).
- The node was noisy for both tools: medians far above the fastest call (eca-deg K562 vs the control at 64
  threads 1.18 against 0.28 s; illico K562 vs the rest at 64 threads 18.0 against 10.3 s, its first call 3.6 s), and
  both Fat clusterings in one call took 0.082 s in round 1 and 0.278 s in round 2. eca-deg at 1 thread is also
  slower here than on Rome (10.2 against 6.5 s). Not investigated; these numbers show the ratio, not the node's
  best. The engine alone on this node class was 0.142 s for K562 vs the rest at 64 threads (12-06).

Script: `snap-012.BhH1/job_bench.sh`; results `runs/deg-dev-20261203/results-54921671.jsonl`.

### Sapphire Rapids again, NUMA-pinned (12-08)

The same node (sh04-01n16) has 4 sockets of 16 cores and 1 TB each; the first run left placement to the kernel. Rerun
with every tool pinned the same way: up to 16 threads on socket 0 with its memory (`numactl --cpunodebind=0
--membind=0`), 64 threads with memory interleaved over the 4 sockets (`numactl --interleave=all`). eca-deg 0.1.4
(image wheel; the CPU engine as 0.1.2's), job 55061874; illico job 55151668 (the first job ran eca-deg only: the tool
list went in unquoted). Median of three calls after the first (the fastest within 1 % of it in every cell now),
memory = peak RSS above the input:

| Task | Threads | eca-deg 0.1.4 | illico | eca-deg faster |
|---|---|---|---|---|
| K562, every group vs the rest | 1 | 5.98 s, 0.57 GB | 81.8 s, 1.18 GB | 13.7x |
| | 8 | 0.801 s, 0.57 GB | 11.3 s, 2.38 GB | 14.1x |
| | 64 | 0.152 s, 0.57 GB | 3.45 s, 9.57 GB | 22.7x |
| K562, every group vs the control | 1 | 6.62 s, 0.57 GB | 94.9 s, 1.19 GB | 14.3x |
| | 8 | 0.883 s | 14.3 s, 1.20 GB | 16.2x |
| | 64 | 0.166 s | 3.13 s, 1.50 GB | 18.9x |
| Fat r1.0 round | 1 | 1.44 s, 0.10 GB | 71.1 s, 0.13 GB | 49x |
| | 8 | 0.205 s | 10.8 s, 0.37 GB | 52x |
| | 64 | 0.087 s, 0.11 GB | 3.52 s, 1.56 GB | 41x |
| Fat r2.0 round | 1 | 1.60 s, 0.13 GB | 68.0 s, 0.18 GB | 43x |
| | 8 | 0.228 s | 11.1 s, 0.38 GB | 49x |
| | 64 | 0.066 s, 0.15 GB | 4.38 s, 1.56 GB | 66x |

Both Fat clusterings in one call: 1.91 s (1 thread), 0.27 s (8), 0.068-0.073 s (64), against 2.94 / 0.41 / 0.10 s
for two calls. Pinning is what changed (the CPU engine is the same): eca-deg 1 thread 10.2 -> 5.98 s, 64 threads
1.68 -> 0.152 s; illico 64 threads 18.0 -> 3.45 s. Use these numbers, not the first run's.

## Accuracy (against exact, unquantized ranks)

- **Fat**, our engine with ties uncorrected vs eca-rsi's current engine (scanpy Wilcoxon, no tie correction):
  top 10 identical, top 50 49-50 of 50, Spearman ρ 1.0, max |Δz| 0.033, padj < 0.05 sets Jaccard ≥ 0.9992,
  pct identical, logFC median |Δ| 0.0008 (max 0.13).
- **Fat, tie correction on** vs the current engine: top 10 median 2 of 10 shared, top 50 about 24 of 50,
  |Δz| up to 173, padj < 0.05 Jaccard 0.43-0.65 (the corrected test calls about 1.7x as many genes).
  The difference is the tie correction itself, not the levels: genes with many zeros get much larger |z|, by
  different factors. So the library keeps `tie_correct=True` (statistically right, scipy's and illico's default),
  and a caller that must keep today's markers passes `tie_correct=False`.
- **K562 OVO, all 2,057 perturbations vs control** (exact U and tie term by searchsorted into the control's sorted
  columns, `bench/acc_k562.py`; the hardest case: small effects): top 10 identical in 1,923 (ties uncorrected) /
  1,948 (corrected) comparisons, 9 of 10 in the rest; top 50 at least 48 / 47 of 50; Spearman ρ ≥ 0.99997;
  max |Δz| 0.066 (median 0.035); padj < 0.05 genes in total 866,520 exact against 866,464 ours (uncorrected),
  1,174,506 against 1,174,458 (corrected); the lowest set overlap (Jaccard 0.67) is a comparison with 3 exact
  against 2 significant genes, all differences sit at the 0.05 line; pct identical; max |ΔlogFC| 0.038.
  Two decimals are enough. The tie correction moves far more than the levels do here too: 35 % more significant
  genes with it.

## Correctness on other CPUs

- Zen 4 (dev node, EPYC 8224P): dispatch picks `znver4`; the suite passes, including every runnable build giving
  the same bytes.

## Independent review before 0.1.1 (Codex, 12-05)

Codex (gpt-6.2-astra, xhigh, read-only) reviewed the gpu branch at 66afeb5 (the 0.1.1 candidate); its report is
`wheels/v0.1.1/codex-review-66afeb5.md` in the run directory. Every finding was run against the built 0.1.1 wheel
(`wheels/v0.1.1/review/repro.py`); tests/test_inputs.py holds one test per confirmed finding (all 7 fail on the
66afeb5 wheel, pass after the fixes).

| Finding | Checked | Fix |
|---|---|---|
| Fewer OpenMP threads than `n_threads` (OMP_THREAD_LIMIT, OMP_DYNAMIC, a nested region): pass 0 and the copy gave chunk k to thread k, so the other chunks' rows were never counted | wrong result: 2 threads asked, 1 granted, pct1 0.667 -> 0 | the chunks are loop iterations (`omp for schedule(static, 1)`), the largest level a max over chunks; same assignment when all threads come |
| A dense view whose rows are not a whole number of elements apart (structured array field, strides (9, 4)) | wrong result: row starts read from the wrong byte | copied when `strides[0] % itemsize` |
| `Result.pvals`, `pvals_adj` and `logfc` in numpy/scipy, the table in msun | different: complete separation of 723 + 723 cells, scipy erfc 0, the table a subnormal p | the attributes come from the table's code (one full table, scattered back, kept): the same bytes |
| CSR `indptr` not checked (length, start, monotone, end within the arrays) | read past the arrays | checked at the Python boundary (host and cupyx) |
| Non-native byte order: `>f8` narrowed to float32 | level 2 -> 1 for 0.015 | float64 stays float64 in native order; complex rejected |
| `levels_per_unit` 0, negative, NaN | NaN/inf means | must be a positive number |
| logFC where expm1 overflows (means above ~709: counts at levels_per_unit 1) | NaN for equal means | `em::logfc`: where the direct formula is not finite, the difference of the logs (x log2 e where expm1 overflows); the vector path only takes finite lanes, so the same bytes |
| A grouping of only -1 among several | IndexError for the whole call | empty runs for it |
| Unsigned codes; a comparison label 0.9 taken as group 0 | OverflowError; silent | unsigned codes converted; labels through `operator.index` (TypeError) |
| GPU host CSR with a row longer than the gene count (repeated columns) | the chunk loop never advanced (hang) | E_UNSORTED from the row lengths |
| GPU scratch allocated for every block of the card before the block count was cut to the genes | 1.17 GiB for one gene at level 65,535 | cut first |
| GPU: device memory taken before the call lock (two waiting calls hold both inputs); the lock released before the stream drained on an error path (the next call could refill a pinned buffer in flight); an event leaked when the second one failed | by reading | the lock first, a guard drains the stream on every exit, events destroyed on a failed constructor |
| `table()`: a failed allocation inside the OpenMP region ends the process; a thread per requested thread even for one tile | by reading | threads capped at the tiles, allocations caught in the region and raised after it as MemoryError |
| 1 billion cells (int32 weights), blocks over 2^32 values, 2^31 genes | limits | checked: fewer than 2^30 rows and 2^31 columns, `block_entries` at most 2^31 |
| GPU tests skipped on any RuntimeError; the int64 CSR tests could get int32 indices back from scipy's constructor | test gaps | skipped only without a GPU or driver; int64 set after construction and asserted |
| pandas only a test dependency though `table()` needs it | packaging | a dependency |

Not changed: the sdist (none is published; the wheels come from `tools/build-wheels.sh`); the ISA check exempts any
`[clone .…]` function (needed for emath's clones inside the variant objects; it cannot tell a baseline object's own
clone); explicit zeros in a CSR still take space in the copy and on the GPU (results are right; such matrices are
rare).

After the fixes (snapshot `rev1`), L40S (job 54834926): 37 tests passed on the card; K562 from device memory at 16
threads, full table, vs rest 0.397 s (engine 0.212), vs control 0.379 s, as before (0.404 / 0.398 s). CPU, Milan dev
node (sh03-17n14), 4 threads, K562 CSR with the top-50 table, three alternating rounds before / after: vs rest
2.16-2.17 / 2.12-2.17 s, vs control 2.31-2.39 / 2.31-2.37 s (`rev1/ab_k562.sh`).

Codex's optimization ideas, to measure next: (1) the table's top k rows on the GPU, only C x k rows to the host
(the dropped GPU table brought all 17.6 M down); (2) on cupyx input, counting while packing, or scattering from the
CSR directly without the 4-bytes-a-value packed copy; (3) the CPU top-k prescan walks a tie block once per selected
gene (O(k x block) when many genes tie); (4) GPU scratch by task (no reference-set histograms for vs-rest only; one
high-level gene pushes every gene to global scratch); (5) the full table's logFC recomputes expm1 of a shared
reference's mean for every comparison.

## Review before 0.1.2 (12-05)

A review workflow read the changes since 0.1.1 (the Python wrapper, the CPU engine, the GPU fused path) and ran
what it found against the 0.1.1 and 0.1.2-candidate builds (`review-0.1.2/` in the run directory: a 131-case
wrapper harness, hashes and ASan builds of the engine, the u128d conversion on 23.76 M values, the ISA check).
The engine and the GPU path had no defect: the same bytes as 0.1.1 across builds, threads and block sizes, ASan
clean. One confirmed wrapper bug (both verifiers), fixed with a test (fails before, passes after):

| Finding | Checked | Fix |
|---|---|---|
| The per-call reference cache keyed any tuple or frozenset: a reference of 0-d integer arrays (cupy's `tuple(array)`) raised TypeError (unhashable), and `(0.0, 3.0)` after an equal `(0, 3)` hit the cache and passed where it alone raises TypeError | both reproduced; 0.1.1 accepted the 0-d arrays and rejected the floats | only ints, or tuples/frozensets of ints, are cache keys; anything else goes through `_as_set` each time, as in 0.1.1 |
| One grouping with no excluded cell and no empty group handed the caller's codes to the engine uncopied (a no-copy view when already int32); the engine reads them twice without the GIL | by reading (a caller changing the array from another thread meanwhile) | copied (`astype(np.int32)`, 1.2 MB for K562) |

Not changed: `madvise` is called on kernels before 4.6 too (harmless there, measured); the copy buffer can reach 512 MB
on the 768-per-row builds (in the notes); the GPU scatter reads the CSR indices a second time without checking them
again (a concurrent change by the caller is undefined, as for any numpy input).

### As eca-rsi calls it (12-06)

eca-rsi's `cellgraph.wilcoxon` passes one grouping of int32 codes, references as lists, `tie_correct=False`,
`device="gpu"` on a pool GPU task (a host CSR), and reads the full table with object gene names. `compat-012.8Bvb/`
in the run directory runs that pattern on Fat (both clusterings, globals and locals) and K562 (vs rest, vs the
control), ties corrected and not, 12 cases, and hashes the result arrays, both tables' columns and their dtypes.

| Run | Result |
|---|---|
| CPU, session node (Skylake-SP, avx2 build), 4 threads: 0.1.2 image and general cp312 wheels against the 0.1.1 image wheel | 12/12 the same bytes, dtypes the same (comparison, rank int32; gene category; the rest float64) |
| L40S, job 54884221: host CSR with `device="gpu"` and a cupyx CSR, 0.1.1 and 0.1.2 image wheels, against CPU 0.1.1 | 48/48 the same bytes. Engine time, host CSR: unchanged (K562 0.43-0.45 s; that path's code did not change); cupyx CSR: K562 0.361-0.365 -> 0.324-0.332 s |

The wrapper's own work (run_engine a no-op, `compat-012.8Bvb/overhead.py`, median of 15 or 7 calls):

| Calls | 0.1.1 | 0.1.2, references as lists | 0.1.2, as tuples | 0.1.2, other |
|---|---|---|---|---|
| Fat r1.0, 56 comparisons (eca-rsi's kind) | 3.19 ms | 2.06 | 2.13 | |
| Fat r2.0, 90 comparisons | 3.41 ms | 2.17 | 2.15 | |
| K562, 2,057 against the control | 25.6 ms | 12.4 | 7.2 | an int: 5.8 |
| K562, 2,058 against the rest | 10.0 ms (explicit) | 4.5 (explicit) | | `None`: 4.0 |

The release job (54881845, L40S on sh04-01n10, 38 tests passed with each cp312 wheel) timed K562 from device memory
at 0.256 s with the general wheel and 0.177 s with the image wheel (0.1.1: 0.210-0.216 for both). Their sm_89 code is
the same instruction for instruction (`cuobjdump -sass`, only the anonymous namespace's name differs). Job 54890787,
same node, three rounds alternated, median of 5: general 0.257 / 0.265 / 0.265 s, image 0.263 / 0.262 / 0.267,
0.1.1 0.297 / 0.297 / 0.213. The wheels do not differ; the whole engine moves by ±0.05 s from run to run on that
shared 4-card node, more than the device path's 0.025 s saving, so the notes give the phase (packing, upload and
count 0.035 → 0.010 s, job 54835528) and the range.

eca-rsi gets the general gains (3.2-3.4 -> 2.1 ms) without a change. The reference cache only pays when many
comparisons share one reference; eca-rsi's local comparisons have a reference each, so tuples gain nothing there,
and lists are not made cache keys (no caller needs it; a tuple or an int is the caller's way).

## After 0.1.2: the result table and eca-rsi's calls (12-06)

The full table, split (`table.lG2F/` in the run directory; session node, Xeon Gold 5118, avx2 build, 8 threads,
median of 5): Fat r2.0 globals and locals (3,791,520 rows): C++ table 0.110-0.144 s, the Categorical gene column
0.011-0.022, the DataFrame 0.001, freeing it 0.03; `table()` 0.121-0.125 s. K562 vs the rest (17,622,654 rows):
C++ 0.38-0.44 s, Categorical 0.04, freeing 0.13-0.14; `table()` 0.435 s. `NUMPY_MADVISE_HUGEPAGE=1` changed nothing
on that node (AnonHugePages 4 MB in all: no huge pages to be had). The same C++ table into arrays already touched:
Fat 0.118 → 0.122 s (pages cost nothing at this size), K562 0.380 → 0.300 s (80 ms of page faults). Fat at 1 / 4
threads: 0.49-0.55 / 0.17 s.

`perf` of the 1-thread table (Fat): about 30 % gathering the tile's columns from the gene-major results (a tile is
8 comparisons, so half of each 64-byte line of the 4-byte arrays is read for nothing), 29 % the log fold change (two
expm1 and a log2 per row), 17 % writing the rows, 12 % the |z| radix sort; erfc little.

eca-rsi's production DEG takes top-50 tables (`ecarsi/stages/common.py`: `compute_deg(..., top_n=50)`), where the
table is small: Fat, 4 threads (busy session node), engine 1.0-1.4 s per call, top-50 table 0.036-0.060 s. The full
table matters to callers that keep every gene (benchmarks against rank_genes_groups), not to eca-rsi.

What does matter there: a DEG stage calls the engine four times on the same matrix (r1.0 and r2.0, globals and
locals: `msp/integrate/deg.py` `compute_deg`), each pass reading, levelling and transposing the whole matrix again.
One call with both groupings and all four lists (`onecall.py`), Milan dev node (EPYC 7543P), 4 threads, 3 rounds
alternated: 4 calls 1.350-1.405 s, 1 call 0.484-0.495 s, the same top-50 rows. That change is eca-rsi's.

## A scanpy-compatible front end and PyPI (12-06)

0.1.2's five general wheels are on PyPI (`pip install eca-deg`; on a Milan dev node the installed package picked
the avx2 build; the cp312 wheel's sha256 matches the release's). `eca_deg.rank_genes_groups(adata, groupby, ...)`
(0.1.3) takes scanpy's arguments for the Wilcoxon test and writes scanpy's `adata.uns` layout. Checked in
`tests/test_scanpy.py` against scanpy 1.12.6 (the science image 20261204-3) on 600 cells x 80 genes with values on
the 0.01 grid, 4 groups with markers and 20 cells without a group: every group against the rest, tie correction
off and on, BH and Bonferroni; a reference group with a subset of groups; n_genes; rankby_abs with a log1p base of
2, read from `.raw`; a layer. Per gene the scores are scanpy's to the float32 bit (largest difference 0.0 on the
first case), pvals and pvals_adj within 1e-6 relative, logfoldchanges within 1e-4, pts and pts_rest equal, params
equal, and `sc.get.rank_genes_groups_df` reads the result. Genes whose values are all equal: scanpy computes 0/0
under tie correction and stores 0, eca-deg gives z = 0, the same. Ordering differs only among equal scores (scanpy's
argpartition order is arbitrary, eca-deg lists them by gene index). The default path takes the rows from
`Result.table` (the top n_genes per group), rankby_abs and a log1p base from the full arrays.

### rank_genes_groups on K562: building scanpy's records (12-06)

K562 every group against the rest with every gene (scanpy's default `n_genes=None`: 2,058 groups x 8,563 genes =
17.6 M rows), 8 threads, on the session's node (sh02-08n56, 16 CPUs shared with other sessions: the engine's own
time swings 1.6-2.8 s there). The first version took 4.2-5.2 s, the engine 1.6-2.3 s of it. cProfile of one call
(4.48 s): engine 1.90, `np.empty` 0.92, field assignment 0.90, the table 0.36, the rest 0.41 s.

- `np.rec.fromarrays` (what scanpy does, through pandas' `to_records`) took 1.55 s for the names; an empty array
  filled field by field 0.54 s (the take 0.25, the assignment 0.29), but `np.empty` of a structured array with
  2,058 object fields costs 0.9 s by itself: numpy sets every object field of every record to None, field by field.
- Filling in blocks of rows (64, 256, 1024 rows, all fields per block): 1.48-1.62 s, no gain: the cost is not the
  stride. Dropped.
- Kept: the records as a view of a (k, C) array (C fields of one type are the same bytes as k rows of C values).
  numpy's `view()` refuses object dtypes; the array interface takes them (`O` is in its specification), the view
  keeps the array that owns the references. Floats: a transposed copy and a view 0.15 s against 0.19 s.
- The four transposed copies then cost 1.28 s (numpy's transpose, 0.5 GB/s): the table writes the rank-major layout
  itself (`_make(by_rank=True)`, internal). Written straight, every row of a comparison goes to another cache line:
  the table alone (K562 full, 8 threads) 0.36-0.38 -> 0.74-0.83 s on fresh pages, 0.30 -> 0.60 s on touched ones.
  Kept: each thread buffers its tile's rows (8 comparisons, 56 bytes a row) and writes them out rank by rank:
  0.59-0.64 s fresh, 0.41-0.52 touched. The rest were page faults (every thread touches every page): kept, the
  outputs first touched on 2 MB pages one thread per piece before the rows (engine.cpp's huge_zeros), for both
  layouts: default 0.31-0.34 s fresh (was 0.36-0.38), by_rank 0.45-0.47 s. What is left of the difference: a row of
  2,058 values is not a multiple of a cache line, so the tile's 8 values straddle two lines; scanpy's records have no
  padding.
- After: rank_genes_groups 2.76 s with the engine 1.94 s, 0.82 s around it (was 2.6 s): the table 0.43, the names'
  take 0.25 (17.6 M references), the casts 0.08.

### Table tiles of 16 comparisons (12-06, dropped)

Tiles of 16 comparisons instead of 8 (the tile's 4-byte columns read as whole cache lines), K562 every group vs the
rest, Milan dev node (EPYC 7543P), 4 threads, table only, median of 5, two builds of main alternated over 3 rounds
(`tb16.YJzc/`), same hashes: full table 0.360-0.368 -> 0.369-0.372 s, rank-major full table 0.523-0.532 ->
0.498-0.510 s, top 50 0.089-0.090 -> 0.085-0.086 s. Under 5 % where it gains and a loss on the default full table:
dropped, TB stays 8. At 4 threads the full table (0.36 s) is a quarter of the engine's call (1.54-1.59 s).

## GPU: the results on 2 MB pages (12-06, kept)

The GPU engine's result arrays (allocated by the caller's numpy) were first touched by the download, 4 KB at a
time. As the CPU engine does since 0.1.2: madvise(MADV_HUGEPAGE) on the arrays' inner 2 MB pieces and one host
thread per piece touching them while the kernels run (src/gpu.cu `touch`). A = 0.1.3's general cp312 wheel, B = the
same with the new `_gpu.so`; matrix in device memory, 16 threads, 5 calls per case after a warm-up, 3 rounds
alternated; job 54978212 on an H100 80GB (sh04-01n01, Xeon 8462Y+, THP madvise; the L40S queue had held the job
for hours, and A and B share the card, so any card with 24 GB did). Every hash the same.

| | A (0.1.3) | B (2 MB pages) |
|---|---|---|
| K562 every group vs rest, call min / median | 0.083-0.089 / 0.084-0.198 s | 0.076-0.078 / 0.078-0.115 s |
| K562 vs the control, median | 0.084-0.085 s | 0.076-0.077 s |
| Fat round (both clusterings), median | 0.063-0.064 s | 0.063 s |
| freeing the results (K562) | 0.028-0.032 s | 0.002 s |

The K562 medians vs rest swing on this shared node in both (one slow round each); the minima and the control
case, which hold still, show B about 0.007 s (8-9 %) faster. Freeing a result on 2 MB pages costs almost nothing:
0.03 s less after every call, outside wilcoxon()'s own time. Fat's results are small; no change. Merged.

## GPU stage split on the L40S (12-07)

Job 54921470 (sh04-11n09, L40S, Xeon 6426Y, THP madvise): the 0.1.2 image wheel (gpu.cu as in 0.1.3, so before
the 2 MB result pages), matrix in device memory, 16 threads, `ECA_DEG_PROFILE=1`, 2 rounds with numpy's own huge
pages off and on (`NUMPY_MADVISE_HUGEPAGE`). Steady calls (round 1; round 2's first case had a slow PCIe spell,
download 0.09-0.12 s, in both settings):

| stage (s) | K562 vs rest | K562 vs the control | Fat round |
|---|---|---|---|
| wilcoxon() wall, median | 0.155-0.158 | 0.145-0.146 | 0.093-0.094 |
| engine total | 0.141 | 0.130 | 0.077 |
| prep / alloc | 0.002 / 0.001 (first call 0.031-0.034) | 0.002 / 0.001 | 0.000 / 0.000 |
| pack + upload + count | 0.014 | 0.014 | 0.004 |
| layout | 0.044 | 0.044 | 0.011 |
| genes | 0.055 | 0.043 | 0.052 |
| download | 0.024 | 0.024-0.025 | 0.008-0.009 |
| outside the engine's total (Python, device frees) | 0.014-0.017 | 0.015 | 0.016 |
| freeing the results afterwards, numpy huge pages off / on | 0.016-0.018 / 0.001-0.002 | 0.016-0.017 / 0.001 | 0.005-0.006 / - |

- numpy's huge pages do not change wilcoxon()'s time; they make freeing the results cheap. The engine's own 2 MB
  pages (kept 12-06 on the H100) give that without the environment variable.
- The kernels (layout and genes) are 64-70 % of the K562 call and 0.063 of Fat's 0.077: the next GPU target.
- Device buffer reuse can win at most the part outside the engine's total, 0.014-0.017 s (10-17 %), and that part
  also holds Python's work; steady-state allocation is already 0.001 s. Next: time the frees inside that gap
  before deciding.

Script: `runs/deg-dev-20261203/gpuhost.Chwd/` (gprof.py, job.sh).

## GPU kernels and device memory (12-07; 0.1.4)

Candidates on branch gpu-opt (not merged), each A/B'd on an L40S (Xeon 6426Y; bench.py: K562 vs rest, K562 vs
the control, the Fat round, tie on and off, matrix in device memory, 8 threads, 5 calls after a warm-up, 3 rounds
alternated, median per round). Every candidate gave base's bytes in every case.

- **v3, kept: statistics on 32 lanes.** genes_kernel had lane 0 of each warp compute every comparison's z, means
  and counts in FP64 (ncu, base: FP64 pipe 86 %, issue slots 9 %). Now each lane holds one comparison's sums and
  put() runs on 32 lanes at once. genes stage K562 0.055 -> 0.012 s, Fat 0.061 -> 0.053 s.
- **Own memory pool, kept.** Device buffers from eca-deg's own pool per device (cudaMemPoolCreate, release threshold
  unlimited), freed with cudaFreeAsync: a call reuses the last call's memory. The frees had cost 0.010-0.012 s per
  K562 call and 0.008 s per Fat call; now 0. `eca_deg.release_gpu_memory()` trims the pool. The device's default
  pool is left alone (other libraries in the process use it). The same pool with release threshold 0 (v4k0) is
  worse than cudaFree: 0.060 s of frees per K562 call.
- **v1, dropped: shared memory sized by the call** (no jobs area without local comparisons, no tie area without
  tie correction): 3 blocks per SM instead of 2 where it fits. Mixed: Fat no-tie 0.088 -> 0.074 s, but K562 vs rest
  0.109 -> 0.114 s and Fat with tie 0.097 -> 0.102 s (genes 0.012 -> 0.018 s on K562 vs rest at 3 blocks).
- **v2, dropped: count and scatter by chunks of rows** (512 threads, per-chunk cursors in shared memory, two 16-bit
  cursors per word): layout 0.041 -> 0.474 s. ncu (job 55000833): scatter_chunk 478 ms against scatter_csr's 61 ms,
  1,818 cycles per issued instruction, of them 647 waiting on the LG queue and 550 on the MIO queue; DRAM 30 %,
  SM 5 %; 2.43 G global sectors mostly uncoalesced (a group start per value) and 96 M excess shared wavefronts (the
  packed atomics with return). The layout stays as it is (L2-bound, 69-72 %).
- **v5, dropped: genes in slices**, each slice's results downloaded on a second stream while the next slices run
  (4 or 8 slices): within the spread of the pool alone (K562 vs rest 0.100-0.105 against 0.097-0.107 s).

| median per round (s) | base (0.1.3) | + v3 | + v3 + own pool (0.1.4) |
|---|---|---|---|
| K562 vs rest, tie | 0.151-0.155 | 0.109-0.112 | 0.098-0.100 |
| K562 vs rest, no tie | 0.153 | 0.110 | 0.098 |
| K562 vs the control, tie | 0.141-0.142 | 0.113-0.114 | 0.101-0.103 |
| K562 vs the control, no tie | 0.142 | 0.110-0.111 | 0.098-0.099 |
| Fat round, tie | 0.105-0.106 | 0.096-0.097 | 0.091-0.094 |
| Fat round, no tie | 0.095-0.096 | 0.088 | 0.083 |

(job 55004861, sh04-01n12; job 55000360 the same for base and + v3 and the other candidates; the GPU tests,
with a call after release_gpu_memory(), 12 passed there.) The K562 call is now layout 0.041, download 0.028,
genes 0.012, count 0.010 s: the layout (scatter) and the download are what is left.

Scripts and outputs: `runs/deg-dev-20261203/gpuopt.ZfQJ/` (bench.py, ab.sh, final.sh, ab-*.out, final-*.out,
ncu-scatter.sh).

## GPU at 16 threads, and against rapids-singlecell with 0.1.4 (12-07/08)

**16 threads on an L40S node.** With the full table built after every call (the rapids comparison's workload),
0.1.4's engine took 0.100 s at 8 threads and 0.19-0.21 s at 16 (job 55071976, sh04-11n09). Repeated calls without
the table (bench.py, job 55095981, sh04-07n12) did not show it: K562 vs rest 0.095-0.098 s at 16 threads against
0.1.3's 0.150-0.152 s, same at 8. When it happens the time goes to the two host steps: the touch of the result pages
(the genes mark 0.045-0.055 s for a kernel of 0.012) and the copies from the pinned buffers (download 0.10 against
0.026 s). 0.1.3 shows the same slow download on a process's first call. These nodes: Xeon Gold 6426Y, 4 NUMA nodes,
THP `defrag` = always, the job's 16 CPUs spread over the sockets.

Switches in an experiment build (job 55101305, sh04-07n11, bench_ours3 workload, K562 vs rest from device memory,
3 rounds, engine median per round):

| 16 threads | engine | with the full table |
|---|---|---|
| 0.1.3 | 0.176-0.245 s | 0.273-0.405 s |
| 0.1.4 | 0.099-0.198 s | 0.201-0.353 s |
| touch on at most 8 threads | 0.140-0.180 s | 0.242-0.372 s |
| no touch (the copies fault) | 0.103-0.182 s | 0.207-0.288 s |
| no 2 MB pages | 0.138-0.249 s | 0.244-0.375 s |
| copies on at most 8 threads | 0.128-0.137 s | 0.236-0.241 s |
| touch and copies on at most 8 threads ("c8") | 0.099-0.102 s | 0.206-0.244 s |

At 8 threads every variant gave 0.099-0.105 s except no 2 MB pages (0.131-0.143 s).

c8 against 0.1.4 (same hashes in every case; GPU tests 12 passed on both cards):

| | L40S (job 55114669) 0.1.4 / c8 | H100 (job 55114672) 0.1.4 / c8 |
|---|---|---|
| bench.py K562 vs rest, 16 threads, median per round | 0.093-0.095 / 0.096-0.100 s | 0.074-0.076 / 0.076-0.078 s |
| the same, slowest single call | 0.198-0.212 / 0.103-0.107 s | 0.080-0.100 / 0.078-0.094 s |
| K562 vs the control, 16 threads, median per round | 0.095-0.190 / 0.097-0.100 s | 0.072-0.079 / 0.074-0.080 s |
| bench_ours3, 16 threads, engine / with table | 0.099 / 0.200-0.203 against 0.100-0.102 / 0.204-0.282 s | 0.077-0.078 / 0.163-0.164 against 0.079-0.080 / 0.172-0.178 s |
| 8 threads | the same | the same |

Not kept (owner, 12-08): c8 removes the L40S node's occasional doubling but costs the H100 1-3 % in the engine and 5-8 %
with the table (pages first touched by 8 threads sit on fewer NUMA nodes for the 16-thread table). At 8 threads both
cards are as fast as at 16 and steady, so the README says: on such nodes call the GPU engine with `n_threads=8`.
Branch `archive/gpu-hostcap`.

**Against rapids-singlecell** on the same kind of node (L40S, Xeon Gold 6426Y, 16 CPUs). rapids: job 55061892,
`rsc.tl.rank_genes_groups`, tie correction, every gene; eca-deg 0.1.4: `wilcoxon(device="gpu")` plus `table(full=True)`
(every gene of every comparison with z, p, BH, logFC and both fractions), jobs 55071976 and 55114669. Median of the
calls after the first:

| Task | Input | eca-deg 0.1.4, 8 threads | eca-deg 0.1.4, 16 threads | rsc 0.18.1 | rsc 0.19.0rc2 |
|---|---|---|---|---|---|
| K562 vs rest | host | 0.649 s | 1.26 s | 1.86 s | 1.63 s |
| | device | 0.259-0.322 s | 0.200-0.338 s | 1.55 s | 1.37 s |
| K562 vs the control | host | 0.737 s | 1.27 s | 2.06 s | 1.23 s |
| | device | 0.322 s | 0.410 s | 1.47 s | 0.96 s |

From device memory eca-deg is 3.0-6.0x faster than rapids' exact test (8 threads); from host memory 1.7-2.9x at 8
threads, but at 16 threads the host path is slower than at 8 on this node (host packing; the same NUMA effect, not
studied further). The engine alone from device memory: 0.10 s; the rest is the table on the CPU.

## Wheels for glibc 2.17 (CentOS 7, manylinux2014; 12-06)

A user on CentOS 7 nodes (glibc 2.17) could not install the wheels. The code itself needs no glibc symbol newer
than 2.17 (`_core` 2.14, `_gpu.so` 2.17); what fails is libstdc++: the manylinux_2_28 build needs GLIBCXX_3.4.21
from the system's libstdc++, CentOS 7 has 3.4.19, and the tag says glibc 2.28. The manylinux2014 image's own
compiler (devtoolset-10, GCC 10.2) does not know `-march=x86-64-v3`, `x86-64-v4` or `znver4`: building with it
would drop three of the five CPU builds.

Built instead in quay.io/pypa/manylinux2014_x86_64 with conda-forge's GCC 14.4 (`gxx_linux-64=14`,
`sysroot_linux-64=2.17`; the compiler and its libgomp need only glibc 2.17), `LDFLAGS="-static-libstdc++
-static-libgcc"`, auditwheel `--plat manylinux2014_x86_64` (libgomp bundled as before). Main 98578bb, cp312:

- tag manylinux2014 / manylinux_2_17; no libstdc++ or libgcc_s dependency left; ISA check clean.
- On glibc 2.17 (the image itself) with numpy 2.2.6, scipy 1.16.3, pandas 2.3.2: 28 passed, 12 skipped (scanpy,
  GPU).
- Against 0.1.3's manylinux_2_28 wheel (same code but the two lines of 98578bb): the same bytes (K562 vs rest and
  a Fat round, every output array and the top-50 tables), and the same speed. Milan dev node (EPYC 7543P), 4
  threads, 5 calls after one warm-up, 3 rounds alternated:

| | 0.1.3 manylinux_2_28 | manylinux2014, GCC 14.4 |
|---|---|---|
| K562 every group vs rest, median | 1.559-1.576 s | 1.544-1.570 s |
| Fat round, median | 0.471-0.476 s | 0.469-0.472 s |

  (A first try on the shared session node, Skylake, was useless for time: 1.3-6.1 s from round to round; the
  hashes agreed there too.)
- The GPU engine builds the same way (nvcc 12.8 with `-ccbin` the conda g++, static libstdc++): glibc 2.17
  symbols at most, no libstdc++ dependency; not run on a GPU yet.

- A crash the tests did not show (found by the eca-umap session on its own wheel): the static libstdc++ left its
  STB_GNU_UNIQUE symbols exported (`_gpu.so` 106 of 4,244 exported symbols, `_core` 5 of 888, among them the
  locale facet ids and std::string's `_S_empty_rep_storage`). Such symbols bind process-wide whatever RTLD_LOCAL
  says, so they mix with the system libstdc++ a later module loads: on glibc 2.17, loading the GPU engine and then
  `from scipy.spatial import cKDTree` aborts with `free(): invalid pointer` in `std::locale::_Impl`. The tests
  import scipy first, which does not trigger it. Fixed by `-Wl,--exclude-libs,ALL` (nvcc: `-Xlinker
  --exclude-libs,ALL`): 0 UNIQUE, 7 and 3 exported symbols; every Python survives eca-deg (CPU, then the GPU
  library) before cKDTree and the reverse. The first five wheels were never uploaded.
- Released 12-06 as extra files of 0.1.3 (built from c36be6b with `tools/build-wheels.sh manylinux2014`, owner's
  OK): on glibc 2.17 every Python 28 passed, 12 skipped; the GPU tests 11 passed on an RTX 2080 Ti (job 54974321,
  the uploaded `_gpu.so`); `pip install eca-deg==0.1.3 numpy==2.2.6` from PyPI in the manylinux2014 image takes the
  new wheel.

Scripts and outputs: `runs/deg-dev-20261203/ml2014.u64t/` (ab.py, ab.MLN.txt, order.py, test-ml2014-b.txt,
gputest.sh).

## Pitfalls met

- setuptools did not relink after an engine change because the variant objects were not dependencies of the
  extension; tests ran the old module. `depends=["src/engine.cpp", "src/eca_deg.hpp"]` fixed it.
- The z order read-off (9f31ba1, after 0.1.0) stored one slot past `order` when a full table's last negative z
  came before larger positive \|z\|: harmless where malloc left slack, `free(): invalid pointer` at m = 50.
  The slot is never read; `order` has m + 1. Found by the cross-build test once it compared full tables;
  the suite now also passes a `-D_GLIBCXX_ASSERTIONS` build (`ECA_DEG_DEBUG=-D_GLIBCXX_ASSERTIONS`), which
  aborts on the old code.
- libm's `erfc` and scipy's differ by about 1e-13 relative, and scipy's reaches 0 where msun's still gives a
  subnormal p: the attributes now come from the table's code (same bytes).
- scanpy 1.13 (`wilcoxon_illico`) needs Python ≥ 3.13; the comparison environment is a separate 3.13 image.
