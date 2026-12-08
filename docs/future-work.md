# Future work

Updated 2026-12-08, after 0.1.4 (first written 12-06, after 0.1.2). Every number here is measured and recorded in
[experiments.md](experiments.md); an item is done when an alternated A/B (at least three rounds, same bytes, at 8
and at 16 threads for the GPU) shows its gain beyond the run-to-run spread of the node, and its result, kept or
dropped, goes into experiments.md.

## Where things stand

| What | Measured |
|---|---|
| CPU, K562 every group vs the rest (310,385 cells, 2,058 groups), top-50 table | Sapphire Rapids node, NUMA-pinned: 1 thread 5.98 s, 8 threads 0.801 s, 64 threads 0.152 s (illico 81.8 / 11.3 / 3.45 s) |
| CPU, one MSP round of TS Fat (both clusterings in one call) | Sapphire Rapids, 64 threads: 0.068-0.073 s; 8 threads 0.27 s |
| GPU (L40S), K562 vs rest, matrix on the card | engine 0.095-0.100 s at 8 threads (layout 0.041, download 0.028, genes 0.012, count 0.010); with the full table 0.26-0.32 s (rapids-singlecell 1.37-1.55 s) |
| GPU (L40S), K562 vs rest, matrix in host memory | 0.65 s with the full table at 8 threads; 1.26 s at 16 threads |
| Result table, K562 vs rest, every gene (17.6 M rows) | 0.10-0.22 s after a GPU call (8-16 threads): more than the GPU engine itself; top-50 tables 0.02-0.06 s |

The CPU engine is past the easy gains: the ideas tried and dropped on 12-05 (sub-blocks, write combining, deeper
prefetch, socket teams, pipelining copy and count, largest gene first, pass 0 inside the copy) are in
experiments.md. The GPU candidates of 12-07 (call-sized shared memory, chunked count/scatter, sliced downloads, a
pool that releases at once) and of 12-08 (host steps on at most 8 threads) are there too.

## Done

- **GPU, the results' way to the host** (12-06/07): result arrays on 2 MB pages first touched while the kernels run
  (H100 8-9 %), statistics on 32 lanes and eca-deg's own device memory pool (0.1.4; L40S K562 vs rest 0.153 ->
  0.098 s).
- **Head-to-heads**: Rome (12-06), Sapphire Rapids NUMA-pinned (12-08, 13.7-66x faster than illico, less memory in
  every cell), L40S against rapids-singlecell (12-07, 3.0-6.0x from device memory). README tables.
- **Full table, part (a)** (12-06): outputs on 2 MB pages first touched in parallel (K562 full, 8 threads 0.36-0.38
  -> 0.31-0.34 s), the rank-major layout for scanpy's records written a tile at a time.

## Next, in this order

1. **GPU: the layout's scatter (0.041 s of a 0.095 s call) and the download (0.028 s).** These two are 70 % of the
   K562 call now that the per-gene kernel takes 0.012 s.
   - Scatter: L2-bound (ncu: L2 69-72 %, 2.41 G global sectors, mostly uncoalesced 2-byte level writes through
     global atomic cursors). The chunked version with cursors in shared memory was 8x slower (LG and MIO queue
     stalls; experiments.md). Ideas not yet tried: a warp-aggregated cursor per (group, gene) run (one atomic per
     run of equal genes in a row segment instead of one per value); writing 4-byte pairs where two values of one
     segment land side by side; sorting values by gene within a block in shared memory before the global write so
     each warp writes contiguous runs.
   - Download: 0.028 s for 5 arrays of comparisons x genes (z 8 bytes, two counts 4 bytes, two means 4 bytes) =
     24 bytes per cell of the table. Ideas: download the means as one array of float pairs and the counts as one
     array of int pairs (fewer, larger copies); counts as 32-bit only where a group exceeds 65,535 cells, else
     16-bit (halves 8 of 24 bytes); start each array's download as soon as its genes are done instead of after the
     whole kernel (the sliced-download try of 12-07 overlapped all five arrays together and gained nothing; one
     array at a time not tried).
   - Measure at 8 and at 16 threads on an L40S and an H100 (the 12-08 lesson: an 8-thread-only A/B missed a
     16-thread effect).
2. **Host memory as input on multi-NUMA nodes.** On the L40S node (Xeon 6426Y, 4 NUMA nodes) the GPU path from host
   memory takes 0.65 s at 8 threads and 1.26 s at 16 (job 55071976); the host packing reads the caller's matrix
   and writes the pinned buffers, and 16 threads spread over 4 sockets lose to 8. Not studied. First the stage split
   under `ECA_DEG_PROFILE=1` at 8 and 16 threads (pack, upload); then candidates: packing threads capped per
   NUMA node, or packing on the threads of the pinned buffers' node, or `numactl --interleave` advice in the README
   as for the CPU engine. The CPU engine at 16+ threads is the reference: the README's NUMA note says
   `--interleave=all` helps it.
3. **The full result table**, for callers that keep every gene (`rank_genes_groups` takes every gene by default, as
   scanpy). After a GPU call it is now the larger part: 0.10-0.22 s against the engine's 0.10 s for K562 (17.6 M
   rows). From the 12-06 profile: (b) the gather of the tile's columns, 30 %: tiles of 16 comparisons for the
   4-byte arrays (whole cache lines; today half of each line is read for nothing), or a blocked transpose; (c) the
   log fold change, 29 %: expm1 of a mean once per gene and group where groups repeat across comparisons or share
   a reference; (d) the rows, 17 %, and the |z| sort, 12 %, after those. A GPU-built table was tried on 12-04 and
   dropped (bringing 0.92 GB of rows to the host cost more than the CPU table); with the table smaller per row it
   may be worth one more look. Stop when the full table at a node's threads is below the engine's time there.

## Only on a trigger

- **Memory of the AVX2, Zen 2 and baseline builds** (up to +358 MB against 0.1.1, at about 350,000 rows): if a
  caller's tasks are killed for memory, a block rule from a byte budget. Today `block_entries` restores 0.1.1's
  blocks. Hit on 12-06 in the head-to-head: Fat at 1 thread on Rome takes 0.18 GB against illico's 0.13 (r1.0) and
  0.21 against 0.18 (r2.0); 0.1.1's blocks (41 MB of copy buffer instead of 123) would win that cell back and cost
  about 12 % of the call at 1 thread (the 12-05 block measurements). Owner 12-06: keep the speed (the blocks
  stay); on the large datasets, where memory matters, eca-deg stays far below illico and scanpy.
- **GPU from host memory.** Bound by the host packing (4 bytes a value over PCIe); packing on the GPU would send
  8 bytes a value. Nothing planned: the CPU engine is as fast with the same CPUs. Reopen for a caller with a GPU and
  very few CPUs.
- **Reusing a levelled matrix across calls.** One call with several groupings covers eca-rsi's case. Reopen when a
  caller cannot batch (comparisons known only after earlier results).
- **New CPU types** (Zen 5, Granite Rapids): measure the per-build defaults there; dispatch maps Zen 5 to the
  znver4 build today.
- **GPU host steps at 16+ threads** (12-08): on L40S nodes (4 NUMA nodes, THP defrag=always) a 16-thread GPU call
  occasionally doubles; capping the touch and download at 8 threads fixed it but cost the H100 1-8 %, so it was not
  kept (branch `archive/gpu-hostcap`) and the README advises `n_threads=8` for GPU calls. Reopen if a caller
  cannot pass 8, or if item 2 above finds a placement that fixes both cards.

## Packaging and upkeep

- On PyPI since 0.1.2 (12-06); since 0.1.3 also manylinux2014 wheels for glibc 2.17 (CentOS 7). Release recipe:
  `tools/build-wheels.sh general|manylinux2014|image`, then the suites on every wheel, the UNIQUE-symbol and
  import-order checks on glibc 2.17, and the GPU tests of the cp312 wheels on a card.
- CI since 12-06 (`.github/workflows/ci.yml`): ruff, the CPU build on Python 3.9, 3.12 and 3.13, the ISA check and
  the tests without a GPU (scanpy's on 3.12).
- Left from the 0.1.2 review: the GPU scatter reads the CSR indices a second time without checking them again (a
  caller changing them meanwhile is undefined); explicit zeros in a CSR take space in the copy and on the GPU.

## Features, not speed (the owner's call)

- Done in 0.1.3: `eca_deg.rank_genes_groups`, scanpy's Wilcoxon `rank_genes_groups` with
  one changed line; K562 every gene at 8 threads 0.82 s around the engine (scanpy's own record building, through
  pandas, would take about 2.6 s of that kind).
