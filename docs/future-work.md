# Future work

Written 2026-12-06, after 0.1.2. Every number here is measured and recorded in [experiments.md](experiments.md);
an item is done when an alternated A/B (at least three rounds, same bytes) shows its gain beyond the run-to-run
spread of the node, and its result, kept or dropped, goes into experiments.md.

## Where things stand

| What | Measured |
|---|---|
| CPU, K562 every group vs the rest (310,385 cells, 2,058 groups) | whole Sapphire Rapids node (64 threads) 0.141-0.144 s; Rome 16 threads 0.559-0.562 s; Milan 4 threads 1.54-1.59 s |
| CPU, eca-rsi's DEG stage (Fat, both clusterings, globals and locals, top-50 tables) | Milan 4 threads: one call 0.484-0.495 s (four calls, as eca-rsi makes them today, 1.350-1.405 s) |
| GPU (L40S), K562 vs rest | matrix on the card: engine 0.18-0.27 s from run to run on a shared node; matrix in host memory: 0.43-0.45 s (host packing) |
| Result table, K562 vs rest, every gene (17.6 M rows) | 0.38-0.44 s at 8 threads, more than the whole-node engine; top-50 tables 0.02-0.06 s |

The CPU engine is past the easy gains: the ideas tried and dropped on 12-05 (sub-blocks, write combining, deeper
prefetch, socket teams, pipelining copy and count, largest gene first, pass 0 inside the copy) are in
experiments.md. What is left is mostly outside the engine's two passes.

## Next, in this order

1. **GPU, matrix on the card: the results' way to the host.** First the stage split of the current code under
   `ECA_DEG_PROFILE=1` (count, layout, per-gene kernel, download, the host's page touch, device frees). A related
   split points at the host side: the GPU result table experiment of 12-04 (not merged) measured device work 0.014 s
   against touching the caller's fresh pages 0.047, the download 0.054 and device frees 0.025 (job 54803839), and
   numpy's huge pages cut the touch to 0.013 s. Plan: the result arrays on 2 MB pages, first touched by the host
   threads one page each while the kernels run (what the CPU engine does since 0.1.2): done 12-06 (H100: K562 8-9 %
   faster, freeing the results 0.03 -> 0.002 s; experiments.md). Done 12-07 (0.1.4): device buffers from eca-deg's own
   pool, kept between calls, and the statistics on 32 lanes (K562 vs rest 0.153 -> 0.098 s on the L40S). Left on
   the GPU: the layout's scatter (0.041 s, L2-bound; chunked scatter tried and dropped) and the download (0.028 s).
2. **Head-to-head with 0.1.2.** Rome done 12-06 (experiments.md, "Rome again with 0.1.2": 1.4-2.0x faster than
   3800981 in every cell; memory lost one cell to illico, below); the Sapphire Rapids node (eca-deg and illico) done
   12-07 (3.6-110x, less memory in every cell; the node was noisy, a quiet rerun would give its best times). The table in experiments.md is from 12-04 (eca-deg 3800981). Again: illico and
   scanpy 1.13 `wilcoxon_illico` on the CPU, rapids-singlecell on the GPU; on a whole Rome node, a whole Sapphire
   Rapids node and an L40S; K562 vs rest, K562 vs the control, one Fat MSP round; top-50 and full tables; time and
   peak memory above the input. The README's speed table comes from it.
3. **The full result table**, for callers that keep every gene (rank_genes_groups-style output, and the
   head-to-head's full-table rows; `rank_genes_groups` takes every gene by default, as scanpy). From the 12-06
   profile: (a) done 12-06: the outputs on 2 MB pages, first touched in parallel (K562 full, 8 threads 0.36-0.38 ->
   0.31-0.34 s), and the rank-major layout for scanpy's records written a tile at a time; (b) the gather of the tile's columns, 30 %: tiles of
   16 comparisons for the 4-byte arrays (whole cache lines; today half of each line is read for nothing), or a
   blocked transpose; (c) the log fold change, 29 %: expm1 of a mean once per gene and group where groups repeat
   across comparisons or share a reference; (d) the rows, 17 %, and the |z| sort, 12 %, after those. Stop when
   the full table at a node's threads is below the engine's time there.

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

## Packaging and upkeep

- On PyPI since 0.1.2 (12-06, the five general wheels).
- CI since 12-06 (`.github/workflows/ci.yml`): ruff, the CPU build on Python 3.9, 3.12 and 3.13, the ISA check and
  the tests without a GPU (scanpy's on 3.12).
- Left from the 0.1.2 review: the GPU scatter reads the CSR indices a second time without checking them again (a
  caller changing them meanwhile is undefined); explicit zeros in a CSR take space in the copy and on the GPU.

## Features, not speed (the owner's call)

- Done in 0.1.3 (main, not released): `eca_deg.rank_genes_groups`, scanpy's Wilcoxon `rank_genes_groups` with
  one changed line; K562 every gene at 8 threads 0.82 s around the engine (scanpy's own record building, through
  pandas, would take about 2.6 s of that kind).
