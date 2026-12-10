# Bound JSON cache read-ahead

The installed Exca 0.6.2 JSON handler opens offset/length entries with default
Python buffering. On this filesystem a small requested JSON value can cause
megabytes of read-ahead. The candidate uses a registered loader only when
loading TimedArray caches, limiting buffering to the requested length or 8192
bytes. It preserves the JSON decoder, cache format, inline values, and explicit
caller loader replacements. Cache writers and published model settings are unchanged.

## Matched Voyager measurements

Each comparison used fresh processes interleaved before1/after1/after2/before2/
before3/after3 and separate profiles in one pod on vgr-10-31. Pods requested and
were limited to 8 CPUs, 32 GiB RAM and 12 GiB ephemeral storage. OMP, OpenBLAS and
MKL pools were limited to one thread; P3 PyTorch used two. The node and Ceph were
shared, with no cache eviction. These are CPU results, not accelerator timings.

Mayo used the same 2,048 existing native float16 cache keys in every arm. All
signal/header digests match. Process read characters fell from 7,751,500,379–384
to 7,629,453–458 bytes. This is process read volume, not physical Ceph device I/O;
read syscall counts were effectively unchanged. Original elapsed seconds were
108.33, 209.07, 2.88; candidate 49.90, 51.52, 66.72. The wide range, including an
original trial faster than every candidate trial, prevents a reliable end-to-end
speedup claim. This patch is justified by consistent read amplification reduction.
Peak process RSS was roughly 738–893 MB original and 888–890 MB candidate;
there is no demonstrated peak-RSS improvement.

The full published EEG P3 fixed-weight task used 8,000 windows (4,800 train,
1,600 validation, 1,600 test) with existing prepared caches and source signal
reads prohibited. Every trial/profile matched counts, input bytes, order and
prediction bytes across arms and the prior 1199145 full reference. Original
traversal seconds were 11.61, 7.81, 7.70; candidate 8.04, 8.05, 8.26. This task
shows no speedup (median 7.81 versus 8.05 s). The timer starts after driver imports;
it includes suite configuration, cached preparation, model creation and all split
predictions, but excludes Python startup and initial package imports. This is a
full cached task on the stated larger CPU reservation, not a cold-start small-machine
portability benchmark or a training schedule.

The 50 base regression tests passed, including JSON offset, Unicode, inline,
invalid payload and existing TimedArray round-trip tests. See comparison.json,
individual receipts, and timeline flamegraphs. Reproduction drivers retain the
campaign layout and require its pre-existing native caches; they contain no data.
No source records, cache payloads or credentials are included.

The raw Mayo receipts retain `json_reads` and `serialized_json_B` fields from
an earlier instrumentation wrapper. Both are uninstrumented zero placeholders
in this matched driver, not measurements of JSON traffic. Use `linux_io.rchar`
for the measured process read volume; comparison.json excludes those placeholders.
