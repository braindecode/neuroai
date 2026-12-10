# Complete cached MEG P3 and fMRI video tasks

These follow-up measurements test the bounded-JSON patch on full published
fixed-weight tasks, with no cohort reduction and no source signal preparation.
Every arm/trial/profile matches counts, input bytes, ordered windows and prediction
bytes, including the prior complete 1199145 reference for each task. MEG P3 has
26,985 windows; fMRI video has 40,170. They do not establish completion of the
entire Lite suites or native catalog, and neither is a training comparison.

Fresh processes ran before1/after1/after2/before2/before3/after3 in one pod per
task. MEG used vgr-10-36; fMRI vgr-10-24. Both reserved/limited 8 CPUs, 64 GiB RAM,
12 GiB ephemeral storage; OMP/OpenBLAS/MKL pools were one thread, PyTorch two.
Profiles were separate runs on the corresponding same nodes. Nodes and Ceph
were shared; OS/filesystem cache state was not evicted or controlled. Baseline is
aa92121; candidate changes only neuralset/base.py to the measured bounded reader.

| Task | Before seconds (three trials) | After seconds (three trials) | Median before → after |
|---|---|---|---|
| MEG P3 | 59.907, 59.580, 60.009 | 59.991, 60.316, 59.561 | 59.907 → 59.991 |
| fMRI video | 151.517, 135.626, 136.469 | 138.622, 135.903, 134.821 | 136.469 → 135.903 |

There is no material demonstrated warm-cache end-to-end timing gain. Single
profiled pairs were faster after (MEG 88.88→68.46 s; fMRI 252.03→155.41 s), but
repetition did not sustain that apparent advantage. fMRI original peak RSS was
3.69 GB on its first timed run and 1.26/1.32 GB subsequently; candidate was
1.30/1.32/1.30 GB. This also does not establish a consistent memory reduction.

The timer includes configuration, cached preparation, model creation, all split
predictions and parity hashing. It excludes process startup and driver package
imports. Hashing adds substantial validation overhead (about 47 s in fMRI
profiles) and is not a production bottleneck. These are CPU measurements on the
stated larger reservation, not the 2-vCPU portability target or HPU results.

The prior fMRI reference itself had an input-digest discrepancy against its
original historical control while matching predictions/order. Both current arms
match the prior reference; this experiment does not resolve that older discrepancy.
See individual receipts, raw Speedscope files and SVG timeline flamegraphs.
No source data or cache payloads are included. The reproduction driver requires
the existing campaign sources, configuration and complete cached task receipts.


## Complete iEEG anatomical-region profile

The full 181,220-window task (109,280 train, 25,220 validation, 46,720 test)
completed in sequential fresh before/after processes on vgr-10-31, using the
same 8-CPU/64-GiB reservation, native pools of one thread and two PyTorch threads.
Both arms exactly match each other and the prior full reference on every split's
counts, dense input digests, ordered windows and serialized prediction bytes.
The same frozen baseline and bounded-reader candidate described above were used;
source preparation was prohibited. No published task configuration was reduced.

| Profiled CPU measurement | Before | After |
|---|---:|---:|
| Wall seconds | 5402.706 | 5298.017 |
| Load seconds | 393.564 | 399.319 |
| Forward seconds | 4944.356 | 4834.493 |
| Peak process RSS bytes | 8330756096 | 6442688512 |

This single sequential profiled pair does not establish a repeatable timing or
memory gain. Loading did not improve. Baseline convolution accounts for 4221.112
seconds and batch normalization for 500.553 seconds; model kernels dominate this
task. Validation hashing remains measurement overhead, not an optimization target.

[Before flamegraph](fullcached-ieeg-anatomical_region-before.svg) and
[after flamegraph](fullcached-ieeg-anatomical_region-after.svg) accompany complete
receipts and compressed raw Speedscope JSON (`.json.gz`; decompress before opening).
The hotspot summaries attribute synthetic `[self]` spans to their parent function.
These are complete fixed-weight CPU traversals, not full training, HPU results,
a constrained-machine test, or completion of the entire iEEG suite.
