# Mayo batching qualification

Both completed full evaluations exactly match the independent stock original on
all 113,260 selected windows: 82,255 train, 11,169 validation and 19,836 test.
Counts, every dense input digest, ordered samples and serialized predictions match.
Both cover all 155,182 native three-second clips across 257 contacts and have the
same decoded float16 cache digest. See [parity](parity.json) and the independent
[stock original](../mayo-native/mayo-stock-original-full.json).

The separate native shard audit also matches all 155,182 float32 and stock-codec
clips. Contact-local event construction matches original and fork frame values,
counts and schema across the entire source cohort, including 771 direct pandas
checks. This does not authorize cross-contact standardization: that earlier
experiment changed missing anatomy-label dtypes on 64 clips and was rejected.

## Scope and full evaluation timings

These are frozen CPU experiments, not upgraded MNE-BIDS 0.21.0 comparisons. Scalar
ran on vgr-10-30; batched ran on vgr-10-11, each with four CPUs, 80 GiB RAM and
native pools of two threads. They used the original campaign cpu-env.tar. They
are different-node parity controls, not a matched hardware timing experiment.
The drivers replay contact-local event frames through a bounded three-contact
cache and disable timeline infrastructure caching. Public task selection is
unrestricted. Prepared shard caches and benchmark caches are separate; the full
evaluation logs show repeated native filtering. These timings do not isolate
FIR batching or prove that full evaluation reused the prepared batched payloads.

| Phase seconds | Scalar | Batched |
|---|---:|---:|
| Preparation | 28392.119 | 31872.979 |
| Full prediction loop | 527.867 | 727.519 |
| Load within loop | 110.136 | 154.330 |
| Forward within loop | 414.691 | 569.028 |

No end-to-end speedup is established. No production batching patch is promoted
from these results. The retained drivers require the existing native sources,
private shard caches, site configuration and suite_probe.py; they are campaign
reproduction records, not standalone download tools. No native data is included.

## Representative preprocessing result

The separate 128-clip measurement returned identical signal and metadata digests
with batch sizes one and sixteen. Total measured time was 19.715 and 7.690 seconds;
compute time was 12.566 and 1.850 seconds. This small measurement is not full-task
performance or a repeated full-cohort timing comparison. The scalar receipt's
filter_s and design_batches zero fields are uninstrumented placeholders, not
claims of no filtering work.

[Scalar receipt](mayo-batch-signal-1-latest.json) ·
[Batch receipt](mayo-batch-signal-16-latest.json) ·
[Scalar flamegraph](mayo-batch-signal-1.svg) ·
[Batch flamegraph](mayo-batch-signal-16.svg)
