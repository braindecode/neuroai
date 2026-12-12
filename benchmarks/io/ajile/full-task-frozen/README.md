# Frozen AJILE full-task traversal

The original `2e0dc209` and frozen fork `1199145be15a` match all 7,763 windows:
6,203 train, 789 validation, 771 test. Both receipts cover 55 complete recordings
and 12 subjects, with no query or batch limit. Counts, every dense input field,
sample order and serialized prediction digests match. Run `python verify.py`.

This frozen fork predates the event I/O optimization documented in the parent
README. These receipts establish frozen full-task coverage; they do not establish
end-to-end prediction parity or speedup for the subsequently integrated event patch.
The parent directory separately retains the complete original/candidate event
comparison, source audit, tests and representative event flamegraphs.

The CPU job `nb-ext-ajile-local-pair-320gi-1210` ran both arms on `vgr-10-31`
with 8 logical CPUs, 320 GiB RAM and 620 GiB ephemeral-storage allocation.
Nested OMP/MKL/OpenBLAS pools were limited to 2, timeline jobs to 1 and loader
workers to 0. The explicit runtime override was
`data.neuro.infra.keep_in_ram=False`; published configurations were not edited.
The frozen CPU environment was retained: recorded imports include MNE 1.13.2,
PyTorch 2.15.0+cpu, Exca 0.6.2 and Joblib 1.6.0. MNE-BIDS was not recorded
per arm by this frozen driver. This is not validation of the upgraded runtime.

The fork ran first with a fresh node-local cache; the original reused that same
cache. Fork/original preparation was 105786.078 / 11.782 seconds and prediction
was 38.428 / 37.849 seconds. Preparation is not a matched cold comparison;
no speedup or repeatable inference improvement is claimed. This is full-cohort
CPU traversal on a large worker, not a 2-CPU portability result or HPU benchmark.

The prior 210 GiB job exhausted both attempts with OOMKilled (last termination
2026-12-10 19:44:18 UTC). Recovery increased RAM to 320 GiB and disabled automatic
retries, retaining the cohort, code and runtime. Failed attempts are excluded
from these completed-arm timings. The surviving job subsequently completed the paired training runs below;
fixed-weight traversal and trained-model parity are separate checks.

The receipts contain only metadata, timings and hashes, not native signals or
predictions. The archived pair driver requires the campaign layout and native
sources; it is retained to expose execution order, overrides and cache sharing.

## Completed training comparisons

The recovery job completed all original/fork fits for seeds 33, 34 and 35.
Each configured 40 epochs and reports `budget_limited=false`, with 771 test
windows. Prediction and target bytes (recorded as digests, sizes and shapes),
metadata digests and every test metric match exactly per seed. The verifier
checks the underlying fields independently of the receipt's parity flags.
This remains comparison of frozen `1199145be15a` against `2e0dc209`, not the
subsequent event patch or upgraded environment.

Original/fork training seconds were 2967.662/2930.298 (seed 33),
2318.650/2267.826 (34), and 2023.647/1967.354 (35). These sequential fits use
the shared prepared cache; no repeatable training-speed improvement is claimed.
The receipts disclose the storage and timeline execution overrides, including
one ProcessPool timeline job and timeline `keep_in_ram=true`, distinct from
neuro `keep_in_ram=false`. Published model configurations remain fixed.
