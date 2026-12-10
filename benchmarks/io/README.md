# NeuralBench I/O measurements

## Voyager results

In the matched Tangermann comparison, the fork took **79.73 s** from a fresh application cache to predictions for all 5,184 windows, down from **213.49 s** on the same CPU worker. Timing a full training schedule, warming a dataset cache, and timing model inference answer different questions. The measurements below identify which cost changed.

| Voyager workload | Measured result | What matched the original |
|---|---|---|
| Tangermann EEG, cold data to predictions | 213.49 → 79.73 s median over three same-worker pairs with node-local application caches | Five dense inputs, window order, split counts and prediction bytes for all 5,184 windows. [Paired timings](voyager-local-cache-pairs.csv) |
| Tangermann EEG, full 40-epoch fit | 511.41 → 385.60 s median after changing checkpoint publication | All 1,152 held-out predictions, labels, metadata and seven metrics. [Training comparisons](voyager-checkpoint-pairs.csv) |
| EMG typing, full model forward | 2,174.82 → 699.77 s using two and eight threads on the same worker. A separate 24-CPU worker took 383.52 s | Predictions, dense inputs and order for all 37,150 windows. Preparation cache states differed. [Timings](emg-full-traversals.csv) · [Two-thread flamegraph](emg-forward-2.svg) · [Eight-thread flamegraph](emg-forward-8.svg) |
| ERP CORE, repeat preparation of the same task | LRP 125.75 → 0.95 s and P3 66.51 → 0.43 s. With MNE-BIDS 0.20.0, copied lock files caused two 60 s waits on one participant. Version 0.21.0 acquired zero soft file locks on the same Linux replay | Full original inputs, predictions and order on both tasks. ERN and LRP require distinct processed caches even where native signals match. [Cache, lock and worker-count experiments](erp-preparation.md) |
| AJILE12, event construction | 443.78 → 18.12 s median across eight recordings on one worker. Logical EEG reads fell from 1.38 GB to 9.14 MB | Ordered event frames, schema and indices across **all 55 recordings** and 80,972 rows. [Full-release checks and flamegraphs](ajile/README.md) |
| AlexMI EEG, two CPUs and 16 GiB RAM | Cold original/fork medians 24.40/24.74 s. Repeat original/fork medians 0.812/0.545 s. A clean fork run peaked at 933 MiB RSS | Inputs, labels, order and predictions for all 480 windows on every traversal. The clean install, source and cache occupied 2.475 GB excluding the worker image. [Reproducer, timings and flamegraphs](alexmi.md) |

For Mayo, the full native audit covered 155,182 clips and exact predictions on all 113,260 configured windows. Bounding JSON read-ahead in a separate experiment reduced process read volume from 7.75 GB to 7.63 MB for 2,048 cache keys. Elapsed times varied substantially. Braindecode Zarr conversion paid back after an estimated 5–44 inference passes in the measured placements. Joblib replay also depended on DataLoader generator state and available file descriptors. [Mayo source and prediction parity](mayo-native/README.md) · [Cache read profiles](bounded-json/README.md) · [Storage alternatives](storage-alternatives.csv)

### Catalog coverage on 10 December 2026 at 05:30 UTC

| Scope | Verified |
|---|---|
| Extended, fixed-weight prediction parity | **151/200** released configurations matched original predictions and split counts on every configured window in at least one measured revision. Another 27 registrations have no released loader. |
| Lite, fixed-weight prediction parity | **16/23** released entries. EEG 6/7, iEEG 4/5, MEG 5/6 and fMRI 1/5. These entries also count toward Extended. |
| Full training on frozen revision `1199145` | **197/600** seed schedules finished, **149** with an exact original comparison. The three seeds per configuration are tracked individually. |

Published source selections can cover a subset of a native release. The per-entry ledger gives the dataset variant, selection, available source counts and parity on each revision. Missing recordings, access agreements and reconstruction derivatives still limit coverage. All performance figures above were measured on Voyager CPUs. HPU throughput remains unmeasured. [Per-entry coverage and sources](catalog-overview.csv) · [Split and input parity by revision](extended-coverage.csv) · [Training by seed](reference-fits.csv) · [Timestamped summary](coverage-summary.json)

### Reproduce a small complete benchmark

From the repository root, use an installed fork with `NEURALBENCH_CONFIG` pointing to a CPU site configuration and all eight native AlexMI recordings. The runner measures one first request and two repeat requests in the same process. It rebuilds the model and checks every split fingerprint on each repeat.

```bash
MOABB_DOWNLOAD_PROVIDER=upstream python benchmarks/io/catalog_entry.py eeg motor_imagery alexmi.json --dataset barachant2012 --threads 2 --repeat 3
```

Use the same runner, native files, software stack and CPU allocation for both revisions. Compare the split digests and record cache state for each arm. [AlexMI setup and expected split sizes](alexmi.md)

## Tangermann storage placement

On Voyager CPU, the original Tangermann data-to-prediction run took 256.70 seconds. Grouping serial MOABB cache misses by subject and removing redundant recording operations reduced the median to 196.15 seconds on the same shared filesystem. Keeping the application cache on the worker’s local disk reduced it to 78.67 seconds. All nine runs reproduced the same five input fields, window order and EEGNet logits across all 5,184 windows. These figures cover this EEG task. Different studies spend their time in different stages.

| Fresh application cache | Preparation (s) | Data to predictions (s) | Range (s) | Read calls during preparation | GB returned to read calls |
|---|---:|---:|---:|---:|---:|
| Original, Ceph | 251.63 | 256.70 | 244.21–309.18 | 19,185 | 25.83 |
| Optimized, Ceph | 190.76 | 196.15 | 176.32–255.07 | 5,670 | 4.69 |
| Optimized, node-local | 73.07 | 78.67 | 76.18–78.76 | 5,742 | 4.69 |

Three rotations ran on one CPU pod. All arms read the same 108 source recordings from Ceph. Each ran in a new process with two Torch threads and one preprocessing job. Linux process read counters include cached reads. The operating system and storage server could retain file pages across runs. The original was upstream commit `2e0dc20`. The optimized measurements used the narrowed I/O patch incorporated into fork commit `4d8099e`. Each phase timer excludes verification hashes. The flamegraphs include sampling overhead. [Per-run timings](voyager-timings.csv) · [Original flamegraph](voyager-original.svg) · [Optimized with node-local cache](voyager-node-local.svg)

On a two-core Voyager CPU worker, repeated full AlexMI requests took 0.545 seconds after a 24.74-second fresh-process traversal. All 480 predictions matched. [Two-core resource measurements and persistent-process reproducer](alexmi.md)

## Combined fork revision

Three interleaved cold-process pairs compared upstream `2e0dc20` with the combined fork at `1199145` on Apple Silicon. Median data-to-prediction time fell from **68.78 to 31.79 seconds (2.16×)**. The three original runs ranged from 68.53 to 71.08 seconds, and the fork runs from 31.41 to 31.84. Every run reproduced all 5,184 windows, dense input fields, window order and raw predictions. MAT file opens fell from 178 to 36. Separately on Voyager, all three complete Wei 2022A fits reproduced the original checkpoint epoch, 600 held-out predictions per seed, labels, metadata and seven test metrics. The combined revision also matched all 600 resolved catalog configurations, 14 public callable signatures and 11 model field layouts. Its combined regression run passed 1,160 tests with 212 skips. [Local paired timings](local-timings.csv) · [Original flamegraph](local-original.svg) · [Combined fork flamegraph](local-candidate.svg)

On a single Voyager CPU pod, a second three-pair comparison held application-cache placement constant on node-local disk. The original median was **213.49 seconds** and the combined fork at `1199145` took **79.73 seconds** (2.68×). Both arms read the same raw source on Ceph and started each repetition in a new process with an empty application cache. All six runs exactly matched all five input fields, window order, split counts and predictions. [Paired Voyager phase timings](voyager-local-cache-pairs.csv)

## Avoiding the second source decode

On the complete native Tangermann input, preparing signals while each subject was still decoded cut logical MAT decoder demand from 1.56 to 0.78 GB. Across three interleaved pairs on an Apple M4 Pro at runtime revision `3405e4f`, cold pipeline time fell from 29.73 to 26.14 s and preparation time from 24.49 to 20.93 s. Both schedules returned identical labels, dense inputs, segment order and EEGNet predictions across all 5,184 windows. Peak RSS was 1.79 and 1.80 GB respectively. [Per-run measurements](tangermann-subject-timings.csv) · [Default cold flamegraph](tangermann-subject-before.svg) · [Subject-prepared cold flamegraph](tangermann-subject-after.svg)

To reproduce the subject-prepared run, use `python benchmarks/io/tangermann.py subject.json --prepare-by-subject` with a fresh local application cache. The optional flag warms recording keys before the ordinary whole-study split and evaluates all nine subjects. The standard invocation on a separate fresh cache provides the control. With existing caches both paths made zero MAT opens and took 5.45 and 5.43 s, respectively.

The ordinary public loader prepares only the recordings that survive the study transforms. A downstream query keeping three subjects prepared 36 recordings in 11.91 s. Eagerly preparing all nine subjects first processed 108 recordings in 22.77 s and changed the NumPy RNG state left for callers. With an existing gathered event table and signal cache but no raw files or individual timeline entries, the ordinary loader served all 5,184 windows. Eager subject queries attempted to open a missing source file.

Independent experiments can retain native event metadata by pointing `study.source.infra.folder` and `study.source.timelines.infra.folder` at the same persistent event cache. In these Apple M4 Pro diagnostics, priming the public Tangermann source with `data.study["source"].run()` took 5.79 s, read 18 MAT files and wrote 1.20 MB. A new full-data experiment with an empty signal cache then prepared in 19.38 s with 18 MAT reads, preserving the ordinary shuffled order, dense fields and all three tested RNG states. For the three-subject and nine-timeline selections, it preprocessed only 36 and nine recordings respectively. These comparisons used one process per case and exclude the separate one-time staging cost. [Public-loader diagnostics](tangermann-public-cache.csv)

On Voyager, three alternating cold pairs on the same CPU worker reduced median elapsed time from **83.35 to 67.41 seconds** with subject preparation. Both arms used the same executable and raw Ceph inputs, with a fresh node-local application cache per process. Decoder opens fell from 36 to 18, and every run reproduced the earlier native baseline’s five input hashes, window order and predictions. [Voyager per-run results](tangermann-subject-voyager.csv)

## Reproducing the Tangermann comparison

Point `NEURALBENCH_CONFIG` at a local site configuration with the complete Tangermann recordings in its data directory, CPU extraction and a fresh `CACHE_DIR`. Keep the same source directory and environment for both revisions. Execute the same script once per fresh interpreter, alternating revision order across repetitions. A warm-cache run uses the same cache directory on a subsequent invocation.

```sh
MOABB_DOWNLOAD_PROVIDER=upstream python tangermann.py run.json
```

The script visits the public train, validation and test loaders with a fixed EEGNet initialization and verifies their lengths. Compare the `split_sizes`, `inputs`, `order` and `predictions` objects in the resulting JSON. The reference training experiments separately fit NeuralBench’s configured model for its published schedule. To inspect a wall-time flamegraph, install Pyinstrument in the profiling environment and run the script with `--profile`.

## Reproducing a catalog entry

With the study data, stimulus weights and derivatives installed for your site, run the first configured reference model through every window in its training, validation and test splits. This probe sets two Torch CPU threads, one MNE preprocessing job, ordered batches and zero loader workers to match the controlled traversal. Each JSON records split sizes, dense-input, order and prediction digests, and elapsed times for six phases. Compare the `splits` objects between revisions on the same machine and software stack. Output hashing is excluded from the phase timers. Where the distributed campaign reused frozen features, rebuilding them independently is a separate experiment.

```sh
python catalog_entry.py eeg motor_imagery tangermann.json --dataset tangermann2012
```

The NeuralBench CLI runs full training schedules. For example, `neuralbench eeg lite` selects the EEG Lite suite and `neuralbench eeg extended` selects its Extended catalog. Extended includes the Lite members. The per-entry ledger records the selected study, release status and measured coverage for each device.

## CPU threads for EMG typing

On the canonical EMG typing task, model execution took 2,284 s in the original traversal. To reproduce a run with an eight-core CPU allocation, use `python catalog_entry.py emg typing result.json --threads 8`. The default is two threads. On one eight-CPU worker, two and eight threads took 2,174.8 and 699.8 s for the forward pass across all 37,150 windows (3.11×). A separate 24-CPU worker completed the same forward pass in 383.5 s with 24 threads. All three runs matched the original split counts, window order, dense inputs and raw logits. The eight-thread run populated the application cache (342.4 s for preparation, 19.1 GB on disk), and the subsequent two-thread run reused it (19.1 s). The full traversal receipts include the separate startup, preparation, loader, forward and process wall times. These measurements use fixed weights. [Full traversal receipts](emg-full-traversals.csv)

Three interleaved trials on each worker used the same 48 real windows from three participants (one batch per split). On eight allocated CPUs, two and eight Torch threads took 2.972 and 0.937 s per pass, respectively. On 24 CPUs, two and 24 threads took 2.803 and 0.522 s. On a two-CPU worker, one and two threads took 5.566 and 3.003 s. All trials produced identical output bytes on their worker. Two-thread operator profiling attributed 31% of the caller's operator time to dense matrix products and 23% to convolutions. The flamegraphs show synchronous PyTorch operator scopes for the same full 16-window batch on one eight-CPU worker. [Trial timings](emg-forward-threads.csv) · [Two-thread flamegraph](emg-forward-2.svg) · [Eight-thread flamegraph](emg-forward-8.svg)

For independent work, a second eight-CPU worker ran twelve warm forwards per trial from the same three real batches. One process with eight threads evaluated those 192 windows in 3.74 s. Two processes with four threads each took 3.31 s, and four with two threads each took 3.14 s (three medians). All raw logits matched. The comparison times inference after each process loaded its model and inputs. [Concurrent inference trials](emg-forward-threads.csv)

Converting only the convolution weights to PyTorch’s channels-last format reduced median forward time on two CPUs from 2.902 to 2.335 s for the same three batches, but all three prediction digests changed on all five trials. We retained the original layout. The selected native BDFs and per-session sidecars occupied 28.61 GB. Keeping them alongside the 19.07 GB application cache requires at least 47.69 GB before Python and other software. During cold preparation, MNE-BIDS 0.20.0 attempted to create 240 adjacent sidecar lock files on the read-only native mount, then read the immutable files after EROFS. A library-level policy for locks on immutable read-only data would avoid these attempts. [Layout comparison](emg-forward-layout.csv)

## Where full catalog traversals spend time

In the original Voyager CPU survey, preparation was the longest measured phase for 89 of the 125 full configurations with a prediction match. Imports led for 22, waiting for batches for 11, and model forward for three. Preparation accounted for 39.71 of 46.08 summed worker-hours in the six instrumented phases. These are elapsed times per entry, including waits. Jobs ran concurrently with different source and cache states. The sum excludes output verification and does not estimate the time to finish the remaining catalog. Each row gives the train, validation and test window counts so that a large task can be distinguished from an expensive import on a small one. [Per-entry stage measurements](original-catalog-phases.csv)

The bottleneck changed after preparation. In one complete warm Tangermann training run, loading and collation accounted for 176.32 of 426.07 sampled seconds. Checkpoint save and restore took 74.73 seconds. The trace places 74.62 seconds under a cross-filesystem file move between the pod temporary directory and Ceph. Training throughput and acceleration claims therefore depend on where both prepared data and temporary checkpoints live. [Voyager training flamegraph](voyager-training.svg)

Three alternating-order pairs measured the effect of publishing Lightning checkpoints from a temporary file on the destination filesystem. Median time for a full 40-epoch Tangermann fit fell from 511.41 to 385.60 seconds (24.6%). All six fits reproduced 1,152 held-out predictions, labels, metadata and seven metrics. The fork applies atomic replacement to local absolute POSIX paths on the standard single-device and DDP strategies. Other checkpoint backends use Lightning’s existing writer. In a separate paired profile of the actual trainer, checkpoint save and restore fell from 34.43 to 0.19 seconds. Loading and collation took 142.26 and 142.23 seconds. [Checkpoint-only training pairs](voyager-checkpoint-pairs.csv) · [Original full training flamegraph](checkpoint-original.svg) · [Optimized full training flamegraph](checkpoint-local.svg)

## Reading one iEEG contact per trigger

The Duan anatomical-region task names one contact in each trigger. Its loader used to materialize and scale the full multichannel window before selecting the requested contact. Across three paired Voyager comparisons on the same worker, median loader time fell from **15.85 to 2.43 seconds**. Traversal including model forward and output verification fell from **50.73 to 38.88 seconds**. All five dense fields, ordered indices and predictions matched on 384 evenly spaced windows from each split, 1,152 total. Each control issued 4.032 GB of Exca reads. The patch uses a short-lived memory mapping for this storage layout. All six runs recorded zero major page faults and zero kernel-attributed physical read bytes, so the comparison establishes a warm-cache gain. A supported strided read in Exca would let the fork retire its private metadata lookup. [Paired runs](duan-contact-timings.csv) · [Original flamegraph](duan-original.svg) · [Patched flamegraph](duan-optimized.svg)

Two further experiments measured adjacent contacts in release order. On 2,304 windows, caching the last 64 MiB of encoded windows reduced loader time from 4.80 to 2.37 seconds. The cache reused 2,274 of 2,304 requests in each pass. Complete traversal moved from 69.17 to 67.28 seconds. Window reuse depends on sample order and worker count.

On 1,152 windows from three recordings, copying 115.5 MB of encoded data to node-local scratch brought loader time from 2.94 to 1.77 seconds. Transposing those bytes once to store each contact contiguously brought it to 1.20 seconds. The original and contact-major readers mapped 4.435 GB and 35.4 MB of virtual address ranges respectively. Writing and syncing the contact-major files took 0.43 seconds, and inference took 36.98 seconds. All dense fields, segment orders and EEGNet logits matched across the two rotations in each experiment. These measurements support discussing a per-task storage layout for repeated single-contact workloads. [Trial data](duan-storage.csv)

## Removing signal reads from event preparation

On Salter EMG, validating metadata opened and decoded every signal and target channel to obtain the cropped duration and frequency. The fork gets both from the annotated BDF header. On 40 recordings from 40 participants, the median time for event construction fell from **5.966 to 4.188 seconds** over three paired runs. Bytes returned to process read calls fell from 1.192 GB to 0.684 GB. All 40 full signal arrays, target masks and annotations matched when the signal loader ran. The event frames matched in values and column order. The 40-recording sample spans a release with 25,253 recordings. [Paired timings](salter-event-timings.csv) · [Original flamegraph](salter-original.svg) · [Patched flamegraph](salter-optimized.svg)

On CNP BART, seven reconstructed surfaces were available for 263 raw runs. Opening each raw header only after finding a matching surface reduced header opens from **263 to 7** and warm event augmentation time from **1.820 to 0.956 seconds** on the same Voyager worker. All 263 output frames matched. A separate empty-cache traversal of the seven available participants reproduced all input tensors, window order and predictions across 55 training, 28 validation and 36 test windows. Cohort-wide fMRI prediction parity remains open. [Original flamegraph](fmri-original.svg) · [Patched flamegraph](fmri-optimized.svg)

AJILE atlas loading widened the complete FreeSurfer label volume to 64-bit integers before looking up the electrode coordinates. Retaining the native integer type until the selected labels are sorted reduced median traced peak memory during header loading from 323.15 to 188.21 MB. The first header took a median of 1.969 and 1.308 seconds, respectively, in three paired fresh-process runs. Eight recording headers and a complete 94-channel ten-minute signal matched in each pair. [Voyager measurements](atlas-header-timings.csv)

## Which costs move

- **Repeated disk reads.** MOABB decodes an entire subject to return one run. Keeping the runs together reduced MAT decoder calls from 178 to 36. On Healthy Brain Network, caching the release participant table reduced TSV parses from 26,615 to 11. Lookup fell from 56.03 to 10.41 seconds in one full trial per arm. A separate comparison of all 966,984 standardized event rows preserved values and schema.
- **Source discovery.** On WAND, pruning Git and DataLad metadata directories before scanning for selected annex pointers reduced median warm scan time from 10.258 to 1.748 seconds on Voyager. Six interleaved measurements per arm returned the same 2,250 pointers in the same order. On Miller, reading ECoG names from channel metadata instead of copying the recording preserved the ordered names on all 189 native inputs. The original selection copied from 25.19 GB of float64 signals and took 9.901 seconds in aggregate. The metadata selection took 0.039 seconds. On CNP BART, checking for an empty derivative list before reading raw BOLD headers removed 263 header reads. The event frames matched across all 30 recordings used for the assembly comparison.
- **Training setup.** Encoding each distinct static trigger label once reduced class-weight preparation from 10.270 to 0.290 seconds on 89,602 EEG typing windows, and from 17.398 to 0.422 seconds on 147,960 EEG P3 windows. Both used three rotated fresh-process comparisons and preserved labels, weights and RNG state. These are setup times.
- **Job counts.** One, two and four MNE preprocessing jobs took 173.41, 231.96 and 216.63 seconds on the measured Voyager workload. Across all three Tangermann splits, four persistent loader workers reduced second-epoch batch wait from 3.64 to 0.46 seconds. Worker startup matters for short runs.
- **Prepared dataset snapshots.** Joblib reduced the cost of reopening a dataset. Replayed training also requires matching DataLoader generator state. Large mapped snapshots can exceed descriptor limits. Braindecode Zarr amortized conversion on repeated full inference passes after an estimated 5 passes on iEEG attention direction, 11 on EEG typing and 44 on MEG mental imagery with the measured storage placements. The native and Joblib inputs lived on Ceph. The Zarr arm used node-local scratch, so its benefit includes data placement. Conversion created additional float64 memory maps. On EEG typing, the snapshot trimmed total elapsed time by 2.73 seconds, while on the other two tasks it took longer. [Measured conversion, snapshot sizes and replay costs](storage-alternatives.csv)
- **Coordinating seeds.** Three Wei 2022A workers shared one cold application cache per arm. Letting one finish data preparation before releasing the other two reduced median full-launch time for the three fits from 244.1 to 167.2 seconds across three paired rotations. All 18 fits preserved the original predictions and metrics. [Per-rotation elapsed times and cache waits](voyager-seed-schedule.csv)
- **Training and synchronization.** In a separate two-pod Exca test, another worker reclaimed a live computation after 621 seconds. Renewable claims and ownership checks at publication merit an upstream discussion. Device-specific timing requires synchronization at the measurement boundary. On Apple MPS, returning predictions every four batches instead of every batch reduced median held-out traversal and persistence from 85.78 to 78.65 ms on 1,152 windows. All persisted hashes matched between schedules over nine repetitions. All MPS and CPU class predictions agreed, with a maximum logit difference of 2.98e−8. The older Gaudi container could see the card but its project user lacked permission to allocate a tensor. The compatible 1.24 job expired after one hour awaiting a card. HPU timings and numerical parity remain unmeasured. [Voyager requests and device observations](voyager-device.json)

At revision `8d71fb5`, the combined regression selection passed 1,184 tests with 212 skips. The selection includes the new checkpoint, fMRI derivative and channel-layout tests. The API audit at `025c153` found identical values for all 600 resolved seeded configs, 14 public callable signatures and 11 model field layouts. A separate source-level comparison preserved the signatures of all 365 existing public definitions in the 15 modified modules.

The combined fMRI and iEEG changes at `16733d3` passed 1,256 tests with 212 skips. All 600 resolved configurations, 14 public callable signatures, 11 model field layouts and 400 pre-existing public definitions in 19 changed modules matched the original. After integrating Salter, the combined run at `a0b5832` passed 1,261 tests with 212 skips and preserved all 406 existing public definitions across the 20 changed modules.

The configured Extended workload and the raw release can have different sizes. For example, EMG typing selects 120 of the 1,135 native recordings under its published study query. Its standard benchmark parity covers those 120 recordings. Both original and fork full-source probes initially stopped when pandas interpreted a literal quote keystroke as CSV syntax. Five of 1,135 event tables in NEMAR v2.0.0 triggered the error. The patched reader preserves literal TSV fields. The independent original-side comparison uses equivalent quoting for the five affected tables. Both sides read the native signal files.

The public `extended` selector also resolved exactly the same ordered training configurations on the original and integrated fork for every device. Each of the four `lite` selectors matched in order as well. The 600 Extended seeded configurations include all 69 released Lite seeded configurations.

The measured CPU environment included Torch 2.15.0, Braindecode 2.1.0, MOABB 1.7.2, MNE 1.13.2, Exca 0.6.2 and Joblib 1.6.0. The environment used NiBabel 5.4.2 under Neuralset’s constraint `nibabel<5.5`. The Gaudi bridge uses vendor-matched versions.

## Extended coverage

The catalog contains 227 registered entries, including 28 members of the four Lite suites. Of these, 200 have released loaders. The tables record full split traversals and the three reference training seeds for both fork revisions. Each row identifies the revision. A successful traversal must return a prediction for every window in each declared split. The traversal table records the window count for each split and any query set on the source by the published configuration. Additional study transforms can select events after the source query. The parity columns record comparisons with the original code. Source counts and their provenance identify incomplete inventories. Some source recordings, gated stimuli and reconstruction derivatives are unavailable. Frozen-feature replays exercise the full data selection with previously computed features. Training checks compare held-out predictions, labels, metadata and metrics.

EEG sentence predictions and segment order matched against the archived original despite a difference in cached text-target values. With independently prepared text stores under matching conditions, the full dense-input comparison also passed. The ledger keeps the archived comparison visible.

The overview identifies every revision on which an entry matched original prediction bytes and split counts. “Historical survey” covers multiple earlier development revisions. Each configuration counts once in the cross-revision total. The source note records native files or additional derivative and access requirements. All counts are a timestamped snapshot of an ongoing run. [Deduplicated coverage and source availability](catalog-overview.csv) [Summary with observation time](coverage-summary.json) · [Every Extended and Lite entry](extended-coverage.csv) · [Every reference fit](reference-fits.csv)

The ERP CORE measurements cover three complete tasks, two concurrent cache writers and a controlled 1/4/8-process sweep. [ERP cache and preparation measurements](erp-preparation.md)
