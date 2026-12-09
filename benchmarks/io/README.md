# NeuralBench I/O measurements

On Voyager CPU, the original Tangermann data-to-prediction run took 256.70 seconds. Grouping serial MOABB cache misses by subject and removing redundant recording operations reduced the median to 196.15 seconds on the same shared filesystem. Keeping the application cache on the worker’s local disk reduced it to 78.67 seconds. All nine runs reproduced the same five input fields, window order and EEGNet logits across all 5,184 windows. These figures cover this EEG task. Different studies spend their time in different stages.

| Fresh application cache | Preparation (s) | Data to predictions (s) | Range (s) | Read calls during preparation | GB returned to read calls |
|---|---:|---:|---:|---:|---:|
| Original, Ceph | 251.63 | 256.70 | 244.21–309.18 | 19,185 | 25.83 |
| Optimized, Ceph | 190.76 | 196.15 | 176.32–255.07 | 5,670 | 4.69 |
| Optimized, node-local | 73.07 | 78.67 | 76.18–78.76 | 5,742 | 4.69 |

Three rotations ran on one CPU pod. All arms read the same 108 source recordings from Ceph. Each ran in a new process with two Torch threads and one preprocessing job. Linux process read counters include cached reads. The operating system and storage server could retain file pages across runs. The original was upstream commit `2e0dc20`. The optimized measurements used the narrowed I/O patch incorporated into fork commit `4d8099e`. Each phase timer excludes verification hashes. The flamegraphs include sampling overhead. [Per-run timings](voyager-timings.csv) · [Original flamegraph](voyager-original.svg) · [Optimized with node-local cache](voyager-node-local.svg)

## Combined fork revision

Three interleaved cold-process pairs compared upstream `2e0dc20` with the combined fork at `1199145` on Apple Silicon. Median data-to-prediction time fell from **68.78 to 31.79 seconds (2.16×)**. The three original runs ranged from 68.53 to 71.08 seconds, and the fork runs from 31.41 to 31.84. Every run reproduced all 5,184 windows, dense input fields, window order and raw predictions. MAT file opens fell from 178 to 36. Separately on Voyager, all three complete Wei 2022A fits reproduced the original checkpoint epoch, 600 held-out predictions per seed, labels, metadata and seven test metrics. The combined revision also matched all 600 resolved catalog configurations, 14 public callable signatures and 11 model field layouts. Its combined regression run passed 1,160 tests with 212 skips. [Local paired timings](local-timings.csv) · [Original flamegraph](local-original.svg) · [Combined fork flamegraph](local-candidate.svg)

On a single Voyager CPU pod, a second three-pair comparison held application-cache placement constant on node-local disk. The original median was **213.49 seconds** and the combined fork at `1199145` took **79.73 seconds** (2.68×). Both arms read the same raw source on Ceph and started each repetition in a new process with an empty application cache. All six runs exactly matched all five input fields, window order, split counts and predictions. [Paired Voyager phase timings](voyager-local-cache-pairs.csv)

## Avoiding the second source decode

On the complete native Tangermann input, preparing signals while each subject was still decoded cut logical MAT decoder demand from 1.56 to 0.78 GB. Across three interleaved pairs on an Apple M4 Pro at runtime revision `3405e4f`, cold pipeline time fell from 29.73 to 26.14 s and preparation time from 24.49 to 20.93 s. Both schedules returned identical labels, dense inputs, segment order and EEGNet predictions across all 5,184 windows. Peak RSS was 1.79 and 1.80 GB respectively. [Per-run measurements](tangermann-subject-timings.csv) · [Default cold flamegraph](tangermann-subject-before.svg) · [Subject-prepared cold flamegraph](tangermann-subject-after.svg)

To reproduce the subject-prepared run, use `python benchmarks/io/tangermann.py subject.json --prepare-by-subject` with a fresh local application cache. The optional flag warms recording keys before the ordinary whole-study split and evaluates all nine subjects. The standard invocation on a separate fresh cache provides the control. With existing caches both paths made zero MAT opens and took 5.45 and 5.43 s, respectively.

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

## Where full catalog traversals spend time

In the original Voyager CPU survey, preparation was the longest measured phase for 89 of the 125 full configurations with a prediction match. Imports led for 22, waiting for batches for 11, and model forward for three. Preparation accounted for 39.71 of 46.08 summed worker-hours in the six instrumented phases. These are elapsed times per entry, including waits. Jobs ran concurrently with different source and cache states. The sum excludes output verification and does not estimate the time to finish the remaining catalog. Each row gives the train, validation and test window counts so that a large task can be distinguished from an expensive import on a small one. [Per-entry stage measurements](original-catalog-phases.csv)

The bottleneck changed after preparation. In one complete warm Tangermann training run, loading and collation accounted for 176.32 of 426.07 sampled seconds. Checkpoint save and restore took 74.73 seconds. The trace places 74.62 seconds under a cross-filesystem file move between the pod temporary directory and Ceph. Training throughput and acceleration claims therefore depend on where both prepared data and temporary checkpoints live. [Voyager training flamegraph](voyager-training.svg)

Three alternating-order pairs measured the effect of publishing Lightning checkpoints from a temporary file on the destination filesystem. Median time for a full 40-epoch Tangermann fit fell from 511.41 to 385.60 seconds (24.6%). All six fits reproduced 1,152 held-out predictions, labels, metadata and seven metrics. The fork applies atomic replacement to local absolute POSIX paths on the standard single-device and DDP strategies. Other checkpoint backends use Lightning’s existing writer. In a separate paired profile of the actual trainer, checkpoint save and restore fell from 34.43 to 0.19 seconds. Loading and collation took 142.26 and 142.23 seconds. [Checkpoint-only training pairs](voyager-checkpoint-pairs.csv) · [Original full training flamegraph](checkpoint-original.svg) · [Optimized full training flamegraph](checkpoint-local.svg)

## Which costs move

- **Repeated disk reads.** MOABB decodes an entire subject to return one run. Keeping the runs together reduced MAT decoder calls from 178 to 36. On Healthy Brain Network, caching the release participant table reduced TSV parses from 26,615 to 11. Lookup fell from 56.03 to 10.41 seconds in one full trial per arm. A separate comparison of all 966,984 standardized event rows preserved values and schema.
- **Source discovery.** On WAND, pruning Git and DataLad metadata directories before scanning for selected annex pointers reduced median warm scan time from 10.258 to 1.748 seconds on Voyager. Six interleaved measurements per arm returned the same 2,250 pointers in the same order. On CNP BART, checking for an empty derivative list before reading raw BOLD headers removed 263 header reads. The event frames matched across all 30 recordings used for the assembly comparison.
- **Training setup.** Encoding each distinct static trigger label once reduced class-weight preparation from 10.270 to 0.290 seconds on 89,602 EEG typing windows, and from 17.398 to 0.422 seconds on 147,960 EEG P3 windows. Both used three rotated fresh-process comparisons and preserved labels, weights and RNG state. These are setup times.
- **Job counts.** One, two and four MNE preprocessing jobs took 173.41, 231.96 and 216.63 seconds on the measured Voyager workload. Across all three Tangermann splits, four persistent loader workers reduced second-epoch batch wait from 3.64 to 0.46 seconds. Worker startup matters for short runs.
- **Prepared dataset snapshots.** Joblib reduced the cost of reopening a dataset. Replayed training also requires matching DataLoader generator state. Large mapped snapshots can exceed descriptor limits. Braindecode Zarr amortized conversion on repeated full inference passes after an estimated 5 passes on iEEG attention direction, 11 on EEG typing and 44 on MEG mental imagery with the measured storage placements. The native and Joblib inputs lived on Ceph. The Zarr arm used node-local scratch, so its benefit includes data placement. Conversion created additional float64 memory maps. On EEG typing, the snapshot trimmed total elapsed time by 2.73 seconds, while on the other two tasks it took longer. [Measured conversion, snapshot sizes and replay costs](storage-alternatives.csv)
- **Coordinating seeds.** Three Wei 2022A workers shared one cold application cache per arm. Letting one finish data preparation before releasing the other two reduced median full-launch time for the three fits from 244.1 to 167.2 seconds across three paired rotations. All 18 fits preserved the original predictions and metrics. [Per-rotation elapsed times and cache waits](voyager-seed-schedule.csv)
- **Training and synchronization.** In a separate two-pod Exca test, another worker reclaimed a live computation after 621 seconds. Renewable claims and ownership checks at publication merit an upstream discussion. Device-specific timing requires synchronization at the measurement boundary. On Apple MPS, returning predictions every four batches instead of every batch reduced median held-out traversal and persistence from 85.78 to 78.65 ms on 1,152 windows. All persisted hashes matched between schedules over nine repetitions. All MPS and CPU class predictions agreed, with a maximum logit difference of 2.98e−8. The older Gaudi container could see the card but its project user lacked permission to allocate a tensor. The compatible container was still awaiting placement at the observation time.

At revision `8d71fb5`, the combined regression selection passed 1,184 tests with 212 skips. The selection includes the new checkpoint, fMRI derivative and channel-layout tests. The API audit at `025c153` found identical values for all 600 resolved seeded configs, 14 public callable signatures and 11 model field layouts. A separate source-level comparison preserved the signatures of all 365 existing public definitions in the 15 modified modules.

The public `extended` selector also resolved exactly the same ordered training configurations on the original and integrated fork for every device. Each of the four `lite` selectors matched in order as well. The 600 Extended seeded configurations include all 69 released Lite seeded configurations.

The measured CPU environment included Torch 2.15.0, Braindecode 2.1.0, MOABB 1.7.2, MNE 1.13.2, Exca 0.6.2 and Joblib 1.6.0. The environment used NiBabel 5.4.2 under Neuralset’s constraint `nibabel<5.5`. The Gaudi bridge uses vendor-matched versions.

## Extended coverage

The catalog contains 227 registered entries, including 28 members of the four Lite suites. Of these, 200 have released loaders. The tables record full split traversals and the three reference training seeds for both fork revisions. Each row identifies the revision. A successful traversal must return a prediction for every window in each declared split. The parity columns separately record comparison with the original code. Source counts and their provenance identify incomplete inventories. Some source recordings, gated stimuli and reconstruction derivatives are unavailable. Frozen-feature replays exercise the full data selection with previously computed features. Training checks compare held-out predictions, labels, metadata and metrics.

EEG sentence predictions and segment order matched against the archived original despite a difference in cached text-target values. With independently prepared text stores under matching conditions, the full dense-input comparison also passed. The ledger keeps the archived comparison visible.

The overview identifies every revision on which an entry matched original prediction bytes and split counts. “Historical survey” covers multiple earlier development revisions. Each configuration counts once in the cross-revision total. The source note records native files or additional derivative and access requirements. All counts are a timestamped snapshot of an ongoing run. [Deduplicated coverage and source availability](catalog-overview.csv) [Summary with observation time](coverage-summary.json) · [Every Extended and Lite entry](extended-coverage.csv) · [Every reference fit](reference-fits.csv)
