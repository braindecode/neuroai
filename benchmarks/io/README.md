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

## Reproducing the Tangermann comparison

Point `NEURALBENCH_CONFIG` at a local site configuration with the complete Tangermann recordings in its data directory, CPU extraction and a fresh `CACHE_DIR`. Keep the same source directory and environment for both revisions. Execute the same script once per fresh interpreter, alternating revision order across repetitions. A warm-cache run uses the same cache directory on a subsequent invocation.

```sh
MOABB_DOWNLOAD_PROVIDER=upstream python tangermann.py run.json
```

The script visits the public train, validation and test loaders with a fixed EEGNet initialization and verifies their lengths. Compare the `split_sizes`, `inputs`, `order` and `predictions` objects in the resulting JSON. The reference training experiments separately fit NeuralBench’s configured model for its published schedule. To inspect a wall-time flamegraph, install Pyinstrument in the profiling environment and run the script with `--profile`.

## Where full catalog traversals spend time

In the original Voyager CPU survey, preparation was the longest measured phase for 89 of the 125 full configurations with a prediction match. Imports led for 22, waiting for batches for 11, and model forward for three. Preparation accounted for 39.71 of 46.08 summed worker-hours in the six instrumented phases. These are elapsed times per entry, including waits. Jobs ran concurrently with different source and cache states. The sum excludes output verification and does not estimate the time to finish the remaining catalog. Each row gives the train, validation and test window counts so that a large task can be distinguished from an expensive import on a small one. [Per-entry stage measurements](original-catalog-phases.csv)

The bottleneck changed after preparation. In one complete warm Tangermann training run, loading and collation accounted for 176.32 of 426.07 sampled seconds. Checkpoint save and restore took 74.73 seconds. The trace places 74.62 seconds under a cross-filesystem file move between the pod temporary directory and Ceph. Training throughput and acceleration claims therefore depend on where both prepared data and temporary checkpoints live. [Voyager training flamegraph](voyager-training.svg)

## Which costs move

- **Repeated disk reads.** MOABB decodes an entire subject to return one run. Keeping the runs together reduced MAT decoder calls from 178 to 36. On Healthy Brain Network, caching the release participant table reduced TSV parses from 26,615 to 11. Lookup fell from 56.03 to 10.41 seconds in one full trial per arm. A separate comparison of all 966,984 standardized event rows preserved values and schema.
- **Training setup.** Encoding each distinct static trigger label once reduced class-weight preparation from 10.270 to 0.290 seconds on 89,602 EEG typing windows, and from 17.398 to 0.422 seconds on 147,960 EEG P3 windows. Both used three rotated fresh-process comparisons and preserved labels, weights and RNG state. These are setup times.
- **Job counts.** One, two and four MNE preprocessing jobs took 173.41, 231.96 and 216.63 seconds on the measured Voyager workload. Across all three Tangermann splits, four persistent loader workers reduced second-epoch batch wait from 3.64 to 0.46 seconds. Worker startup matters for short runs.
- **Prepared dataset snapshots.** Joblib reduced the cost of reopening a dataset. Replayed training also requires matching DataLoader generator state. Large mapped snapshots can exceed descriptor limits. Braindecode Zarr amortized conversion on repeated full inference passes after an estimated 5 passes on iEEG attention direction, 11 on EEG typing and 44 on MEG mental imagery with the measured storage placements. Joblib and Zarr were evaluated as alternatives. Native storage remains the default.
- **Training and synchronization.** In a separate two-pod Exca test, another worker reclaimed a live computation after 621 seconds. Renewable claims and ownership checks at publication merit an upstream discussion. Device-specific timing requires synchronization at the measurement boundary. The older Gaudi container could see the card but its project user lacked permission to allocate a tensor. The compatible container was still awaiting placement at the observation time.

At revision `9cbcdeb`, 1,170 regression tests passed and 212 were skipped. Comparing with the original found identical values for all 600 resolved seeded configs, 14 public callable signatures and 11 model field layouts. A separate source-level comparison preserved the signatures of all 365 existing public definitions in the 15 modified modules.

The measured CPU environment included Torch 2.15.0, Braindecode 2.1.0, MOABB 1.7.2, MNE 1.13.2, Exca 0.6.2 and Joblib 1.6.0. The Gaudi bridge uses vendor-matched versions.

## Extended coverage

The catalog contains 227 registered entries, including 28 members of the four Lite suites. Of these, 200 have released loaders. The tables record full split traversals and the three reference training seeds for both fork revisions. Each row identifies the revision. A successful traversal must return a prediction for every window in each declared split. The parity columns separately record comparison with the original code. Source counts and their provenance identify incomplete inventories. Some source recordings, gated stimuli and reconstruction derivatives are unavailable. Frozen-feature replays exercise the full data selection with previously computed features. Training checks compare held-out predictions, labels, metadata and metrics.

The counts are a timestamped snapshot of an ongoing run. [Summary with observation time](coverage-summary.json) · [Every Extended and Lite entry](extended-coverage.csv) · [Every reference fit](reference-fits.csv)
