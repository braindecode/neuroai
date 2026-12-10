# Preparing ERP CORE on Voyager

On Linux with MNE 1.13.2, upgrading MNE-BIDS from 0.20.0 to **0.21.0** eliminated the two sidecar read-lock waits observed below. We replayed the same ERN recording (participant 001) with both a clean private copy and a copy containing the two lock files. On 0.21.0 the two event builds took 6.52 and 3.49 seconds respectively, with zero calls to acquire a soft file lock. All four old/new event tables matched across 401 rows after excluding the staging path. A separate read of the complete 33-channel, 935,936-sample signal matched byte for byte across versions, along with channel metadata and annotations. The individual timings include filesystem cache effects.

In the 0.20.0 experiment, a private copy of the ERP CORE release contained two empty MNE-BIDS lock files next to the first participant's EEG sidecars. Opening that recording took **128.41 s**. Copying the native files alone took **9.94 s** to open the same recording in a new process on the same Voyager CPU worker. FileLock waited **60.001 s twice** in the first condition and less than 1 ms per lock in the second. Both produced the same 401-row digest after excluding the path field. The source files and the MNE-BIDS locking configuration stayed fixed. [Copied-lock flamegraph](erp-copied-locks.svg) · [Native-files flamegraph](erp-native-files.svg)

This occurs when staging an immutable native dataset. MNE-BIDS uses a soft file lock for the coordinate-system and EEG JSON sidecars. Copying another process's lock filename into a new scratch directory makes that lock appear held there. Stage scientific files and BIDS sidecars from a completed download. Live locks on working datasets remain owned by the processes accessing them.

## Full validation and cache costs

The benchmark traversed all 40 participants in each of three released EEG configurations. Each process used the public catalog runner with two Torch threads and one MNE preprocessing job. On a single 4-vCPU, 16 GiB Voyager worker, staging all native inputs onto node-local disk took 19.80 s. The source and OS pages could remain warm between fresh Python processes. Data preparation uses the application cache independently of the OS cache.

| Task and incoming cache | Windows | Preparation (s) |
|---|---:|---:|
| ERN, empty | 15,972 | 130.21 |
| LRP, after ERN | 15,972 | 125.75 |
| LRP, after LRP | 15,972 | 0.95 |
| P3, after LRP | 8,000 | 66.51 |
| P3, after P3 | 8,000 | 0.43 |

Every run reproduced the original counts, dense input bytes, sample order and fixed-weight output bytes in each split. The application cache for all three tasks occupied 558.35 MB. Timings are single traversals on one worker. [Per-run phase timings](erp-full-traversals.csv)

ERN and LRP share all 40 native EEG signal binaries, event TSVs, channel TSVs and electrode TSVs by SHA-256. Their MOABB encoders construct different labels and their model inputs and targets differ in every split. Keep their prepared datasets separate. In private scratch, linking just the 40 verified, read-only signal binaries reduced storage for the three sources from **11.09 GB to 6.91 GB**. The largest per-task file savings came from those 4.17 GB of identical EEG samples.

On another Voyager worker limited to 2 vCPUs and 16 GiB, two simultaneous LRP processes started from the same empty local application cache. Exca logged waits for the active writer's source data and for 36 in-flight signal keys. The processes finished in 190.51 and 214.97 s, with peak process RSS of 2.94 and 0.87 GiB. A subsequent process traversed the full task in 28.79 s. All three outputs matched the original on every split. This measures normal completion on one local filesystem.

## Parallelizing native event construction

An 8-vCPU, 32 GiB Voyager worker prepared the 40 independent ERN event tables twice at each process count, in the order 1, 4, 8, 8, 4, 1. The worker used local input and limited native library thread pools to one thread per process. All 16,012 standardized rows matched at each process count after excluding the source filepath from the per-subject CSV digest. Source file pages could be warm. These timings include the process pool but exclude imports, signal preprocessing and inference.

| Processes | Run times (s) | Data returned by process reads (GB) |
|---:|---|---:|
| 1 | 24.69, 20.03 | 4.48 |
| 4 | 8.64, 8.41 | 4.56 |
| 8 | 6.25, 6.28 | 4.67 |

Eight workers reduced elapsed time while slightly increasing the bytes returned by reads. The process read counters include cached reads. The largest individual worker peak was 1.5 GiB at eight processes. The total working set also includes other workers, shared libraries and the OS page cache. [Individual sweeps and peak RSS](erp-job-scaling.csv)

## Repeating the catalog measurements

Set `NEURALBENCH_CONFIG` to a site configuration pointing to a completed ERP CORE source and a fresh node-local application cache. Set `MOABB_DOWNLOAD_PROVIDER=upstream` for the staged upstream MOABB release layout. Use the same paths for every invocation. The first pass populates the application cache and each command starts a new Python process.

```bash
python benchmarks/io/catalog_entry.py eeg ern ern.json
python benchmarks/io/catalog_entry.py eeg lrp lrp-after-ern.json
python benchmarks/io/catalog_entry.py eeg lrp lrp-replay.json
python benchmarks/io/catalog_entry.py eeg p3 p3-after-lrp.json
python benchmarks/io/catalog_entry.py eeg p3 p3-replay.json
```
