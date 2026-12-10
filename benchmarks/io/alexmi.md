# A complete EEG benchmark on two CPU cores

The released AlexMI motor-imagery variant uses eight recordings from eight participants. On a Voyager CPU worker with a two-core CPU quota and 16 GiB memory limit, the fork returned all 480 predictions in a median of **24.74 s** from a fresh process and empty application cache. Imports took 16.72 s and preparation took 7.23 s. The original took 24.40 s under the same conditions. At this scale, repeated use of the same Python process and application cache produced the largest reduction.

| Voyager CPU traversal | Original | Fork |
|---|---:|---:|
| Fresh process, empty application cache (3 trials each) | 24.40 s | 24.74 s |
| Repeat in the same process (4 requests each) | 0.81 s | 0.545 s |

Each request rebuilds the experiment, resets the seeds, initializes a new EEGNet with the configured seed, constructs the loaders and runs every forward pass. Imported modules, process-local caches and the study's application cache persist between calls. Each pass fingerprints the signal, targets, subject and timeline IDs, channel positions, segment order and output bytes. All 18 unprofiled traversals matched the original on 288 training, 96 validation and 96 test windows. These timings cover fixed-weight inference. Training, source acquisition, interpreter launch and container startup have separate costs. The native files were pre-staged on local storage and OS file pages could be warm.

With the regular NeuralBench site configuration initialized and AlexMI staged, run three traversals in one process.

```bash
MOABB_DOWNLOAD_PROVIDER=upstream python benchmarks/io/catalog_entry.py \
    eeg motor_imagery alexmi.json --dataset barachant2012 --repeat 3
```

The benchmark exits with an error if any repeated split changes. Its JSON includes wall and phase times and per-split SHA-256 digests. Run it with an empty site application cache to measure a first request. The upstream provider setting reuses the eight validated Zenodo FIFs, totaling 138,420,368 bytes. In a separate trial, MOABB's automatic provider downloaded a second native copy from NEMAR despite those files already being present. Source storage then grew from 138.42 to 276.85 MB.

A separate cold fork traversal with an empty Hugging Face cache used 933 MiB peak process RSS. The Python runtime, virtual environment, fork, benchmark driver, source and application files occupied 2.475 GB in total. This excludes platform image layers and transient container files. The measurements used Voyager's Linux CPU stack. [Paired Voyager timings](alexmi-voyager.csv) · [Prediction fingerprints, resource limits and standalone footprint](alexmi-parity.json)

Separate 10 ms sampling runs captured Python wall-time stacks during the first and second traversals. Each profile reproduced the original split fingerprints. [Original first traversal](alexmi-original-first.svg) · [Original repeat](alexmi-original-repeat.svg) · [Fork first traversal](alexmi-current-first.svg) · [Fork repeat](alexmi-current-repeat.svg)
