"""Profile the full Tangermann data-to-prediction path and record output digests."""

import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from braindecode.models import EEGNet

from neuralbench import get_default_dataloaders


def _prepare_subject_signals() -> None:
    """Prepare native Tangermann recordings while each subject is still decoded."""
    from neuralbench.data import Data
    from neuralbench.experiment_config import build_experiment_configs

    config = build_experiment_configs(
        "eeg", "motor_imagery", dataset="tangermann2012", quiet=True, cluster=None
    )[0]["data"]
    config["neuro.mne_cpus"] = 1
    data = Data(**config)
    source = data.study["source"]
    for subject in source.study_summary()["subject"].unique():
        subset = source.model_copy(update={"query": f"subject == {subject!r}"})
        data.neuro.prepare(subset.run())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--profile", action="store_true", help="Save a Pyinstrument HTML flamegraph"
    )
    parser.add_argument(
        "--prepare-by-subject",
        action="store_true",
        help="Warm the local signal cache one Tangermann subject at a time",
    )
    args = parser.parse_args()

    np.random.seed(33)
    torch.manual_seed(33)
    torch.set_num_threads(2)
    profiler = None
    if args.profile:
        from pyinstrument import Profiler

        profiler = Profiler(interval=0.002)
        profiler.start()
    start = perf_counter()
    if args.prepare_by_subject:
        _prepare_subject_signals()
    loaders = get_default_dataloaders(
        "eeg",
        "motor_imagery",
        dataset="tangermann2012",
        num_workers=0,
        train_shuffle=False,
        pin_memory=False,
        **{"neuro.mne_cpus": 1},
    )
    phases = {"prepare": perf_counter() - start}
    start = perf_counter()
    model = EEGNet(n_chans=22, n_outputs=4, n_times=360).eval()
    phases["model_init"] = perf_counter() - start
    phases.update(load=0.0, transfer=0.0, inference=0.0, output=0.0)
    counts = {}
    inputs = {}
    order = hashlib.sha256()
    predictions = hashlib.sha256()
    with torch.inference_mode():
        for name, loader in loaders.items():
            count = 0
            start = perf_counter()
            for batch in loader:
                phases["load"] += perf_counter() - start
                start = perf_counter()
                placed = batch.to("cpu")
                phases["transfer"] += perf_counter() - start
                start = perf_counter()
                logits = model(placed.data["neuro"])
                phases["inference"] += perf_counter() - start
                start = perf_counter()
                array = logits.cpu().numpy()
                phases["output"] += perf_counter() - start

                predictions.update(memoryview(np.ascontiguousarray(array)))
                order.update(
                    repr(
                        [(s.timeline, s.start, s.duration) for s in batch.segments]
                    ).encode()
                )
                for key, value in batch.data.items():
                    inputs.setdefault(key, hashlib.sha256()).update(
                        memoryview(value.contiguous().numpy())
                    )
                count += len(array)
                start = perf_counter()
            phases["load"] += perf_counter() - start
            counts[name] = count
    if profiler is not None:
        profiler.stop()
        args.output.with_suffix(".html").write_text(profiler.output_html())
    assert counts == {"train": 2880, "val": 1152, "test": 1152}, counts
    record = {
        "split_sizes": counts,
        "seconds": phases,
        "pipeline_s": sum(phases.values()),
        "predictions": predictions.hexdigest(),
        "order": order.hexdigest(),
        "inputs": {key: digest.hexdigest() for key, digest in inputs.items()},
    }
    args.output.write_text(json.dumps(record, indent=2) + "\n")


if __name__ == "__main__":
    main()
