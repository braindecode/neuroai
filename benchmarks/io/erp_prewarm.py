"""Populate the ordinary local ERP CORE event and EEG caches by participant (Linux)."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context

from threadpoolctl import threadpool_limits

from neuralbench.data import Data
from neuralbench.experiment_config import build_experiment_configs
from neuralbench.main import Experiment

_data: Data


def _init_worker(data: Data) -> None:
    global _data
    _data = data


def _prepare_subject(subject: str) -> None:
    source = _data.study.steps["source"]
    subset = source.model_copy(update={"query": f"subject == {subject!r}"})
    _data.neuro.prepare(subset.run())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=("ern", "lrp", "p3"))
    parser.add_argument("--jobs", required=True, type=int)
    args = parser.parse_args()
    if args.jobs < 1:
        parser.error("--jobs must be positive")

    config = build_experiment_configs("eeg", args.task, quiet=True, cluster=None)[0]
    config.update({"data.neuro.mne_cpus": 1})
    data = Experiment(**config).data
    source = data.study.steps["source"]
    subjects = source.study_summary()["subject"]
    if not subjects.is_unique:
        raise ValueError("This example requires one recording per participant")
    if data.neuro.infra.folder is None:
        raise ValueError("Set a local cache directory in NEURALBENCH_CONFIG")
    with threadpool_limits(limits=1):
        if args.jobs == 1:
            _init_worker(data)
            for subject in subjects:
                _prepare_subject(subject)
        else:
            with ProcessPoolExecutor(
                max_workers=args.jobs,
                mp_context=get_context("fork"),
                initializer=_init_worker,
                initargs=(data,),
            ) as pool:
                for _ in pool.map(_prepare_subject, subjects):
                    pass


if __name__ == "__main__":
    main()
