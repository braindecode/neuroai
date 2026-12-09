"""Time one full CPU catalog traversal and fingerprint each split for comparison."""

import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("device")
    parser.add_argument("task")
    parser.add_argument("output", type=Path)
    parser.add_argument("--dataset", help="Study variant, as in the NeuralBench CLI")
    args = parser.parse_args()

    start = perf_counter()
    import numpy as np
    import torch

    from neuralbench import registry
    from neuralbench.experiment_config import build_experiment_configs
    from neuralbench.main import Experiment

    seconds = {"imports": perf_counter() - start}
    torch.set_num_threads(2)
    torch.manual_seed(33)
    np.random.seed(33)
    start = perf_counter()
    if (
        args.task
        not in (
            *registry.TASKS.get(args.device, []),
            *registry.UNVALIDATED_TASKS.get(args.device, []),
        )
        or args.dataset == "all"
    ):
        parser.error("Choose one registered task and one dataset variant")
    configs = build_experiment_configs(
        args.device, args.task, dataset=args.dataset, cluster=None, quiet=True
    )
    if not configs:
        parser.error("No released configuration matches this selection")
    config = configs[0]
    config.update(
        {"data.num_workers": 0, "data.pin_memory": False, "data.train_shuffle": False}
    )
    if args.device != "fmri":
        config["data.neuro.mne_cpus"] = 1
    experiment = Experiment(**config)
    seconds["config"] = perf_counter() - start

    start = perf_counter()
    loaders = experiment.data.prepare()
    seconds["prepare"] = perf_counter() - start
    start = perf_counter()
    experiment.prepare_pl_module(loaders["train"], loaders["val"])
    model = experiment._brain_module.eval()
    seconds["model_setup"] = perf_counter() - start

    seconds.update(load=0.0, forward=0.0)
    splits = {}
    with torch.inference_mode():
        for split, loader in loaders.items():
            count = 0
            predictions = hashlib.sha256()
            order = hashlib.sha256()
            fields = {}
            start = perf_counter()
            for batch in loader:
                seconds["load"] += perf_counter() - start
                start = perf_counter()
                output = model.model_forward(batch)
                seconds["forward"] += perf_counter() - start
                logits = output.contiguous().reshape(-1).view(torch.uint8)
                predictions.update(memoryview(logits.numpy()))
                for field, value in batch.data.items():
                    if isinstance(value, torch.Tensor) and value.layout == torch.strided:
                        raw = value.detach().contiguous().reshape(-1).view(torch.uint8)
                        if field not in fields:
                            fields[field] = hashlib.sha256()
                        fields[field].update(memoryview(raw.numpy()))
                order.update(
                    repr(
                        [(s.timeline, s.start, s.duration) for s in batch.segments]
                    ).encode()
                )
                count += len(output)
                start = perf_counter()
            seconds["load"] += perf_counter() - start
            if count != len(loader.dataset):
                raise RuntimeError(
                    f"{split} returned {count} predictions for {len(loader.dataset)} windows"
                )
            splits[split] = {
                "count": count,
                "predictions": predictions.hexdigest(),
                "order": order.hexdigest(),
                "dense_inputs": {
                    field: digest.hexdigest() for field, digest in fields.items()
                },
            }
    record = {
        "device": args.device,
        "task": args.task,
        "dataset": args.dataset,
        "seconds": seconds,
        "splits": splits,
    }
    args.output.write_text(json.dumps(record, indent=2) + "\n")


if __name__ == "__main__":
    main()
