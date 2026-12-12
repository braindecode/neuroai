"""Validate the archived full-cohort frozen AJILE comparison."""
import json
from pathlib import Path

root = Path(__file__).resolve().parent
original, final = [json.loads((root / (arm + ".json")).read_text())
                   for arm in ("original", "final")]
assert original["fork_commit"] == "2e0dc209e02e21f269f7cdce2a74026faac4ca4a"
assert final["fork_commit"] == "1199145be15a8f5955e59e76888741a24f9fd482"
for receipt in (original, final):
    assert receipt["status"] == "ok"
    assert receipt["query"] is None and receipt["batch_limit"] is None
    assert receipt["effective_query"] is None
    assert receipt["native_inventory"]["timelines"] == 55
    assert receipt["native_inventory"]["subjects"] == 12
    assert receipt["counts"] == {"train": 6203, "val": 789, "test": 771}
    assert receipt["config_overrides"] == {"data.neuro.infra.keep_in_ram": False}
    for split, count in receipt["counts"].items():
        assert receipt["predictions"][split]["n"] == count
        assert receipt["predictions"][split]["digest"]
        assert receipt["inputs"][split] and receipt["order"][split]
for key in ("counts", "inputs", "order", "predictions", "package_versions", "producer_pod"):
    assert original[key] == final[key], key
print("55 recordings, 12 subjects, 7763 windows: counts, inputs, order and predictions exact")

for seed in (33, 34, 35):
    a, b = [json.loads((root / ("training-%s-s%d.json" % (arm, seed))).read_text())
            for arm in ("original", "final")]
    assert a["commit"] == original["fork_commit"]
    assert b["commit"] == final["fork_commit"]
    for receipt in (a, b):
        assert receipt["status"] == "ok"
        assert receipt["seed"] == seed and receipt["configured_epochs"] == 40
        assert receipt["test_windows"] == receipt["expected_test_windows"] == 771
        assert receipt["metrics"]["budget_limited"] is False
    for key in ("y_pred", "y_true", "metadata", "test_windows", "configured_epochs",
                "seed", "y_pred_shape", "y_true_shape", "y_pred_bytes", "y_true_bytes"):
        assert a[key] == b[key], (seed, key)
    assert {k: v for k, v in a["metrics"].items() if k.startswith("test/")} == {
        k: v for k, v in b["metrics"].items() if k.startswith("test/")}
print("Training seeds 33/34/35: predictions, targets, metadata and test metrics exact")
