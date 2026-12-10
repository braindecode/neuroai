# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

from pathlib import Path

import h5py
import numpy as np
import pytest

from neuralfetch.studies.peterson2022ajile12 import Peterson2022Ajile12, _usable_reaches


def test_reach_gap_windows(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    data = np.zeros((40, 2))
    data[10, 0] = np.nan
    data[20, 0] = np.inf
    data[21, 1] = np.nan
    onsets = np.array([10.5, 0.5, 3.0, 20.0, 5.5, 3.0, 17.5, 18.0])
    lengths = []
    original = h5py.Dataset.__getitem__

    def read(signal: h5py.Dataset, key: tuple[slice, int]) -> np.ndarray:
        values = original(signal, key)
        lengths.append(values.size)
        return values

    with h5py.File(tmp_path / "signal.h5", "w") as h5:
        signal = h5.create_dataset("signal", data=data, chunks=(10, 1))
        monkeypatch.setattr(h5py.Dataset, "__getitem__", read)
        keep = _usable_reaches(onsets, signal, rate=2.0)
        assert not _usable_reaches(onsets[:0], signal, rate=2.0).size
    # The upper window endpoint is exclusive. Touching the recording end is rejected.
    np.testing.assert_array_equal(
        keep, [True, True, True, False, False, True, True, False]
    )
    assert max(lengths) == 8


def test_event_table_uses_recording_header(tmp_path: Path) -> None:
    study = Peterson2022Ajile12(path=tmp_path)
    root = study.path / "download" / study.DANDISET_ID / "sub-01"
    root.mkdir(parents=True)
    with h5py.File(root / "sub-01_ses-3_behavior+ecephys.nwb", "w") as nwb:
        series = nwb.create_group("acquisition/ElectricalSeries")
        series.create_dataset("data", shape=(51, 2), dtype="f4")
        series.create_dataset("starting_time", data=0.0).attrs["rate"] = 5.0
        reaches = nwb.create_group("intervals/reaches")
        for key in (
            "Bimanual_class",
            "Reach_magnitude_px",
            "Reach_angle_degrees",
            "Onset_speed_px_per_sec",
            "Bimanual_ratio",
            "Bimanual_overlap",
            "Speech_ratio",
        ):
            reaches.create_dataset(key, data=[0.0])
        reaches.create_dataset("start_time", data=[2.0])
        reaches.create_dataset("stop_time", data=[3.0])
        epochs = nwb.create_group("intervals/epochs")
        epochs.create_dataset("labels", data=[b"rest"])
        epochs.create_dataset("start_time", data=[0.0])
        epochs.create_dataset("stop_time", data=[12.0])
        nwb.create_group("processing/behavior/ReachEvents").attrs["description"] = "left"
        nwb.create_dataset("processing/behavior/Position/Nose/data", shape=(300, 2), dtype="f4")
    # This fixture contains the source event metadata, without a coordinate table or montage.
    events = study._load_one({"subject": "01", "session": "3"})
    recording = events.loc[events.type == "Ieeg"].iloc[0]
    assert recording.frequency == 5.0
    assert recording.duration == 51 / 5.0
    assert events.loc[events.type == "Behavior", "duration"].item() == recording.duration


@pytest.mark.parametrize("rate", [0.25, 2.0, 30.0])
def test_reach_windows_match_original_prefix_sum(tmp_path: Path, rate: float) -> None:
    rng = np.random.default_rng(42)
    data = rng.normal(size=(123, 2))
    data[rng.choice(123, 15, replace=False), 0] = np.nan
    onsets = np.concatenate((rng.uniform(-5, 140, 200) / rate, [0, -0.1]))
    margin = int(2.0 * rate)
    lo = np.clip((onsets * rate).astype(int) - margin, 0, len(data))
    hi = np.clip((onsets * rate).astype(int) + margin, 0, len(data))
    blanks = np.concatenate([[0], np.cumsum(np.isnan(data[:, 0]))])
    expected = (onsets * rate + margin < len(data)) & (blanks[hi] == blanks[lo])
    with h5py.File(tmp_path / "prefix.h5", "w") as h5:
        signal = h5.create_dataset("signal", data=data, chunks=(10, 1))
        np.testing.assert_array_equal(_usable_reaches(onsets, signal, rate), expected)
