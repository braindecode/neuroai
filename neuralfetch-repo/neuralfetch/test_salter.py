# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import mne
import numpy as np
import pytest

from neuralfetch.studies.salter2024emg2pose import Salter2024Emg2pose


@pytest.mark.parametrize(
    ("annotations", "samples", "invalid"),
    [
        ([], 100, []),
        ([("BAD_IK", 0.2, 0.03)], 100, [20, 21, 22]),
        ([("gesture", 0.0, 0.756), ("BAD_IK", 0.70, 0.10)], 76, list(range(70, 76))),
        ([("gesture", 0.0, 0.2), ("second", 0.4, 0.12)], 52, []),
        ([("gesture", 0.0, 0.0)], 1, []),
    ],
)
def test_salter_metadata_and_signal_match(
    tmp_path, monkeypatch, annotations, samples, invalid
):
    """Return the same cropped range and target mask without loading a signal for metadata."""
    file = tmp_path / "test_raw.fif"
    values = np.arange(200, dtype=float).reshape(2, 100)
    raw = mne.io.RawArray(values, mne.create_info(["arm", "joint"], 100, ["emg", "misc"]))
    raw.set_annotations(
        mne.Annotations(
            onset=[a[1] for a in annotations],
            duration=[a[2] for a in annotations],
            description=[a[0] for a in annotations],
        )
    )
    raw.save(file, fmt="double", verbose=False)
    from neuralfetch.studies import salter2024emg2pose as module

    monkeypatch.setattr(module.mne_bids, "get_bids_path_from_fname", lambda path: file)
    monkeypatch.setattr(
        module.mne_bids,
        "read_raw_bids",
        lambda fname, verbose: mne.io.read_raw_fif(fname, verbose=False),
    )
    row = dict(subject="01", path=str(file))
    study = Salter2024Emg2pose(path=tmp_path)
    with monkeypatch.context() as m:

        def reject(self):
            raise AssertionError("metadata unexpectedly decoded the recording")

        m.setattr(mne.io.BaseRaw, "load_data", reject)
        event = study._load_one(row).iloc[0]
        assert event.duration == samples / 100
        assert event.frequency == 100
    with study._load_raw(row) as masked:
        expected = values[:, :samples].copy()
        expected[1, invalid] = np.nan
        np.testing.assert_array_equal(masked.get_data(), expected)
