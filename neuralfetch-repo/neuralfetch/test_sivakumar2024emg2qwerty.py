# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

from pathlib import Path

from neuralfetch.studies.sivakumar2024emg2qwerty import (
    PAPER_KEY_TO_LABEL,
    Sivakumar2024Emg2qwerty,
)


def test_typing_literal_quote_in_keystroke_and_prompt(tmp_path: Path) -> None:
    study = Sivakumar2024Emg2qwerty(path=tmp_path)
    emg = study.path / "download/nm000104/sub-001/ses-01/emg"
    emg.mkdir(parents=True)
    (emg / "sub-001_ses-01_task-typing_events.tsv").write_text(
        "onset\tduration\tvalue\tkey\tprompt_text\n"
        '0.0\t1.0\tprompt\tn/a\t"start here"\n'
        '0.1\t0.0\tkeystroke_down\t"\tn/a\n'
        "0.2\t0.0\tkeystroke_down\ta\tn/a\n"
    )
    events = study._load_timeline_events({"subject": "001", "session": "01"})
    keys = events.loc[events.type == "Keystroke"]
    assert keys.text.tolist() == ['"', "a"]
    assert keys.label.tolist() == [PAPER_KEY_TO_LABEL['"'], PAPER_KEY_TO_LABEL["a"]]
    assert events.loc[events.type == "Sentence", "text"].tolist() == ['"start here"']
