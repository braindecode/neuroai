# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import pytest
import torch

import neuralset as ns
from neuralset.events.etypes import Audio, Video, Word

from . import extractors


@pytest.mark.parametrize(
    ("decimals", "same_as_first"), [(0, [True, True, False]), (1, [True, False, False])]
)
def test_window_stimulus_id_pools_subjects_at_the_same_moment(
    tmp_path, decimals, same_as_first
) -> None:
    film = tmp_path / "cars-2.mp4"
    film.touch()
    extractor = extractors.WindowStimulusId(decimals=decimals)
    ids = []
    # film times 50.0 s, 49.8 s and 52.0 s
    for subject, trigger_start, offset, start in [
        ("sub_3", 100.0, 40.0, 110.0),
        ("sub_7", 7.5, 48.0, 9.3),
        ("sub_3", 100.0, 40.0, 112.0),
    ]:
        trigger = Video(
            start=trigger_start,
            timeline=subject,
            offset=offset,
            duration=30.0,
            frequency=25.0,
            filepath=film,
        )
        ids.append(extractor([trigger], start, 1.0, trigger=trigger).item())
    assert [i == ids[0] for i in ids] == same_as_first
    word = Word(start=0.0, timeline="sub_3", duration=0.3, text="car")
    with pytest.raises(ValueError, match="needs a continuous trigger"):
        extractors.WindowStimulusId(event_types="Word")([word], 0.0, 1.0, trigger=word)


def test_window_stimulus_id_identifies_word_tokens_in_their_audio(tmp_path) -> None:
    story = tmp_path / "story.wav"
    story.touch()
    extractor = extractors.WindowStimulusId(aggregation="first", decimals=2)
    ids = []
    # story times 12.3 s, 12.3 s and 12.7 s: one token heard by two subjects, the next word
    for subject, audio_start, word_start in [
        ("sub_1", 100.0, 112.3),
        ("sub_2", 5.0, 17.3),
        ("sub_1", 100.0, 112.7),
    ]:
        audio = Audio(
            start=audio_start,
            timeline=subject,
            duration=60.0,
            frequency=16000.0,
            filepath=story,
        )
        word = Word(start=word_start, timeline=subject, duration=0.3, text="the")
        ids.append(extractor([audio, word], word_start, 3.0, trigger=word).item())
    assert ids[0] == ids[1] != ids[2]


def test_channel_features_follow_the_trigger_channel(tmp_path) -> None:
    events = ns.Study(name="Test2025Ieeg", path=tmp_path).run()
    recording = ns.events.Event.from_dict(events[events.type == "Ieeg"].iloc[0])
    neuro = extractors.TriggerChannelIeeg(channel_order="unique", frequency=100.0)
    neuro.prepare(events)
    name = sorted(neuro._channels)[3]
    trigger = ns.events.Event.from_dict(
        dict(
            type="Stimulus",
            start=recording.start + 1.0,
            duration=0.5,
            timeline=recording.timeline,
            channel=name,
        )
    )
    signal = neuro(recording, start=trigger.start, duration=0.5, trigger=trigger)
    assert signal.shape[0] == 1
    # one study and recording for all: preparing them is the slow part
    for per_channel, counterpart in [
        (ns.extractors.ChannelPositions(n_spatial_dims=3), "TriggerChannelPositions"),
        (ns.extractors.ChannelType(), "TriggerChannelTypes"),
        (ns.extractors.ChannelRegions(), "TriggerChannelRegions"),
        (
            ns.extractors.ChannelSpectra(nperseg=[10], bins=[(0, 3)]),
            "TriggerChannelSpectra",
        ),
    ]:
        features = extractors.follow_trigger_channel(per_channel).build(neuro)
        assert type(features).__name__ == counterpart
        features.prepare(events)
        rows = features(recording, start=trigger.start, duration=0.5, trigger=trigger)
        every_row = features(
            recording, start=trigger.start, duration=0.5, trigger=recording
        )
        assert rows.shape[0] == 1, counterpart
        assert torch.equal(rows[0], every_row[neuro._channels[name]]), counterpart


@pytest.mark.parametrize("store_dtype", ["float16", "float32"])
def test_trigger_channel_windows_match_full_recording(tmp_path, store_dtype) -> None:
    events = ns.Study(name="Test2025Ieeg", path=tmp_path).run()
    rec = ns.events.Event.from_dict(events[events.type == "Ieeg"].iloc[0])
    ext = extractors.TriggerChannelIeeg(
        channel_order="per_recording",
        frequency=100.0,
        store_dtype=store_dtype,
        scale_factor=1.5,
        offset=0.03,
        clamp=2e-7,
        allow_missing=True,
        infra={"folder": tmp_path / "cache"},
    )
    ext.prepare(events)
    names = next(ext._get_data([rec])).ch_names

    def contact(name):
        return ns.events.Event.from_dict(
            dict(
                type="Stimulus",
                start=rec.start,
                duration=0.5,
                timeline=rec.timeline,
                channel=name,
            )
        )

    for row in (0, len(names) - 1):
        trigger = contact(names[row])
        for delta, duration in [
            (-0.15, 0.5),
            (0.625, 0.373),
            (rec.duration - 0.1, 0.5),
            (rec.duration + 1, 0.1),
            (0.4, 0.0),
        ]:
            start = rec.start + delta
            expected = ns.extractors.IeegExtractor.extract(
                ext, [rec], start, duration, trigger
            )[""][row : row + 1]
            actual = ext.extract([rec], start, duration, trigger)[""]
            assert actual.shape == expected.shape
            assert actual.numpy().tobytes() == expected.numpy().tobytes()
    assert ext([rec], rec.start, 0.5, trigger=rec).shape[0] == len(names)
    assert ext([], rec.start, 0.5, trigger=trigger).shape == (1, 50)
    with pytest.raises(ValueError, match="absent from"):
        ext([rec], rec.start, 0.5, trigger=contact("missing contact"))
    with pytest.raises(ValueError, match="needs a trigger"):
        ext([rec], rec.start, 0.5, trigger=None)
    with pytest.raises(ValueError, match="duration must"):
        ext([rec], rec.start, -0.5, trigger=trigger)


def test_trigger_channel_preserves_extraction_state_and_validation(tmp_path, monkeypatch):
    events = ns.Study(name="Test2025Ieeg", path=tmp_path).run()
    rec = ns.events.Event.from_dict(events[events.type == "Ieeg"].iloc[0])
    ext = extractors.TriggerChannelIeeg(
        channel_order="per_recording",
        frequency=100.0,
        allow_missing=True,
        infra={"folder": tmp_path / "cache"},
    )
    ext.prepare(events)
    cached = next(ext._get_data([rec]))
    names = cached.ch_names
    trigger = ns.events.Event.from_dict(
        dict(
            type="Stimulus",
            start=rec.start,
            duration=0.2,
            timeline=rec.timeline,
            channel=names[-1],
        )
    )
    expected = ext(rec, rec.start, 0.2, trigger=rec)[-1:]

    # Keep the same native recording while exercising copied extractor settings.
    def read(self, events):
        return (cached for _ in events)

    monkeypatch.setattr(type(ext), "_get_data", read)
    original = type(ext)._recording_window
    channels_read = []

    def window(self, *args, **kwargs):
        channels_read.append(kwargs.get("channel"))
        return original(self, *args, **kwargs)

    monkeypatch.setattr(type(ext), "_recording_window", window)
    for normalized in (trigger, trigger.model_dump() | {"type": trigger.type}):
        got = ext([rec], rec.start, 0.2, trigger=normalized)
        assert torch.equal(got, expected)
    assert channels_read == [len(names) - 1, None]
    with pytest.raises(NotImplementedError, match="Conversion of"):
        ext(iter([rec]), rec.start, 0.2, trigger=trigger)
    updated = ext.model_copy(update={"frequency": 500000.0})
    with pytest.raises(ValueError, match="too high"):
        updated(rec, rec.start, 0.001, trigger=trigger)
    for fresh in (False, True):
        copied = ext.model_copy()
        copied._channels = {}
        copied._max_recording_channels = 0
        if fresh:
            copied._missing_default = {}
            copied._effective_frequency = None
        assert torch.equal(copied(rec, rec.start, 0.2, trigger=trigger), expected)
        assert copied._channels == {name: i for i, name in enumerate(names)}
        assert copied._max_recording_channels == len(names)
        assert copied._missing_default[""][0].shape == (len(names),)
        assert copied._effective_frequency == 100.0
        assert copied([], rec.start, 0.2, trigger=rec).shape == (len(names), 20)
    unique = ext.model_copy(update={"channel_order": "unique"})
    unique._channels = {names[-1]: 0}
    with pytest.raises(KeyError, match="unseen by prepare"):
        unique(rec, rec.start, 0.2, trigger=trigger)
    for aggregation in ("cat", "stack", "sum"):
        other = ext.model_copy(update={"aggregation": aggregation})
        full = ns.extractors.IeegExtractor.extract(other, [rec], rec.start, 0.2, trigger)[
            ""
        ]
        assert torch.equal(
            other([rec], rec.start, 0.2, trigger=trigger),
            full[len(names) - 1 : len(names)],
        )
