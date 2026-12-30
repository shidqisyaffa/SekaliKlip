"""Test unit & properti (Hypothesis) untuk modul `klip.timemap`."""

from __future__ import annotations

from fractions import Fraction

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from klip.timemap import TimeMap, parse_fps

_FPS_VALUES = [
    Fraction(24, 1),
    Fraction(24000, 1001),
    Fraction(25, 1),
    Fraction(30000, 1001),
    Fraction(30, 1),
    Fraction(50, 1),
    Fraction(60000, 1001),
    Fraction(60, 1),
]


@settings(max_examples=120, deadline=None)
@given(
    fps=st.sampled_from(_FPS_VALUES),
    src_dur=st.floats(min_value=10.0, max_value=900.0, allow_nan=False, allow_infinity=False),
    raw_pairs=st.lists(
        st.tuples(
            st.floats(min_value=0.0, max_value=1.0, allow_nan=False, allow_infinity=False),
            st.floats(min_value=0.05, max_value=8.0, allow_nan=False, allow_infinity=False),
        ),
        min_size=1,
        max_size=60,
    ),
)
def test_timemap_hypothesis_properties(
    fps: Fraction,
    src_dur: float,
    raw_pairs: list[tuple[float, float]],
) -> None:
    """Invarian TimeMap selalu berlaku pada potongan acak non-kelipatan-frame."""
    intervals = [
        (frac * max(0.2, src_dur - 0.1), min(src_dur, frac * max(0.2, src_dur - 0.1) + dur))
        for frac, dur in raw_pairs
    ]
    tm = TimeMap.from_intervals(intervals, fps=fps, source_duration_s=src_dur, sample_rate=48000)

    # 1. Total durasi & frame sama persis dengan jumlah segmen.
    assert tm.total_frames == sum(s.frame_count for s in tm.segments)
    assert abs(tm.total_duration_s - sum(s.duration_s for s in tm.segments)) < 1e-9

    # 2. Setiap segmen tepat kelipatan integer 1 frame & naik tegas tanpa tumpang tindih.
    prev_dst_end = 0.0
    prev_src_end = 0.0
    for i, seg in enumerate(tm.segments):
        assert seg.frame_count >= 1
        assert abs(seg.duration_s - (seg.frame_count / float(fps))) < 1e-12
        assert abs(seg.dst_start_s - prev_dst_end) < 1e-12
        if i > 0:
            assert seg.src_start_s >= prev_src_end - 1e-9
        assert seg.src_end_s <= src_dur + 1e-6
        prev_dst_end = seg.dst_end_s
        prev_src_end = seg.src_end_s

    # 3. Jumlah sampel audio kumulatif konsisten (selisih <= 1 sampel).
    total_samp = sum(s.audio_sample_count for s in tm.segments)
    assert total_samp == tm.total_audio_samples
    assert abs(total_samp - tm.total_duration_s * 48000.0) <= 1.0

    # 4. Pemetaan selalu naik & bolak-balik konsisten di dalam setiap segmen.
    prev_mapped = -1.0
    for seg in tm.segments:
        for alpha in (0.05, 0.5, 0.95):
            t_src = seg.src_start_s + alpha * seg.duration_s
            t_dst = tm.src_to_dst(t_src)
            assert t_dst is not None
            assert t_dst > prev_mapped
            prev_mapped = t_dst
            roundtrip = tm.dst_to_src(t_dst)
            assert abs(roundtrip - t_src) < 1e-9

    # 5. Clamp di luar rentang dan pengelompokan input aman.
    assert tm.src_to_dst_clamp(-1.0) == 0.0
    assert abs(tm.src_to_dst_clamp(src_dur + 10.0) - tm.total_duration_s) < 1e-12
    groups = tm.plan_input_groups(max_gap_s=8.0, max_inputs=8)
    assert 1 <= len(groups) <= 8
    assert [seg.index for g in groups for seg in g.segments] == [s.index for s in tm.segments]


def test_parse_fps_ntsc() -> None:
    assert parse_fps("30000/1001") == Fraction(30000, 1001)
    assert parse_fps(29.97) == Fraction(30000, 1001)
    assert parse_fps(59.94) == Fraction(60000, 1001)
    assert parse_fps(60) == Fraction(60, 1)
    with pytest.raises(ValueError):
        parse_fps(0)
    with pytest.raises(ValueError):
        parse_fps(-30)


def test_timemap_gap_returns_none() -> None:
    tm = TimeMap.from_intervals([(1.0, 3.0), (6.0, 8.0)], fps=30, source_duration_s=10.0)
    assert tm.src_to_dst(0.5) is None
    assert tm.src_to_dst(4.5) is None
    assert tm.src_to_dst(9.0) is None
    assert tm.map_span(3.5, 5.5) is None
    assert tm.map_span(2.0, 2.5) == pytest.approx((1.0, 1.5), abs=1e-9)
