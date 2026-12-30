"""Test unit & properti acak untuk modul `klip.timemap`."""

from __future__ import annotations

import random
from fractions import Fraction

import pytest

from klip.timemap import TimeMap, parse_fps


@pytest.mark.parametrize(
    "fps",
    [
        Fraction(24, 1),
        Fraction(24000, 1001),
        Fraction(25, 1),
        Fraction(30000, 1001),
        Fraction(30, 1),
        Fraction(60000, 1001),
        Fraction(60, 1),
    ],
)
def test_timemap_random_properties(fps: Fraction) -> None:
    """Uji invarian properti TimeMap pada ratusan potongan acak bukan kelipatan frame."""
    rng = random.Random(1337 + fps.numerator)
    for trial in range(50):
        src_dur = rng.uniform(30.0, 600.0)
        n_cuts = rng.randint(1, 130)
        intervals: list[tuple[float, float]] = []
        for _ in range(n_cuts):
            s = rng.uniform(0.0, src_dur - 0.1)
            d = rng.uniform(0.05, 6.0)
            intervals.append((s, min(src_dur, s + d)))

        tm = TimeMap.from_intervals(
            intervals, fps=fps, source_duration_s=src_dur, sample_rate=48000
        )

        # 1. Total durasi & frame sama dengan jumlah segmen.
        assert tm.total_frames == sum(s.frame_count for s in tm.segments)
        assert abs(tm.total_duration_s - sum(s.duration_s for s in tm.segments)) < 1e-9

        # 2. Setiap segmen tepat kelipatan integer 1 frame & naik tegas.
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

        # 3. Jumlah sampel audio kumulatif cocok dengan durasi total (<= 1 sampel).
        total_samp = sum(s.audio_sample_count for s in tm.segments)
        assert total_samp == tm.total_audio_samples
        assert abs(total_samp - tm.total_duration_s * 48000.0) <= 1.0

        # 4. Selalu naik & bolak-balik konsisten di dalam setiap segmen.
        prev_mapped = -1.0
        for seg in tm.segments:
            for alpha in (0.01, 0.25, 0.5, 0.75, 0.99):
                t_src = seg.src_start_s + alpha * seg.duration_s
                t_dst = tm.src_to_dst(t_src)
                assert t_dst is not None
                assert t_dst > prev_mapped
                prev_mapped = t_dst
                roundtrip = tm.dst_to_src(t_dst)
                assert abs(roundtrip - t_src) < 1e-9

        # 5. Waktu di luar/celah tidak merusak clamp dan pengelompokan input aman.
        assert tm.src_to_dst_clamp(-1.0) == 0.0
        assert abs(tm.src_to_dst_clamp(src_dur + 10.0) - tm.total_duration_s) < 1e-12

        groups = tm.plan_input_groups(max_gap_s=8.0, max_inputs=8)
        assert 1 <= len(groups) <= 8
        reconstructed = [seg.index for g in groups for seg in g.segments]
        assert reconstructed == [seg.index for seg in tm.segments]

        # Pastikan trial loop memakai variabel trial tanpa warning.
        assert trial >= 0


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
