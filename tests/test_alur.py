"""Uji alur bersama yang dipakai baris perintah dan aplikasi web."""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
from test_render_potongan import CROP_W, H, W, _baca_frame, _buat_sumber, _rencana, _titik

from klip import alur
from klip.cli import main
from klip.media import probe_media
from klip.proyek import Project, Transcript, TranscriptSegment, Word
from klip.timemap import TimeMap
from klip.vision_core import ScenePlan


def test_render_proyek_memakai_titik_nol_analisis_bukan_awal_segmen(tmp_path: Path) -> None:
    # Analisis mulai di detik 0, tetapi 0,8 detik pertama adalah jeda yang dibuang. Pembicara
    # pindah ke kanan di detik sumber 2,0, jadi di hasil harus terlihat pada 1,2 (frame 30).
    src = _buat_sumber(
        tmp_path / "s.mp4",
        f"color=c=red:s={W}x{H}:r=25,drawbox=x={W // 2}:y=0:w={W // 2}:h={H}:color=blue:t=fill",
        5.0, "25",
    )
    info = probe_media(src)
    tm = TimeMap.from_intervals([(0.8, 5.0)], fps=25, source_duration_s=5.0)
    plan = _rencana(
        [ScenePlan(0, 0.0, 5.0, "crop", CROP_W, 1.0, [1, 2], "")],
        [_titik(0.0, 0.2, 0), _titik(2.0, 0.8, 0, cut=True), _titik(5.0, 0.8, 0)],
    )
    pj = Project(info.path, info.to_dict(), None, tm.to_dict(), None,
                 layout_plan=plan.to_summary_dict(), analysis_start_s=0.0)
    pj.save(tmp_path / "p.json")
    out = tmp_path / "o.mp4"
    assert main(["render-proyek", str(tmp_path / "p.json"), "-o", str(out), "--cpu"]) == 0
    fr = _baca_frame(out, 8, 8)
    biru = fr[:, :, :, 2].mean(axis=(1, 2)) > fr[:, :, :, 0].mean(axis=(1, 2))
    assert int(np.argmax(biru)) == 30 and biru[30:].all()


def test_proyek_lama_tanpa_titik_nol_masih_bisa_dibuka(tmp_path: Path) -> None:
    p = tmp_path / "p.json"
    pj = Project("a.mp4", {}, None, None, None)
    pj.save(p)
    p.write_text(p.read_text(encoding="utf-8").replace('"analysis_start_s": null,', ""),
                 encoding="utf-8")
    assert Project.load(p).analysis_start_s is None


def _transkrip() -> Transcript:
    w = [Word("Halo.", 0.1, 0.5)]
    return Transcript("id", 1.0, 1.0, "uji", None, [TranscriptSegment(0.1, 0.5, "Halo.", w)])


def test_transkrip_disimpan_dan_dipakai_lagi(tmp_path: Path, monkeypatch) -> None:
    video = tmp_path / "v.mp4"
    video.write_bytes(b"isi video")
    panggilan: list[str | None] = []

    def palsu(path, language=None, force_cpu=False, on_progress=None):
        panggilan.append(language)
        return _transkrip()

    monkeypatch.setattr(alur, "_transcribe_and_align", palsu)
    cache = tmp_path / "cache"
    a = alur.get_transcript(video, cache_dir=cache)
    b = alur.get_transcript(video, cache_dir=cache)
    assert a == b and panggilan == [None]
    alur.get_transcript(video, language="en", cache_dir=cache)
    assert panggilan == [None, "en"]
    # Berkas yang berubah tidak boleh memakai transkrip lama.
    video.write_bytes(b"isi video yang lain")
    os.utime(video, (1, 1))
    alur.get_transcript(video, cache_dir=cache)
    assert len(panggilan) == 3


def test_cache_transkrip_rusak_dibuat_ulang(tmp_path: Path, monkeypatch) -> None:
    video = tmp_path / "v.mp4"
    video.write_bytes(b"x")
    monkeypatch.setattr(alur, "_transcribe_and_align", lambda *a, **k: _transkrip())
    cache = tmp_path / "cache"
    alur.get_transcript(video, cache_dir=cache)
    berkas = next(cache.glob("*.json"))
    berkas.write_text("{rusak", encoding="utf-8")
    assert alur.get_transcript(video, cache_dir=cache).words[0].text == "Halo."
    assert not list(cache.glob("*.tmp"))
