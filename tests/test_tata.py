"""Uji geometri tata letak yang dipakai bersama oleh render FFmpeg dan pratinjau browser."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from PIL import Image, ImageFilter
from test_render_potongan import _baca_frame, _buat_sumber, _rencana, _titik

from klip.caption import OUT_H, OUT_W
from klip.media import probe_media
from klip.render import LAYOUTS, render_clip
from klip.tata import preview_slices
from klip.timemap import TimeMap
from klip.vision_core import ScenePlan

W, H = 640, 360
KOTAK = (20 / W, 200 / H, 180 / W, 340 / H)


def _tiru_browser(src: Image.Image, potongan: dict, frame: int) -> np.ndarray:
    """Gambar satu frame hanya dari data pratinjau, seperti yang dilakukan kanvas di browser."""
    out = Image.new("RGB", (OUT_W, OUT_H))
    for lp in potongan["lapisan"]:
        x, y, w, h = lp["sumber"]
        if lp.get("kamera"):
            titik = potongan["kamera"]
            x = titik[0][1]
            for (f0, x0, _), (f1, x1, lompat) in zip(titik, titik[1:]):
                if f0 <= frame - potongan["f0"] < f1:
                    maju = 0.0 if lompat else (frame - potongan["f0"] - f0) / (f1 - f0)
                    x = x0 + (x1 - x0) * maju
                elif frame - potongan["f0"] >= f1:
                    x = x1
        dx, dy, dw, dh = (round(v) for v in lp["tujuan"])
        kotak = (x, y, x + w, y + h)
        if lp["jenis"] == "latar":
            k = lp["kecil"]
            im = src.resize((k[0], k[1]), Image.BILINEAR, box=kotak)
            im = im.filter(ImageFilter.GaussianBlur(lp["blur"])).resize((dw, dh), Image.BILINEAR)
        else:
            im = src.resize((dw, dh), Image.BICUBIC, box=kotak)
        out.paste(im, (dx, dy))
    return np.asarray(out.resize((135, 240), Image.BOX), np.float32)


def _adegan(mode: str, jenis: str = "", isi: str = "", kotak=None) -> ScenePlan:
    return ScenePlan(0, 0.0, 2.0, mode, 202 / W if mode == "crop" else 1.0, 1.0, [1], "",
                     content_type=jenis, facecam_box=kotak, pip_ratio=0.4, pip_content_mode=isi)


KASUS = {
    "crop": _adegan("crop"),
    "blur": _adegan("blur"),
    "bagi dua": _adegan("split_two"),
    "gaming penuh": _adegan("pip_split", "gaming", "penuh", KOTAK),
    "gaming utuh": _adegan("pip_split", "gaming", "utuh", KOTAK),
    "vtuber utuh": _adegan("pip_split", "vtuber", "utuh", KOTAK),
    "vtuber penuh": _adegan("pip_split", "vtuber", "penuh", KOTAK),
    "berbagi layar": _adegan("pip_split", "screenshare", "utuh", KOTAK),
}


@pytest.fixture(scope="module")
def sumber(tmp_path_factory) -> tuple[Path, Image.Image]:
    p = _buat_sumber(tmp_path_factory.mktemp("s") / "s.mp4", f"testsrc=s={W}x{H}:r=25", 2.0, "25")
    fr = _baca_frame(p, W, H)[30].astype(np.uint8)
    return p, Image.fromarray(fr)


def _bandingkan(tmp_path: Path, sumber, layout: str, plan) -> float:
    p, frame = sumber
    info = probe_media(p)
    tm = TimeMap.from_intervals([(0.0, 2.0)], fps=25, source_duration_s=2.0)
    out = tmp_path / "o.mp4"
    render_clip(info, tm, out, layout=layout, force_cpu=True, layout_plan=plan)
    asli = _baca_frame(out, 135, 240)[30]
    ptg = preview_slices(info, tm, layout, plan, 0.0)
    assert ptg[0]["f0"] == 0 and ptg[-1]["f1"] == tm.total_frames
    return float(np.abs(asli - _tiru_browser(frame, ptg[0], 30)).mean())


@pytest.mark.parametrize("nama", list(KASUS))
def test_pratinjau_sama_dengan_hasil_render(tmp_path: Path, sumber, nama: str) -> None:
    kam = [_titik(0.0, 0.3, 0), _titik(1.0, 0.3, 0), _titik(1.96, 0.7, 0)]
    plan = _rencana([KASUS[nama]], kam if nama == "crop" else [])
    assert _bandingkan(tmp_path, sumber, "otomatis", plan) < 4.0


@pytest.mark.parametrize("layout", [x for x in LAYOUTS if x != "otomatis"])
def test_pratinjau_tata_letak_tetap_sama_dengan_hasil_render(
    tmp_path: Path, sumber, layout: str
) -> None:
    assert _bandingkan(tmp_path, sumber, layout, None) < 4.0


def test_video_tegak(tmp_path: Path) -> None:
    p = _buat_sumber(tmp_path / "t.mp4", "testsrc=s=360x640:r=25", 2.0, "25")
    fr = Image.fromarray(_baca_frame(p, 360, 640)[30].astype(np.uint8))
    for layout in LAYOUTS:
        assert _bandingkan(tmp_path, (p, fr), layout, None) < 4.0, layout
