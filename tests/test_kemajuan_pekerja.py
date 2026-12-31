"""Pekerja analisis gambar yang sesungguhnya melaporkan kemajuannya."""

import subprocess

import pytest

from klip import vision


@pytest.mark.skipif(not vision.YUNET_ONNX.exists() or not vision.ANIME_ONNX.exists(),
                    reason="model wajah belum diunduh")
def test_analisis_gambar_melaporkan_kemajuan(tmp_path):
    src = tmp_path / "s.mp4"
    subprocess.run(
        ["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "testsrc2=s=640x360:r=30:d=30",
         "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p", str(src)], check=True)
    seen = []
    plan, _ = vision.analyze_video(src, force_cpu=True, on_progress=seen.append)
    assert plan.scenes
    assert seen == sorted(seen) and seen[-1] == 1.0
    assert len([f for f in seen if 0.0 < f < 1.0]) >= 3, seen
