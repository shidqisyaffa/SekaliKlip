"""Cari setelan AAC yang membuat encoder FFmpeg macet, dengan suara acak yang banyak heningnya.

    uv run python bench/fase5_aac.py --ffmpeg <ffmpeg.exe versi yang diuji>
"""

from __future__ import annotations

import argparse
import json
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parents[1]
SR = 48000
BATAS_S = 8  # Yang normal selesai jauh di bawah satu detik.
# (nama, bitrate, kanal, setelan coder, banyak suara)
SETELAN = [
    ("ekspor", "192k", 2, None, 500),
    ("salinan pratinjau", "128k", 2, None, 300),
    ("mono 128k", "128k", 1, None, 200),
    ("mono 192k", "192k", 1, None, 60),
    ("mono 192k, coder fast", "192k", 1, "fast", 60),
]


def suara(seed: int) -> np.ndarray:
    """Empat detik hening berisi beberapa bunyi pendek, kadang dengan desis pelan."""
    r = np.random.default_rng(seed)
    t = np.arange(SR * 4) / SR
    x = np.zeros((len(t), 2), np.float32)
    for _ in range(r.integers(1, 7)):
        mulai, lama = r.uniform(0, 3.8), r.choice([0.005, 0.02, 0.05, 0.2, 1.0])
        m = (t >= mulai) & (t < mulai + lama)
        sinus = np.sin(2 * np.pi * r.uniform(60, 15000) * t)
        bunyi = [sinus, r.standard_normal(len(t)) * 0.3, np.sign(sinus)][int(r.integers(3))]
        for c in ((0, 1), (0,), (1,))[int(r.integers(3))]:
            x[m, c] += (10 ** r.uniform(-4, -0.05) * bunyi[m]).astype(np.float32)
    if r.random() < 0.3:
        x += r.standard_normal(x.shape).astype(np.float32) * 10 ** r.uniform(-6, -3)
    return np.clip(x, -1, 1)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ffmpeg", default="ffmpeg")
    ap.add_argument("--keluar", type=Path, default=ROOT / "reports" / "fase5_aac.json")
    args = ap.parse_args()
    versi = subprocess.run([args.ffmpeg, "-version"], capture_output=True, text=True, check=True)
    hasil = []
    with tempfile.TemporaryDirectory(prefix="klip_aac_") as td, ThreadPoolExecutor(8) as ex:
        for nama, bitrate, kanal, coder, banyak in SETELAN:

            def macet(seed: int, bitrate=bitrate, kanal=kanal, coder=coder) -> bool:
                wav = Path(td) / f"{seed}.wav"
                x = suara(seed)
                sf.write(wav, x if kanal == 2 else x.mean(axis=1), SR, subtype="PCM_16")
                cmd = [args.ffmpeg, "-nostdin", "-v", "error", "-i", str(wav), "-c:a", "aac",
                       "-b:a", bitrate, "-ac", str(kanal)]
                cmd += ["-aac_coder", coder] if coder else []
                try:
                    subprocess.run([*cmd, "-f", "null", "-"], check=True, timeout=BATAS_S)
                    return False
                except subprocess.TimeoutExpired:
                    return True
                finally:
                    wav.unlink(missing_ok=True)

            n = sum(ex.map(macet, range(banyak)))
            hasil.append({"setelan": nama, "bitrate": bitrate, "kanal": kanal,
                          "coder": coder or "bawaan", "suara": banyak, "macet": n})
            print(f"{nama:24} {n} macet dari {banyak}", flush=True)
    args.keluar.write_text(
        json.dumps({"ffmpeg": versi.stdout.split()[2], "hasil": hasil}, indent=2) + "\n",
        encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
