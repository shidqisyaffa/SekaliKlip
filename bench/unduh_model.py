"""Unduh model, dataset FLEURS id_id test, dan font terbuka untuk Fase 0.

Semua sumber resmi dan tercatat. SHA-256 disimpan di reports/model_sha256.json.
"""

from __future__ import annotations

import hashlib
import json
import sys
import tarfile
import urllib.request
from pathlib import Path

from huggingface_hub import hf_hub_download, snapshot_download

ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = ROOT / "models"
DATA_DIR = ROOT / "data"
FONTS_DIR = ROOT / "assets" / "fonts"
LICENSES_DIR = ROOT / "assets" / "licenses"
REPORTS_DIR = ROOT / "reports"

# Commit SHA dipin agar unduhan dapat diulang persis.
WHISPER_TURBO_REPO = "dropbox-dash/faster-whisper-large-v3-turbo"
WHISPER_TURBO_REV = "0a363e9161cbc7ed1431c9597a8ceaf0c4f78fcf"

WHISPER_LARGE_V3_REPO = "Systran/faster-whisper-large-v3"
WHISPER_LARGE_V3_REV = "edaa852ec7e145841d8ffdb056a99866b5f0a478"

WAV2VEC2_REPO = "cahya/wav2vec2-large-xlsr-indonesian"
WAV2VEC2_REV = "fe66c9f1114e958d0c08de5dcc7e82bb8001d4a1"

ANIME_FACE_REPO = "deepghs/anime_face_detection"
ANIME_FACE_REV = "784dc4c0bb692351ddcdbe6131a050b17d3025d5"

YUNET_URL = (
    "https://media.githubusercontent.com/media/opencv/opencv_zoo/main/"
    "models/face_detection_yunet/face_detection_yunet_2023mar.onnx"
)

FLEURS_TEST_TSV_URL = (
    "https://huggingface.co/datasets/google/fleurs/resolve/main/data/id_id/test.tsv"
)
FLEURS_TEST_TAR_URL = (
    "https://huggingface.co/datasets/google/fleurs/resolve/main/data/id_id/audio/test.tar.gz"
)

FONT_BASE = "https://raw.githubusercontent.com/JulietaUla/Montserrat/master"
FONT_FILES = {
    "Montserrat-Regular.ttf": f"{FONT_BASE}/fonts/ttf/Montserrat-Regular.ttf",
    "Montserrat-Bold.ttf": f"{FONT_BASE}/fonts/ttf/Montserrat-Bold.ttf",
    "Montserrat-ExtraBold.ttf": f"{FONT_BASE}/fonts/ttf/Montserrat-ExtraBold.ttf",
}
FONT_LICENSE_FILES = {
    "Montserrat-OFL.txt": f"{FONT_BASE}/OFL.txt",
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def download_url(url: str, dest: Path) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0:
        print(f"[skip] {dest.relative_to(ROOT)} sudah ada ({dest.stat().st_size:,} byte)")
        return dest
    print(f"[unduh] {url} -> {dest.relative_to(ROOT)}")
    tmp = dest.with_suffix(dest.suffix + ".part")
    req = urllib.request.Request(url, headers={"User-Agent": "SekaliKlip-Fase0/0.1"})
    with urllib.request.urlopen(req, timeout=120) as resp, tmp.open("wb") as out:
        total = int(resp.headers.get("Content-Length", "0"))
        done = 0
        last_pct = -1
        while True:
            chunk = resp.read(1024 * 1024)
            if not chunk:
                break
            out.write(chunk)
            done += len(chunk)
            if total > 0:
                pct = int(done * 100 / total)
                if pct >= last_pct + 10:
                    print(f"  {pct}% ({done / 1e6:.1f} / {total / 1e6:.1f} MB)", flush=True)
                    last_pct = pct
    tmp.replace(dest)
    return dest


def record_dir(root_dir: Path) -> dict[str, dict]:
    items = {}
    for p in sorted(root_dir.rglob("*")):
        if p.is_file() and ".cache" not in p.parts:
            rel = p.relative_to(ROOT).as_posix()
            items[rel] = {"size": p.stat().st_size, "sha256": sha256_file(p)}
    return items


def main() -> int:
    targets = set(sys.argv[1:]) or {
        "fonts",
        "yunet",
        "anime",
        "wav2vec2",
        "whisper-turbo",
        "whisper-large-v3",
        "fleurs",
    }
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    manifest: dict = {"items": {}, "sources": {}}

    if "fonts" in targets:
        print("=== Font Montserrat (OFL-1.1) ===")
        for fname, url in FONT_FILES.items():
            download_url(url, FONTS_DIR / fname)
        for fname, url in FONT_LICENSE_FILES.items():
            download_url(url, LICENSES_DIR / fname)
        manifest["items"].update(record_dir(FONTS_DIR))
        manifest["items"].update(record_dir(LICENSES_DIR))
        manifest["sources"]["fonts"] = {"repo": "JulietaUla/Montserrat", "license": "OFL-1.1"}

    if "yunet" in targets:
        print("=== YuNet (MIT) ===")
        dest = MODELS_DIR / "yunet" / "face_detection_yunet_2023mar.onnx"
        download_url(YUNET_URL, dest)
        # Pastikan bukan pointer Git LFS
        if dest.stat().st_size < 50_000:
            raise RuntimeError(f"Berkas YuNet terlalu kecil ({dest.stat().st_size} byte), cek LFS.")
        manifest["items"].update(record_dir(MODELS_DIR / "yunet"))
        manifest["sources"]["yunet"] = {
            "url": YUNET_URL,
            "license": "MIT",
        }

    if "anime" in targets:
        print("=== Anime face detection v1.4_n (MIT menurut kartu model; arsitektur YOLOv8) ===")
        anime_dir = MODELS_DIR / "anime_face_v1.4_n"
        anime_dir.mkdir(parents=True, exist_ok=True)
        for rel in ("face_detect_v1.4_n/model.onnx", "face_detect_v1.4_n/labels.json",
                    "face_detect_v1.4_n/threshold.json", "README.md"):
            p = Path(
                hf_hub_download(
                    repo_id=ANIME_FACE_REPO,
                    filename=rel,
                    revision=ANIME_FACE_REV,
                    local_dir=str(anime_dir),
                )
            )
            print(f"  ok: {p.relative_to(ROOT)} ({p.stat().st_size:,} byte)")
        manifest["items"].update(record_dir(anime_dir))
        manifest["sources"]["anime_face_v1.4_n"] = {
            "repo": ANIME_FACE_REPO,
            "revision": ANIME_FACE_REV,
            "license": "MIT (kartu model; arsitektur YOLOv8)",
        }

    if "wav2vec2" in targets:
        print("=== wav2vec2-large-xlsr-indonesian (Apache-2.0) ===")
        w2v_dir = MODELS_DIR / "wav2vec2_id_hf"
        snapshot_download(
            repo_id=WAV2VEC2_REPO,
            revision=WAV2VEC2_REV,
            local_dir=str(w2v_dir),
            allow_patterns=[
                "config.json",
                "preprocessor_config.json",
                "pytorch_model.bin",
                "special_tokens_map.json",
                "tokenizer_config.json",
                "vocab.json",
                "README.md",
            ],
        )
        manifest["items"].update(record_dir(w2v_dir))
        manifest["sources"]["wav2vec2_id_hf"] = {
            "repo": WAV2VEC2_REPO,
            "revision": WAV2VEC2_REV,
            "license": "Apache-2.0",
        }

    if "whisper-turbo" in targets:
        print("=== faster-whisper large-v3-turbo CT2 (MIT) ===")
        wt_dir = MODELS_DIR / "whisper_large_v3_turbo_ct2"
        snapshot_download(
            repo_id=WHISPER_TURBO_REPO,
            revision=WHISPER_TURBO_REV,
            local_dir=str(wt_dir),
            allow_patterns=[
                "config.json",
                "model.bin",
                "preprocessor_config.json",
                "tokenizer.json",
                "vocabulary.json",
                "README.md",
            ],
        )
        manifest["items"].update(record_dir(wt_dir))
        manifest["sources"]["whisper_large_v3_turbo_ct2"] = {
            "repo": WHISPER_TURBO_REPO,
            "revision": WHISPER_TURBO_REV,
            "license": "MIT",
        }

    if "whisper-large-v3" in targets:
        print("=== faster-whisper large-v3 CT2 (MIT) ===")
        wl_dir = MODELS_DIR / "whisper_large_v3_ct2"
        snapshot_download(
            repo_id=WHISPER_LARGE_V3_REPO,
            revision=WHISPER_LARGE_V3_REV,
            local_dir=str(wl_dir),
            allow_patterns=[
                "config.json",
                "model.bin",
                "preprocessor_config.json",
                "tokenizer.json",
                "vocabulary.json",
                "README.md",
            ],
        )
        manifest["items"].update(record_dir(wl_dir))
        manifest["sources"]["whisper_large_v3_ct2"] = {
            "repo": WHISPER_LARGE_V3_REPO,
            "revision": WHISPER_LARGE_V3_REV,
            "license": "MIT",
        }

    if "fleurs" in targets:
        print("=== FLEURS id_id test (CC-BY-4.0) ===")
        fleurs_dir = DATA_DIR / "fleurs_id_test"
        tsv = download_url(FLEURS_TEST_TSV_URL, fleurs_dir / "test.tsv")
        tgz = download_url(FLEURS_TEST_TAR_URL, fleurs_dir / "test.tar.gz")
        audio_dir = fleurs_dir / "test"
        if not audio_dir.exists() or len(list(audio_dir.glob("*.wav"))) < 100:
            print("  mengekstrak test.tar.gz ...")
            with tarfile.open(tgz, "r:gz") as tf:
                # Filter keamanan terhadap path traversal di arsip
                tf.extractall(fleurs_dir, filter="data")
        wavs = list((fleurs_dir / "test").glob("*.wav"))
        print(f"  ok: {len(wavs)} berkas WAV, TSV={tsv.stat().st_size:,} byte")
        manifest["items"]["data/fleurs_id_test/test.tsv"] = {
            "size": tsv.stat().st_size,
            "sha256": sha256_file(tsv),
        }
        manifest["items"]["data/fleurs_id_test/test.tar.gz"] = {
            "size": tgz.stat().st_size,
            "sha256": sha256_file(tgz),
        }
        manifest["sources"]["fleurs_id_test"] = {
            "repo": "google/fleurs",
            "split": "id_id/test",
            "license": "CC-BY-4.0",
        }

    # Gabungkan jika manifest lama sudah ada (agar bisa unduh bertahap).
    out_path = REPORTS_DIR / "model_sha256.json"
    if out_path.exists():
        old = json.loads(out_path.read_text(encoding="utf-8"))
        old.setdefault("items", {}).update(manifest["items"])
        old.setdefault("sources", {}).update(manifest["sources"])
        manifest = old
    out_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Manifest ditulis ke {out_path.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
