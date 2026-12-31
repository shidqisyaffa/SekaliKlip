"""Buat resep kecil untuk merakit ONNX wav2vec2 dari berkas bobot aslinya, tanpa PyTorch.

`pytorch_model.bin` adalah zip yang isinya data tensor mentah. Hampir semua bobot di ONNX sama
persis dengan data itu (sebagian dibalik baris-kolomnya). Resep mencatat potongan mana diambil dari
mana, ditambah byte ONNX selebihnya. `klip.unduh` memakainya dan memeriksa SHA-256 hasilnya.

Jalankan setelah `ekspor_wav2vec2.py`:  ekspor/.venv/Scripts/python ekspor/buat_resep_wav2vec2.py
"""

from __future__ import annotations

import hashlib
import json
import zipfile
from pathlib import Path

import numpy as np
import onnx

ROOT = Path(__file__).resolve().parent.parent
ONNX = ROOT / "models" / "wav2vec2_id_onnx" / "wav2vec2_id_160000.onnx"
ASAL = ROOT / "models" / "wav2vec2_id_hf" / "pytorch_model.bin"
RESEP = ROOT / "assets" / "model" / "wav2vec2_id" / "onnx.resep"
MIN_BYTE = 1024


def panjang(v: np.ndarray, g: np.ndarray, w: np.ndarray) -> np.ndarray:
    """Panjang tiap kolom sehingga `v / n * g == w` tepat sampai bit terakhir (weight norm)."""
    out = np.sqrt((v.astype(np.float64) ** 2).sum((0, 1))).astype(np.float32)
    for k in range(v.shape[2]):
        a, b = v[:, :, k], w[:, :, k]
        calon = [out[k]]
        for arah in (-np.inf, np.inf):
            x = out[k]
            for _ in range(20):
                x = np.nextafter(x, np.float32(arah), dtype=np.float32)
                calon.append(x)
        out[k] = next(n for n in calon if np.array_equal(a / n * g[k], b))
    return out


def main() -> None:
    model = onnx.load(str(ONNX))
    zipasal = zipfile.ZipFile(ASAL)
    asal = {}
    for i in zipasal.infolist():
        if "/data/" in i.filename:
            asal.setdefault(hashlib.sha256(zipasal.read(i)).digest(), i.filename)
    tensor = [t for t in model.graph.initializer]
    tensor += [a.t for n in model.graph.node for a in n.attribute if a.HasField("t")]
    utuh = ONNX.read_bytes()
    potong: list[tuple[int, int, list]] = []
    norma = b""
    for t in tensor:
        raw = t.raw_data
        if len(raw) < MIN_BYTE:
            continue
        if (nama := asal.get(hashlib.sha256(raw).digest())) is not None:
            langkah = ["salin", nama]
        else:
            a = np.frombuffer(raw, np.float32).reshape(tuple(t.dims))
            balik = hashlib.sha256(a.T.tobytes()).digest() if a.ndim == 2 else b""
            if balik in asal:
                langkah = ["balik", asal[balik], a.shape[1], a.shape[0]]
            else:
                (nama,) = [i.filename for i in zipasal.infolist() if i.file_size == len(raw)]
                v = np.frombuffer(zipasal.read(nama), np.float32).reshape(a.shape)
                (skala,) = [i for i in zipasal.infolist() if i.file_size == a.shape[2] * 4]
                g = np.frombuffer(zipasal.read(skala), np.float32)
                norma += panjang(v, g, a).tobytes() + g.tobytes()
                langkah = ["norma", nama, a.shape[2]]
        di = utuh.find(raw)
        while any(p == di for p, _, _ in potong):  # tensor kembar: ambil kemunculan berikutnya
            di = utuh.find(raw, di + 1)
        potong.append((di, len(raw), langkah))
    langkah_semua: list[list] = []
    lain = b""
    posisi = 0
    for di, n, langkah in sorted(potong):
        assert di >= posisi
        langkah_semua += [["tetap", di - posisi], langkah]
        lain += utuh[posisi:di]
        posisi = di + n
    langkah_semua.append(["tetap", len(utuh) - posisi])
    lain += utuh[posisi:]
    RESEP.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(RESEP, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as z:
        for nama, isi in (("langkah.json", json.dumps({
                "ukuran": len(utuh), "sha256": hashlib.sha256(utuh).hexdigest(),
                "langkah": langkah_semua}, separators=(",", ":")).encode()),
                ("tetap.bin", lain), ("norma.f32", norma)):
            z.writestr(zipfile.ZipInfo(nama, (2026, 1, 1, 0, 0, 0)), isi, zipfile.ZIP_DEFLATED)
    print(f"{RESEP.name}: {RESEP.stat().st_size:,} byte, {len(potong)} tensor, sisa {len(lain):,}")


if __name__ == "__main__":
    main()
