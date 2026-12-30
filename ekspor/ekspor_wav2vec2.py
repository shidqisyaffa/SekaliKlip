"""Ekspor cahya/wav2vec2-large-xlsr-indonesian ke ONNX dengan bentuk input tetap.

Dijalankan dari lingkungan terpisah `ekspor/` (PyTorch CPU saja).
Bobot pickle (`pytorch_model.bin`) dimuat secara eksplisit dengan `weights_only=True`.
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import onnx
import torch
from transformers import Wav2Vec2Config, Wav2Vec2ForCTC

ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = ROOT / "models" / "wav2vec2_id_hf"
OUT_DIR = ROOT / "models" / "wav2vec2_id_onnx"

# Bentuk input tetap untuk TensorRT (dalam sampel pada 16 kHz).
# Default 160000 sampel = 10 detik audio.
DEFAULT_SEQ_LEN = 160_000


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


class Wav2Vec2LogitsOnly(torch.nn.Module):
    def __init__(self, inner: Wav2Vec2ForCTC) -> None:
        super().__init__()
        self.inner = inner

    def forward(self, input_values: torch.Tensor) -> torch.Tensor:
        return self.inner(input_values=input_values).logits


def main() -> int:
    seq_len = int(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_SEQ_LEN
    if not SRC_DIR.exists():
        raise FileNotFoundError(f"Direktori sumber tidak ditemukan: {SRC_DIR}")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    bin_path = SRC_DIR / "pytorch_model.bin"
    cfg_path = SRC_DIR / "config.json"

    print(f"Memuat config dari {cfg_path}")
    config = Wav2Vec2Config.from_json_file(str(cfg_path))
    model = Wav2Vec2ForCTC(config)

    print(f"Memuat bobot dengan weights_only=True dari {bin_path}")
    state_dict = torch.load(bin_path, map_location="cpu", weights_only=True)
    # Tangani kemungkinan nama weight_norm lama (weight_g / weight_v)
    missing, unexpected = model.load_state_dict(state_dict, strict=False)
    print(f"load_state_dict: missing={len(missing)}, unexpected={len(unexpected)}")
    if missing:
        print("  missing:", missing[:10])
    if unexpected:
        print("  unexpected:", unexpected[:10])
    if missing:
        # Coba periksa jika hanya weight_g/weight_v lama dari transformers versi awal
        renamed = {}
        for k, v in state_dict.items():
            if k.endswith(".weight_g"):
                renamed[k.replace(".weight_g", ".parametrizations.weight.original0")] = v
            elif k.endswith(".weight_v"):
                renamed[k.replace(".weight_v", ".parametrizations.weight.original1")] = v
            else:
                renamed[k] = v
        missing2, unexpected2 = model.load_state_dict(renamed, strict=False)
        print(
            f"load_state_dict (mapped weight_norm): "
            f"missing={len(missing2)}, unexpected={len(unexpected2)}"
        )
        if missing2:
            raise RuntimeError(f"Kunci model masih hilang: {missing2}")

    model.eval()
    wrapper = Wav2Vec2LogitsOnly(model).eval()

    dummy = torch.zeros(1, seq_len, dtype=torch.float32)
    out_onnx = OUT_DIR / f"wav2vec2_id_{seq_len}.onnx"

    print(f"Mengekspor ke {out_onnx} (input [1, {seq_len}]) ...")
    with torch.no_grad():
        ref_logits = wrapper(dummy).cpu().numpy()
        # dynamo=False (exporter klasik TorchScript) agar kompatibel penuh dengan TensorRT RTX.
        torch.onnx.export(
            wrapper,
            (dummy,),
            str(out_onnx),
            input_names=["input_values"],
            output_names=["logits"],
            opset_version=17,
            do_constant_folding=True,
            dynamo=False,
        )

    print("Memvalidasi model ONNX ...")
    onnx_model = onnx.load(str(out_onnx), load_external_data=True)
    onnx.checker.check_model(onnx_model)

    # Salin vocab dan config yang diperlukan saat inferensi
    for fname in ("vocab.json", "preprocessor_config.json", "special_tokens_map.json"):
        src = SRC_DIR / fname
        if src.exists():
            (OUT_DIR / fname).write_bytes(src.read_bytes())

    # Simpan referensi keluaran PyTorch (pada sinyal uji deterministik) untuk verifikasi opsional
    rng = np.random.default_rng(42)
    test_audio = (rng.standard_normal((1, seq_len)).astype(np.float32) * 0.1)
    with torch.no_grad():
        test_logits = wrapper(torch.from_numpy(test_audio)).cpu().numpy()
    np.save(OUT_DIR / "ref_test_audio.npy", test_audio)
    np.save(OUT_DIR / "ref_test_logits.npy", test_logits)

    meta = {
        "model_file": out_onnx.name,
        "seq_len": seq_len,
        "sample_rate": 16000,
        "logits_shape": list(ref_logits.shape),
        "size_bytes": out_onnx.stat().st_size,
        "sha256": sha256_file(out_onnx),
        "opset": 17,
        "external_data_files": sorted(
            p.name for p in OUT_DIR.iterdir() if p.is_file() and p.name != out_onnx.name
            and not p.name.endswith((".json", ".npy"))
        ),
    }
    (OUT_DIR / "export_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print("Selesai:", json.dumps(meta, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
