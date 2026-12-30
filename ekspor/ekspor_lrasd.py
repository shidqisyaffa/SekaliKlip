"""Ekspor LR-ASD (finetuning_TalkSet.model, MIT) ke ONNX bentuk tetap untuk TensorRT RTX.

Berjalan di lingkungan terpisah `ekspor/` (PyTorch CPU). Bobot pickle hanya dibuka
dengan `weights_only=True` sesuai Aturan 5.
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parent.parent
LR_SRC = ROOT / "ekspor" / "lr_asd_src"
WEIGHT_PATH = LR_SRC / "weight" / "finetuning_TalkSet.model"
OUT_DIR = ROOT / "models" / "lrasd_onnx"

WINDOW_FRAMES = 50  # 2,0 detik @ 25 fps
AUDIO_FRAMES = WINDOW_FRAMES * 4  # 200 frame MFCC (100 fps)


class _LRASDWrapper(nn.Module):
    """Gabungkan frontend audio/visual, fusi, detector, dan FC `lossAV` dalam 1 graf ONNX."""

    def __init__(self, asd_model: nn.Module, fc_av: nn.Linear) -> None:
        super().__init__()
        self.model = asd_model
        self.fc_av = fc_av

    def forward(self, audio_feature: torch.Tensor, visual_feature: torch.Tensor) -> torch.Tensor:
        embed_a = self.model.forward_audio_frontend(audio_feature)
        embed_v = self.model.forward_visual_frontend(visual_feature)
        outs_av = self.model.forward_audio_visual_backend(embed_a, embed_v)
        logits = self.fc_av(outs_av)  # [T, 2]
        return logits


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    if not LR_SRC.exists() or not WEIGHT_PATH.exists():
        raise FileNotFoundError(
            f"Sumber/bobot LR-ASD tidak ditemukan di {WEIGHT_PATH}. "
            "Clone https://github.com/Junhua-Liao/LR-ASD ke ekspor/lr_asd_src."
        )
    sys.path.insert(0, str(LR_SRC))
    from model.Model import ASD_Model

    asd_model = ASD_Model()
    fc_av = nn.Linear(128, 2)

    state = torch.load(str(WEIGHT_PATH), map_location="cpu", weights_only=True)
    model_sd = {}
    fc_sd = {}
    for k, v in state.items():
        if k.startswith("model."):
            model_sd[k[len("model.") :]] = v
        elif k.startswith("lossAV.FC."):
            fc_sd[k[len("lossAV.FC.") :]] = v
    asd_model.load_state_dict(model_sd, strict=True)
    fc_av.load_state_dict(fc_sd, strict=True)

    # audioEncoder memakai MaxPool3d((1,1,3)) pada tensor 4D [B,C,M,T] yang menghasilkan
    # atribut dilations ONNX tidak valid; ganti ke MaxPool2d((1,3)) yang identik secara matematis.
    asd_model.audioEncoder.pool1 = nn.MaxPool2d(kernel_size=(1, 3), stride=(1, 2), padding=(0, 1))
    asd_model.audioEncoder.pool2 = nn.MaxPool2d(kernel_size=(1, 3), stride=(1, 2), padding=(0, 1))

    wrapper = _LRASDWrapper(asd_model, fc_av)
    wrapper.eval()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    onnx_name = f"lrasd_t{WINDOW_FRAMES}.onnx"
    onnx_path = OUT_DIR / onnx_name

    rng = np.random.default_rng(1234)
    dummy_a = torch.from_numpy(rng.normal(0.0, 5.0, (1, AUDIO_FRAMES, 13)).astype(np.float32))
    dummy_v = torch.from_numpy(
        rng.uniform(0.0, 255.0, (1, WINDOW_FRAMES, 112, 112)).astype(np.float32)
    )

    with torch.no_grad():
        ref_out = wrapper(dummy_a, dummy_v).numpy()

    export_kwargs = {
        "input_names": ["audio_feature", "visual_feature"],
        "output_names": ["logits"],
        "opset_version": 17,
        "do_constant_folding": True,
    }
    try:
        torch.onnx.export(
            wrapper, (dummy_a, dummy_v), str(onnx_path), dynamo=False, **export_kwargs
        )
    except TypeError:
        torch.onnx.export(wrapper, (dummy_a, dummy_v), str(onnx_path), **export_kwargs)

    meta = {
        "model_file": onnx_name,
        "source_repo": "https://github.com/Junhua-Liao/LR-ASD",
        "source_weight": "weight/finetuning_TalkSet.model",
        "source_weight_sha256": _sha256(WEIGHT_PATH),
        "onnx_sha256": _sha256(onnx_path),
        "onnx_size_bytes": onnx_path.stat().st_size,
        "license": "MIT (Copyright (c) 2025 Liao Junhua)",
        "window_frames": WINDOW_FRAMES,
        "audio_frames": AUDIO_FRAMES,
        "fps": 25,
        "visual_shape": [1, WINDOW_FRAMES, 112, 112],
        "audio_shape": [1, AUDIO_FRAMES, 13],
        "output_shape": list(ref_out.shape),
        "opset": 17,
        "ref_sample_logit1": [round(float(x), 6) for x in ref_out[:5, 1]],
    }
    meta_path = OUT_DIR / "export_meta.json"
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(json.dumps(meta, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
