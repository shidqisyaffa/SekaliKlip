# Model dan SHA-256

Bobot model **tidak dimasukkan ke git** (lihat `.gitignore`). Semua model diunduh dari sumber resminya memakai `bench/unduh_model.py`, dan `wav2vec2` diekspor ke ONNX di lingkungan terpisah `ekspor/` (`torch` CPU, `weights_only=True`).

Ringkasan lengkap SHA-256 juga tersimpan di [model_sha256.json](../reports/model_sha256.json) dan [export_meta.json](wav2vec2_id_onnx/export_meta.json) (lokal).

| Model | Berkas utama | Asal & revisi | Lisensi | Catatan |
|---|---|---|---|---|
| **Whisper large-v3-turbo (CTranslate2)** | `whisper_large_v3_turbo_ct2/model.bin` (1.617.884.929 byte) | `dropbox-dash/faster-whisper-large-v3-turbo` (`0a363e9161cbc7ed1431c9597a8ceaf0c4f78fcf`) | MIT | Konversi CTranslate2 dari `openai/whisper-large-v3-turbo`. Format CT2 biner (bukan pickle). |
| **Whisper large-v3 (CTranslate2)** | `whisper_large_v3_ct2/model.bin` (3.087.284.237 byte) | `Systran/faster-whisper-large-v3` (`edaa852ec7e145841d8ffdb056a99866b5f0a478`) | MIT | Format CT2 biner (bukan pickle). |
| **wav2vec2-large-xlsr-indonesian** | `wav2vec2_id_hf/pytorch_model.bin` (1.262.048.599 byte) → `wav2vec2_id_onnx/wav2vec2_id_160000.onnx` (1.262.182.483 byte) | `cahya/wav2vec2-large-xlsr-indonesian` (`fe66c9f1114e958d0c08de5dcc7e82bb8001d4a1`) | Apache-2.0 | Bobot pickle hanya dibuka di `ekspor/ekspor_wav2vec2.py` dengan `torch.load(..., map_location="cpu", weights_only=True)`. Diekspor ke ONNX bentuk tetap `[1, 160000]`. |
| **YuNet** | `yunet/face_detection_yunet_2023mar.onnx` (232.589 byte) | `opencv/opencv_zoo` (`face_detection_yunet_2023mar.onnx`) | MIT | Dijalankan lewat ONNX Runtime / TensorRT RTX EP. |
| **Anime Face Detection `v1.4_n`** | `anime_face_v1.4_n/face_detect_v1.4_n/model.onnx` (12.102.558 byte) | `deepghs/anime_face_detection` (`784dc4c0bb692351ddcdbe6131a050b17d3025d5`) | MIT (menurut kartu model) | **Catatan lisensi & arsitektur:** kartu model menyatakan lisensi MIT, tetapi arsitekturnya YOLOv8. Paket `ultralytics` (AGPL) **tidak** dipasang; model hanya dijalankan lewat ONNX Runtime / TensorRT RTX EP dengan bobot di luar git. |
| **LR-ASD** | `ekspor/lr_asd_src/weight/finetuning_TalkSet.model` (3.426.337 byte) → `lrasd_onnx/lrasd_t50.onnx` (3.361.846 byte) | `Junhua-Liao/LR-ASD` (`1b6dcd2d8fc2895683de6508ec6294ec47d388ca`) | MIT (`Copyright (c) 2025 Liao Junhua`) | Bobot pickle hanya dibuka di `ekspor/ekspor_lrasd.py` dengan `torch.load(..., map_location="cpu", weights_only=True)`. Dua `MaxPool3d((1,1,3))` pada tensor 4D diganti `MaxPool2d((1,3))` yang identik secara matematis agar ONNX valid. Bentuk tetap `[1, 200, 13]` + `[1, 50, 112, 112]` (2,0 s @ 25 fps). |
| **WeSpeaker ResNet34** | `wespeaker_resnet34/voxceleb_resnet34.onnx` (26.534.127 byte) | `Wespeaker/wespeaker-voxceleb-resnet34` (`ff1ac5bca8ef11e90662b879aa923979e0bd277b`) | Apache-2.0 | Model embedding pembicara (256-dim dari log-fbank 80-dim, CMN) untuk mengelompokkan potongan ucapan berdasarkan suara sebelum dipasangkan dengan skor LR-ASD. Dijalankan langsung lewat ONNX Runtime. |

## SHA-256 berkas utama

- `models/whisper_large_v3_turbo_ct2/model.bin`: `e76620f83d5f5b69efd3d87e3dc180c1bd21df9fbebacfd4335e5e1efcc018da`
- `models/whisper_large_v3_ct2/model.bin`: `69f74147e3334731bc3a76048724833325d2ec74642fb52620eda87352e3d4f1`
- `models/wav2vec2_id_hf/pytorch_model.bin`: `c5040535ffd0d67f26d24fbebbc3b9c887450085e7014c9294e25494d7b3954b`
- `models/wav2vec2_id_onnx/wav2vec2_id_160000.onnx`: `b0ddd6b1daf39e35087f104300b4d2ebcd2f9aba0383f311f6d0d26141ac8a1d`
- `models/yunet/face_detection_yunet_2023mar.onnx`: `8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4`
- `models/anime_face_v1.4_n/face_detect_v1.4_n/model.onnx`: `fd860b650a4377046842c3cd80d01b0b408bdfbdb4acee5759630f82c6ef04a9`
- `ekspor/lr_asd_src/weight/finetuning_TalkSet.model`: `6b4ef53694e874e96cf630198dc479c78aebb3993bbf166aee3d926dfe7d9342`
- `models/lrasd_onnx/lrasd_t50.onnx`: `07a0b293a3bfdd6ce2aa29b7c063100e4a0421e684d817cdfa13364673a42406`
- `models/wespeaker_resnet34/voxceleb_resnet34.onnx`: `9fea6516d7ad6bf0a76c7689f5a49b65d330fad6dde96c91bb4435ffbfe056a1`

Model non-komersial seperti InsightFace/SCRFD tidak digunakan.
