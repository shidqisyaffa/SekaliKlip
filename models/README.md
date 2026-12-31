# Model

Isi folder ini diunduh oleh `uv run klip unduh`, sekitar 5,7 GB. Unduhan yang terputus dilanjutkan dari tempat terakhir. Tiap berkas dikunci ke satu revisi dan diperiksa SHA-256-nya sebelum dipakai; daftar alamat, ukuran, dan SHA-256 ada di [klip/unduh.py](../klip/unduh.py).

| Model | Dipakai untuk | Asal dan revisi | Ukuran | Lisensi |
|---|---|---|---:|---|
| Whisper large-v3-turbo (CTranslate2) | Mengubah ucapan menjadi teks | [dropbox-dash/faster-whisper-large-v3-turbo](https://huggingface.co/dropbox-dash/faster-whisper-large-v3-turbo) `0a363e9` | 1.618 MB | MIT |
| wav2vec2-large-xlsr-indonesian | Menepatkan waktu tiap kata bahasa Indonesia | [cahya/wav2vec2-large-xlsr-indonesian](https://huggingface.co/cahya/wav2vec2-large-xlsr-indonesian) `fe66c9f` | 1.262 MB | Apache-2.0 |
| Qwen3.5-4B Q4_K_M | Memilih momen dan menulis judul | [unsloth/Qwen3.5-4B-GGUF](https://huggingface.co/unsloth/Qwen3.5-4B-GGUF) `e87f176` | 2.741 MB | Apache-2.0 |
| llama.cpp b13849 (Vulkan, Windows) | Menjalankan Qwen | [ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp/releases/tag/b13849) | 31 MB | MIT |
| WeSpeaker ResNet34 | Membedakan suara pembicara | [Wespeaker/wespeaker-voxceleb-resnet34](https://huggingface.co/Wespeaker/wespeaker-voxceleb-resnet34) `ff1ac5b` | 27 MB | Apache-2.0 |
| Anime Face Detection v1.4_n | Menemukan wajah avatar | [deepghs/anime_face_detection](https://huggingface.co/deepghs/anime_face_detection) `784dc4c` | 12 MB | MIT menurut kartu modelnya |
| YuNet 2023mar | Menemukan wajah manusia | [opencv/opencv_zoo](https://github.com/opencv/opencv_zoo) `f12e127` | 0,2 MB | MIT |
| LR-ASD | Menebak wajah mana yang sedang bicara | [Junhua-Liao/LR-ASD](https://github.com/Junhua-Liao/LR-ASD) `1b6dcd2` | 3,4 MB | MIT, sudah ada di `assets/model/` |

## Catatan

- **wav2vec2** hanya tersedia sebagai berkas PyTorch. `klip unduh` menyusunnya menjadi ONNX dari data tensornya langsung, dengan resep di `assets/model/wav2vec2_id/`. PyTorch tidak diperlukan dan pickle di dalam berkas itu tidak pernah dibuka. Hasilnya sama persis, byte demi byte, dengan ekspor PyTorch di `ekspor/`.
- **LR-ASD** diekspor sekali di `ekspor/` (`weights_only=True`). Dua lapisan `MaxPool3d` diganti `MaxPool2d` yang setara supaya bisa dijalankan ONNX Runtime.
- **Anime Face Detection** memakai arsitektur YOLOv8. Paket `ultralytics` (AGPL) tidak dipakai; modelnya dijalankan ONNX Runtime.
- Model dengan lisensi nonkomersial seperti InsightFace dan SCRFD tidak dipakai.
- `klip unduh --tanpa-llm` melewati Qwen dan llama.cpp, untuk yang memakai API sendiri.
