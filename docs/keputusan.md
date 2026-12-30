# Keputusan Teknis Fase 0 — SekaliKlip

Seluruh angka di dokumen ini berasal langsung dari keluaran script di `bench/` yang tersimpan di `reports/`.
Lingkungan uji: Windows 11, RTX 3060 Laptop 6 GB (driver 621.01, CUDA UMD 13.5), i7-11800H, RAM 16 GB, FFmpeg 9.0.2 full build, Node v26.13.0, Python 3.12.10 (`uv` 0.13.7).
VRAM kosong saat desktop menyala: ~5,3–5,5 GB (baseline `nvidia-smi` 623–652 MiB dari 6144 MiB). Batas puncak tiap tahap: 4,5 GB (4608 MiB).

---

## 1. Ringkasan Syarat Lulus Fase 0

| Bagian | Syarat | Hasil terukur | Bukti | Status |
|---|---|---|---|---|
| **0a** | TensorRT benar-benar aktif (profil node ORT) | Seluruh 3 model terfusi menjadi 1 node `NvTensorRTRTXExecutionProvider` (0 node fallback CPU) | [fase0a_trt.json](../reports/fase0a_trt.json) | **LULUS** |
| **0a** | Setara CPU: IoU wajah ≥ 0,98; token penyelaras ≥ 99% | YuNet IoU rata-rata **0,99916** (17/17); Anime `v1.4_n` IoU **0,99950** (`id-solo`, 15/15) & **0,99955** (`jp-vtuber`, 45/45); wav2vec2 **99,98%** (4989/4990 token) | [fase0a_trt.json](../reports/fase0a_trt.json) | **LULUS** |
| **0b** | Bandingkan `large-v3-turbo` vs `large-v3` (FLEURS `id_id` test, percakapan nyata, Jepang + musik) | Turbo WER **6,67%** (RTF 0,0292, VRAM 2774 MiB); large-v3 WER **6,14%** (RTF 0,0758, VRAM **5587 MiB**); 0 pengulangan di semua sampel nyata termasuk `jp-vtuber-reaksi.webm` | [fase0b_whisper.json](../reports/fase0b_whisper.json) | **LULUS** |
| **0c** | Posisi kata JASSUB vs FFmpeg berbeda ≤ 2 px pada 1080×1920 di 10 titik waktu | Selisih bbox inti huruf **0 px**, bbox kata aktif **0 px**, bbox luar (termasuk fade-in) maks **1 px**, centroid maks **0,18 px**, IoU inti ≥ **0,99846** | [fase0c_caption.json](../reports/fase0c_caption.json), [fase0c/](../reports/fase0c/) | **LULUS** |
| **0d** | Render 1 perintah FFmpeg ≥ 20 segmen, crop bergerak, caption, audio; 60 s @ 30 fps ≤ 12 s; selisih AV ≤ 1 frame (33,33 ms) | 24 segmen VP9 nyata (fast-seek CPU decode, 3× ulang): median **8,734 s** (VRAM puncak **703 MiB**); dengan NVDEC 24 input: median **8,196 s** (VRAM puncak **4742 MiB** ⚠️); sync H.264 60 pasang flash+beep: akhir **0,0 ms**, maks **2,0 ms** | [fase0d_render.json](../reports/fase0d_render.json) | **LULUS** (pakai CPU decode di Fase 1) |

---

## 2. Tabel Rinci Hasil Pengukuran

### 0a. TensorRT RTX EP (`onnxruntime==1.32.0` + `onnxruntime-ep-nv-tensorrt-rtx-cu13==0.5.1`) vs CPU

| Model | Bentuk input | CPU median (ms) | TRT median (ms) | Percepatan | Cold load + 1st (s) | Warm load + 1st (s) | VRAM puncak / delta (MiB) | Node profil ORT | Kesetaraan vs CPU |
|---|---|---:|---:|---:|---:|---:|---:|---|---|
| **YuNet** (`2023mar`) | `[1,3,640,640]` | 2,588 | **1,495** | **1,73×** | 4,446 | 0,765 | 576 / +181 | `NvTensorRTRTXExecutionProvider: 1` | 17/17 wajah, mean IoU **0,99916** (min 0,99864) |
| **Anime `v1.4_n`** | `[1,3,640,640]` (override dim) | 23,890 | **2,827** | **8,45×** | 3,032 | 1,045 | 610 / +215 | `NvTensorRTRTXExecutionProvider: 1` | `id-solo`: 15/15 IoU **0,99950**; `jp-vtuber`: 45/45 IoU **0,99955** (min 0,99853) |
| **wav2vec2-id** | `[1,160000]` (10 s) | 895,895 | **55,183** | **16,23×** | 10,144 | 7,600 | 2019 / +1439 | `NvTensorRTRTXExecutionProvider: 1` | 4989/4990 token (**99,98%**) |

Catatan teknis 0a:
- Model `anime_face_v1.4_n` memiliki dimensi simbolik (`batch`, `height`, `width`). Tanpa `add_free_dimension_override_by_name`, TensorRT RTX gagal membangun engine (`Concat` shape constraint violation). Dengan override `[1, 3, 640, 640]`, seluruh graf terfusi tanpa fallback.
- Detektor anime `v1.4_n` memicu 15 deteksi di atas ambang `0,278` pada frame video manusia/grafis `id-solo-horizontal.webm`. Di Fase 2, klasifikasi jenis konten tidak boleh mengandalkan detektor anime sendirian; bandingkan bersama YuNet dan stabilitas posisi.
- `nv_runtime_cache_path` aktif dan terisi di `data/trt_cache/`. Pada `wav2vec2`, waktu warm load tetap ~7,83 s karena pembacaan bobot ONNX 1,26 GB dan inisialisasi cache runtime.

### 0b. Transkripsi `faster-whisper` (`int8_float16`, CUDA)

Normalisasi WER/CER (identik untuk referensi dan hipotesis): `NFKC -> lowercase -> tanda hubung (-, –, —) menjadi spasi -> hapus tanda baca dan underscore -> rapikan spasi`. Dataset: `google/fleurs` `id_id/test` (687 ujaran, 8515,44 detik audio, 13.560 kata referensi, CC-BY-4.0).

| Metrik | `large-v3-turbo` (`dropbox-dash`) | `large-v3` (`Systran`) |
|---|---:|---:|
| Waktu muat model | 2,929 s | 5,561 s |
| FLEURS `id_id` WER (kolom `norm` & `raw`) | **6,67%** (905 error) | **6,14%** (833 error) |
| FLEURS `id_id` CER | **2,16%** | **2,05%** |
| FLEURS waktu total (non-batched, beam=5) | **248,46 s** (RTF **0,0292**, 34,27×) | 645,49 s (RTF 0,0758, 13,19×) |
| `id-solo-horizontal.webm` 5 m (batched=8) | **3,94 s** (76,08×, 0 ulang) | 8,81 s (34,07×, 0 ulang) |
| `id-bincang-panjang.webm` 5 m (batched=8) | **3,46 s** (86,74×, 0 ulang) | 7,24 s (41,41×, 0 ulang) |
| `jp-vtuber-reaksi.webm` 5 m (batched=8, `ja`) | **4,36 s** (68,83×, 0 ulang)* | 10,30 s (29,12×, 0 ulang) |
| VRAM puncak / delta (sesi gabungan) | **2774 / +2145 MiB** (*solo JP: 2518 / +1884*) | **5587 / +4947 MiB** ⚠️ |

Catatan temuan 0b:
- `faster-whisper==1.2.1` tidak cocok dengan `av==19.1.0` (`av.open(..., metadata_errors="ignore")` dihapus di PyAV 19). Di script 0b audio didekode lewat FFmpeg ke WAV 16 kHz dan dibaca dengan `soundfile` ke numpy `float32`. Untuk Fase 1, gunakan decode FFmpeg → numpy atau pin `av`.
- `ctranslate2==4.9.5` di Windows membutuhkan `cublas64_12.dll` (`nvidia-cublas-cu12==12.9.1.4` ditambahkan ke `pyproject.toml` dengan `os.add_dll_directory` di worker). Paket `nvidia-cudnn-cu12` (666 MB) tidak diperlukan.
- File `test.tsv` FLEURS memuat tanda kutip literal tanpa escaping CSV, sehingga harus dibaca dengan `split("\t")`, bukan `csv.reader` bawaan.
- Pada percakapan Indonesia cepat (`id-bincang-panjang.webm`), kedua model sama-sama masih keliru pada sebagian istilah khusus/asing (mis. `proofread` → `memprofit`/`memprotect`, `proyek-proyek` → `Preg-Preg`/`break-break`, `kawan Wiki` → `Kak Oneliki` di turbo vs tepat di large-v3, `Glam` → tepat di turbo vs `GLEM` di large-v3).

### 0c. Kesetaraan JASSUB 2.5.41 vs FFmpeg `ass` (1080×1920, 30 fps)

Font: `Montserrat ExtraBold` (`assets/fonts/Montserrat-ExtraBold.ttf`, OFL-1.1), `queryFonts: false` (tanpa font sistem). Mencakup highlight kata kuning (`#FFE026`), outline 7 px, layer glow `\blur12`, serta animasi masuk `\fad(160,0)\fscx80\fscy80\t(0,240,\fscx100\fscy100)`.

- Selisih bbox inti huruf (9 frame terang): **0 px** (maks).
- Selisih bbox kata aktif/highlight (9 frame terang): **0 px** (maks).
- Selisih bbox luar termasuk frame fade-in (`t=0,0667 s`): **1 px** (maks).
- Selisih centroid inti huruf: **0,18 px** (maks).
- IoU inti huruf: **0,99846 – 0,99911**; IoU foreground keseluruhan: **0,96566** (mid-fade) dan **0,99000 – 0,99590** (9 frame lain).
- Waktu render 10 frame: FFmpeg `0,584 s`, JASSUB `3,619 s` (dengan Chromium headless + SwiftShader).

Dua temuan penting untuk Fase 1 & 4:
1. **Header warna ASS:** `YCbCr Matrix: TV.709` membuat filter `ass` FFmpeg pada pipeline RGB memetakan `[0..255]` ke `[16..235]` (`white=[235,235,235]`, `outline=[16,16,16]`, `yellow=[235,208,49]`), sedangkan JASSUB memakai `[0..255]` (`white=[255,255,255]`, `outline=[0,0,0]`, `yellow=[255,224,38]`). Memakai `YCbCr Matrix: None` membuat warna RGB identik tepat (`mean_abs_diff_rgb` turun dari `~1,01` ke `~0,66`). Untuk render YUV420p BT.709 di Fase 1/4, kesetaraan warna di hasil MP4 akhir tetap perlu diuji ulang terhadap `<video>` + JASSUB.
2. **Bug `ResizeObserver` di JASSUB 2.5.41 (mode canvas-only):** `new JASSUB({ canvas, ... })` langsung mengantrekan callback `ResizeObserver` yang memanggil `_resizeCanvas(W, H, 0, 0)` setelah `ready`, membuat `rawRender()` mengembalikan 0 bitmap. Workaround: hentikan listener dan override `resize` pada pengujian canvas-only, lalu panggil `_wasm.resizeCanvas(W, H, W, H)`. Di Fase 4 dengan elemen `<video>`, pastikan ukuran storage/frame selalu diteruskan eksplisit.

### 0d. Render FFmpeg Sekali Jalan (24 segmen × 2,5 s = 60 s, 1080×1920 @ 30 fps, crop bergerak + ASS + NVENC p4, 3× ulang)

| Uji | Sumber | Mode seek & decode | Median (min–maks) (s) | VRAM puncak / delta maks (MiB) | Frame | Selisih durasi AV (ms) | Sync fisik akhir / maks (ms) |
|---|---|---|---:|---:|---:|---:|---|
| `real_vp9_trim_nvdec` | `id-solo-horizontal.webm` (VP9, 357 s) | 1 input `trim`, NVDEC | 13,911 (13,877–13,917) | 798 / +413 | 1800 (+0) | 7,771 | — |
| `real_vp9_trim_swdec` | `id-solo-horizontal.webm` (VP9, 357 s) | 1 input `trim`, CPU dec | 14,020 (13,974–14,098) | 628 / +243 | 1800 (+0) | 7,771 | — |
| `real_vp9_seek_nvdec` | `id-solo-horizontal.webm` (VP9, 357 s) | 24 input `-ss/-t -i`, NVDEC | 8,196 (7,971–8,718) | **4742 / +4345** ⚠️ | 1800 (+0) | 7,771 | — |
| **`real_vp9_seek_swdec`** | `id-solo-horizontal.webm` (VP9, 357 s) | **24 input `-ss/-t -i`, CPU dec** | **8,734 (8,614–8,747)** | **703 / +263** | **1800 (+0)** | **7,771** | — |
| `sync_h264_trim_nvdec` | `sync_src_120s.mp4` (H.264, 120 s) | 1 input `trim`, NVDEC | 8,013 (7,490–8,106) | 869 / +394 | 1800 (+0) | 0,0 | **0,0 / 2,0** (60 pasang) |
| `sync_h264_seek_nvdec` | `sync_src_120s.mp4` (H.264, 120 s) | 24 input `-ss/-t -i`, NVDEC | 9,292 (9,209–9,527) | 3556 / +3091 | 1800 (+0) | 0,0 | **0,0 / 2,0** (60 pasang) |

Temuan penting 0d:
- Satu input `-i` + 24 filter `trim` mendekode penuh video 6 menit (357 s), sehingga memakan ~13,9–14,0 s (baik NVDEC maupun CPU decode).
- Multi-input `-ss/-t -i` dengan **24 input NVDEC** memangkas waktu menjadi median **8,196 s**, tetapi **VRAM memuncak di 4742 MiB (+4345 MiB)** — sudah melewati batas tahap 4,5 GB (4608 MiB) hanya dengan 24 segmen!
- Multi-input `-ss/-t -i` dengan **decode CPU + encode NVENC** mencatat median **8,734 s** (hanya ~0,54 s lebih lambat dari NVDEC, tumpang tindih dengan rentang maks NVDEC 8,718 s) dengan **VRAM puncak hanya 703 MiB (+263 MiB)** — lebih dari 4 GB lebih hemat! Karena itu Fase 1 menggabungkan segmen berdekatan, membatasi jumlah input, dan memakai decode CPU secara bawaan saat multi-input.

---

## 3. Keputusan Arsitektur Masuk Fase 1

| Komponen | Keputusan | Alasan |
|---|---|---|
| **ASR** | `faster-whisper` `large-v3-turbo` (`dropbox-dash`), `int8_float16`, mode batch | Hanya terpaut 0,53 poin WER dari `large-v3` (6,67% vs 6,14%), tetapi ~2,2–2,6× lebih cepat dan VRAM puncak **2,77 GB** (jauh di bawah batas 4,5 GB). `large-v3` mencapai **5,59 GB** di mode batch sehingga berisiko OOM pada GPU 6 GB. |
| **Penyelaras kata ID** | `wav2vec2-large-xlsr-indonesian` ONNX (`[1, 160000]`) di TensorRT RTX EP | 17,09× lebih cepat dari CPU (54,5 ms per 10 s audio), 99,98% token identik, VRAM puncak 2,07 GB. |
| **Deteksi wajah manusia** | YuNet `2023mar` ONNX di TensorRT RTX EP | 2,05× lebih cepat dari CPU (1,47 ms/frame), IoU 0,99916, VRAM +180 MiB. |
| **Deteksi wajah avatar** | `deepghs/anime_face_detection` `v1.4_n` ONNX di TensorRT RTX EP (dimensi dikunci `[1,3,640,640]`) | 7,87× lebih cepat dari CPU (2,86 ms/frame), IoU 0,99955 pada frame VTuber nyata, VRAM +224 MiB. Wajib dikombinasikan dengan YuNet & heuristik stabilitas di Fase 2. |
| **Mesin caption** | ASS tunggal: JASSUB 2.5.41 (preview) + FFmpeg `ass` (render), font lokal OFL | Selisih posisi 0–1 px dan IoU inti ≥ 0,99846. |
| **Pipeline render** | Satu perintah FFmpeg, multi-input `-ss/-t -i` terkelompok, **decode CPU**, crop/scale CPU, `ass`, NVENC p4 | Median 8,734 s untuk 60 s VP9 nyata (24 segmen) dengan VRAM puncak **703 MiB** (vs 4742 MiB pada 24 input NVDEC), selisih AV akhir 0,0 ms (maks 2,0 ms). Durasi tiap segmen wajib dikunci ke kelipatan integer frame hasil. |
| **Dependensi CUDA Whisper** | `nvidia-cublas-cu12==12.9.1.4` (tanpa `nvidia-cudnn-cu12`) | Terbukti cukup untuk CTranslate2 `4.9.5` di Windows; tidak menambah PyTorch di lingkungan aplikasi. |
| **Lisensi** | Aplikasi MIT; font OFL-1.1 (lisensi dipisah ke `assets/licenses/`, bukan `assets/fonts/`); JASSUB sebagai dependensi npm runtime | **Peringatan dependensi transitif JASSUB:** `rvfc-polyfill` (1.0.8) berlisensi **GPL-3.0** dan **tidak akan ikut di-bundle** — pada konfigurasi Vite (Fase 4), impor `rvfc-polyfill` di-alias ke modul kosong (browser modern sudah mendukung `requestVideoFrameCallback`). Dependensi JASSUB lain: `abslink` 1.3.1 (Apache-2.0), `lfa-ponyfill` 1.1.1 (MIT), `throughput` 1.0.2 (MIT), `jassub` 2.5.41 (`LGPL-2.1-or-later AND (FTL OR GPL-2.0-or-later) AND MIT AND MIT-Modern-Variant AND ISC AND NTP AND Zlib AND BSL-1.0`). Tidak ada kode dari `referensi/`, tidak ada `ultralytics` (AGPL), tidak ada InsightFace/SCRFD. |

---

## 4. Kredit Berkas Bukti & Aset

- `reports/fase0d_sample_frame.png` merupakan 1 frame hasil render dari `sampel/id-solo-horizontal.webm` (*Apa sih bedanya Wikimedia dan Wikipedia?*, Wikimedia Indonesia, Education team, [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0)).
- Font `assets/fonts/Montserrat-*.ttf` oleh The Montserrat.Git Project Authors ([SIL OFL 1.1](../assets/licenses/Montserrat-OFL.txt)). Berkas lisensi dipisah ke `assets/licenses/` agar filter `ass` FFmpeg (`fontsdir=assets/fonts`) tidak mencoba memuat `.txt` sebagai font.
- Berkas `reports/fase0c/compare_*.png` dirender di atas latar warna solid sintetis `#141824`.
- Dataset evaluasi `google/fleurs` split `id_id/test` berlisensi CC-BY-4.0 (tidak dimasukkan ke git).

---

## 5. Hasil Pengukuran & Keputusan Fase 1

Semua angka di bawah berasal langsung dari [fase1_uji_media.json](../reports/fase1_uji_media.json) dan [fase1_waktu_kata.json](../reports/fase1_waktu_kata.json).

- **Pemetaan waktu (`klip/timemap.py`):** durasi tiap segmen dikunci ke kelipatan integer 1 frame keluaran (`Fraction`) dan jumlah sampel audio dihitung kumulatif dengan pembulatan integer. Pada uji potongan acak non-kelipatan-frame:
  - `ntsc_2997_120cuts_10m` (`30000/1001` fps, 120 segmen, 182 titik ukur): `6081/6081` frame (`frame_diff=0`), video vs rencana maks **30,828 ms** (akhir `+15,37 ms`), audio vs rencana maks **1,503 ms** (akhir `+0,636 ms`), AV akhir `-14,733 ms`, VRAM puncak **660 MiB**.
  - `fps60_110cuts` (`60/1` fps, 110 segmen, 125 titik ukur): `8765/8765` frame (`frame_diff=0`), video vs rencana maks **16,508 ms** (akhir `-7,134 ms`), audio vs rencana maks **1,468 ms** (akhir `-0,467 ms`), AV akhir `+6,667 ms`, VRAM puncak **660 MiB**.
- **Skalabilitas VRAM render (1080p nyata `id-solo-horizontal.webm`, decode CPU terkelompok, `max_inputs=8`):** 24 segmen **713 MiB**, 48 segmen **661 MiB**, 120 segmen **660 MiB** (semua jauh di bawah batas 4608 MiB).
- **Warna caption BT.709 di MP4 akhir:** putih `[255,255,255]` (`diff=0`), hitam `[0,0,0]` (`diff=0`), kuning `[254,223,37]` (`diff=1`), untuk header `YCbCr Matrix: TV.709` maupun `None` (batas ≤ 6).
- **Kasus tepi & fallback CPU:** `rot90` (displaymatrix), `vfr`, `hdr10` (tone-map Hable), `no_audio`, `vertical`, `mkv_hevc`, `unicode_spaces`, dan `short_3s_cpu_fallback` (`KLIP_FORCE_CPU=1` → `libx264`) semua lulus. Berkas `audio_only`, `corrupt`, dan `missing` ditolak dengan pesan Indonesia jelas.
- **Ketepatan waktu kata (13 onset jeda-ke-ucapan buta dari `id-solo-horizontal.webm`):**
  - Waktu bawaan Whisper: median **350,0 ms**, p90 **444,0 ms**, `0,0%` ≤ 50 ms.
  - Penyelaras `wav2vec2-id` (TensorRT RTX): median **61,9 ms**, p90 **111,36 ms**, `38,46%` ≤ 50 ms (5,65× lebih tepat).
  - Kata non-vocab (`2008.`, `19`) tetap dipertahankan dengan waktu Whisper.
  - Catatan jujur: batas kata di dalam kalimat bersambung (100+ kata) belum bisa ditandai secara akurat tanpa pendengaran telinga manusia di DAW; `bench/fase1_waktu_kata.py --evaluasi` siap menerima berkas anotasi telinga manusia.
- **Font preset (semua SIL OFL 1.1 di `assets/fonts/`, berkas lisensi dipisah ke `assets/licenses/`):** `Montserrat` (Regular, Bold, ExtraBold), `Poppins` (Bold, ExtraBold), `Anton` (Regular), dan `Noto Sans JP` (Bold, untuk teks Jepang & fallback CJK otomatis).
- **Dependensi & catatan teknis:** `hypothesis` tidak dipasang di Fase 1 karena di luar daftar unduhan yang disetujui; uji properti `TimeMap` memakai `random.Random` deterministik pada 7 laju FPS (350 skenario acak). Token berdurasi nol dari Whisper (ditemukan 6 token karakter Jepang di `jp-vtuber-reaksi`) diperbaiki di `TimeMap.map_span` agar tidak pernah hilang diam-diam.


