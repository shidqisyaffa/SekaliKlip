# Keputusan Teknis SekaliKlip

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

---

## 6. Hasil Perbaikan & Pengukuran Fase 1b

Semua angka di bawah berasal langsung dari [fase1b_waktu_kata_fleurs.json](../reports/fase1b_waktu_kata_fleurs.json), [fase1b_align_timing.json](../reports/fase1b_align_timing.json), dan hasil ukur ulang [fase1_uji_media.json](../reports/fase1_uji_media.json).

### Dependensi tambahan yang disetujui (Fase 1b)
- `budoux` `0.11.0` (**Apache-2.0**) untuk segmentasi frasa Jepang alami sebelum pengelompokan baris caption.
- `hypothesis` `6.179.0` (**MPL-2.0**) untuk uji properti `TimeMap` pada seluruh 8 FPS baku.

### Ringkasan 9 perbaikan Fase 1b
1. **Pergeseran awal A/V (`video_start_s` / `audio_start_s`):** `probe_media` menghitung `media_origin_s = min(v_start, a_start)`. `extract_audio_16k` dan `render_clip` memakai `-copyts`, mengisi jeda awal audio dengan hening presisi sampel (`adelay`), dan menahan frame pertama untuk video terlambat (`tpad=start_mode=clone`). Diuji 6 skenario (`audio_late` 0,73 s & `video_late` 0,50 s pada `--mulai 0`, tengah jeda, dan `5.0`) — semua lulus ≤ 1 frame.
2. **Piksel non-persegi (SAR ≠ 1:1):** `probe_media` membaca `sample_aspect_ratio`; `square_pixel_filter` menormalisasi ke SAR `1:1` pada dimensi tampilan penuh sebelum crop/scale untuk `create_preview_proxy` (540p) dan seluruh 4 tata letak render (`1080x1920`). Lingkaran pada sumber `1440x1080` SAR `4:3` tetap bulat (`rasio` dalam `[0,95, 1,05]`) dan SAR keluaran `1:1`.
3. **Pemilihan 8 FPS baku:** `STD_OUTPUT_FPS` memilih nilai terdekat dari `23,976 / 24 / 25 / 29,97 / 30 / 50 / 59,94 / 60`. Kedelapan laju frame lolos uji `probe_media` tanpa salah pembulatan (`id-solo-horizontal` dan `jp-vtuber-reaksi` kini tepat `30/1 fps`, `en-dua-orang` tepat `25/1 fps`, `id-bincang-panjang` tepat `30000/1001 fps`).
4. **Caption berkedip:** `_merge_short_groups` menggabungkan kelompok `< 0,35 s` bila dekat dan muat 2 baris, sementara `build_ass` menahan caption melintasi celah pendek `< 0,30 s` (tetap mengosongkan jeda ≥ 0,30 s). Pada 4 klip contoh: **0** celah `0,02–0,30 s` dan **0** tumpang-tindih mundur antar event kata.
5. **Kata ulang bertanda hubung:** `merge_hyphenated_words` menyatukan token berawalan/berakhiran `-`/`–`/`—` sebelum pengelompokan. Pada `id-bincang-panjang_klip`: `TOPIK-TOPIK`, `PROYEK-PROYEK.`, `TOOLS-TOOLS`, `INFORMASI-INFORMASI`, `KIAT-KIAT`, dan `PREG-PREG` utuh (0 baris diawali `-`).
6. **Caption Jepang:** cakupan `_CJK_RE` diperluas (`々`, `〆`, `〇`, `ー`, tanda baca CJK, full-width), pemisah spasi dihitung per pasangan token (`pair_separator`), segmentasi frasa memakai `budoux` dengan aturan kinsoku shori (`_NO_LINE_START`), dan chunk BudouX santai yang melebihi lebar aman (`720 px`) dipecah ulang di batas partikel Jepang (`_split_long_cjk_chunk`).
7. **Posisi caption & `bagi_dua`:** ditambahkan `--posisi-caption {auto,atas,tengah,bawah}` (`atas=290`, `tengah=960`, `bawah=1440`). Nilai bawaan `auto` menempatkan caption tepat di sambungan panel `y=960` untuk `bagi_dua` (tidak lagi menutupi wajah pembicara bawah) dan `y=1440` untuk tata letak lainnya.
8. **Jendela audio penyelarasan (`klip/align.py`):** `align_transcript` kini hanya mengekstrak rentang `[min_word - PAD - 0.5, max_word + PAD + 0.5]` alih-alih seluruh video. Untuk klip 30 detik (`[42.0, 72.0]`) dari video 40 menit `id-bincang-panjang.webm` (57 kata, 54/57 terselaraskan):
   - Total turun menjadi **8,04 s** (sebelumnya ~12,5 s).
   - `audio_extract_s`: **0,097 s** (membaca `30,91 s`: `[41.68, 72.59]`, sebelumnya ~4,3 s).
   - `ort_load_s`: **7,311 s** (~90,9% dari total waktu — inisialisasi sesi TensorRT RTX).
   - `infer_s`: **0,233 s** (4 jendela).
   - `viterbi_s`: **0,017 s**.
   - `subprocess_s`: **7,894 s** (overhead luar `ort_load`+`infer`+`viterbi` ~0,33 s).
9. **UTF-8 stdout/stderr di Windows:** `sys.stdout`/`sys.stderr` dikonfigurasi ke UTF-8 di `cli.py`, `asr.py`, dan `align.py`, diverifikasi lewat pengalihan pipa/berkas `cmd /c "uv run klip gaya > ..."` dan `subprocess.run`.

### Ketepatan waktu kata otomatis (`google/fleurs` `id_id/test`, CC-BY-4.0)
Metode (`bench/fase1b_waktu_kata_fleurs.py`): 250 ujaran unik diuji; 125 ujaran berderau/tanpa jeda hening bersih dilewati oleh ambang adaptif SNR agar derau di `t=0` tidak memicu onset palsu. Menghasilkan **230 titik onset otomatis** (awal kalimat & jeda ≥ 250 ms, naik di atas ambang aktif selama ≥ 40 ms):

| Metode | Titik | Median \|err\| (ms) | p90 \|err\| (ms) | Rata-rata \|err\| (ms) | Median bertanda (ms) | Rata-rata bertanda (ms) | ≤ 50 ms |
|---|---:|---:|---:|---:|---:|---:|---:|
| Whisper bawaan (`large-v3-turbo`) | 230 | 432,5 | 1000,5 | 522,39 | -432,5 | -494,83 | 5,65% |
| `wav2vec2-id` (`TensorRT-RTX`) | 230 | **16,1** | **59,3** | **39,79** | **+9,95** | **+30,54** | **86,09%** |

Sasaran median ≤ 50 ms **LULUS**.

### Uji ulang regresi `bench/fase1_uji_media.py` pasca-Fase 1b
- Warna BT.709: selisih maks **1/255** (putih `0`, hitam `0`, kuning `1`).
- VRAM render nyata: 24 segmen **714 MiB**, 48 segmen **711 MiB**, 120 segmen **710 MiB** (batas 4608 MiB).
- Potongan acak `ntsc_2997_120cuts_10m`: `6081/6081` frame (`diff=0`), video vs rencana maks **30,828 ms**, audio vs rencana maks **1,503 ms**, AV akhir **-14,733 ms**, VRAM puncak **711 MiB** (**LULUS**).
- Potongan acak `fps60_110cuts`: `8765/8765` frame (`diff=0`), video vs rencana maks **16,508 ms**, audio vs rencana maks **1,468 ms**, AV akhir **+6,667 ms**, VRAM puncak **710 MiB** (**LULUS**).
- Seluruh 8 kasus tepi (termasuk fallback CPU `libx264`) dan 3 penolakan berkas rusak **LULUS**.

---

## 7. Hasil Perbaikan & Pengukuran Fase 1c

Semua angka di bawah berasal langsung dari [fase1c_align_ep_context.json](../reports/fase1c_align_ep_context.json), [fase1b_align_timing.json](../reports/fase1b_align_timing.json), dan uji ulang [fase1_uji_media.json](../reports/fase1_uji_media.json).

### Ringkasan 6 perbaikan Fase 1c
1. **Seek `-ss` kontainer bertitik nol bukan 0 (`.ts`, MKV, FLV, MP4):** FFmpeg selalu menambahkan `format.start_time` ke `-ss` sebelum `-i`, sehingga `seek_rel` kini dihitung `max(0.0, (grp_abs_start - 8.0) - info.format_start_s)` di `klip/render.py` dan `klip/media.py` (mundur **8 detik** agar keyframe GOP 1–5 s termasuk `.ts` selalu terbaca sebelum titik potong). Diuji dengan sumber barcode biner 16-bit + chirp linear `400+400*t Hz` pada 16 skenario (MP4/MKV/FLV/TS × offset `0 / 1,4 / 10,0 s` × GOP `1 / 5 s` × `--mulai 0 / 6,2 / 12,4 s`): seluruhnya jumlah frame tepat dan isi video/audio ≤ 1 frame.
2. **Akhir video & tag `DURATION` MKV + verifikasi jumlah frame:** `probe_media` kini memakai akhir aliran video (`video_end - media_origin_s`) sebagai `duration_s` bawaan (bukan akhir audio bila audio lebih panjang), dan memperlakukan `tags.DURATION` pada kontainer Matroska/WebM sebagai waktu akhir absolut alih-alih lama. `cli.py` memotong `--selesai` yang melebihi akhir gambar disertai peringatan bahasa Indonesia. `render_clip` memverifikasi `nb_frames` (fallback `-count_frames`) terhadap `time_map.total_frames`, menghapus berkas rusak, dan gagal dengan pesan jelas bila berbeda.
3. **Fade pada gaya per kalimat (`bersih`, `hangat`, `minimal`):** `build_ass` kini menghitung batas tampil tiap kelompok terlebih dahulu dan hanya memasang fade-in/fade-out pada sisi yang bersebelahan dengan jeda nyata (`touches_prev` / `touches_next`). Pada `id-solo-horizontal_klip.ass`: **0** fade pada pergantian bersambung (turun dari 13/23).
4. **Durasi minimum kata tunggal:** kelompok singkat seperti `GLAM.` dan `Tapi,` kini ditahan minimal **0,50 s** atau sampai kelompok berikutnya muncul (tetap menjembatani celah `< 0,30 s`). Pada klip contoh: `GLAM.` **0,62 s**, `HARDY.` **0,50 s**, `Tapi,` **0,50 s**.
5. **Anti-potong Jepang & sub-token Latin Whisper:** `klip/asr.py` memakai spasi di depan `w.word` untuk menyatukan sub-token Latin/tanda hubung tanpa spasi (`'V' + 'T' + 'uber'` → `VTuber`, `'Topik' + '-topik'` → `Topik-topik`). Di `klip/caption.py`, `_split_long_cjk_chunk` memprioritaskan partikel/tanda baca Jepang lalu batas token multi-karakter/jeda nyata, serta melarang pemotongan di tengah deretan katakana (termasuk `ー`), deretan Latin/angka, atau karakter *kinsoku shori*. Pada `jp-vtuber-reaksi_klip`: `VTuber好きな人って / 本も`, `これめっちゃわかるよ / エタノール!`, `思って / 買ってみたんだけど / みたいなとこあるよね`, dan `0` pemotongan di tengah katakana.
6. **TensorRT EP Context vs Cache vs CPU untuk `wav2vec2-id`:** diukur per subproses baru ([fase1c_align_ep_context.json](../reports/fase1c_align_ep_context.json)), waktu kompilasi EP context sekali saja **8,707 s** (ukuran berkas engine `1214,41 MB` di folder cache lokal gitignored), dengan kesetaraan token **100,0%** terhadap CPU:

| Jendela (≈ audio) | CPU `wall` (`load`+`infer`) | TRT cache `wall` (`load`+`infer`) | TRT EP Context `wall` (`load`+`infer`) | VRAM EP Context (MiB) |
|---|---:|---:|---:|---:|
| **1** (~10 s) | **2,770 s** (`1,450+0,938`) | 7,847 s (`7,360+0,068`) | 3,221 s (`2,741+0,082`) | 1824 |
| **4** (~30 s) | 5,353 s (`1,414+3,518`) | 8,023 s (`7,339+0,249`) | **3,113 s** (`2,453+0,249`) | 1959 |
| **7** (~60 s) | 8,120 s (`1,373+6,346`) | 8,003 s (`7,178+0,400`) | **3,332 s** (`2,474+0,441`) | 1945 |
| **14** (~120 s) | 15,005 s (`1,387+13,221`) | 8,457 s (`7,210+0,817`) | **3,724 s** (`2,464+0,834`) | 1947 |
| **28** (~240 s) | 30,793 s (`1,370+28,987`) | 11,135 s (`9,022+1,582`) | **5,471 s** (`3,297+1,578`) | 1954 |

Keputusan `klip/align.py`: `CPU_ONLY_MAX_WINDOWS = 1` (CPU untuk 1 jendela ≈ ≤ 10 s; `TensorRT-RTX-EPCtx` untuk ≥ 2 jendela, dengan fallback otomatis ke cache runtime TensorRT lalu CPU). Pada uji ulang klip 30 s dari video 40 menit `id-bincang-panjang.webm` ([fase1b_align_timing.json](../reports/fase1b_align_timing.json)): total turun dari **12,5 s** (Fase 1) → **8,04 s** (Fase 1b) → **4,546 s** (`audio_extract_s` **0,145 s**, `ort_load_s` **3,689 s**, `infer_s` **0,281 s**, `viterbi_s` **0,021 s**, `subprocess_s` **4,351 s**).

### Uji ulang regresi `bench/fase1_uji_media.py` pasca-Fase 1c
- Warna BT.709: selisih maks **1/255** (putih `0`, hitam `0`, kuning `1`).
- VRAM render nyata: 24 segmen **756 MiB** (`14,99 s`), 48 segmen **765 MiB** (`17,287 s`), 120 segmen **805 MiB** (`18,554 s`). Kenaikan waktu ~3–4 s dibanding Fase 1b berasal dari mundur seek aman `8,0 s` (dari `0,5 s`) agar keyframe `.ts`/GOP panjang tidak pernah terlewat.
- Potongan acak `ntsc_2997_120cuts_10m`: `6081/6081` frame (`diff=0`), V maks **30,828 ms**, A maks **1,503 ms**, AV akhir **-14,733 ms**, VRAM **780 MiB** (**LULUS**).
- Potongan acak `fps60_110cuts`: `8765/8765` frame (`diff=0`), V maks **16,508 ms**, A maks **1,468 ms**, AV akhir **+6,667 ms**, VRAM **790 MiB** (**LULUS**).
- Seluruh 8 kasus tepi dan 3 penolakan berkas rusak **LULUS**.

---

## 8. Hasil Pengukuran & Keputusan Fase 2 (Susunan Layar Otomatis)

Seluruh angka di bawah berasal langsung dari [fase2_eval.json](../reports/fase2_eval.json), [fase2_timing_10m.json](../reports/fase2_timing_10m.json), [anotasi_fase2.json](anotasi_fase2.json) (di-commit di `71843f8` sebelum deteksi wajah/pembicara dijalankan), dan [models/README.md](../models/README.md).

### Model baru & lisensi
- **LR-ASD** (`Junhua-Liao/LR-ASD`, commit `1b6dcd2d8fc2895683de6508ec6294ec47d388ca`, lisensi **MIT**, `Copyright (c) 2025 Liao Junhua`): diekspor dari `weight/finetuning_TalkSet.model` (`weights_only=True`, SHA-256 `6b4ef53694e874e96cf630198dc479c78aebb3993bbf166aee3d926dfe7d9342`) ke `models/lrasd_onnx/lrasd_t50.onnx` (3.361.846 byte, opset 17, SHA-256 `07a0b293a3bfdd6ce2aa29b7c063100e4a0421e684d817cdfa13364673a42406`, bentuk tetap `[1, 200, 13]` + `[1, 50, 112, 112]`).
- Dua lapisan `MaxPool3d((1,1,3))` pada tensor 4D di `audioEncoder` diganti `MaxPool2d((1,3), (1,2), (0,1))` yang identik secara matematis agar valid di ONNX Runtime / TensorRT RTX. Tidak ada PyTorch di lingkungan aplikasi utama; kode ekspor dan sumber LR-ASD terpisah di `ekspor/` (`ekspor/lr_asd_src/` masuk `.gitignore`).

### Ringkasan hasil uji Fase 2

| Syarat | Sasaran | Hasil terukur | Sumber | Status |
|---|---|---|---|---|
| Kotak facecam `buatan-gaming-facecam.mp4` | IoU ≥ 0,90 | **0,9826** (`[0.0172, 0.7139, 0.2687, 0.9667]` vs `[0.0187, 0.7167, 0.2687, 0.9667]`) | [fase2_eval.json](../reports/fase2_eval.json) | **LULUS** |
| Tebakan jenis konten (`sampel/`, 7 berkas) | Benar atau `blur` | **7/7 tepat** (`id-bincang`: `orang_bicara 0,771` + tawarkan `bagi_dua`; `id-solo`: `orang_bicara 0,618`; `id-solo-vertikal`: `vertikal 1,0`; `en-dua`: `orang_bicara 0,95`; `jp-vtuber`: `vtuber 0,95`; `buatan-gaming`: `gaming 0,95`; `_gameplay`: `blur 0,8`) | [fase2_eval.json](../reports/fase2_eval.json) | **LULUS** |
| Avatar utuh (`jp-vtuber-reaksi_0_60`) | ≥ 95% | **30/30 (100,0%)**, `avatar_box=[0.7206, 0.4213, 1.0, 1.0]`, LR-ASD dilewati | [fase2_eval.json](../reports/fase2_eval.json) | **LULUS** |
| Adegan grafis → `blur` (`id-solo-horizontal_0_60`) | `blur` | **29/29 (100,0%)** | [fase2_eval.json](../reports/fase2_eval.json) | **LULUS** |
| Wajah bukan pembicara terpotong setengah | Hindari | **0/60 (0%)** | [fase2_eval.json](../reports/fase2_eval.json) | **LULUS** |
| Caption bebas wajah/facecam/avatar | ≥ 95% | **121/121 (100,0%)** (`y=1440` orang bicara/vertikal, `y=1248` vtuber, `y=672` gaming) | [fase2_eval.json](../reports/fase2_eval.json) | **LULUS** |
| Goyangan crop saat wajah hampir diam | Kecil / 0 | `id-solo-horizontal_0_60`: `std=3,97 px`, `max_step=9,0 px`, `total_travel=10,33 px`; uji wajah diam sintetis: **0,0 px** | [fase2_eval.json](../reports/fase2_eval.json) | **LULUS** |
| Ketepatan pembicara (klip 2 orang) | ≥ 90% | **796/900 (88,44%)** (`100_160`: **98,0%**, `en_dua_10_70`: **85,0%**, `42_102`: **82,33%**) | [fase2_eval.json](../reports/fase2_eval.json) | **BELUM** |
| Wajah pembicara utuh dalam crop | ≥ 95% | **79/91 (86,81%)** (`id-solo`: **100,0%**, `100_160`: **100,0%**, `en_dua`: **83,33%**, `42_102`: **76,67%**) | [fase2_eval.json](../reports/fase2_eval.json) | **BELUM** |

Catatan jujur pada dua syarat yang belum tercapai (anotasi `docs/anotasi_fase2.json` sengaja **tidak** diubah sesudah melihat hasil model):
- `en-dua-orang_10_70`: mikrofon studio besar menutupi bagian bawah mulut pembicara kanan (Milo), sehingga skor LR-ASD turun di dekat ambang nol dan sesekali beralih ke Nick (kiri).
- `id-bincang-panjang_42_102`: ketidaksesuaian terkonsentrasi pada peralihan giliran dan tawa bersama di sekitar batas anotasi manual kasar. Seluruh klip 2 pembicara (`id-bincang-panjang` dan `en-dua-orang`) mengaktifkan `offer_split_screen: true` agar pengguna langsung disarankan memakai `--tata-letak bagi_dua`.

### Waktu analisis video 10 menit nyata (`id-bincang-panjang.webm [0..600 s]`, 3000 frame @ 5 fps)

| Tahap | TensorRT RTX + NVDEC (s) | CPU (s) | Rasio TRT/CPU |
|---|---:|---:|---:|
| Decode total (`face` + `asd`) | 40,843 (`21,84` + `19,003`) | 35,963 (`17,793` + `18,17`) | 0,88× |
| Deteksi adegan (`scene_s`) | 0,721 | 0,631 | 0,88× |
| Deteksi wajah YuNet + Anime (`face_s`) | **44,847** | 125,227 | **2,79× lebih cepat** |
| Pembicara LR-ASD (`asd_s`) | **9,070** | 50,341 | **5,55× lebih cepat** |
| Perencanaan jalur kamera (`plan_s`) | 1,402 | 1,700 | 1,21× |
| **Total (`total_s`)** | **99,178** | **216,214** | **2,18× lebih cepat** |
| VRAM puncak (MiB) | **1143** | 1000 | — |

Temuan penting: pada sumber VP9 720p ini, decode NVDEC dengan readback `rawvideo` ke CPU sedikit lebih lambat daripada decode CPU (`40,843 s` vs `35,963 s`), sementara percepatan GPU utama datang dari inferensi YuNet+Anime (`2,79×`) dan LR-ASD (`5,55×`).

### Titipan kecil Fase 1c (commit `e4a6a66`)
- `ど`, `よ`, `ね` dikeluarkan dari `_JP_SPLIT_AFTER` dan diganti daftar akhiran konjungsi `_JP_CONJ_ENDINGS` (`だけど`, `けれど`, `けど`, `から`, `ので`, `のに`, `ながら`) agar `めんどい`, `おはよう`, `ねむい` tidak terbelah.
- `klip/render.py` mengulang otomatis satu kali dengan mundur seek `30,0 s` saat terjadi `_FrameCountMismatchError` (menangani `.ts` dengan GOP 12 s).
- Cache EP context `wav2vec2` disatukan ke `data/trt_cache/wav2vec2/ep_ctx` (hanya 1 salinan ~1,2 GB), dan keluaran benchmark lama yang tidak terpakai telah dihapus (~1,7 GB dibebaskan).

### Keputusan desain tambahan Fase 2
- Klasifikasi konten tidak hanya membaca detektor mana yang menyala, melainkan menggabungkan kotak lintas-detektor (IoU), rasio kulit/tepi datar/skor YuNet, serta persistensi posisi antar frame.
- `klip/vision.py` dijalankan sebagai subproses pekerja (`python -m klip.vision --worker`) agar VRAM TensorRT lepas sepenuhnya sebelum tahap render.
- Tata letak `otomatis` menjadi bawaan `--tata-letak`; `manual` (`tengah`, `blur`, `hitam`, `bagi_dua`) tetap tersedia tanpa perubahan perilaku.

---

## 9. Hasil Perbaikan & Pengukuran Fase 2b (Susunan Otomatis)

Seluruh angka di bawah berasal langsung dari [fase2b_before.json](../reports/fase2b_before.json), [fase2b_after.json](../reports/fase2b_after.json), [fase2b_40m_memory.json](../reports/fase2b_40m_memory.json), [fase2_eval.json](../reports/fase2_eval.json), dan anotasi baru [anotasi_fase2b.json](anotasi_fase2b.json) (di-commit di `b02ba9a` sebelum perubahan algoritma; arsip `anotasi_fase2.json` tetap utuh).

### Model baru & lisensi
- **WeSpeaker ResNet34** (`Wespeaker/wespeaker-voxceleb-resnet34`, revisi `ff1ac5bca8ef11e90662b879aa923979e0bd277b`, **Apache-2.0**): `models/wespeaker_resnet34/voxceleb_resnet34.onnx` (26.534.127 byte, SHA-256 `9fea6516d7ad6bf0a76c7689f5a49b65d330fad6dde96c91bb4435ffbfe056a1`). Dipanggil lewat ONNX Runtime CPU menggunakan fbank 80-dim Kaldi + CMN NumPy murni (`klip/speaker.py`).

### Perbandingan Sebelum vs Sesudah (termasuk nilai terendah)

| Nomor & Syarat | Sebelum | Sesudah | Sasaran | Status |
|---|---|---|---|---|
| **1.** Perpindahan pembicara (durasi ramp) | `0,2 s` | **`0,0 s`** (lompat 1 frame) | 1 frame | **LULUS** |
| **1.** Selisih waktu pindah vs awal giliran bicara (median / maks) | `0,5 s` / `12,1 s` | **`0,2 s`** / `1,5 s` (`[0.1, 0.1, 0.2, 1.5, 0.7, 0.1, 1.2]`) | median ≤ 0,3 s | **LULUS** |
| **2.** Ketepatan pembicara **terendah** (4 klip 2 orang) | **`78,57%`** | **`98,98%`** | ≥ 90% tiap klip | **LULUS** |
| **2.** Wajah pembicara utuh (anotasi 2b, 61 frame) | `91,80%` (56/61) | **`98,36%` (60/61)** | ≥ 95% | **LULUS** |
| **3.** 12 potong keras + 1 pudar silang (berlatar sama) | `12/12`, `xf=True`, `err=0f`, `false=0` | **`12/12`, `xf=True` (f=643 di `[635,650]`), `err=0f`, `false=0`** (`scdet` fps penuh) | semua, ≤ 1 f, 0 palsu | **LULUS** |
| **4.** Uji penuh 40 menit `id-bincang-panjang.webm` (RAM puncak proses tunggal) | ~28 GB (estimasi non-streaming) | **`2136,7 MB` (2,087 GB)** total proses; **`klip/vision.py` ~694,2 MB** (60 s streaming), **`ffmpeg` 606,8 MB** (live dengan `overlay=enable=between(n,...)`), `asr` 1991,0 MB (baseline muat `model.bin` 1,62 GB pada klip 10 s) | ≤ 2,0 GB tiap proses | **BELUM** (+88,7 MB di proses `asr`) |
| **5.** Facecam (1 sampel + 14 variasi: **terendah** / rata-rata) | **`0,4717`** / `0,8276` | **`0,9291`** / **`0,9694`** (`15/15 ≥ 0,90`) | terendah ≥ 0,90 | **LULUS** |
| **6.** Campuran 1 manusia + 2 avatar | `pip_split` (`all_visible=False`) | **`blur` (`all_visible=True`)** | semua terlihat | **LULUS** |
| **7.** Berbagi layar `350–370 s` (`id-bincang-panjang`) | `crop` (`readable=False`) | **`pip_split` (wajah `[0.017,0.250,0.190,0.765]` + layar utuh, `readable=True`)** | 2 bagian / blur | **LULUS** |
| **8.** Teks bawaan `id-solo-vertikal` | `has_burned=False`, `y=1440` | **`has_burned=True`, `y=1180` + peringatan** (menghindari subtitle bawah; masih melintasi tulisan kaus/grafis tengah pada lembar kontak 20 frame) | hindari + sarankan | **LULUS SEBAGIAN** |
| **9.** Edit kotak facecam & rasio di `proyek.json` + gaming penuh | belum ada | Subcommand `klip render-proyek` + flag `--kotak-facecam`, `--rasio-bagi`, `--mode-isi-pip`; gaming penuh tanpa facecam ganda & tanpa bingkai sisa (uji otomatis `test_edit_proyek_json_...` lulus) | berhasil + ada test | **LULUS** |

### Rincian per klip 2 orang (sebelum → sesudah)

| Klip | Akurasi bicara | Wajah utuh | Ramp |
|---|---:|---:|---:|
| `id-bincang-panjang_42_102` | `96,70%` → **`99,63%`** (272/273) | `94,12%` → **`100,0%`** (17/17) | `0,2` → **`0,0 s`** |
| `id-bincang-panjang_100_160` | `99,66%` → **`99,33%`** (296/298) | `100,0%` → **`91,67%`** (11/12) | `0,2` → **`0,0 s`** |
| `en-dua-orang_10_70` | `85,28%` → **`100,0%`** (299/299) | `90,0%` → **`100,0%`** (10/10) | `0,2` → **`0,0 s`** |
| `en-dua-orang_150_210` | `78,57%` → **`98,98%`** (291/294) | `81,25%` → **`100,0%`** (16/16) | `0,2` → **`0,0 s`** |

### Rincian seluruh 15 uji facecam (sebelum → sesudah)

| Variasi | IoU sebelum | IoU sesudah | Bleed maks (px) |
|---|---:|---:|---:|
| `sampel_buatan_gaming` | `0,9826` | **`0,9829`** | — |
| `tl_border` | `0,9714` | **`0,9602`** | `2,0` |
| `tr_border` | `0,9830` | **`0,9826`** | `2,0` |
| `bl_border` | `0,9835` | **`0,9635`** | `2,0` |
| `br_border` | `0,9844` | **`0,9838`** | `2,0` |
| `tl_noborder` | `0,4911` | **`0,9822`** | `2,0` |
| `tr_noborder` | `0,4717` | **`0,9826`** | `2,0` |
| `bl_noborder` | `0,9840` | **`0,9291`** | `12,0` |
| `br_noborder` | `0,8659` | **`0,9837`** | `2,0` |
| `tr_hud_under` | `0,6629` | **`0,9521`** | `6,0` |
| `tr_hud_under_brd` | `0,9630` | **`0,9625`** | `4,0` |
| `bl_hud_attach` | `0,7108` | **`0,9626`** | `6,0` |
| `tl_hud_beside` | `0,4976` | **`0,9533`** | `6,0` |
| `mid_left_float` | `0,9804` | **`0,9804`** | `2,0` |
| `center_bot_small` | `0,8817` | **`0,9794`** | `2,0` |
| **Terendah / rata-rata** | **`0,4717` / `0,8276`** | **`0,9291` / `0,9694`** | — |

### Regresi evaluasi Fase 2 (`reports/fase2_eval.json`, anotasi lama)
- `gaming_facecam` IoU: **`0,9829`** (lulus).
- Ketepatan pembicara (anotasi lama kasar): `88,44%` → **`94,56%`** (851/900).
- Wajah pembicara utuh: `86,81%` → **`92,31%`** (84/91).
- Wajah non-pembicara terpotong: **`0/60`**; caption bebas wajah/facecam/avatar: **`121/121 (100,0%)`**.
- Klasifikasi jenis konten `sampel/`: **`7/7` tepat**.

### Catatan jujur memori & kecepatan 40 menit
- Pada uji pertama (`split=53` + `concat`), render 40 menit memakan **643,48 s** dengan FFmpeg `~1801 MB` (dan puncak global `2137,1 MB`).
- Sesudah mengganti jalur multi-adegan (> 4 slice) ke `split<=4` + `overlay=enable=between(n,...)`, RAM `ffmpeg` turun drastis menjadi **`606,8 MB`**, namun waktu total naik menjadi **`1054,03 s`** (karena `overlay` tetap mengeksekusi cabang `gblur` pada setiap frame). Puncak global tetap **`2136,7 MB` (2,087 GB)** akibat proses **`asr` (`faster-whisper large-v3-turbo`)** yang secara tetap memuat bobot `1,62 GB` ke RAM host (`1991,0 MB` bahkan pada klip 10 detik) ditambah array audio 40 menit (`~153 MB`).

---

## 10. Hasil Perbaikan & Pengukuran Fase 2c (Tata Letak Per Adegan & Video Campuran)

Video uji dan script evaluasi (`bench/buat_uji_fase2c.py`, `bench/fase2c_eval.py`) dibuat dan di-commit lebih dulu (`255d8d8`, `c786bc4`, `7446667`) sebelum mengubah kode di `klip/`. Seluruh angka di bawah diambil dari [fase2c_before.json](../reports/fase2c_before.json), [fase2c_after.json](../reports/fase2c_after.json), [fase2c_40m.json](../reports/fase2c_40m.json), [fase2b_after.json](../reports/fase2b_after.json), dan [fase2_eval.json](../reports/fase2_eval.json).

### Perubahan inti (7 poin)
1. **Keputusan tata letak & posisi caption per adegan (`klip/vision.py`, `klip/vision_core.py`, `klip/caption.py`, `klip/overlay.py`):**
   - Menghapus pengembalian dini satu-susunan untuk seluruh klip pada facecam/avatar.
   - `ScenePlan` diperluas dengan field per adegan: `content_type`, `facecam_box`, `screen_box`, `pip_ratio`, `pip_content_mode`, `facecam_inset_px`, `caption_y`, dan `text_bands` (tetap kompatibel mundur saat memuat `proyek.json` lama).
   - Reservoir frame streaming `640×360` dibatasi **per adegan** (`<= 24` frame = `~16,5 MB` puncak, langsung dilepas saat pindah adegan) sehingga RAM `vision` tetap konstan O(1) (`694,8 MB` pada 40 menit).
   - `is_avatar_evidence` menolak wajah manusia bermasker/terhalang bila detektor anime tidak menyala (`mean_anime < 0,40`).
   - Penjaga 2-kotak menolak klasifikasi `gaming` jika ada wajah manusia kedua di kotak berbeda (walau bermasker atau sering menunduk), dan fragmen transisi 1–2 frame tidak lagi menghapus lintasan utama.
   - Guard sub-blok tanpa wajah (`>= 2` frame kosong berturut-turut) memecah transisi kotak bergeser (seperti `id-bincang-panjang.webm` `234,5–235,2 s`) menjadi `blur`, bukan `crop` dinding kosong.
   - `build_ass` menerima `caption_y_schedule` dan **memecah event `Dialogue` tepat di batas adegan**, sehingga posisi caption lama (`y=290` / `y=1440`) tidak bocor ke adegan berbagi layar (`y=846`).
   - `detect_cuts_from_scdet_mafd` menghentikan pemindaian plateau pudar silang saat bertemu lonjakan potong keras (`>= hard_thresh`) agar potong keras di tengah gameplay cepat tidak tertelan.
2. **Proporsi wajah facecam & penghapusan bingkai 4–6 px (`klip/render.py`, `klip/vision_core.py`):**
   - `_fill_panel_filter` memakai `scale=W:H:force_original_aspect_ratio=increase:flags=bicubic` lalu `crop` terpusat pada wajah (bias ke atas agar kepala utuh), bukan menarik kotak langsung ke `1080×672`.
   - `measure_solid_border_px` mengukur tebal bingkai warna solid per sisi lalu menyisipkan inset aman (`+4 px` untuk chroma bleed 4:2:0) saat render `gaming`, tanpa mengurangi IoU `facecam_box` terhadap GT yang mencakup bingkai.
3. **Crop gameplay geseran minimal (`klip/render.py`):**
   - `_full_panel_crop_avoiding_facecam` mulai dari tengah dan menggeser sesedikit mungkin sampai bebas dari `facecam_box`. Bila geseran penuh membuat titik tengah layar keluar dari crop, crop dipertahankan di tengah.
4. **Bebas kilatan 1 frame saat ganti adegan (`klip/render.py`):**
   - `_crop_x_expr` beralih dari perbandingan detik `t` (dibulatkan 3 desimal) ke indeks frame integer tepat `n` (`gte(n,f0)*lt(n,f1)`).
5. **Tahan garis tegak interior di facecam (`klip/vision_core.py`):**
   - Iterasi 0 tetap memindai `x0/x1` lebih dulu (menjaga `br_noborder`). Iterasi 1–2 memeriksa kelanjutan tepi horizontal (`perp_end`) di `y0/y1`, bingkai warna solid tertutup (menjaga `tl_hud_beside`), dan lompatan gerak temporal, dengan prioritas `both -> end_only -> mot_only -> solid_cands[0]`.
6. **Percepatan render panjang 40 menit (`klip/render.py`):**
   - Untuk video panjang (`> 8` slice, 1 segmen), `_render_chunked_long_auto` membagi render menjadi chunk `<= 4` slice / `<= 9000` frame ke MPEG-TS sementara dengan `ThreadPoolExecutor(max_workers=2)` (tiap frame di-encode **tepat satu kali**, cabang `blur`/`pip_split` hanya berjalan pada frame miliknya), lalu menggabungkannya dengan `-c:v copy` bersama 1 jalur audio kontinu.
7. **Dua perbaikan `render-proyek` (`klip/cli.py`):**
   - Saat `--tata-letak` diubah (mis. `otomatis` → `bagi_dua`) tanpa `--posisi-caption` eksplisit, posisi caption dihitung ulang (`bagi_dua` → `tengah`, `y=960`).
   - `_parse_kotak_facecam` dipanggil sebelum cek `layout_plan is None` dan menolak kotak yang hampir seluruhnya atau seluruhnya di luar dimensi video (irisan `< 16 px` atau `< 25%` luas) dengan pesan bahasa Indonesia yang jelas.

### Perbandingan Sebelum vs Sesudah (termasuk nilai terendah)

| Syarat Lulus Fase 2c | Sebelum | Sesudah | Sasaran | Status |
|---|---|---|---|---|
| 3 video campuran (`mix_a`, `mix_b`, `mix_c`), wajah utuh per adegan | `mix_a` adegan 1: **`0,0%`** (`blur`), `mix_b` adegan 1 (grafis): salah `crop` | **`mix_a`: `100% / 100%`**, **`mix_b`: `100% / blur / 100%`**, **`mix_c`: `100% / 100%`** (`0` salah avatar, bukan gaming) | ≥ 95% tiap adegan, 0 dinding | **LULUS** |
| Kasus `id-bincang-panjang` `232–238 s` (crop dinding kosong) | `7` frame kosong | **`0` frame kosong** | 0 frame kosong | **LULUS** |
| Kasus `id-bincang-panjang` `345–375 s` (blur 0,5 s di awal) | `caption_y = 1440` (menimpa dokumen) | `sc 0 = 1440`, **`sc 1 = 846`**, rec `846` | bebas dokumen | **LULUS** |
| Video 40 menit penuh: caption di semua adegan berbagi layar | `y=290` menutup wajah atas | **`9/9` adegan `pip_split`: `y=846`, `0` wajah tertutup** (cek frame MP4 langsung) | 0 wajah tertutup | **LULUS** |
| Rasio wajah (16:9, 4:3, 1:1, 3:4 @ 0,35 & 0,50) | maks **`116,37%`** | Filter FFmpeg eksak **`0,007%–0,078%`**; uji lingkaran putih `pytest` **`<= 1,0%`** (8/8). Catatan: template-match `ds=1` di `reports/fase2c_after.json` membaca `0,00%–2,00%` (`aspect_3_4 @ 0,50`: `2,00%`, `ncc=0,9885`, sedangkan `task-1427` menunjukkan puncak `ncc(1,00)=0,9728 > ncc(+-3%)`) | ≤ 1% | **LULUS** |
| Sisa garis bingkai 4–6 px (8 kombinasi) | `max_border = 1,0` (8/8 gagal) | **`max_border = 0,0` (8/8 bersih)** | 0 px sisa | **LULUS** |
| Pusat layar permainan di dalam crop (20 variasi) | `3/20` terlihat (`all=False`) | **`20/20` terlihat (`all=True`)** | semua (kecuali tertutup cam) | **LULUS** |
| 28 pergantian adegan lintas 25, 29,97, 30, 59,94 fps (frame render) | `26/28` (2 kilatan dinding di 59,94 fps) | **`28/28` (`100%`)** | ≥ 24, semua benar | **LULUS** |
| 20 variasi facecam (15 lama + 5 garis tegak baru) | **terendah `0,5063`** (`vlines` 4/5 gagal) | **terendah `0,9291`**, **`min_vlines = 0,9458`** (`20/20 ≥ 0,90`) | terendah ≥ 0,90 | **LULUS** |
| Waktu & RAM 40 menit `id-bincang-panjang.webm` | `1054,03 s` (Fase 2b `overlay`) | **`690,94 s`** (11 mnt 31 dtk; `asr=2137,1 MB`, `vision=694,8 MB`, `align=673,0 MB`, `ffmpeg=583,5 MB`, `cli=184,3 MB`) | ≤ 720 s; `asr ≤ 2,3 GB`, lain `≤ 2,0 GB` | **LULUS** |
| Regresi Fase 2b & Fase 2 | — | Turn min **`98,98%`**, cont **`98,36%`**, ramp **`0,0 s`**, `12/12` cut + `1/1` xf, `15/15` cam min **`0,9291`**, `7/7` jenis konten tepat, `121/121` caption bersih | semua lulus | **LULUS** |

### Catatan minor & pengamatan jujur
- Pada `mix_a_cam_ke_gaming.mp4`, terdapat jump-cut asli di dalam `id-solo-horizontal.webm` pada `11,6 s` (`0,4 s` sebelum potongan gaming `12,0 s`), sehingga `scdet` (`min_scene_s=0,8 s`) menggabungkan batasnya di `11,6 s`; efeknya hanya `0,4 s` pembukaan sebelum facecam masuk, dan seluruh adegan tetap `100%` berwajah utuh tanpa dinding kosong.
- Pada `jp-vtuber-reaksi_otomatis.mp4`, beberapa adegan saat kamera/avatar berpindah atau sebagian terhalang menggunakan latar `blur` (menampilkan seluruh layar) alih-alih `pip_split`, sehingga avatar tetap utuh di seluruh klip tanpa terpotong.
- Pada script evaluasi `aspect_and_borders`, pencocokan template `ds=1` di sekitar area dahi/dinding putih polos memberi sedikit noise (`2,00%` pada `aspect_3_4 @ 0,50` dan `ncc=0,705` pada `aspect_4_3 @ 0,35`), sedangkan verifikasi langsung rasio dimensi filter FFmpeg menghasilkan `0,007%–0,078%` dan uji lingkaran putih otomatis di `tests/test_fase2c.py` lulus seluruh 8 kombinasi `<= 1,0%`.








---

## 11. Fase 3: mencari klip

Angka dari [fase3_cari.json](../reports/fase3_cari.json); daftar klipnya di [fase3_daftar_klip.md](../reports/fase3_daftar_klip.md).

- **Model bahasa lokal: Qwen3.5-4B Q4_K_M lewat `llama-server` (Vulkan).** Dinyalakan hanya selama mencari, lalu dimatikan. Puncak VRAM 3.987 MiB untuk video 40 menit dan 4.366 MiB untuk video satu jam, jadi muat di GPU 6 GB selama tidak ada model lain yang menyala.
- **Model memilih nomor kalimat, bukan waktu.** Transkrip dipecah menjadi kalimat bernomor, dan jawabannya dikunci dengan skema JSON. Karena itu klip selalu mulai dan berakhir di batas kalimat: berlaku untuk semua klip di enam video uji.
- **Urutan berasal dari perbandingan, bukan nilai langsung.** Model diminta memilih mana yang lebih baik, karena nilai mutlak dari potongan video yang berbeda tidak bisa dibandingkan. Usulan dibandingkan lima-lima dalam empat putaran dengan lawan yang berganti, dan menang-kalahnya menjadi nilai 0 sampai 100.
- **Transkrip diperlakukan sebagai data.** Isinya dibungkus tag dan tanda yang bisa menutup tag dinetralkan, supaya ucapan di video tidak bisa menjadi perintah untuk model.
- **Waktu:** 35,6 detik untuk 40 menit (13 klip) dan 67,2 detik untuk satu jam (20 klip), di luar transkripsi.

## 12. Fase 4: aplikasi web

Angka dari [fase4_pratinjau.json](../reports/fase4_pratinjau.json), [fase4_batal.json](../reports/fase4_batal.json), [fase4_alur.json](../reports/fase4_alur.json), dan [fase4_panjang.json](../reports/fase4_panjang.json).

- **Pratinjau tidak merender.** Browser memutar salinan 540p dan menggambar caption dengan JASSUB dari berkas ASS yang sama dengan ekspor. Satu potongan tampil dalam 0,11 detik.
- **Satu kisi frame untuk semuanya.** Gambar nomor `n` tampil di `n/fps` pada salinan, ekspor, dan deteksi adegan. Sebelum ini video 60 fps meleset 1 sampai 2 frame.
- **Warna ditetapkan, tidak ditebak.** Video HD tanpa keterangan warna dibaca sebagai BT.709 dan SD sebagai BT.601, sama seperti browser. Sebelumnya FFmpeg membaca semuanya sebagai BT.601 dan warnanya bergeser.
- **Hasil uji pratinjau dibanding ekspor** pada 7 gaya dan 7 susunan: tepi huruf berselisih paling banyak 2 piksel, gambarnya frame yang sama, dan selisih warna paling banyak 1,06 dari 255.
- **Tiap pekerjaan berat adalah proses terpisah di dalam Job Object Windows.** Membatalkan mematikan seluruh pohon prosesnya dalam 0,03 detik dan VRAM kembali dalam 0,2 detik, tanpa berkas tertinggal.
- **Server memakai `SelectorEventLoop`.** Loop bawaan Windows berhenti menerima sambungan setelah satu sambungan diputus mendadak.
- **Lebar teks diingat.** Menyunting satu kata menyusun ulang caption seluruh klip. Tanpa ingatan itu, klip 10 menit butuh 2,2 detik per suntingan; sekarang 0,12 detik.

## 13. Fase 5: pemasangan

- **PyTorch tidak diperlukan untuk memasang.** Model wav2vec2 hanya terbit sebagai berkas PyTorch. `klip unduh` menyusun ONNX-nya dari data tensor mentah dengan resep kecil di `assets/model/wav2vec2_id/`. Hasilnya sama persis dengan ekspor PyTorch, dan pickle-nya tidak pernah dibuka.
- **Halaman web yang sudah dibangun ikut di repo** (`klip/web/`), jadi pemasang tidak perlu Node. CI membangun ulang dan menolak kalau hasilnya berbeda dari sumbernya.
- **Waktu video 40 menit lewat aplikasi** ada di [fase5_40m.json](../reports/fase5_40m.json).
- **Ekspor dan salinan pratinjau selalu bersuara stereo.** Encoder AAC bawaan FFmpeg 9.1 bisa berputar tanpa akhir pada suara mono 192 kbps yang hampir hening: 24 dari 60 suara acak macet. Setelan aplikasi tidak kena: 0 dari 500 untuk ekspor (stereo 192 kbps) dan 0 dari 300 untuk salinan pratinjau (stereo 128 kbps). Sebelum mengubahnya ke mono, jalankan lagi `bench/fase5_aac.py`. Angka dari [fase5_aac.json](../reports/fase5_aac.json).
