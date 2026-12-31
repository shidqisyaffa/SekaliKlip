# SekaliKlip

Ubah video panjang menjadi klip vertikal siap unggah, langsung di laptop sendiri. SekaliKlip mencari bagian yang menarik, membuang jeda, mengikuti orang yang bicara, dan menulis caption kata demi kata. Cocok untuk podcast, VTuber, dan gaming.

*Turn long videos into vertical clips with word-by-word captions, entirely on your own Windows laptop. The app and docs are in Indonesian; it transcribes Indonesian, English, and Japanese.*

![Empat klip hasil SekaliKlip: penjelasan satu orang, podcast dua orang, VTuber, dan gaming dengan facecam](docs/gambar/hasil.webp)

<sub>Klipnya dipilih dan disusun sendiri oleh aplikasi; yang ditentukan hanya gaya captionnya. Facecam di klip keempat ditempelkan ke rekaman permainan untuk pengujian. Video asal dari Wikimedia Commons, [pembuat dan lisensinya di sini](docs/sumber-video.md).</sub>

## Yang dikerjakan

- **Mencari klip.** Model bahasa membaca transkrip, memilih bagian yang utuh, lalu memberi judul dan alasannya. Kamu juga bisa menulis apa yang dicari, atau memblok sendiri kalimatnya.
- **Menyusun layar.** Kamera mengikuti pembicara atau menaruh dua orang di dua panel, facecam dipisahkan dari permainannya, dan layar presentasi ditampilkan utuh. Pilihannya ditentukan per adegan dan bisa kamu ganti.
- **Memotong lewat teks.** Hapus kata di naskah, videonya ikut terpotong. Jeda hening bisa dibuang sekali klik.
- **Menulis caption.** Tujuh gaya, termasuk satu untuk teks Jepang. Posisinya menghindari wajah.
- **Pratinjau sama dengan hasil.** Yang terlihat di editor sama dengan MP4-nya: posisi caption berselisih paling banyak 2 piksel dan gambarnya frame yang sama.

![Editor: naskah di kiri, pratinjau di tengah, gaya caption di kanan, pita film di bawah](docs/gambar/editor.webp)

![Halaman proyek: usulan klip dengan judul, alasan, dan letaknya di video](docs/gambar/proyek.webp)

## Pasang

Yang dibutuhkan:

- Windows 10 atau 11.
- GPU NVIDIA dengan VRAM 6 GB dan driver terbaru. Tanpa GPU semuanya tetap jalan di CPU, tetapi jauh lebih lambat.
- Ruang disk sekitar 10 GB: model 5,7 GB, pustaka Python 1,5 GB, dan sisanya untuk proyekmu.

Buka PowerShell, lalu pasang tiga alat ini. Lewati yang sudah ada.

```powershell
winget install --id Git.Git -e
winget install --id astral-sh.uv -e
winget install --id Gyan.FFmpeg -e
```

Tutup PowerShell, buka lagi, kemudian:

```powershell
git clone https://github.com/shidqisyaffa/SekaliKlip
cd SekaliKlip
uv sync
uv run klip unduh
uv run klip cek
```

`klip unduh` mengambil model, sekitar 12 menit dengan internet 9 MB per detik, dan bisa dilanjutkan kalau terputus. `klip cek` memeriksa FFmpeg, GPU, dan model, lalu memberi tahu cara memperbaiki yang kurang.

Untuk mengimpor dari alamat YouTube, jalankan juga `uv sync --extra youtube`. Pakai hanya untuk video yang memang boleh kamu olah.

## Pakai

```powershell
uv run klip buka
```

1. Di halaman yang terbuka, tekan **Pilih video** atau tempel lokasinya.
2. Tekan **Cari klip**, lalu **Sunting** pada usulan yang kamu suka.
3. Rapikan naskah, caption, dan susunan layarnya.
4. Tekan **Ekspor MP4**. Hasilnya 1080×1920.

Tanpa browser juga bisa:

```powershell
uv run klip cari video.mp4
uv run klip buat video.mp4 --mulai 60 --selesai 95 --gaya sorot --buang-jeda
```

## Kecepatan

Diukur di laptop RTX 3060 6 GB, Core i7-11800H, RAM 16 GB, Windows 11, FFmpeg 9.0.2. Seluruh tes juga lulus di FFmpeg 9.1.

| Pekerjaan | Video 100 detik | Video 40 menit |
|---|---:|---:|
| Impor: transkrip dan salinan pratinjau | 15,1 detik | 1 menit 38 detik |
| Mencari klip | 8,5 detik | 43,7 detik |
| Menyiapkan satu klip: wajah, pembicara, waktu kata | 17,8 detik | 12,0 detik |
| Ekspor satu klip | 5,9 detik | 7,4 detik |

Klip di kolom pertama panjangnya 25 detik, di kolom kedua 41,5 detik. Puncak VRAM 4.366 MiB, saat mencari klip di video satu jam.

Whisper large-v3-turbo salah menulis 6,7% kata pada 687 kalimat bahasa Indonesia dari FLEURS. Obrolan cepat dengan banyak istilah asing akan lebih banyak salahnya. Kata yang salah bisa diralat di editor, dan captionnya ikut berubah.

Semua angka di atas berasal dari skrip di [bench/](bench/), dan keluarannya disimpan di [reports/](reports/).

## Batasnya

- Baru diuji di Windows 11 dengan satu laptop. Linux dan macOS belum dicoba.
- Klip dipilih dari kata-katanya. Momen yang lucunya hanya terlihat di gambar tidak akan ditemukan.
- Urutan usulan adalah pendapat model bahasa kecil, bukan ramalan jumlah penonton.
- Waktu tiap kata paling tepat untuk bahasa Indonesia. Bahasa lain memakai waktu dari Whisper.
- Susunan otomatis dibuat untuk satu orang, dua orang, dan facecam. Untuk tampilan lain, kamu mungkin perlu memilih susunannya sendiri.
- Satu klip paling panjang 10 menit.

## Privasi

Video, transkrip, dan hasilnya tetap di komputermu. Server aplikasinya hanya bisa dibuka dari komputer itu sendiri dan menolak permintaan dari situs lain.

Kalau di Pengaturan kamu memilih layanan model bahasa lain, teks transkrip dikirim ke layanan itu. Kunci API-nya disimpan di folder `data/` tanpa enkripsi dan tidak pernah dikirim balik ke halaman.

SekaliKlip tidak membaca cookie browser.

## Cara kerjanya

```mermaid
flowchart LR
  A[Video] --> B[Whisper turbo<br>transkrip]
  B --> C[Qwen3.5-4B<br>memilih klip]
  C --> D[wav2vec2<br>waktu kata]
  D --> E[YuNet, LR-ASD, WeSpeaker<br>wajah dan pembicara]
  E --> F[Editor<br>Svelte + JASSUB]
  F --> G[FFmpeg + NVENC<br>MP4]
```

Setiap tahap berjalan di prosesnya sendiri dan melepas VRAM setelah selesai, jadi cukup dengan GPU 6 GB. Model wajah dan waktu kata dijalankan TensorRT lewat ONNX Runtime, dan pindah ke CPU kalau TensorRT tidak tersedia. PyTorch tidak dipakai. Pratinjau dan ekspor memakai berkas caption ASS dan mesin libass yang sama, itu sebabnya hasilnya cocok.

Alasan di balik tiap pilihan, lengkap dengan angkanya, ada di [docs/keputusan.md](docs/keputusan.md).

## Mengembangkan

```powershell
uv run pytest
uv run ruff check .
cd web
npm ci
npm test
npm run build
```

Halaman yang sudah dibangun ikut disimpan di `klip/web/`, jadi Node hanya diperlukan kalau kamu mengubah isi `web/`. Tes yang memerlukan model dilewati bila modelnya belum diunduh.

## Lisensi dan kredit

Kode SekaliKlip berlisensi [MIT](LICENSE). Komponen lain punya lisensinya sendiri:

- [JASSUB](https://github.com/ThaUnknown/jassub) (LGPL-2.1 atau lebih baru), Svelte (MIT), dan font Archivo (OFL) ikut di halaman web. Teks lengkapnya, termasuk untuk libass, FriBidi, FreeType, dan HarfBuzz di dalam JASSUB, ada di [klip/web/LISENSI.txt](klip/web/LISENSI.txt).
- Font caption Montserrat, Poppins, Anton, dan Noto Sans JP berlisensi OFL, ada di [assets/licenses/](assets/licenses/).
- Model diunduh terpisah dari sumber aslinya, berlisensi MIT atau Apache-2.0. Rinciannya di [models/README.md](models/README.md).
- FFmpeg dan yt-dlp dipasang terpisah dan tidak ikut di repo ini. Pustaka cuBLAS dari NVIDIA diunduh `uv` dengan lisensi NVIDIA.

Idenya berawal dari [Clip-Autosubs](https://github.com/rayinailham/Clip-Autosubs) karya rayinailham. SekaliKlip ditulis ulang dari nol dan tidak memakai kodenya.
