export interface Proyek {
  id: string; nama: string; sumber: string; dibuat: number; diubah: number; siap: boolean
  jumlah_klip: number | null; jumlah_hasil: number | null; peringatan: string[]
  kata?: number; bahasa?: string; durasi?: number; lebar?: number; tinggi?: number
  sumber_ada?: boolean
}
export interface Klip {
  id: string; proyek_id: string; judul: string; alasan: string; nilai: number | null
  mulai: number; selesai: number; revisi: number; hasil: string | null
  siap: boolean; hasil_terbaru: boolean
}
export interface Pekerjaan {
  id: number; jenis: 'impor' | 'cari' | 'analisis' | 'ekspor'
  proyek_id: string; klip_id: string | null
  status: 'antre' | 'jalan' | 'selesai' | 'gagal' | 'batal'
  tahap: string | null; bagian: number; pesan: string | null; dibuat: number
}
export interface Kata { teks: string; s: number; e: number; buang: boolean }
export type ModeAdegan = 'crop' | 'blur' | 'split_two' | 'pip_split'
export interface Dok {
  start_s: number; end_s: number; language: string; words: Kata[]; cuts: [number, number][]
  drop_silence: boolean; captions: boolean; style: string; position: string; layout: string
  facecam_box: [number, number, number, number] | null; pip_ratio: number | null
  pip_content_mode: 'penuh' | 'utuh' | null
  scenes: Record<string, { mode?: ModeAdegan; cx?: number }>; version: number
}
export type Kotak = [number, number, number, number]
export interface Lapisan {
  jenis: 'isi' | 'latar'; sumber: Kotak; tujuan: Kotak
  kecil?: [number, number]; blur?: number; kamera?: boolean
}
export interface Potongan {
  f0: number; f1: number; mode: string; adegan?: number
  lapisan: Lapisan[]; kamera?: [number, number, boolean][]
}
export interface Adegan {
  id: number; mulai: number; selesai: number; mode: ModeAdegan; jenis: string
  dua_panel: boolean; kotak: Kotak | null
}
export interface Pratinjau {
  fps: [number, number]; frame: number; durasi: number; lebar: number; tinggi: number
  segmen: [number, number, number][]; potongan: Potongan[]; adegan: Adegan[]; ass: string | null
}
export interface KlipSiap extends Klip {
  dok: Dok; jeda: [number, number][]; analisis: [number, number]; pratinjau: Pratinjau
  lembar: { berkas: string; jumlah: number; kolom: number; lebar: number; tinggi: number } | null
}
export interface Llm { jenis: 'lokal' | 'awan'; alamat: string; model: string; ada_kunci: boolean }
export interface Status {
  versi: string; pekerjaan: Pekerjaan[]; youtube: boolean; llm: Llm
  gaya: { nama: string; keterangan: string; fon: string; kapital: boolean
    warna: string; aktif: string; garis: string; kotak: boolean; per_kata: boolean }[]
  fon: string[]; posisi: string[]; tata_letak: string[]
}
