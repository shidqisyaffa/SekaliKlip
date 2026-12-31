import { ambil, minta } from './api'
import { pesan } from './keadaan.svelte'
import { tandaiKata } from './kata'
import { Riwayat } from './riwayat'
import { SimpanOtomatis, type KeadaanSimpan } from './simpan'
import type { Dok, KlipSiap, Pratinjau } from './tipe'

/** Satu klip yang sedang disunting: dokumen, riwayat, dan simpanan otomatisnya. */
export class Sunting {
  klip = $state.raw<KlipSiap>(null!)
  dok = $state.raw<Dok>(null!)
  pratinjau = $state.raw<Pratinjau>(null!)
  keadaan = $state<KeadaanSimpan>('tersimpan')
  pesanSimpan = $state<string | null>(null)
  bisaUrung = $state(false)
  bisaUlang = $state(false)
  /** Kata terpilih `[jangkar, ujung]`. */
  pilihan = $state.raw<[number, number] | null>(null)

  #revisi = 0
  #riwayat: Riwayat<Dok>
  #simpan: SimpanOtomatis<Dok, { revisi: number; pratinjau: Pratinjau }>

  constructor(k: KlipSiap) {
    this.#pasang(k)
    this.#riwayat = new Riwayat(k.dok)
    this.#simpan = new SimpanOtomatis(
      async (dok) => {
        const r = await minta<{ revisi: number; pratinjau: Pratinjau }>(
          'PUT', `/klip/${this.klip.id}`, { revisi: this.#revisi, dok })
        this.#revisi = r.revisi
        return r
      },
      (h, terbaru) => { if (terbaru) this.pratinjau = h.pratinjau },
      (k2, galat, isi) => {
        this.keadaan = k2
        this.pesanSimpan = galat?.message ?? null
        // Isi yang tidak bisa dirender dikembalikan ke langkah sebelumnya.
        if (galat?.status === 422 && isi === this.dok && this.#riwayat.urung()) {
          pesan.tampil(galat.message, 'salah')
          this.#setelah()
        }
      },
    )
  }

  get revisi() { return this.#revisi }
  get batas(): [number, number] | null {
    return this.pilihan && [Math.min(...this.pilihan), Math.max(...this.pilihan)]
  }

  #pasang(k: KlipSiap) {
    this.klip = k
    this.dok = k.dok
    this.pratinjau = k.pratinjau
    this.#revisi = k.revisi
  }

  #setelah() {
    this.dok = this.#riwayat.kini
    this.bisaUrung = this.#riwayat.bisaUrung
    this.bisaUlang = this.#riwayat.bisaUlang
    this.#simpan.jadwalkan(this.dok)
  }

  ubah(baru: Dok, kunci: string | null = null) { this.#riwayat.ubah(baru, kunci); this.#setelah() }
  atur(bagian: Partial<Dok>, kunci: string | null = null) { this.ubah({ ...this.dok, ...bagian }, kunci) }
  putus() { this.#riwayat.putus() }
  urung() { if (this.#riwayat.urung()) this.#setelah() }
  ulang() { if (this.#riwayat.ulang()) this.#setelah() }

  aturAdegan(id: number, isi: { mode?: Dok['scenes'][string]['mode']; cx?: number } | null, kunci: string | null = null) {
    const scenes = { ...this.dok.scenes }
    if (isi) scenes[id] = { ...scenes[id], ...isi }
    else delete scenes[id]
    this.atur({ scenes }, kunci)
  }

  /** Potong kata terpilih, atau kembalikan bila semuanya sudah terpotong. */
  potongPilihan() {
    if (!this.batas) return
    const [a, b] = this.batas
    const semua = this.dok.words.slice(a, b + 1).every((w) => w.buang)
    this.ubah(tandaiKata(this.dok, a, b, !semua))
  }

  tuntas() { return this.#simpan.tuntas() }

  /** Muat ulang dari server, misalnya setelah rentangnya diperluas. */
  async segarkan() {
    const k = await ambil<KlipSiap>(`/klip/${this.klip.id}`)
    if (k.revisi === this.#revisi) { this.klip = { ...this.klip, ...k, dok: this.klip.dok, pratinjau: this.klip.pratinjau }; return }
    this.#pasang(k)
    this.#riwayat = new Riwayat(k.dok)
    this.bisaUrung = this.bisaUlang = false
    this.pilihan = null
  }
}
