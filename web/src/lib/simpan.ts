import { GagalError } from './api'

export type KeadaanSimpan = 'tersimpan' | 'menyimpan' | 'gagal' | 'bentrok'

/** Simpan otomatis: satu permintaan pada satu waktu, selalu berakhir dengan isi terbaru. */
export class SimpanOtomatis<T, H> {
  #antre: { isi: T } | null = null
  #jalan: Promise<void> | null = null
  #timer: ReturnType<typeof setTimeout> | null = null
  keadaan: KeadaanSimpan = 'tersimpan'

  constructor(
    private kirim: (isi: T) => Promise<H>,
    private saatHasil: (hasil: H, terbaru: boolean) => void,
    private saatKeadaan: (k: KeadaanSimpan, galat: GagalError | null, isi: T | null) => void,
    private jeda = 60,
  ) {}

  #ganti(k: KeadaanSimpan, galat: GagalError | null = null, isi: T | null = null) {
    this.keadaan = k
    this.saatKeadaan(k, galat, isi)
  }

  jadwalkan(isi: T): void {
    if (this.keadaan === 'bentrok') return
    this.#antre = { isi }
    this.#ganti('menyimpan')
    if (this.#timer) clearTimeout(this.#timer)
    this.#timer = setTimeout(() => { void this.#putar() }, this.jeda)
  }

  /** Kirim sekarang juga dan tunggu sampai semuanya tersimpan. */
  async tuntas(): Promise<boolean> {
    if (this.#timer) clearTimeout(this.#timer)
    await this.#putar()
    return this.keadaan === 'tersimpan'
  }

  #putar(): Promise<void> {
    this.#jalan ??= this.#kerjakan().finally(() => { this.#jalan = null })
    return this.#jalan
  }

  async #kerjakan() {
    while (this.#antre) {
      const { isi } = this.#antre
      this.#antre = null
      try {
        const h = await this.kirim(isi)
        const terbaru = this.#antre === null
        this.saatHasil(h, terbaru)
        if (terbaru) this.#ganti('tersimpan')
      } catch (e) {
        const galat = e instanceof GagalError ? e : new GagalError(0, String(e))
        if (galat.status === 409) { this.#antre = null; this.#ganti('bentrok', galat, isi) }
        else if (!this.#antre) this.#ganti('gagal', galat, isi)
      }
    }
  }
}
