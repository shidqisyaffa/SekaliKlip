import { LEBAR, lukis, TINGGI } from './lukis'
import { awalSegmen, fpsDari, potonganDiFrame, segmenDiFrame, sumberDariFrame } from './peta'
import { Teks } from './teks'
import type { Pratinjau } from './tipe'

/**
 * Memutar hasil suntingan langsung dari salinan 540p tanpa merender.
 *
 * Dua elemen video bergantian: saat satu memutar segmen, yang lain sudah menunggu di awal segmen
 * berikutnya, sehingga potongan tidak terasa tersendat.
 */
export class Pemutar {
  frame = $state(0)
  main = $state(false)
  siap = $state(false)
  salah = $state<string | null>(null)
  p = $state.raw<Pratinjau | null>(null)

  #ctx: CanvasRenderingContext2D
  #teks: Teks
  #v: HTMLVideoElement[] = []
  #aktif = 0
  #segmen = 0
  #siapDi: number[] = [-1, -1] // segmen yang sudah disiapkan tiap video
  #urutan = 0
  #hidup = true
  #tujuan: number | null = null
  #mencari = false

  constructor(private kanvas: HTMLCanvasElement, teks: HTMLCanvasElement, wadah: HTMLElement,
    urlVideo: string, fon: string[]) {
    kanvas.width = LEBAR
    kanvas.height = TINGGI
    this.#ctx = kanvas.getContext('2d', { alpha: false })!
    this.#teks = new Teks(teks, fon)
    for (let i = 0; i < 2; i++) {
      const v = document.createElement('video')
      v.src = urlVideo
      v.preload = 'auto'
      v.playsInline = true
      v.className = 'sumber-tersembunyi'
      v.tabIndex = -1
      v.setAttribute('aria-hidden', 'true')
      v.onerror = () => { this.salah = 'Salinan pratinjau tidak bisa dibuka.' }
      wadah.append(v)
      this.#v.push(v)
    }
  }

  get durasi() { return this.p ? this.p.frame / fpsDari(this.p) : 0 }
  get waktu() { return this.p ? this.frame / fpsDari(this.p) : 0 }
  get waktuSumber() { return this.p ? sumberDariFrame(this.p, this.frame) : 0 }

  /** Ganti rencana. Titik putar bertahan di gambar yang sama bila masih ada. */
  async pasang(p: Pratinjau, frame: number | null = null): Promise<void> {
    const main = this.main
    if (main) this.jeda()
    this.p = p
    this.#siapDi = [-1, -1]
    try {
      await this.#teks.pasang(p.ass)
    } catch (e) {
      this.salah = `Caption tidak bisa ditampilkan: ${e instanceof Error ? e.message : e}`
    }
    await this.ke(Math.min(frame ?? this.frame, p.frame - 1))
    this.siap = true
    if (main) void this.putar()
  }

  #waktuVideo(segmen: number, k = 0) {
    return (awalSegmen(this.p!, segmen) + k + 0.5) / fpsDari(this.p!)
  }

  async #lompat(v: HTMLVideoElement, t: number): Promise<void> {
    if (v.readyState < 1) await new Promise((r) => v.addEventListener('loadedmetadata', r, { once: true }))
    if (Math.abs(v.currentTime - t) < 1e-4 && v.readyState >= 2 && !v.seeking) return
    const beres = new Promise((r) => v.addEventListener('seeked', r, { once: true }))
    v.currentTime = Math.min(t, Math.max(0, v.duration - 1e-3))
    await beres
  }

  /** Tampilkan satu frame hasil. Permintaan beruntun (menggeser) selalu berakhir di yang terakhir. */
  async ke(f: number): Promise<void> {
    if (!this.p) return
    if (this.main) this.jeda()
    this.frame = Math.max(0, Math.min(this.p.frame - 1, Math.round(f)))
    this.#tujuan = this.frame
    if (this.#mencari) return
    this.#mencari = true
    try {
      while (this.#tujuan !== null && this.#hidup) {
        const kini: number = this.#tujuan
        this.#tujuan = null
        const i = segmenDiFrame(this.p, kini)
        this.#segmen = i
        this.#siapDi[this.#aktif] = i
        await this.#lompat(this.#v[this.#aktif], this.#waktuVideo(i, kini - this.p.segmen[i][1]))
        this.#gambar(kini)
        await this.#teks.gambar(this.#detik(kini))
      }
    } finally {
      this.#mencari = false
    }
  }

  #detik(f: number) { return f / fpsDari(this.p!) + 1e-6 }

  #gambar(f: number) {
    const v = this.#v[this.#aktif]
    if (!this.p || !v.videoWidth) return
    lukis(this.#ctx, v, [v.videoWidth / this.p.lebar, v.videoHeight / this.p.tinggi],
      potonganDiFrame(this.p, f), f)
  }

  #siapkanBerikut() {
    const n = this.#segmen + 1
    const lain = 1 - this.#aktif
    if (!this.p || n >= this.p.segmen.length || this.#siapDi[lain] === n) return
    this.#siapDi[lain] = n
    this.#v[lain].pause()
    void this.#lompat(this.#v[lain], this.#waktuVideo(n))
  }

  async putar(): Promise<void> {
    if (!this.p || this.main) return
    if (this.frame >= this.p.frame - 1) await this.ke(0)
    while (this.#mencari) await new Promise((r) => setTimeout(r, 5))
    this.main = true
    this.#siapkanBerikut()
    const giliran = ++this.#urutan
    try {
      await this.#v[this.#aktif].play()
    } catch {
      if (giliran === this.#urutan) this.main = false
      return
    }
    this.#ikuti(giliran)
  }

  #ikuti(giliran: number) {
    const v = this.#v[this.#aktif]
    const langkah = (_: number, m: { mediaTime: number }) => {
      if (giliran !== this.#urutan || !this.main || !this.p) return
      const [, f0, n] = this.p.segmen[this.#segmen]
      const k = Math.round(m.mediaTime * fpsDari(this.p)) - awalSegmen(this.p, this.#segmen)
      if (k >= n - 1) {
        this.#tampil(f0 + n - 1)
        this.#pindah(giliran)
        return
      }
      this.#tampil(f0 + Math.max(0, k))
      v.requestVideoFrameCallback(langkah)
    }
    v.requestVideoFrameCallback(langkah)
    v.onended = () => { if (giliran === this.#urutan && this.main) this.#pindah(giliran) }
  }

  #tampil(f: number) {
    this.frame = f
    this.#gambar(f)
    void this.#teks.gambar(this.#detik(f))
  }

  /** Lanjut ke segmen berikutnya memakai video yang sudah menunggu. */
  #pindah(giliran: number) {
    if (!this.p) return
    if (this.#segmen + 1 >= this.p.segmen.length) { this.jeda(); return }
    const lama = this.#v[this.#aktif]
    setTimeout(() => {
      if (giliran !== this.#urutan || !this.main) return
      lama.pause()
      this.#aktif = 1 - this.#aktif
      this.#segmen++
      const v = this.#v[this.#aktif]
      const mulai = () => {
        if (giliran !== this.#urutan || !this.main) return
        this.#ikuti(giliran)
        void v.play().catch(() => this.jeda())
        this.#siapkanBerikut()
      }
      if (v.seeking) v.addEventListener('seeked', mulai, { once: true })
      else mulai()
    }, 1000 / fpsDari(this.p) / 2)
  }

  jeda(): void {
    this.#urutan++
    this.main = false
    for (const v of this.#v) v.pause()
  }

  ganti(): void { if (this.main) this.jeda(); else void this.putar() }

  /** Gabungan gambar dan caption satu frame, untuk dibandingkan dengan hasil ekspor. */
  async tangkap(f: number): Promise<HTMLCanvasElement> {
    await this.ke(f)
    while (this.#mencari) await new Promise((r) => setTimeout(r, 5))
    const k = document.createElement('canvas')
    k.width = LEBAR
    k.height = TINGGI
    const c = k.getContext('2d')!
    c.drawImage(this.kanvas, 0, 0)
    const t = document.createElement('canvas')
    t.width = LEBAR
    t.height = TINGGI
    t.getContext('2d')!.putImageData(await this.#teks.tangkap(this.#detik(f)), 0, 0)
    c.drawImage(t, 0, 0)
    return k
  }

  tutup(): void {
    this.#hidup = false
    this.jeda()
    this.#teks.tutup()
    for (const v of this.#v) { v.removeAttribute('src'); v.load(); v.remove() }
  }
}
