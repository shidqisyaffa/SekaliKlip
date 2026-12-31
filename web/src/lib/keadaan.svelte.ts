import { ambil } from './api'
import type { Pekerjaan, Status } from './tipe'

type Kabar =
  | { jenis: 'pekerjaan'; pekerjaan: Pekerjaan }
  | { jenis: 'proyek' | 'klip'; id: string }

/** Keadaan bersama: pekerjaan yang berjalan dan kabar dari server. */
class Keadaan {
  status = $state.raw<Status | null>(null)
  pekerjaan = $state<Record<number, Pekerjaan>>({})
  putus = $state(false)
  #pendengar = new Set<(k: Kabar) => void>()
  #es: EventSource | null = null

  aktif = $derived(Object.values(this.pekerjaan)
    .filter((j) => j.status === 'jalan' || j.status === 'antre').sort((a, b) => a.id - b.id))

  async mulai(): Promise<void> {
    await this.muat()
    this.#es = new EventSource('/api/peristiwa')
    let pernahPutus = false
    this.#es.onopen = () => {
      this.putus = false
      if (pernahPutus) void this.muat().then(() => this.#umumkanUlang())
    }
    this.#es.onerror = () => { this.putus = true; pernahPutus = true }
    this.#es.onmessage = (e) => {
      const k = JSON.parse(e.data) as Kabar
      if (k.jenis === 'pekerjaan') this.pekerjaan[k.pekerjaan.id] = k.pekerjaan
      for (const f of this.#pendengar) f(k)
    }
  }

  async muat(): Promise<void> {
    const s = await ambil<Status>('/status')
    this.status = s
    this.pekerjaan = Object.fromEntries(s.pekerjaan.map((j) => [j.id, j]))
  }

  #umumkanUlang() {
    for (const f of this.#pendengar) f({ jenis: 'proyek', id: '*' })
  }

  dengar(f: (k: Kabar) => void): () => void {
    this.#pendengar.add(f)
    return () => this.#pendengar.delete(f)
  }

  /** Pekerjaan terbaru untuk satu proyek atau klip. */
  terbaru(jenis: Pekerjaan['jenis'], proyek: string, klip: string | null = null) {
    let t: Pekerjaan | undefined
    for (const j of Object.values(this.pekerjaan)) {
      if (j.jenis === jenis && j.proyek_id === proyek && j.klip_id === klip && (!t || j.id > t.id)) t = j
    }
    return t
  }
}

export const keadaan = new Keadaan()

/** Alamat halaman: `/`, `/proyek/<id>`, `/klip/<id>`. */
class Rute {
  jalur = $state(location.pathname)
  constructor() { addEventListener('popstate', () => { this.jalur = location.pathname }) }
  ke(jalur: string) {
    if (jalur !== location.pathname) history.pushState(null, '', jalur)
    this.jalur = jalur
    scrollTo(0, 0)
  }
}
export const rute = new Rute()

/** Pesan singkat di bawah layar. */
class Pesan {
  daftar = $state<{ id: number; teks: string; jenis: 'info' | 'salah' }[]>([])
  #n = 0
  tampil(teks: string, jenis: 'info' | 'salah' = 'info') {
    const id = ++this.#n
    this.daftar.push({ id, teks, jenis })
    setTimeout(() => { this.tutup(id) }, jenis === 'salah' ? 9000 : 4500)
  }
  tutup(id: number) { this.daftar = this.daftar.filter((p) => p.id !== id) }
  salah = (e: unknown) => { this.tampil(e instanceof Error ? e.message : String(e), 'salah') }
}
export const pesan = new Pesan()
