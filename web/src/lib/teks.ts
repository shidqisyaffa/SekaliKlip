import JASSUB from 'jassub'
import wasmUrl from 'jassub/dist/wasm/jassub-worker.wasm?url'
import wasmModernUrl from 'jassub/dist/wasm/jassub-worker-modern.wasm?url'
import wasmWorkerUrl from 'jassub/dist/wasm/jassub-worker.js?url'
import wasmModernWorkerUrl from 'jassub/dist/wasm/jassub-worker-modern.js?url'
import workerUrl from 'jassub/dist/worker/worker.js?worker&url'
import { LEBAR, TINGGI } from './lukis'

const KOSONG = `[Script Info]
ScriptType: v4.00+
PlayResX: ${LEBAR}
PlayResY: ${TINGGI}

[V4+ Styles]
Format: Name, Fontname, Fontsize
Style: Default,Montserrat,40

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
`

interface Mesin {
  _resizeCanvas(a: number, b: number, c: number, d: number): Promise<void>
  _draw(t: number, ulang: boolean): Promise<void>
  _drawCapture(t: number): Promise<{ data: Uint8ClampedArray; width: number; height: number }>
  setTrack(isi: string): Promise<void>
}

/** Caption digambar libass yang sama dengan FFmpeg, di kanvas 1080x1920 miliknya sendiri. */
export class Teks {
  siap: Promise<void>
  #j: JASSUB
  #m!: Mesin
  #sibuk = false
  #minta: number | null = null
  #isi: string | null = null

  constructor(kanvas: HTMLCanvasElement, fon: string[]) {
    kanvas.width = LEBAR
    kanvas.height = TINGGI
    this.#j = new JASSUB({
      canvas: kanvas, subContent: KOSONG, fonts: fon, defaultFont: 'Montserrat', queryFonts: false,
      workerUrl, wasmUrl, modernWasmUrl: wasmModernUrl, wasmWorkerUrl,
      modernWasmWorkerUrl: wasmModernWorkerUrl,
      prescaleFactor: 1, prescaleHeightLimit: TINGGI, maxRenderHeight: TINGGI,
    } as ConstructorParameters<typeof JASSUB>[0])
    // JASSUB 2.5.41 tanpa video mengubah ukuran sendiri memakai penyimpanan 0x0 sehingga tidak ada
    // yang tergambar. Ukurannya kita kunci sendiri.
    const j = this.#j as unknown as {
      _removeListeners(): void; resize: () => Promise<void>; ready: Promise<void>; renderer: Mesin
    }
    j._removeListeners()
    j.resize = async () => {}
    this.siap = j.ready.then(async () => {
      this.#m = j.renderer
      await this.#m._resizeCanvas(LEBAR, TINGGI, LEBAR, TINGGI)
    })
  }

  async pasang(ass: string | null): Promise<void> {
    const isi = ass ?? KOSONG
    if (isi === this.#isi) return
    this.#isi = isi
    await this.siap
    await this.#m.setTrack(isi)
  }

  /** Gambar waktu terbaru saja; permintaan yang tertinggal dilewati. */
  async gambar(t: number): Promise<void> {
    this.#minta = t
    if (this.#sibuk) return
    this.#sibuk = true
    try {
      await this.siap
      while (this.#minta !== null) {
        const kini: number = this.#minta
        this.#minta = null
        await this.#m._draw(kini, true)
      }
    } finally {
      this.#sibuk = false
    }
  }

  async tangkap(t: number): Promise<ImageData> {
    await this.siap
    const c = await this.#m._drawCapture(t)
    return new ImageData(new Uint8ClampedArray(c.data), c.width, c.height)
  }

  tutup(): void { void this.#j.destroy() }
}
