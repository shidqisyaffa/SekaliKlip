import { kameraDiFrame } from './peta'
import type { Kotak, Lapisan, Potongan } from './tipe'

export const LEBAR = 1080
export const TINGGI = 1920

let kecil: HTMLCanvasElement | null = null
let buram: HTMLCanvasElement | null = null

function kanvas(c: HTMLCanvasElement | null, w: number, h: number): HTMLCanvasElement {
  const k = c ?? document.createElement('canvas')
  if (k.width !== w || k.height !== h) { k.width = w; k.height = h }
  return k
}

/** Latar buram: diperkecil, tepinya diulang ke luar (seperti gblur FFmpeg), lalu dibesarkan. */
function latar(
  ctx: CanvasRenderingContext2D, gambar: CanvasImageSource, s: Kotak, t: Kotak, l: Lapisan,
) {
  const [w, h] = l.kecil!
  const tepi = Math.ceil(l.blur! * 3)
  const [W, H] = [w + tepi * 2, h + tepi * 2]
  kecil = kanvas(kecil, W, H)
  buram = kanvas(buram, W, H)
  const a = kecil.getContext('2d')!
  a.imageSmoothingQuality = 'high'
  a.drawImage(gambar, ...s, tepi, tepi, w, h)
  a.drawImage(kecil, tepi, tepi, 1, h, 0, tepi, tepi, h)
  a.drawImage(kecil, tepi + w - 1, tepi, 1, h, tepi + w, tepi, tepi, h)
  a.drawImage(kecil, 0, tepi, W, 1, 0, 0, W, tepi)
  a.drawImage(kecil, 0, tepi + h - 1, W, 1, 0, tepi + h, W, tepi)
  const b = buram.getContext('2d')!
  b.filter = `blur(${l.blur}px)`
  b.drawImage(kecil, 0, 0)
  b.filter = 'none'
  ctx.drawImage(buram, tepi, tepi, w, h, ...t)
}

/** Lukis satu frame hasil. `skala` mengubah piksel video asli menjadi piksel `gambar`. */
export function lukis(
  ctx: CanvasRenderingContext2D, gambar: CanvasImageSource, skala: [number, number],
  ptg: Potongan, frame: number,
): void {
  ctx.fillStyle = '#000'
  ctx.fillRect(0, 0, LEBAR, TINGGI)
  ctx.imageSmoothingQuality = 'high'
  for (const l of ptg.lapisan) {
    const x = l.kamera ? kameraDiFrame(ptg, frame) : l.sumber[0]
    const s: Kotak = [x * skala[0], l.sumber[1] * skala[1], l.sumber[2] * skala[0],
      l.sumber[3] * skala[1]]
    const t = l.tujuan.map(Math.round) as Kotak
    if (l.jenis === 'latar') latar(ctx, gambar, s, t, l)
    else ctx.drawImage(gambar, ...s, ...t)
  }
}
