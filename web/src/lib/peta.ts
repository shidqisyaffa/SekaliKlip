import type { Potongan, Pratinjau } from './tipe'

/** Pemetaan antara frame hasil dan waktu video asli, dari angka yang juga dipakai render. */
export const fpsDari = (p: Pratinjau) => p.fps[0] / p.fps[1]

function cariTerakhir<T>(a: T[], ok: (v: T) => boolean): number {
  let lo = 0, hi = a.length
  while (lo < hi) {
    const m = (lo + hi) >> 1
    if (ok(a[m])) lo = m + 1
    else hi = m
  }
  return lo - 1
}

export const segmenDiFrame = (p: Pratinjau, f: number) =>
  Math.max(0, cariTerakhir(p.segmen, (s) => s[1] <= f))

/** Nomor frame video asli yang pertama dipakai satu segmen (`trim` FFmpeg: pts >= mulai). */
export const awalSegmen = (p: Pratinjau, i: number) =>
  Math.ceil(p.segmen[i][0] * fpsDari(p) - 1e-3)

export function sumberDariFrame(p: Pratinjau, f: number): number {
  const i = segmenDiFrame(p, f)
  return (awalSegmen(p, i) + f - p.segmen[i][1]) / fpsDari(p)
}

/** Frame hasil untuk waktu asli; waktu yang terpotong jatuh ke sambungan berikutnya. */
export function frameDariSumber(p: Pratinjau, t: number): number {
  const fps = fpsDari(p)
  for (const [mulai, f0, n] of p.segmen) {
    if (t < mulai) return f0
    const k = Math.max(0, Math.floor(t * fps + 1e-3) - Math.ceil(mulai * fps - 1e-3))
    if (k < n) return f0 + k
  }
  return p.frame - 1
}

export const potonganDiFrame = (p: Pratinjau, f: number): Potongan =>
  p.potongan[Math.max(0, cariTerakhir(p.potongan, (s) => s.f0 <= f))]

/** Posisi kiri kamera (piksel asli) di satu frame, sama dengan ekspresi `crop` FFmpeg. */
export function kameraDiFrame(ptg: Potongan, f: number): number {
  const titik = ptg.kamera
  if (!titik?.length) return 0
  const k = f - ptg.f0
  let x = titik[0][1]
  for (let i = 1; i < titik.length; i++) {
    const [f0, x0] = titik[i - 1]
    const [f1, x1, lompat] = titik[i]
    if (k >= f1) x = x1
    else {
      if (k >= f0) x = lompat || f1 <= f0 ? x0 : x0 + ((x1 - x0) * (k - f0)) / (f1 - f0)
      break
    }
  }
  return x
}
