import type { Dok, Kata } from './tipe'

/** Indeks kata yang sedang atau terakhir diucapkan pada waktu asli `t`. */
export function kataDi(words: Kata[], t: number): number {
  let lo = 0, hi = words.length
  while (lo < hi) {
    const m = (lo + hi) >> 1
    if (words[m].s <= t) lo = m + 1
    else hi = m
  }
  return lo - 1
}

/** Pecah kata menjadi alinea di akhir kalimat atau hening panjang, supaya naskah enak dibaca. */
export function alinea(words: Kata[]): [number, number][] {
  const out: [number, number][] = []
  let a = 0
  for (let i = 0; i < words.length; i++) {
    const akhir = i === words.length - 1
    const hening = !akhir && words[i + 1].s - words[i].e > 1.2
    const titik = /[.!?。！？…]["')\]」』]*$/.test(words[i].teks)
    const n = i - a + 1
    if (akhir || (hening && n > 2) || (titik && n >= 12) || n >= 90) { out.push([a, i + 1]); a = i + 1 }
  }
  return out
}

export function tandaiKata(d: Dok, a: number, b: number, buang: boolean): Dok {
  return { ...d, words: d.words.map((w, i) => (i >= a && i <= b && w.buang !== buang ? { ...w, buang } : w)) }
}

/** Ganti tulisan tanpa mengubah waktunya. */
export function ralatKata(d: Dok, i: number, teks: string): Dok {
  const bersih = teks.replace(/\s+/g, ' ').trim().slice(0, 300)
  return { ...d, words: d.words.map((w, k) => (k === i ? { ...w, teks: bersih } : w)) }
}

/** Tambah rentang terpotong, digabung dengan yang bersinggungan. */
export function tambahPotong(cuts: [number, number][], a: number, b: number): [number, number][] {
  const semua = [...cuts, [a, b] as [number, number]].sort((x, y) => x[0] - y[0])
  const out: [number, number][] = []
  for (const [s, e] of semua) {
    const t = out.at(-1)
    if (t && s <= t[1] + 0.02) t[1] = Math.max(t[1], e)
    else out.push([s, e])
  }
  return out
}

/** Buka kembali bagian `a`-`b` dari daftar potongan. */
export function bukaPotong(cuts: [number, number][], a: number, b: number): [number, number][] {
  return cuts.flatMap(([s, e]): [number, number][] => {
    if (e <= a || s >= b) return [[s, e]]
    return ([[s, a], [b, e]] as [number, number][]).filter(([x, y]) => y - x > 0.02)
  })
}
