import { describe, expect, it } from 'vitest'
import { alinea, bukaPotong, kataDi, ralatKata, tambahPotong, tandaiKata } from './kata'
import type { Dok, Kata } from './tipe'

const kata = (n: number): Kata[] => Array.from({ length: n }, (_, i) => ({ teks: `k${i}`, s: i, e: i + 0.5, buang: false }))

describe('kata', () => {
  it('menemukan kata di waktu tertentu', () => {
    const w = kata(5)
    expect([-1, 0, 2.7, 99].map((t) => kataDi(w, t))).toEqual([-1, 0, 2, 4])
  })
  it('menandai dan meralat tanpa menyentuh waktu atau dokumen lama', () => {
    const d = { words: kata(4) } as Dok
    const b = ralatKata(tandaiKata(d, 1, 2, true), 3, '  dua   kata ')
    expect(b.words.map((w) => w.buang)).toEqual([false, true, true, false])
    expect(b.words[3]).toEqual({ teks: 'dua kata', s: 3, e: 3.5, buang: false })
    expect(d.words.every((w) => !w.buang)).toBe(true)
  })
  it('alinea menutup semua kata tepat satu kali', () => {
    const w = kata(200)
    w[20].teks = 'akhir.'
    w[50].e = 50.1; for (let i = 51; i < 200; i++) { w[i].s += 3; w[i].e += 3 }
    const a = alinea(w)
    expect(a[0]).toEqual([0, 21])
    expect(a.some(([, b]) => b === 51)).toBe(true)
    expect(a.flatMap(([x, y]) => Array.from({ length: y - x }, (_, i) => x + i))).toEqual(w.map((_, i) => i))
  })
  it('potongan bergabung dan bisa dibuka lagi', () => {
    let c = tambahPotong([], 2, 4)
    c = tambahPotong(c, 3.5, 6)
    c = tambahPotong(c, 9, 10)
    expect(c).toEqual([[2, 6], [9, 10]])
    expect(bukaPotong(c, 3, 5)).toEqual([[2, 3], [5, 6], [9, 10]])
    expect(bukaPotong(c, 0, 20)).toEqual([])
  })
})
