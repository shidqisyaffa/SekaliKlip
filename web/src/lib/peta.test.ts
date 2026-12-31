import { describe, expect, it } from 'vitest'
import { frameDariSumber, kameraDiFrame, potonganDiFrame, sumberDariFrame } from './peta'
import type { Potongan, Pratinjau } from './tipe'

const p = {
  fps: [30000, 1001], frame: 90, segmen: [[10, 0, 30], [15, 30, 30], [20, 60, 30]],
  potongan: [{ f0: 0, f1: 40 }, { f0: 40, f1: 90 }],
} as unknown as Pratinjau

describe('pemetaan waktu', () => {
  it('bolak-balik di setiap frame', () => {
    for (let f = 0; f < p.frame; f++) expect(frameDariSumber(p, sumberDariFrame(p, f))).toBe(f)
  })
  it('waktu yang terpotong jatuh ke awal sambungan berikutnya', () => {
    expect(frameDariSumber(p, 12)).toBe(30)
    expect(frameDariSumber(p, 0)).toBe(0)
    expect(frameDariSumber(p, 99)).toBe(89)
  })
  it('potongan berganti tepat di framenya', () => {
    expect(potonganDiFrame(p, 39).f0).toBe(0)
    expect(potonganDiFrame(p, 40).f0).toBe(40)
  })
})

describe('kamera', () => {
  const ptg = { f0: 100, kamera: [[0, 10, false], [10, 30, false], [20, 200, true], [29, 200, false]] }
  const x = (f: number) => kameraDiFrame(ptg as unknown as Potongan, f)
  it('bergerak lurus, lalu melompat tepat di framenya', () => {
    expect(x(100)).toBe(10)
    expect(x(105)).toBe(20)
    expect(x(119)).toBe(30)
    expect(x(120)).toBe(200)
    expect(x(500)).toBe(200)
  })
})
