import { describe, expect, it } from 'vitest'
import { Riwayat } from './riwayat'

describe('riwayat', () => {
  it('urung dan ulang kembali ke isi yang sama', () => {
    const r = new Riwayat(0)
    r.ubah(1); r.ubah(2)
    expect(r.urung() && r.kini).toBe(1)
    expect(r.urung() && r.kini).toBe(0)
    expect(r.urung()).toBe(false)
    expect(r.ulang() && r.kini).toBe(1)
    r.ubah(9)
    expect(r.bisaUlang).toBe(false)
    expect(r.urung() && r.kini).toBe(1)
  })
  it('gerakan geser menjadi satu langkah', () => {
    const r = new Riwayat(0)
    r.ubah(1, 'geser'); r.ubah(2, 'geser'); r.ubah(3, 'geser')
    r.putus()
    r.ubah(4, 'geser')
    expect(r.urung() && r.kini).toBe(3)
    expect(r.urung() && r.kini).toBe(0)
  })
})
