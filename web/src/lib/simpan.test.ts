import { describe, expect, it } from 'vitest'
import { GagalError } from './api'
import { SimpanOtomatis } from './simpan'

const tidur = (ms: number) => new Promise((r) => setTimeout(r, ms))

function buat(kirim: (n: number) => Promise<number>) {
  const hasil: [number, boolean][] = [], keadaan: string[] = []
  const s = new SimpanOtomatis<number, number>(
    kirim, (h, t) => hasil.push([h, t]), (k) => keadaan.push(k), 5)
  return { s, hasil, keadaan }
}

describe('simpan otomatis', () => {
  it('perubahan cepat digabung dan yang terakhir selalu terkirim', async () => {
    const terkirim: number[] = []
    let serentak = 0, puncak = 0
    const { s, hasil } = buat(async (n) => {
      puncak = Math.max(puncak, ++serentak)
      await tidur(20)
      serentak--
      terkirim.push(n)
      return n
    })
    s.jadwalkan(1); s.jadwalkan(2)
    await tidur(12)
    s.jadwalkan(3); s.jadwalkan(4)
    expect(await s.tuntas()).toBe(true)
    expect(terkirim).toEqual([2, 4])
    expect(puncak).toBe(1)
    expect(hasil.at(-1)).toEqual([4, true])
    expect(hasil[0]).toEqual([2, false])
  })
  it('bentrok menghentikan simpanan supaya tidak menimpa jendela lain', async () => {
    let n = 0
    const { s, keadaan } = buat(async () => { n++; throw new GagalError(409, 'berubah') })
    s.jadwalkan(1)
    expect(await s.tuntas()).toBe(false)
    s.jadwalkan(2)
    await tidur(20)
    expect(n).toBe(1)
    expect(keadaan.at(-1)).toBe('bentrok')
  })
  it('setelah gagal, perubahan berikutnya tetap tersimpan', async () => {
    let mati = true
    const { s, keadaan } = buat(async (n) => {
      if (mati) throw new GagalError(0, 'mati')
      return n
    })
    s.jadwalkan(1)
    await s.tuntas()
    expect(keadaan.at(-1)).toBe('gagal')
    mati = false
    s.jadwalkan(2)
    expect(await s.tuntas()).toBe(true)
  })
})
