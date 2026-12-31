/** Undo/redo dari salinan utuh. Perubahan beruntun dengan `kunci` sama menjadi satu langkah. */
export class Riwayat<T> {
  #lalu: T[] = []
  #depan: T[] = []
  #kunci: string | null = null
  #kini: T
  constructor(awal: T, private batas = 300) { this.#kini = awal }

  get kini() { return this.#kini }
  get bisaUrung() { return this.#lalu.length > 0 }
  get bisaUlang() { return this.#depan.length > 0 }

  ubah(baru: T, kunci: string | null = null): void {
    if (kunci === null || kunci !== this.#kunci) {
      this.#lalu.push(this.#kini)
      if (this.#lalu.length > this.batas) this.#lalu.shift()
    }
    this.#kunci = kunci
    this.#depan = []
    this.#kini = baru
  }
  /** Akhiri rangkaian supaya perubahan berikutnya menjadi langkah tersendiri. */
  putus(): void { this.#kunci = null }
  urung(): boolean {
    const v = this.#lalu.pop()
    if (v === undefined) return false
    this.#depan.push(this.#kini)
    this.#kini = v
    this.#kunci = null
    return true
  }
  ulang(): boolean {
    const v = this.#depan.pop()
    if (v === undefined) return false
    this.#lalu.push(this.#kini)
    this.#kini = v
    this.#kunci = null
    return true
  }
}
