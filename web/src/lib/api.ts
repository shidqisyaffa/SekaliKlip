export class GagalError extends Error {
  constructor(public status: number, pesan: string) { super(pesan) }
}

export async function minta<T>(metode: string, jalur: string, isi?: unknown): Promise<T> {
  let r: Response
  try {
    r = await fetch(`/api${jalur}`, {
      method: metode,
      headers: isi === undefined ? {} : { 'Content-Type': 'application/json' },
      body: isi === undefined ? undefined : JSON.stringify(isi),
    })
  } catch {
    throw new GagalError(0, 'Aplikasi tidak menjawab. Pastikan SekaliKlip masih berjalan.')
  }
  if (r.status === 204) return undefined as T
  const data = await r.json().catch(() => null)
  if (!r.ok) throw new GagalError(r.status, data?.pesan ?? `Permintaan gagal (${r.status}).`)
  return data as T
}

export const ambil = <T>(jalur: string) => minta<T>('GET', jalur)
export const kirim = <T>(jalur: string, isi?: unknown) => minta<T>('POST', jalur, isi)
