/** 75.32 -> "1:15", dengan jam bila perlu. */
export function jam(t: number): string {
  const s = Math.max(0, Math.floor(t + 1e-6))
  const [j, m, d] = [Math.floor(s / 3600), Math.floor(s / 60) % 60, s % 60]
  const dd = String(d).padStart(2, '0')
  return j ? `${j}:${String(m).padStart(2, '0')}:${dd}` : `${m}:${dd}`
}

/** 75.32 -> "1:15.3" */
export const jamHalus = (t: number) => {
  const p = Math.floor(Math.max(0, t) * 10 + 1e-6)
  return `${jam(p / 10)}.${p % 10}`
}

export function lama(t: number): string {
  if (t < 60) return `${Math.round(t)} detik`
  if (t < 3600) {
    const [m, d] = [Math.floor(t / 60), Math.round(t % 60)]
    return d ? `${m} mnt ${d} dtk` : `${m} menit`
  }
  return `${Math.floor(t / 3600)} jam ${Math.round((t % 3600) / 60)} mnt`
}
