<script lang="ts">
  import { bukaPotong, tambahPotong } from '../lib/kata'
  import { fpsDari } from '../lib/peta'
  import type { Sunting } from '../lib/sunting.svelte'
  import { jam, jamHalus } from '../lib/waktu'

  let { s, waktu, keWaktu, gelombang, perluas, sibuk, durasi }: {
    s: Sunting; waktu: number; keWaktu: (t: number) => void; gelombang: Uint8Array | null
    perluas: (arah: -1 | 1) => void; sibuk: boolean; durasi: number
  } = $props()
  let gulir: HTMLDivElement
  let kanvas: HTMLCanvasElement
  let film: HTMLCanvasElement
  let lebar = $state(900)
  let zum = $state(1)
  let rentang = $state<[number, number] | null>(null)
  let seret: { jenis: 'awal' | 'akhir' | 'pilih'; x0: number; t0: number; jauh: boolean } | null = null

  const a0 = $derived(s.klip.analisis[0])
  const a1 = $derived(s.klip.analisis[1])
  const pps = $derived((lebar * zum) / (a1 - a0))
  const penuh = $derived((a1 - a0) * pps)
  const x = (t: number) => (t - a0) * pps
  const terpotong = $derived.by(() => {
    const p = s.pratinjau, fps = fpsDari(p)
    const out: [number, number][] = []
    let akhir = s.dok.start_s
    for (const [m, , n] of p.segmen) {
      if (m - akhir > 0.03) out.push([akhir, m])
      akhir = m + n / fps
    }
    if (s.dok.end_s - akhir > 0.05) out.push([akhir, s.dok.end_s])
    return out.filter(([a, b]) => b > s.dok.start_s && a < s.dok.end_s)
  })
  const langkah = $derived([1, 2, 5, 10, 15, 30, 60].find((d) => d * pps >= 64) ?? 60)
  const skala = $derived(Array.from({ length: Math.floor(a1 / langkah) - Math.ceil(a0 / langkah) + 1 },
    (_, i) => (Math.ceil(a0 / langkah) + i) * langkah))
  const bisaKembali = $derived(!!rentang && s.dok.cuts.some(([a, b]) => a < rentang![1] && b > rentang![0]))

  $effect(() => {
    const g = gelombang, w = Math.min(16000, Math.round(penuh)), t = 40
    if (!g || !kanvas || w < 2) return
    kanvas.width = w
    kanvas.height = t
    const c = kanvas.getContext('2d')!
    c.fillStyle = '#dfe3da'
    for (let i = 0; i < w; i += 2) {
      const [m, n] = [Math.floor((a0 + (i / w) * (a1 - a0)) * 50), Math.ceil((a0 + ((i + 2) / w) * (a1 - a0)) * 50)]
      let v = 0
      for (let k = m; k < n; k++) v = Math.max(v, g[k] ?? 0)
      const h = Math.max(1, (v / 255) * t)
      c.fillRect(i, (t - h) / 2, 1.4, h)
    }
  })

  // Lembar berisi satu gambar per detik; tampilkan sebanyak yang muat tanpa menggepengkannya.
  let lembar = $state.raw<HTMLImageElement | null>(null)
  $effect(() => {
    if (!s.klip.lembar) return
    const g = new Image()
    g.onload = () => { lembar = g }
    g.src = `/api/klip/${s.klip.id}/lembar?${s.klip.lembar.berkas}`
  })
  $effect(() => {
    const l = s.klip.lembar, w = Math.min(16000, Math.round(penuh))
    if (!lembar || !film || !l || w < 2) return
    film.width = w
    film.height = 52
    const c = film.getContext('2d')!
    const satu = Math.max(24, Math.min(120, (52 * l.lebar) / l.tinggi))
    const potong = Math.min(l.lebar, (satu / 52) * l.tinggi)
    for (let px = 0; px < w; px += satu + 2) {
      const i = Math.min(l.jumlah - 1, Math.floor(((px + satu / 2) / w) * (a1 - a0)))
      c.drawImage(lembar, (i % l.kolom) * l.lebar + (l.lebar - potong) / 2, Math.floor(i / l.kolom) * l.tinggi, potong, l.tinggi, px, 0, satu, 52)
    }
  })

  const waktuDi = (e: PointerEvent) =>
    Math.max(a0, Math.min(a1, a0 + (e.clientX - gulir.getBoundingClientRect().left + gulir.scrollLeft) / pps))

  /** Tempelkan ke celah antarkata terdekat supaya ucapan tidak terbelah. */
  function lekat(t: number, sisi: 'awal' | 'akhir', bebas: boolean): number {
    if (bebas) return t
    let [baik, jarak] = [t, 9 / pps]
    for (const w of s.dok.words) {
      const c = sisi === 'awal' ? w.s - 0.08 : w.e + 0.15
      if (Math.abs(c - t) < jarak) { baik = c; jarak = Math.abs(c - t) }
    }
    return Math.max(a0, Math.min(a1, baik))
  }
  function aturBatas(sisi: 'awal' | 'akhir', t: number) {
    if (sisi === 'awal') s.atur({ start_s: Math.max(a0, Math.min(t, s.dok.end_s - 1)) }, 'awal')
    else s.atur({ end_s: Math.min(a1, Math.max(t, s.dok.start_s + 1)) }, 'akhir')
  }
  function mulai(e: PointerEvent, jenis: 'awal' | 'akhir' | 'pilih') {
    if (e.button !== 0) return
    e.stopPropagation()
    ;(e.currentTarget as HTMLElement).setPointerCapture(e.pointerId)
    seret = { jenis, x0: e.clientX, t0: waktuDi(e), jauh: false }
  }
  function geser(e: PointerEvent) {
    if (!seret) return
    if (!seret.jauh && Math.abs(e.clientX - seret.x0) < 4) return
    seret.jauh = true
    const t = waktuDi(e)
    if (seret.jenis === 'pilih') rentang = [Math.min(seret.t0, t), Math.max(seret.t0, t)]
    else aturBatas(seret.jenis, lekat(t, seret.jenis, e.altKey))
  }
  function lepas(e: PointerEvent) {
    if (!seret) return
    if (seret.jenis === 'pilih') { if (!seret.jauh) { rentang = null; keWaktu(waktuDi(e)) } }
    else s.putus()
    seret = null
  }
  function tombolBatas(e: KeyboardEvent, sisi: 'awal' | 'akhir') {
    const d = { ArrowLeft: -0.1, ArrowRight: 0.1 }[e.key]
    if (!d) return
    e.preventDefault()
    e.stopPropagation()
    aturBatas(sisi, (sisi === 'awal' ? s.dok.start_s : s.dok.end_s) + d * (e.shiftKey ? 10 : 1))
  }
  function potong() {
    if (!rentang) return
    s.atur({ cuts: tambahPotong(s.dok.cuts, ...rentang) })
    rentang = null
  }
  function kembalikan() {
    if (!rentang) return
    s.atur({ cuts: bukaPotong(s.dok.cuts, ...rentang) })
    rentang = null
  }
  function tombol(e: KeyboardEvent) {
    if (!rentang) return
    if (e.key === 'Delete' || e.key === 'Backspace') potong()
    else if (e.key === 'Escape') rentang = null
    else return
    e.preventDefault()
    e.stopPropagation()
  }
  function roda(e: WheelEvent) {
    if (!e.ctrlKey) return
    e.preventDefault()
    const r = gulir.getBoundingClientRect()
    const t = a0 + (e.clientX - r.left + gulir.scrollLeft) / pps
    zum = Math.max(1, Math.min(12, zum * (e.deltaY < 0 ? 1.25 : 0.8)))
    requestAnimationFrame(() => { gulir.scrollLeft = x(t) - (e.clientX - r.left) })
  }
  // Pita mengikuti titik putar saat diperbesar.
  $effect(() => {
    const px = x(waktu)
    if (zum > 1 && !seret && (px < gulir.scrollLeft || px > gulir.scrollLeft + lebar)) gulir.scrollLeft = px - lebar * 0.2
  })
</script>

<svelte:window onkeydown={tombol} />
<section aria-label="Pita waktu">
  <div class="alat">
    {#if rentang}
      <span class="angka"><strong>{jamHalus(rentang[0])}–{jamHalus(rentang[1])}</strong></span>
      <button class="tbl kecil utama" onclick={potong}>Potong bagian ini</button>
      {#if bisaKembali}<button class="tbl kecil" onclick={kembalikan}>Kembalikan</button>{/if}
      <button class="tbl kecil polos" onclick={() => { rentang = null }}>Batal</button>
    {:else}
      <p class="redup">Klik untuk melompat, geser untuk memilih bagian yang mau dipotong.</p>
    {/if}
    <span class="kanan">
      {#if s.dok.start_s > 0.05}<button class="tbl kecil" disabled={sibuk} onclick={() => perluas(-1)}>Tambah 10 detik di awal</button>{/if}
      {#if s.dok.end_s < durasi - 0.05}<button class="tbl kecil" disabled={sibuk} onclick={() => perluas(1)}>Tambah 10 detik di akhir</button>{/if}
      <label class="zum"><span>Perbesar</span><input type="range" min="1" max="12" step="0.1" bind:value={zum} /></label>
    </span>
  </div>
  <div class="gulir" bind:this={gulir} bind:clientWidth={lebar} onwheel={roda}>
    <!-- svelte-ignore a11y_no_static_element_interactions -->
    <div class="film" style:width="{penuh}px" onpointerdown={(e) => mulai(e, 'pilih')} onpointermove={geser} onpointerup={lepas} onpointercancel={lepas}>
      <canvas class="gambar" bind:this={film} style:width="{penuh}px" aria-hidden="true"></canvas>
      <canvas bind:this={kanvas} style:width="{penuh}px" aria-hidden="true"></canvas>
      {#each terpotong as [a, b] (a)}<div class="potong" style:left="{x(a)}px" style:width="{Math.max(2, (b - a) * pps)}px"></div>{/each}
      {#each s.pratinjau.adegan.slice(1) as g (g.id)}<div class="adegan" style:left="{x(g.mulai)}px"></div>{/each}
      <div class="luar" style:left="0" style:width="{x(s.dok.start_s)}px"></div>
      <div class="luar" style:left="{x(s.dok.end_s)}px" style:right="0"></div>
      {#if rentang}<div class="pilih" style:left="{x(rentang[0])}px" style:width="{(rentang[1] - rentang[0]) * pps}px"></div>{/if}
      {#each ['awal', 'akhir'] as const as sisi (sisi)}
        {const t = $derived(sisi === 'awal' ? s.dok.start_s : s.dok.end_s)}
        <div class="batas {sisi}" style:left="{x(t)}px" role="slider" tabindex="0" aria-label={sisi === 'awal' ? 'Awal klip' : 'Akhir klip'}
          aria-valuemin={a0} aria-valuemax={a1} aria-valuenow={t} aria-valuetext={jamHalus(t)}
          onpointerdown={(e) => mulai(e, sisi)} onpointermove={geser} onpointerup={lepas} onpointercancel={lepas}
          onkeydown={(e) => tombolBatas(e, sisi)} onkeyup={() => s.putus()}></div>
      {/each}
      <div class="jarum" style:left="{x(waktu)}px"></div>
      <div class="tepi skala" aria-hidden="true">{#each skala as t (t)}<span style:left="{x(t)}px">{jam(t)}</span>{/each}</div>
    </div>
  </div>
</section>

<style>
  section { display: grid; gap: 7px; min-width: 0; }
  .alat { display: flex; align-items: center; gap: 9px; min-height: 32px; font-size: 13.5px; }
  .kanan { margin-left: auto; display: flex; gap: 9px; align-items: center; }
  .zum { display: flex; gap: 8px; align-items: center; }
  .zum input { width: 110px; accent-color: var(--tinta); }
  .gulir { overflow-x: auto; overflow-y: hidden; scrollbar-width: thin; border-radius: 3px; }
  .film { padding: 18px 0 32px; background-position: 0 4px, 0 calc(100% - 18px); touch-action: pan-x; cursor: pointer; }
  canvas { display: block; height: 34px; margin-top: 3px; }
  canvas.gambar { height: 52px; margin: 0; background: var(--film2); }
  .film > :is(.potong, .luar, .pilih, .adegan) { position: absolute; top: 16px; bottom: 30px; pointer-events: none; }
  .potong { background: repeating-linear-gradient(-45deg, rgb(240 70 42 / 0.85) 0 3px, rgb(23 24 27 / 0.72) 3px 9px); }
  .luar { background: rgb(23 24 27 / 0.78); }
  .pilih { border: 2.5px solid #8fb7ff; background: rgb(143 183 255 / 0.28); }
  .adegan { width: 0; border-left: 2px dotted #fff; }
  .batas { position: absolute; top: 10px; bottom: 26px; width: 16px; cursor: ew-resize; touch-action: none; }
  .batas::before { content: ''; position: absolute; inset: 0 3px; border: 4px solid var(--merah-terang); }
  .awal { translate: -5px 0; }
  .awal::before { border-right: 0; border-radius: 5px 0 0 5px; }
  .akhir { translate: -11px 0; }
  .akhir::before { border-left: 0; border-radius: 0 5px 5px 0; }
  .batas:focus-visible { outline-color: #8fb7ff; }
  .jarum { position: absolute; top: 0; bottom: 15px; width: 2px; margin-left: -1px; background: #fff; box-shadow: 0 0 0 1px rgb(23 24 27 / 0.6); pointer-events: none; }
  .jarum::before { content: ''; position: absolute; top: 0; left: -5px; border: 6px solid transparent; border-top: 8px solid #fff; border-bottom: 0; }
  .skala { position: absolute; bottom: 0; left: 0; right: 0; height: 17px; }
  .skala span { position: absolute; padding-left: 4px; border-left: 1px solid var(--amber); line-height: 13px; height: 12px; }
</style>
