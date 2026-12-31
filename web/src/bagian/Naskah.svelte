<script lang="ts">
  import { alinea, kataDi, ralatKata } from '../lib/kata'
  import type { Sunting } from '../lib/sunting.svelte'

  let { s, waktu, keWaktu }: { s: Sunting; waktu: number; keWaktu: (t: number) => void } = $props()
  let wadah: HTMLDivElement
  let ralat = $state<{ i: number; teks: string } | null>(null)
  let menyeret = false

  const bagian = $derived(alinea(s.klip.dok.words))
  const jarak = $derived(s.dok.language === 'ja' ? '' : ' ')
  const luar = (w: { s: number; e: number }) => w.e <= s.dok.start_s || w.s >= s.dok.end_s
  const kini = $derived(kataDi(s.dok.words, waktu))
  const semuaTerpotong = $derived(!!s.batas && s.dok.words.slice(s.batas[0], s.batas[1] + 1).every((w) => w.buang))
  const el = (i: number) => wadah?.querySelector<HTMLElement>(`[data-i="${i}"]`) ?? null

  // Sorotan kata berjalan diubah langsung di elemennya supaya naskah panjang tetap ringan.
  let disorot: HTMLElement | null = null
  $effect(() => {
    const e = el(kini)
    if (e === disorot) return
    disorot?.classList.remove('kini')
    e?.classList.add('kini')
    disorot = e
    if (e && !s.pilihan && document.activeElement !== wadah) {
      const [a, b] = [e.getBoundingClientRect(), wadah.getBoundingClientRect()]
      if (a.top < b.top + 30 || a.bottom > b.bottom - 60) wadah.scrollTo({ top: wadah.scrollTop + a.top - b.top - b.height / 3 })
    }
  })

  const indeks = (e: Event) => {
    const n = (e.target as HTMLElement).closest<HTMLElement>('[data-i]')?.dataset.i
    return n === undefined ? null : Number(n)
  }
  function tekan(e: PointerEvent) {
    const i = indeks(e)
    if (i === null || e.button !== 0) return
    s.pilihan = e.shiftKey && s.pilihan ? [s.pilihan[0], i] : [i, i]
    menyeret = true
    if (!e.shiftKey) keWaktu(s.dok.words[i].s)
  }
  function geser(e: PointerEvent) {
    if (!menyeret || !s.pilihan) return
    const i = indeks(e)
    if (i !== null && i !== s.pilihan[1]) s.pilihan = [s.pilihan[0], i]
  }
  function mulaiRalat(i: number) { ralat = { i, teks: s.dok.words[i].teks } }
  function selesaiRalat(simpan: boolean) {
    const r = ralat
    ralat = null
    if (simpan && r && r.teks.trim() !== s.dok.words[r.i].teks) s.ubah(ralatKata(s.dok, r.i, r.teks))
    wadah.focus()
  }
  function tombol(e: KeyboardEvent) {
    if (ralat || e.target !== wadah) return
    const n = s.dok.words.length
    if (!n) return
    const ujung = s.pilihan?.[1] ?? Math.max(0, kini)
    const ke: Record<string, number> = { ArrowRight: ujung + 1, ArrowLeft: ujung - 1, Home: 0, End: n - 1 }
    if (e.key === 'ArrowDown' || e.key === 'ArrowUp') {
      const asal = el(ujung)?.getBoundingClientRect()
      const arah = e.key === 'ArrowDown' ? 1 : -1
      if (asal) {
        for (let i = ujung + arah, atas = asal.top, y: number | null = null; i >= 0 && i < n; i += arah) {
          const r = el(i)!.getBoundingClientRect()
          if (Math.abs(r.top - atas) < 4) continue
          y ??= r.top
          if (Math.abs(r.top - y) > 4) break
          ke[e.key] = i
          if (arah > 0 ? r.right > asal.left : r.left <= asal.left) break
        }
      }
      ke[e.key] ??= ujung
    }
    if (e.key in ke) {
      const i = Math.max(0, Math.min(n - 1, ke[e.key]))
      s.pilihan = e.shiftKey && s.pilihan ? [s.pilihan[0], i] : [i, i]
      el(i)?.scrollIntoView({ block: 'nearest' })
      if (!e.shiftKey) keWaktu(s.dok.words[i].s)
    } else if ((e.key === 'Delete' || e.key === 'Backspace') && s.pilihan) s.potongPilihan()
    else if ((e.key === 'Enter' || e.key === 'F2') && s.pilihan) mulaiRalat(s.pilihan[1])
    else if (e.key === 'Escape') s.pilihan = null
    else if (e.key === 'a' && (e.ctrlKey || e.metaKey)) s.pilihan = [0, n - 1]
    else return
    e.preventDefault()
    e.stopPropagation()
  }
  const fokus = (n: Element) => { (n as HTMLInputElement).focus(); (n as HTMLInputElement).select() }
</script>

<svelte:window onpointerup={() => { menyeret = false }} />
<section class="lembar">
  <h2>Naskah</h2>
  <!-- svelte-ignore a11y_no_noninteractive_tabindex -->
  <div class="isi" bind:this={wadah} tabindex="0" role="listbox" aria-multiselectable="true"
    aria-label="Kata-kata dalam klip" aria-activedescendant={s.pilihan ? `w-${s.pilihan[1]}` : undefined}
    onpointerdown={tekan} onpointermove={geser} onkeydown={tombol}
    ondblclick={(e) => { const i = indeks(e); if (i !== null) mulaiRalat(i) }}>
    {#each bagian as [a, b] (a)}
      <p>
        {#each s.dok.words.slice(a, b) as w, k (a + k)}{const i = $derived(a + k)}{#if ralat?.i === i}<input class="ralat" bind:value={ralat.teks} {@attach fokus} aria-label="Tulisan kata"
              style:width="{Math.max(4, ralat.teks.length + 2)}ch" onblur={() => ralat && selesaiRalat(true)}
              onkeydown={(e) => { if (e.key === 'Enter') selesaiRalat(true); if (e.key === 'Escape') selesaiRalat(false); e.stopPropagation() }} />{:else}<span id="w-{i}" data-i={i} role="option"
              aria-selected={!!s.batas && i >= s.batas[0] && i <= s.batas[1]} class={{ buang: w.buang, luar: luar(w) }}
              aria-label={w.buang ? `${w.teks}, terpotong` : w.teks}>{w.teks}{jarak}</span>{/if}{/each}
      </p>
    {:else}
      <p class="redup">Bagian ini tidak punya ucapan. Potong langsung di pita film di bawah.</p>
    {/each}
  </div>
  <div class="aksi">
    {#if s.batas}
      <button class="tbl kecil utama" onclick={() => { s.potongPilihan(); wadah.focus() }}>{semuaTerpotong ? 'Kembalikan' : 'Potong'}</button>
      <button class="tbl kecil" onclick={() => mulaiRalat(s.pilihan![1])}>Ralat</button>
      <button class="tbl kecil" onclick={() => { const w = s.dok.words[s.batas![0]]; if (w.s + 1 < s.dok.end_s) s.atur({ start_s: Math.max(s.klip.analisis[0], w.s - 0.08) }) }}>Mulai di sini</button>
      <button class="tbl kecil" onclick={() => { const w = s.dok.words[s.batas![1]]; if (w.e - 1 > s.dok.start_s) s.atur({ end_s: Math.min(s.klip.analisis[1], w.e + 0.15) }) }}>Akhiri di sini</button>
    {:else}
      <p class="redup">Pilih kata, lalu tekan Delete untuk memotong videonya.</p>
    {/if}
  </div>
</section>

<style>
  section { display: grid; grid-template-rows: auto 1fr auto; min-height: 0; overflow: hidden; }
  h2 { padding: 14px 18px 8px; }
  .isi { overflow-y: auto; padding: 2px 18px 14px; font-size: 16.5px; line-height: 1.75; user-select: none; cursor: text; }
  .isi:focus-visible { outline-offset: -3px; }
  p { margin: 0 0 12px; }
  span { border-radius: 3px; padding: 2px 0; }
  span:hover { background: #e4e9f3; }
  .luar { color: #6d7267; }
  .buang { color: #6d3a30; text-decoration: line-through; text-decoration-color: var(--merah-terang); text-decoration-thickness: 3px; }
  span[aria-selected='true'] { background: #c9dafa; }
  span:global(.kini) { box-shadow: inset 0 -3px var(--amber); }
  .ralat { font: inherit; border: 0; outline: 2px solid var(--biru); border-radius: 3px; padding: 0 4px; margin-right: 4px; background: #fff; max-width: 100%; }
  .aksi { display: flex; flex-wrap: wrap; gap: 7px; padding: 10px 14px; border-top: 1px solid var(--garis); min-height: 52px; align-items: center; }
  .aksi p { margin: 0; font-size: 13.5px; }
</style>
