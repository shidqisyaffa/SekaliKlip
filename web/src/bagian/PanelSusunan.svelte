<script lang="ts">
  import type { Sunting } from '../lib/sunting.svelte'
  import type { Adegan, ModeAdegan } from '../lib/tipe'
  import { lama } from '../lib/waktu'
  import KotakWajah from './KotakWajah.svelte'

  let { s, adegan, cx, waktu }: { s: Sunting; adegan: Adegan | null; cx: number; waktu: number } = $props()
  let kotak = $state<false | 'atur' | 'pakai'>(false)

  const tata = [['otomatis', 'Ikuti isi video'], ['tengah', 'Potong tengah'], ['blur', 'Utuh, latar buram'], ['hitam', 'Utuh, latar hitam'], ['bagi_dua', 'Kiri dan kanan ditumpuk']] as const
  const mode: [ModeAdegan, string][] = [['crop', 'Ikuti orangnya'], ['blur', 'Utuh, latar buram'], ['split_two', 'Dua orang ditumpuk'], ['pip_split', 'Wajah di atas, layar di bawah']]
  const dalam = $derived(s.pratinjau.adegan.filter((a) => a.selesai > s.dok.start_s + 0.02 && a.mulai < s.dok.end_s - 0.02))
  const urut = $derived(adegan ? dalam.findIndex((a) => a.id === adegan.id) + 1 : 0)
  const diubah = $derived(!!adegan && !!s.dok.scenes[adegan.id])
  const adaPanel = $derived(dalam.some((a) => a.mode === 'pip_split'))
  const pilih = (m: ModeAdegan) => {
    if (!adegan) return
    if (m === 'pip_split' && !adegan.dua_panel && !s.dok.facecam_box) { kotak = 'pakai'; return }
    s.aturAdegan(adegan.id, { mode: m })
  }
  function semua() {
    if (!adegan) return
    const m = adegan.mode
    s.atur({ scenes: Object.fromEntries(s.pratinjau.adegan.map((a) => [a.id, { ...s.dok.scenes[a.id], mode: m }])) })
  }
  const setengah = $derived((s.pratinjau.tinggi * 9) / 16 / s.pratinjau.lebar / 2)
</script>

<fieldset>
  <legend>Tata letak</legend>
  <div class="tata">
    {#each tata as [v, n] (v)}
      <label class="pilih"><input type="radio" name="tata" checked={s.dok.layout === v} onchange={() => s.atur({ layout: v })} /> {n}</label>
    {/each}
  </div>
</fieldset>

{#if s.dok.layout === 'otomatis' && adegan}
  <fieldset>
    <legend>Adegan {urut} dari {dalam.length} <span class="redup">{lama(Math.min(adegan.selesai, s.dok.end_s) - Math.max(adegan.mulai, s.dok.start_s))}</span></legend>
    <div class="tata">
      {#each mode as [v, n] (v)}
        <label class="pilih"><input type="radio" name="mode" checked={adegan.mode === v} onchange={() => pilih(v)} onclick={() => { if (v === 'pip_split' && adegan.mode !== v) pilih(v) }} /> {n}</label>
      {/each}
    </div>
    {#if adegan.mode === 'crop'}
      <label class="baris">Posisi kamera
        <input type="range" min={setengah} max={1 - setengah} step="0.002" value={cx}
          oninput={(e) => s.aturAdegan(adegan.id, { cx: Number(e.currentTarget.value) }, `cx${adegan.id}`)} onchange={() => s.putus()} />
        <small>Bisa juga dengan menggeser gambarnya langsung.</small></label>
    {/if}
    <div class="tombol">
      {#if dalam.length > 1}<button class="tbl kecil" onclick={semua}>Pakai di semua adegan</button>{/if}
      {#if diubah}<button class="tbl kecil" onclick={() => s.aturAdegan(adegan.id, null)}>Kembali ke otomatis</button>{/if}
    </div>
  </fieldset>
  {#if adaPanel}
    <fieldset>
      <legend>Dua panel</legend>
      <label class="baris">Tinggi panel wajah
        <input type="range" min="0.2" max="0.8" step="0.01" value={s.dok.pip_ratio ?? 0.35}
          oninput={(e) => s.atur({ pip_ratio: Number(e.currentTarget.value) }, 'rasio')} onchange={() => s.putus()} /></label>
      <div class="ruas">
        <label><input class="sr" type="radio" name="isi" checked={s.dok.pip_content_mode === null} onchange={() => s.atur({ pip_content_mode: null })} /><span>Otomatis</span></label>
        <label><input class="sr" type="radio" name="isi" checked={s.dok.pip_content_mode === 'penuh'} onchange={() => s.atur({ pip_content_mode: 'penuh' })} /><span>Layar penuh</span></label>
        <label><input class="sr" type="radio" name="isi" checked={s.dok.pip_content_mode === 'utuh'} onchange={() => s.atur({ pip_content_mode: 'utuh' })} /><span>Layar utuh</span></label>
      </div>
      <button class="tbl kecil" onclick={() => { kotak = 'atur' }}>Atur kotak wajah</button>
    </fieldset>
  {/if}
{/if}

{#if kotak}
  <KotakWajah gambar="/api/proyek/{s.klip.proyek_id}/gambar?t={Math.floor(waktu * 2) / 2}" awal={s.dok.facecam_box ?? adegan?.kotak ?? null}
    tutup={() => { kotak = false }}
    simpan={(k) => {
      const pakai = kotak === 'pakai' && adegan
      s.atur({ facecam_box: k, ...(pakai ? { scenes: { ...s.dok.scenes, [adegan.id]: { ...s.dok.scenes[adegan.id], mode: 'pip_split' as const } } } : {}) })
      kotak = false
    }} />
{/if}

<style>
  .tata { display: grid; gap: 2px; }
  .pilih { display: flex; gap: 9px; align-items: center; padding: 5px 8px; border-radius: 5px; cursor: pointer; }
  .pilih:hover { background: #eceFe8; }
  .pilih:has(:checked) { background: #dbe6fa; font-weight: 620; }
  .pilih input { accent-color: var(--biru); width: 16px; height: 16px; margin: 0; }
  legend .redup { font-weight: 420; margin-left: 6px; }
  .tombol { display: flex; flex-wrap: wrap; gap: 7px; }
  .tombol:empty { display: none; }
  input[type='range'] { width: 100%; accent-color: var(--tinta); }
</style>
