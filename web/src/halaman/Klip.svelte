<script lang="ts">
  import { onMount, untrack } from 'svelte'
  import Antrean from '../bagian/Antrean.svelte'
  import Dialog from '../bagian/Dialog.svelte'
  import Naskah from '../bagian/Naskah.svelte'
  import PanelGaya from '../bagian/PanelGaya.svelte'
  import PanelSusunan from '../bagian/PanelSusunan.svelte'
  import Pita from '../bagian/Pita.svelte'
  import { ambil, kirim, minta } from '../lib/api'
  import { keadaan, pesan, rute } from '../lib/keadaan.svelte'
  import { frameDariSumber, kameraDiFrame, potonganDiFrame } from '../lib/peta'
  import { Pemutar } from '../lib/pemutar.svelte'
  import { Sunting } from '../lib/sunting.svelte'
  import type { Klip, KlipSiap, Pratinjau, Proyek } from '../lib/tipe'
  import { jamHalus } from '../lib/waktu'

  let { id }: { id: string } = $props()
  let klip = $state.raw<Klip | null>(null)
  let proyek = $state.raw<Proyek | null>(null)
  let s = $state.raw<Sunting | null>(null)
  let pemutar = $state.raw<Pemutar | null>(null)
  let galat = $state<string | null>(null)
  let gelombang = $state.raw<Uint8Array | null>(null)
  let panel = $state<'gaya' | 'susunan'>('gaya')
  let bantuan = $state(false)
  let judul = $state('')
  let kanvas = $state<HTMLCanvasElement>()
  let teks = $state<HTMLCanvasElement>()
  let bingkai = $state<HTMLDivElement>()

  const siapkan = $derived(klip ? keadaan.terbaru('analisis', klip.proyek_id, id) : undefined)
  const ekspor = $derived(klip ? keadaan.terbaru('ekspor', klip.proyek_id, id) : undefined)
  const sedangEkspor = $derived(ekspor && (ekspor.status === 'jalan' || ekspor.status === 'antre') ? ekspor : null)
  const memperluas = $derived(!!s && !!siapkan && (siapkan.status === 'jalan' || siapkan.status === 'antre'))
  const waktu = $derived(pemutar?.p ? pemutar.waktuSumber : s?.dok.start_s ?? 0)
  const potongan = $derived(pemutar?.p ? potonganDiFrame(pemutar.p, pemutar.frame) : null)
  const adegan = $derived(s?.pratinjau.adegan.find((a) => a.id === potongan?.adegan) ?? null)
  const cx = $derived.by(() => {
    if (!s || !potongan || !pemutar) return 0.5
    const l = potongan.lapisan.find((v) => v.kamera)
    return l ? (kameraDiFrame(potongan, pemutar.frame) + l.sumber[2] / 2) / s.pratinjau.lebar : 0.5
  })
  const bisaGeser = $derived(s?.dok.layout === 'otomatis' && adegan?.mode === 'crop')

  async function muat() {
    try {
      const k = await ambil<Klip | KlipSiap>(`/klip/${id}`)
      klip = k
      judul = k.judul
      document.title = `${k.judul} - SekaliKlip`
      proyek ??= await ambil<Proyek>(`/proyek/${k.proyek_id}`)
      if ('dok' in k) {
        if (!s) s = new Sunting(k)
        else await s.segarkan()
      } else if (!siapkan || siapkan.status === 'selesai') await kirim(`/klip/${id}/siapkan`)
    } catch (e) { galat = e instanceof Error ? e.message : String(e) }
  }

  onMount(() => {
    void muat()
    const lepas = keadaan.dengar((k) => { if ((k.jenis === 'klip' && k.id === id) || (k.jenis === 'proyek' && k.id === '*')) void muat() })
    for (const g of keadaan.status!.gaya) {
      const f = new FontFace(`klip-${g.nama}`, `url(/api/fon/${g.fon})`)
      document.fonts.add(f)
      void f.load().catch(() => {})
    }
    return () => { lepas(); document.title = 'SekaliKlip'; pemutar?.tutup() }
  })

  // Pemutar dibuat begitu kanvasnya ada, lalu mengikuti setiap rencana baru.
  $effect(() => {
    if (!s || !kanvas || !teks || !bingkai || untrack(() => pemutar)) return
    const p = new Pemutar(kanvas, teks, bingkai, `/api/proyek/${s.klip.proyek_id}/video`,
      keadaan.status!.fon.map((f) => `/api/fon/${f}`))
    pemutar = p
    ;(window as unknown as { __klip: unknown }).__klip = { pemutar: p, sunting: s }
    fetch(`/api/proyek/${s.klip.proyek_id}/gelombang`).then(async (r) => { if (r.ok) gelombang = new Uint8Array(await r.arrayBuffer()) }).catch(() => {})
  })
  let batasLama: [number, number] | null = null
  $effect(() => {
    const p: Pratinjau | undefined = s?.pratinjau
    if (!p || !pemutar) return
    untrack(() => {
      const d = s!.dok
      let f: number | null = null
      if (batasLama && d.end_s !== batasLama[1]) f = p.frame - 1
      else if (batasLama && d.start_s !== batasLama[0]) f = 0
      else if (pemutar!.p) f = frameDariSumber(p, pemutar!.waktuSumber)
      batasLama = [d.start_s, d.end_s]
      void pemutar!.pasang(p, f)
    })
  })

  const keWaktu = (t: number) => { if (pemutar?.p) void pemutar.ke(frameDariSumber(pemutar.p, t)) }

  async function simpanJudul() {
    if (!klip || judul.trim() === klip.judul) return
    if (!judul.trim()) { judul = klip.judul; return }
    try { klip = { ...klip, ...(await minta<Klip>('PATCH', `/klip/${id}`, { judul })) } } catch (e) { pesan.salah(e) }
  }
  async function mulaiEkspor() {
    if (!s) return
    await simpanJudul()
    if (!(await s.tuntas())) { pesan.tampil(s.pesanSimpan ?? 'Suntingan belum tersimpan.', 'salah'); return }
    kirim(`/klip/${id}/ekspor`).catch(pesan.salah)
  }
  async function perluas(arah: -1 | 1) {
    if (!s || !proyek) return
    const mulai = arah < 0 ? Math.max(0, s.dok.start_s - 10) : s.dok.start_s
    const selesai = arah > 0 ? Math.min(proyek.durasi!, s.dok.end_s + 10) : s.dok.end_s
    const [a0, a1] = s.klip.analisis
    if (mulai >= a0 && selesai <= a1) { s.atur({ start_s: mulai, end_s: selesai }); return }
    await s.tuntas()
    kirim(`/klip/${id}/siapkan`, { mulai, selesai }).catch(pesan.salah)
  }
  const bukaFolder = () => kirim(`/klip/${id}/buka-folder`).catch(pesan.salah)
  async function pulang(e: MouseEvent) {
    if (e.ctrlKey || e.metaKey || e.shiftKey) return
    e.preventDefault()
    if (s && !(await s.tuntas()) && s.keadaan === 'gagal') { pesan.tampil(s.pesanSimpan ?? 'Suntingan belum tersimpan.', 'salah'); return }
    rute.ke(`/proyek/${klip!.proyek_id}`)
  }

  let geserKamera: { x: number; cx: number } | null = null
  function mulaiGeser(e: PointerEvent) {
    if (!bisaGeser || e.button !== 0) return
    ;(e.currentTarget as HTMLElement).setPointerCapture(e.pointerId)
    geserKamera = { x: e.clientX, cx }
  }
  function geser(e: PointerEvent) {
    if (!geserKamera || !s || !adegan) return
    const lebar = (e.currentTarget as HTMLElement).clientWidth
    const w = (s.pratinjau.tinggi * 9) / 16 / s.pratinjau.lebar
    if (Math.abs(e.clientX - geserKamera.x) < 3) return
    const v = Math.max(w / 2, Math.min(1 - w / 2, geserKamera.cx - ((e.clientX - geserKamera.x) / lebar) * w))
    s.aturAdegan(adegan.id, { cx: Math.round(v * 1e4) / 1e4 }, `cx${adegan.id}`)
  }

  function tombol(e: KeyboardEvent) {
    const t = e.target as HTMLElement
    const mengetik = t.matches('input:not([type=radio],[type=checkbox],[type=range]), textarea, select')
    if (!s || document.querySelector('dialog[open]')) return
    const mod = e.ctrlKey || e.metaKey
    if (mod && !mengetik && e.key.toLowerCase() === 'z') { if (e.shiftKey) s.ulang(); else s.urung() }
    else if (mod && !mengetik && e.key.toLowerCase() === 'y') s.ulang()
    else if (mengetik || mod || e.altKey) return
    else if (e.key === ' ' && !t.matches('button, a, input')) pemutar?.ganti()
    else if (e.key === 'k') pemutar?.ganti()
    else if ((e.key === ',' || e.key === '.') && pemutar) void pemutar.ke(pemutar.frame + (e.key === '.' ? 1 : -1))
    else if ((e.key === 'ArrowLeft' || e.key === 'ArrowRight') && !t.matches('input, [role=slider], [role=listbox], [role=application]') && pemutar?.p) {
      void pemutar.ke(pemutar.frame + (e.key === 'ArrowRight' ? 1 : -1) * Math.round(pemutar.p.fps[0] / pemutar.p.fps[1]))
    } else if (e.key === '?') bantuan = true
    else return
    e.preventDefault()
  }
  const sebelumTutup = (e: BeforeUnloadEvent) => { if (s && s.keadaan !== 'tersimpan' && s.keadaan !== 'bentrok') { void s.tuntas(); e.preventDefault() } }
</script>

<svelte:window onkeydown={tombol} onbeforeunload={sebelumTutup} />

{#if galat}
  <main class="tunggu"><h1>{galat}</h1><button class="tbl" onclick={() => rute.ke('/')}>Ke daftar video</button></main>
{:else if klip && !s}
  <main class="tunggu">
    <h1>{klip.judul}</h1>
    {#if siapkan?.status === 'gagal' || siapkan?.status === 'batal'}
      <p class="salah" role="alert">{siapkan.pesan ?? 'Persiapan klip dibatalkan.'}</p>
      <div class="baris-tbl"><button class="tbl utama" onclick={() => kirim(`/pekerjaan/${siapkan.id}/ulang`).catch(pesan.salah)}>Ulangi</button>
        <button class="tbl" onclick={() => rute.ke(`/proyek/${klip!.proyek_id}`)}>Kembali</button></div>
    {:else}
      <p>{siapkan?.status === 'jalan' ? siapkan.tahap ?? 'Mulai' : 'Menunggu giliran'} <span class="angka">{Math.floor((siapkan?.bagian ?? 0) * 100)}%</span></p>
      <div class="bar" role="progressbar" aria-label="Menyiapkan klip" aria-valuenow={Math.floor((siapkan?.bagian ?? 0) * 100)} aria-valuemin="0" aria-valuemax="100"><i style:width="{(siapkan?.bagian ?? 0) * 100}%"></i></div>
      <p class="redup">Wajah, adegan, dan jedanya sedang ditandai. Ini cukup sekali untuk tiap klip.</p>
      <button class="tbl" onclick={() => rute.ke(`/proyek/${klip!.proyek_id}`)}>Kembali</button>
    {/if}
  </main>
{:else if klip && s}
  <div class="meja">
    <header>
      <a class="tbl kecil polos" href="/proyek/{klip.proyek_id}" onclick={pulang}>← {proyek?.nama ?? 'Kembali'}</a>
      <input class="judul" aria-label="Judul klip" bind:value={judul} onblur={simpanJudul} maxlength="200"
        onkeydown={(e) => { if (e.key === 'Enter') e.currentTarget.blur() }} />
      <span class={['simpan', s.keadaan]} role="status">{{ tersimpan: 'Tersimpan', menyimpan: 'Menyimpan', gagal: 'Belum tersimpan', bentrok: 'Berubah di jendela lain' }[s.keadaan]}</span>
      {#if s.keadaan === 'gagal'}<button class="tbl kecil" onclick={() => s!.tuntas()}>Coba simpan lagi</button>{/if}
      {#if s.keadaan === 'bentrok'}<button class="tbl kecil" onclick={() => location.reload()}>Muat ulang</button>{/if}
      <button class="tbl kecil polos" onclick={() => s!.urung()} disabled={!s.bisaUrung} title="Ctrl+Z">Urungkan</button>
      <button class="tbl kecil polos" onclick={() => s!.ulang()} disabled={!s.bisaUlang} title="Ctrl+Y">Ulangi</button>
      <button class="tbl kecil polos" onclick={() => { bantuan = true }}>Tombol cepat</button>
      <Antrean />
      {#if sedangEkspor}
        <button class="tbl" onclick={() => kirim(`/pekerjaan/${sedangEkspor.id}/batal`).catch(pesan.salah)}>Batalkan ekspor <span class="angka">{Math.floor(sedangEkspor.bagian * 100)}%</span></button>
      {:else}
        <button class="tbl utama" onclick={mulaiEkspor}>Ekspor MP4</button>
      {/if}
    </header>

    {#if ekspor?.status === 'gagal'}
      <div class="kabar salah" role="alert"><span>Ekspor gagal. {ekspor.pesan}</span></div>
    {:else if klip.hasil && !sedangEkspor}
      <div class="kabar"><span><strong>{klip.hasil}</strong> {klip.hasil_terbaru && s.revisi === klip.revisi ? 'sudah jadi.' : 'dibuat sebelum perubahan terakhir.'}</span>
        <a class="tbl kecil" href="/api/klip/{id}/hasil" target="_blank">Tonton MP4</a>
        <a class="tbl kecil" href="/api/klip/{id}/hasil?unduh=true" download>Unduh</a>
        <button class="tbl kecil" onclick={bukaFolder}>Buka folder</button></div>
    {/if}

    <div class="ruang">
      <Naskah {s} {waktu} {keWaktu} />

      <div class="panggung">
        <div class="film tegak">
          <!-- svelte-ignore a11y_no_static_element_interactions -->
          <div class={['bingkai', bisaGeser && 'geser']} bind:this={bingkai} onpointerdown={mulaiGeser} onpointermove={geser}
            onpointerup={() => { geserKamera = null; s!.putus() }} onpointercancel={() => { geserKamera = null }}>
            <canvas bind:this={kanvas} aria-label="Pratinjau klip"></canvas>
            <canvas bind:this={teks} aria-hidden="true"></canvas>
            {#if !pemutar?.siap}<p class="muat">Memuat pratinjau</p>{/if}
          </div>
        </div>
        {#if pemutar?.salah}<p class="salah" role="alert">{pemutar.salah}</p>{/if}
        <div class="putar">
          <button class="tbl" onclick={() => pemutar?.ganti()} disabled={!pemutar?.siap}>{pemutar?.main ? 'Jeda' : 'Putar'}</button>
          <span class="angka">{jamHalus(pemutar?.waktu ?? 0)} <span class="redup">/ {jamHalus(s.pratinjau.durasi)}</span></span>
        </div>
      </div>

      <aside class="lembar">
        <div class="tab" role="tablist" aria-label="Pengaturan klip">
          <button role="tab" aria-selected={panel === 'gaya'} onclick={() => { panel = 'gaya' }}>Caption</button>
          <button role="tab" aria-selected={panel === 'susunan'} onclick={() => { panel = 'susunan' }}>Susunan</button>
        </div>
        <div class="isi">
          {#if panel === 'gaya'}
            <PanelGaya {s} />
            {#if s.klip.jeda.length}
              <label class="saklar"><input type="checkbox" checked={s.dok.drop_silence} onchange={(e) => s!.atur({ drop_silence: e.currentTarget.checked })} /> Buang jeda hening</label>
            {/if}
          {:else}
            <PanelSusunan {s} {adegan} {cx} {waktu} />
          {/if}
        </div>
      </aside>
    </div>

    <Pita {s} {waktu} {keWaktu} {gelombang} {perluas} sibuk={memperluas} durasi={proyek?.durasi ?? 0} />
  </div>
{/if}

{#if bantuan}
  <Dialog judul="Tombol cepat" tutup={() => { bantuan = false }}>
    <dl>
      {#each [['Spasi', 'Putar atau jeda'], ['← →', 'Mundur atau maju satu detik'], [', .', 'Mundur atau maju satu frame'], ['Delete', 'Potong kata atau bagian terpilih, tekan lagi untuk mengembalikan'], ['Enter', 'Ralat tulisan kata terpilih'], ['Shift + ← →', 'Perluas pilihan kata'], ['Ctrl + Z', 'Urungkan'], ['Ctrl + Y', 'Ulangi'], ['Ctrl + roda tetikus', 'Perbesar pita waktu'], ['Alt saat menggeser batas', 'Lepas dari batas kata']] as [k, n] (k)}
        <dt><kbd>{k}</kbd></dt><dd>{n}</dd>
      {/each}
    </dl>
  </Dialog>
{/if}

<style>
  .tunggu { width: min(560px, 100% - 60px); margin: 18vh auto 0; display: grid; gap: 15px; justify-items: start; }
  .tunggu .bar { width: 100%; }
  .baris-tbl { display: flex; gap: 10px; }
  .salah { color: var(--merah); font-weight: 600; }
  .meja { height: 100vh; min-height: 640px; display: grid; grid-template-rows: auto auto minmax(0, 1fr) auto; gap: 10px; padding: 10px 18px 14px; }
  header { display: flex; align-items: center; gap: 6px; }
  header > a { max-width: 200px; overflow: hidden; text-overflow: ellipsis; display: block; line-height: 29px; }
  .judul { flex: 1; min-width: 120px; border: 1px solid transparent; background: none; font-size: 19px; font-weight: 700; font-stretch: 106%; padding: 5px 9px; border-radius: 5px; text-overflow: ellipsis; }
  .judul:hover { border-color: var(--garis); }
  .judul:focus { background: #fff; border-color: #9ea598; }
  .simpan { font-size: 13px; color: var(--tinta2); padding: 0 6px; white-space: nowrap; }
  .simpan.gagal, .simpan.bentrok { color: var(--merah); font-weight: 650; }
  .kabar { grid-row: 2; display: flex; gap: 9px; align-items: center; padding: 7px 13px; background: #e2efe0; border: 1px solid #b3ceb0; border-radius: 6px; font-size: 14px; }
  .kabar span { margin-right: auto; overflow-wrap: anywhere; }
  .kabar.salah { background: #fbe6e1; border-color: #e5b3a8; }
  .ruang { grid-row: 3; display: grid; grid-template-columns: minmax(300px, 1fr) auto 326px; gap: 20px; min-height: 0; }
  .meja > :global(section) { grid-row: 4; }
  .panggung { display: grid; grid-template-rows: minmax(0, 1fr) auto auto; gap: 9px; justify-items: center; min-height: 0; container-type: size; width: min(38vw, calc((100vh - 330px) * 9 / 16 + 44px)); }
  .tegak { padding: 0 20px; height: 100%; aspect-ratio: auto; background-image: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' width='10' height='17'%3E%3Crect x='1' y='4' width='8' height='9' rx='2' fill='%23f6f8f3'/%3E%3C/svg%3E"), url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' width='10' height='17'%3E%3Crect x='1' y='4' width='8' height='9' rx='2' fill='%23f6f8f3'/%3E%3C/svg%3E"); background-repeat: repeat-y; background-position: 5px 0, calc(100% - 5px) 0; }
  .bingkai { position: relative; height: 100%; aspect-ratio: 9 / 16; background: #000; overflow: hidden; max-width: calc(100cqw - 40px); }
  .bingkai canvas { position: absolute; inset: 0; width: 100%; height: 100%; }
  .geser { cursor: ew-resize; touch-action: none; }
  .muat { position: absolute; inset: 0; display: grid; place-content: center; color: #fff; }
  .putar { display: flex; gap: 14px; align-items: center; }
  .putar .tbl { min-width: 84px; }
  aside { display: grid; grid-template-rows: auto 1fr; min-height: 0; overflow: hidden; }
  .tab { display: grid; grid-template-columns: 1fr 1fr; border-bottom: 1px solid var(--garis); }
  .tab button { border: 0; background: none; padding: 12px 0 9px; font-weight: 650; cursor: pointer; color: var(--tinta2); border-bottom: 4px solid transparent; }
  .tab [aria-selected='true'] { color: var(--tinta); border-color: var(--merah-terang); }
  .tab button:focus-visible { outline-offset: -3px; }
  .isi { overflow-y: auto; padding: 15px 16px 20px; display: grid; gap: 18px; align-content: start; }
  .isi :global(fieldset) { border: 0; margin: 0; padding: 0; display: grid; gap: 10px; min-width: 0; }
  .isi :global(fieldset:disabled) { opacity: 0.5; }
  .isi :global(legend) { font-weight: 680; padding: 0 0 8px; }
  .isi :global(.saklar) { display: flex; gap: 10px; align-items: center; font-weight: 620; cursor: pointer; }
  .isi :global(.saklar input) { width: 18px; height: 18px; accent-color: var(--biru); margin: 0; }
  .isi :global(.ruas) { display: flex; border: 1px solid #aab0a3; border-radius: 6px; overflow: hidden; background: #fff; }
  .isi :global(.ruas label) { flex: 1; text-align: center; cursor: pointer; font-size: 13.5px; font-weight: 600; }
  .isi :global(.ruas label + label) { border-left: 1px solid var(--garis); }
  .isi :global(.ruas span) { display: block; padding: 7px 3px; }
  .isi :global(.ruas :checked + span) { background: var(--biru); color: #fff; }
  .isi :global(.ruas :focus-visible + span) { outline: 3px solid var(--biru); outline-offset: -5px; outline-color: #fff; }
  dl { display: grid; grid-template-columns: auto 1fr; gap: 9px 20px; margin: 0; align-items: baseline; }
  dd { margin: 0; }
  kbd { font: inherit; font-size: 13px; font-weight: 650; background: #fff; border: 1px solid #aab0a3; border-bottom-width: 3px; border-radius: 5px; padding: 2px 8px; white-space: nowrap; }
</style>
