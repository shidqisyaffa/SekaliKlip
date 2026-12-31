<script lang="ts">
  import { onMount } from 'svelte'
  import Dialog from '../bagian/Dialog.svelte'
  import { ambil, kirim, minta } from '../lib/api'
  import { keadaan, pesan, rute } from '../lib/keadaan.svelte'
  import type { Proyek } from '../lib/tipe'
  import { jam } from '../lib/waktu'

  let daftar = $state<Proyek[] | null>(null)
  let sumber = $state('')
  let bahasa = $state('')
  let salah = $state<string | null>(null)
  let sibuk = $state(false)
  let hapus = $state<Proyek | null>(null)
  const youtube = $derived(/^\s*"?https?:\/\//i.test(sumber))
  const namaBahasa: Record<string, string> = { id: 'Indonesia', en: 'Inggris', ja: 'Jepang' }

  const muat = () => ambil<Proyek[]>('/proyek').then((d) => { daftar = d }).catch(pesan.salah)
  onMount(() => {
    void muat()
    return keadaan.dengar((k) => {
      if (k.jenis === 'proyek' || (k.jenis === 'pekerjaan' && k.pekerjaan.jenis === 'impor' && k.pekerjaan.status !== 'jalan')) void muat()
    })
  })

  async function pilih() {
    try {
      const r = await kirim<{ berkas: string | null }>('/pilih-berkas')
      if (r.berkas) { sumber = r.berkas; await impor() }
    } catch (e) { pesan.salah(e) }
  }
  async function impor(e?: SubmitEvent) {
    e?.preventDefault()
    if (!sumber.trim() || sibuk) return
    sibuk = true
    salah = null
    try {
      const p = await kirim<Proyek>('/proyek', { sumber, bahasa: bahasa || null })
      sumber = ''
      await muat()
      if (p.siap) rute.ke(`/proyek/${p.id}`)
    } catch (e) { salah = e instanceof Error ? e.message : String(e) } finally { sibuk = false }
  }
  async function buang() {
    const p = hapus!
    hapus = null
    try { await minta('DELETE', `/proyek/${p.id}`); await muat() } catch (e) { pesan.salah(e) }
  }
  const buka = (e: MouseEvent, p: Proyek) => {
    if (e.ctrlKey || e.metaKey || e.shiftKey) return
    e.preventDefault()
    rute.ke(`/proyek/${p.id}`)
  }
  const waktuGambar = (p: Proyek) =>
    Array.from({ length: 7 }, (_, i) => Math.round(((i + 0.5) / 7) * (p.durasi ?? 0) * 2) / 2)
</script>

<main>
  <section class="impor">
    <h1>Taruh videonya di meja</h1>
    <form onsubmit={impor}>
      <button type="button" class="tbl utama" onclick={pilih}>Pilih video</button>
      <span class="redup">atau</span>
      <label class="sr" for="sumber">Lokasi video atau tautan YouTube</label>
      <input id="sumber" class="isian" bind:value={sumber} spellcheck="false" autocomplete="off"
        placeholder={keadaan.status?.youtube ? 'Tempel lokasi video atau tautan YouTube' : 'Tempel lokasi video, misalnya C:\\Video\\obrolan.mp4'}
        aria-describedby={salah ? 'salah' : undefined} aria-invalid={!!salah} />
      <label class="sr" for="bahasa">Bahasa ucapan</label>
      <select id="bahasa" bind:value={bahasa}>
        <option value="">Bahasa otomatis</option>
        <option value="id">Indonesia</option><option value="en">Inggris</option><option value="ja">Jepang</option>
      </select>
      <button class="tbl" disabled={!sumber.trim() || sibuk}>Impor</button>
    </form>
    {#if salah}<p id="salah" class="salah" role="alert">{salah}</p>
    {:else if youtube}<p class="redup">Unduh hanya video milikmu atau yang kamu punya izin untuk memakainya.</p>{/if}
  </section>

  {#if daftar?.length === 0}
    <div class="film kosong"><p>Belum ada video. Yang kamu impor akan muncul di sini sebagai gulungan film, lengkap dengan klip yang ditemukan.</p></div>
  {:else if daftar}
    <ul aria-label="Video">
      {#each daftar as p (p.id)}
        {const job = $derived(keadaan.terbaru('impor', p.id))}
        <li>
          {#if p.siap}
            <a class="film" href="/proyek/{p.id}" onclick={(e) => buka(e, p)} aria-label="Buka {p.nama}">
              <span class="tepi atas"><span class="nama">{p.nama}</span><span>{jam(p.durasi ?? 0)}</span></span>
              <span class="bingkai" aria-hidden="true">
                {#each waktuGambar(p) as t (t)}<img src="/api/proyek/{p.id}/gambar?t={t}" alt="" loading="lazy" />{/each}
              </span>
            </a>
            <div class="ket">
              <span>{p.jumlah_klip ? `${p.jumlah_klip} klip` : 'Belum dicari klipnya'}{p.jumlah_hasil ? `, ${p.jumlah_hasil} sudah diekspor` : ''}</span>
              <span class="redup">{p.kata ? `Bahasa ${namaBahasa[p.bahasa ?? ''] ?? p.bahasa}` : 'Tanpa ucapan'}</span>
              {#if p.sumber_ada === false}<span class="salah">Video asli tidak ditemukan di {p.sumber}</span>{/if}
              <button class="tbl kecil polos bahaya" onclick={() => { hapus = p }} aria-label="Hapus {p.nama}">Hapus</button>
            </div>
          {:else}
            <div class="film proses">
              <span class="tepi atas"><span class="nama">{p.nama}</span></span>
              {#if job?.status === 'gagal' || job?.status === 'batal'}
                <p>{job.status === 'batal' ? 'Impor dibatalkan.' : job.pesan}</p>
                <button class="tbl kecil" onclick={() => kirim(`/pekerjaan/${job.id}/ulang`).catch(pesan.salah)}>Ulangi</button>
                <button class="tbl kecil" onclick={() => { hapus = p }}>Hapus</button>
              {:else}
                <p>{job?.status === 'jalan' ? job.tahap ?? 'Membuka video' : 'Menunggu giliran'} <span class="angka">{Math.floor((job?.bagian ?? 0) * 100)}%</span></p>
                <div class="bar" role="progressbar" aria-label="Impor {p.nama}" aria-valuenow={Math.floor((job?.bagian ?? 0) * 100)} aria-valuemin="0" aria-valuemax="100"><i style:width="{(job?.bagian ?? 0) * 100}%"></i></div>
                {#if job}<button class="tbl kecil" onclick={() => kirim(`/pekerjaan/${job.id}/batal`).catch(pesan.salah)}>Batalkan</button>{/if}
              {/if}
            </div>
          {/if}
        </li>
      {/each}
    </ul>
  {/if}
</main>

{#if hapus}
  <Dialog judul="Hapus {hapus.nama}?" tutup={() => { hapus = null }}>
    <p>Transkrip, daftar klip, dan suntingannya ikut terhapus. Video asli dan MP4 yang sudah diekspor tetap ada.</p>
    {#snippet kaki()}
      <button class="tbl" onclick={() => { hapus = null }}>Batal</button>
      <button class="tbl utama" onclick={buang}>Hapus</button>
    {/snippet}
  </Dialog>
{/if}

<style>
  main { width: min(1180px, 100% - 64px); margin: 26px auto 80px; display: grid; gap: 44px; }
  .impor { display: grid; gap: 18px; }
  h1 { font-size: 44px; }
  form { display: grid; grid-template-columns: auto auto 1fr 172px auto; gap: 12px; align-items: center; }
  .salah { color: var(--merah); font-weight: 600; }
  ul { list-style: none; margin: 0; padding: 0; display: grid; gap: 30px; }
  .film { display: block; text-decoration: none; transition: translate 0.15s; }
  a.film:hover { translate: 0 -2px; }
  .atas { display: flex; justify-content: space-between; gap: 20px; padding: 0 14px 5px; }
  .nama { overflow: hidden; text-overflow: ellipsis; white-space: nowrap; font-size: 14px; }
  .bingkai { display: grid; grid-template-columns: repeat(7, 1fr); gap: 5px; padding: 0 5px; }
  .bingkai img { width: 100%; aspect-ratio: 16 / 9; object-fit: cover; border-radius: 2px; background: var(--film2); display: block; }
  .ket { display: flex; gap: 18px; align-items: center; padding: 8px 2px 0; }
  .ket .tbl { margin-left: auto; }
  .proses { display: grid; grid-template-columns: 1fr auto auto; gap: 10px 12px; align-items: center; padding-inline: 16px; }
  .proses .atas { grid-column: 1 / -1; padding: 0; }
  .proses .bar { grid-row: 3; grid-column: 1 / -1; }
  .kosong { padding: 60px 40px; }
  .kosong p { max-width: 52ch; margin: auto; text-align: center; text-wrap: balance; }
</style>
