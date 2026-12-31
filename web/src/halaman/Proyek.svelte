<script lang="ts">
  import { onMount, tick } from 'svelte'
  import { ambil, kirim, minta } from '../lib/api'
  import { keadaan, pesan, rute } from '../lib/keadaan.svelte'
  import type { Klip, Proyek } from '../lib/tipe'
  import { jam, lama } from '../lib/waktu'

  let { id }: { id: string } = $props()
  type Isi = Proyek & { klip: Klip[] }
  let p = $state.raw<Isi | null>(null)
  let galat = $state<string | null>(null)
  let tab = $state<'usulan' | 'naskah'>('usulan')
  let kalimat = $state.raw<[number, number, string][] | null>(null)
  let pilih = $state<[number, number] | null>(null)
  let jumlah = $state('')
  let minS = $state(20)
  let maksS = $state(90)
  let kriteria = $state('')
  let cari = $state('')

  const job = $derived(keadaan.terbaru('cari', id))
  const berjalan = $derived(job && (job.status === 'jalan' || job.status === 'antre') ? job : null)
  const rentang = $derived(pilih && kalimat
    ? [kalimat[Math.min(...pilih)][0], kalimat[Math.max(...pilih)][1]] as const : null)

  const muat = () => ambil<Isi>(`/proyek/${id}`).then((d) => { p = d; document.title = `${d.nama} - SekaliKlip` })
    .catch((e) => { galat = e.message })
  onMount(() => {
    void muat().then(() => { if (p && !p.klip.length && !p.kata) tab = 'naskah' })
    const lepas = keadaan.dengar((k) => { if (k.jenis === 'proyek' && (k.id === id || k.id === '*')) void muat() })
    return () => { lepas(); document.title = 'SekaliKlip' }
  })
  $effect(() => {
    if (tab === 'naskah' && !kalimat && p?.siap) {
      ambil<{ kalimat: [number, number, string][] }>(`/proyek/${id}/transkrip`)
        .then((d) => { kalimat = d.kalimat }).catch(pesan.salah)
    }
  })

  function mulaiCari(e: SubmitEvent) {
    e.preventDefault()
    kirim(`/proyek/${id}/cari`, {
      jumlah: jumlah ? Number(jumlah) : null, min_s: minS, maks_s: maksS, kriteria,
    }).catch(pesan.salah)
  }
  function sunting(e: MouseEvent, k: Klip) {
    if (e.ctrlKey || e.metaKey || e.shiftKey) return
    e.preventDefault()
    rute.ke(`/klip/${k.id}`)
  }
  async function hapus(k: Klip) {
    try { await minta('DELETE', `/klip/${k.id}`); await muat() } catch (e) { pesan.salah(e) }
  }
  function klikKalimat(e: MouseEvent, i: number) {
    pilih = pilih && (e.shiftKey || pilih[0] === pilih[1]) && pilih[0] !== i ? [pilih[0], i] : [i, i]
  }
  async function buat(mulai: number, selesai: number) {
    try {
      const k = await kirim<Klip>(`/proyek/${id}/klip`, { mulai, selesai })
      rute.ke(`/klip/${k.id}`)
    } catch (e) { pesan.salah(e) }
  }
  async function keKlip(k: Klip) {
    tab = 'usulan'
    await tick()
    document.getElementById(`k-${k.id}`)?.scrollIntoView({ block: 'center', behavior: 'smooth' })
    document.querySelector<HTMLElement>(`#k-${k.id} .sunting`)?.focus({ preventScroll: true })
  }
  const cocok = (t: string) => cari.trim() !== '' && t.toLowerCase().includes(cari.trim().toLowerCase())
  const temuan = $derived(kalimat && cari.trim() ? kalimat.filter((k) => cocok(k[2])).length : 0)
  function keTemuan(e: KeyboardEvent) {
    if (e.key !== 'Enter' || !kalimat) return
    const mulai = pilih ? pilih[0] + 1 : 0
    for (let n = 0; n < kalimat.length; n++) {
      const i = (mulai + n) % kalimat.length
      if (!cocok(kalimat[i][2])) continue
      pilih = [i, i]
      document.getElementById(`s-${i}`)?.scrollIntoView({ block: 'center' })
      return
    }
  }
  const gambar = (t: number) => `/api/proyek/${id}/gambar?t=${Math.floor(t * 2) / 2}`
</script>

{#if galat}
  <main class="kosong"><h1>{galat}</h1><button class="tbl" onclick={() => rute.ke('/')}>Ke daftar video</button></main>
{:else if p && !p.siap}
  <main class="kosong"><h1>{p.nama}</h1><p>Video ini masih diimpor. Kemajuannya ada di daftar video.</p>
    <button class="tbl" onclick={() => rute.ke('/')}>Ke daftar video</button></main>
{:else if p}
  <main>
    <div class="judul">
      <h1>{p.nama}</h1>
      <p class="redup">{lama(p.durasi ?? 0)}, {p.lebar}×{p.tinggi}</p>
    </div>

    <div class="film ikhtisar">
      <div class="bingkai" aria-hidden="true">
        {#each { length: 12 } as _, i (i)}<img src={gambar(((i + 0.5) / 12) * (p.durasi ?? 0))} alt="" />{/each}
      </div>
      {#each p.klip as k, i (k.id)}
        <button class="tanda" style:left="{(k.mulai / p.durasi!) * 100}%" style:width="max(10px, {((k.selesai - k.mulai) / p.durasi!) * 100}%)"
          title="{jam(k.mulai)} {k.judul}" aria-label="Ke klip {i + 1}: {k.judul}" onclick={() => keKlip(k)}></button>
      {/each}
      <div class="tepi skala" aria-hidden="true">{#each { length: 7 } as _, i (i)}<span>{jam((i / 6) * (p.durasi ?? 0))}</span>{/each}</div>
    </div>

    <div class="kolom">
      <form class="lembar" onsubmit={mulaiCari}>
        <h2>Cari klip</h2>
        {#if !p.kata}
          <p class="redup">Video ini tidak punya ucapan yang terbaca, jadi pilih sendiri bagiannya.</p>
        {:else}
          <label class="baris">Yang kamu cari
            <textarea rows="3" maxlength="400" bind:value={kriteria} placeholder="Misalnya: momen lucu, atau tips yang bisa langsung dipraktikkan"></textarea></label>
          <div class="dua">
            <label class="baris">Terpendek<span class="satuan"><input class="isian" type="number" min="5" max="300" bind:value={minS} required /> detik</span></label>
            <label class="baris">Terpanjang<span class="satuan"><input class="isian" type="number" min="10" max="300" bind:value={maksS} required /> detik</span></label>
          </div>
          <label class="baris">Jumlah klip<select bind:value={jumlah}>
            <option value="">Sesuaikan panjang video</option>{#each [3, 5, 8, 12, 20] as n (n)}<option value={String(n)}>{n}</option>{/each}</select></label>
          {#if berjalan}
            <div class="maju">
              <p>{berjalan.status === 'antre' ? 'Menunggu giliran' : berjalan.tahap ?? 'Mulai'} <span class="angka">{Math.floor(berjalan.bagian * 100)}%</span></p>
              <div class="bar" role="progressbar" aria-label="Pencarian klip" aria-valuenow={Math.floor(berjalan.bagian * 100)} aria-valuemin="0" aria-valuemax="100"><i style:width="{berjalan.bagian * 100}%"></i></div>
              <button type="button" class="tbl" onclick={() => kirim(`/pekerjaan/${berjalan.id}/batal`).catch(pesan.salah)}>Batalkan</button>
            </div>
          {:else}
            <button class="tbl utama">{p.klip.length ? 'Cari lagi' : 'Cari klip'}</button>
          {/if}
          {#if job?.status === 'gagal'}<p class="salah" role="alert">{job.pesan}</p>{/if}
          <p class="redup kecil">{keadaan.status?.llm.jenis === 'awan'
            ? `Teks transkrip dikirim ke ${keadaan.status.llm.alamat}.`
            : 'Dikerjakan model di komputer ini. Klip yang sudah kamu sunting tidak ikut terganti.'}</p>
        {/if}
      </form>

      <section>
        <div class="tab" role="tablist" aria-label="Cara memilih klip">
          <button role="tab" aria-selected={tab === 'usulan'} onclick={() => { tab = 'usulan' }}>Usulan <span class="angka">{p.klip.length}</span></button>
          <button role="tab" aria-selected={tab === 'naskah'} onclick={() => { tab = 'naskah' }}>Pilih dari naskah</button>
        </div>

        {#if tab === 'usulan'}
          {#each p.peringatan as w (w)}<p class="salah">{w}</p>{/each}
          {#if !p.klip.length}
            <p class="redup hampa">{berjalan ? 'Usulan muncul di sini begitu pencariannya selesai.' : 'Belum ada klip. Tekan Cari klip, atau pilih sendiri kalimatnya dari naskah.'}</p>
          {/if}
          <ol>
            {#each p.klip as k, i (k.id)}
              <li id="k-{k.id}">
                <div class="film cuplik" aria-hidden="true"><img src={gambar(k.mulai + 1)} alt="" loading="lazy" /><img src={gambar((k.mulai + k.selesai) / 2)} alt="" loading="lazy" /></div>
                <div class={['nomor', i === 0 && k.nilai !== null && 'pertama']} aria-hidden="true">{i + 1}</div>
                <div class="teks">
                  <h2>{k.judul}</h2>
                  {#if k.alasan}<p>{k.alasan}</p>{/if}
                  <p class="redup angka">{jam(k.mulai)}–{jam(k.selesai)}, {lama(k.selesai - k.mulai)}{#if k.hasil}<span class="jadi">{k.hasil_terbaru ? 'Sudah diekspor' : 'Berubah sejak ekspor terakhir'}</span>{/if}</p>
                </div>
                <div class="aksi">
                  <a class="tbl sunting" href="/klip/{k.id}" onclick={(e) => sunting(e, k)}>Sunting</a>
                  <button class="tbl kecil polos bahaya" onclick={() => hapus(k)} aria-label="Hapus klip {k.judul}">Hapus</button>
                </div>
              </li>
            {/each}
          </ol>
        {:else if kalimat}
          {#if kalimat.length}
            <div class="alat">
              <p class="redup">Klik kalimat pertama, lalu klik kalimat terakhir.</p>
              <label class="sr" for="cari">Cari di naskah</label>
              <input id="cari" class="isian" type="search" placeholder="Cari kata" bind:value={cari} onkeydown={keTemuan} />
              {#if cari.trim()}<span class="redup angka">{temuan} kalimat</span>{/if}
            </div>
            <div class="naskah lembar">
              {#each kalimat as [a, , teks], i (i)}
                <button id="s-{i}" class={{ pilih: pilih && i >= Math.min(...pilih) && i <= Math.max(...pilih), cocok: cocok(teks) }}
                  aria-pressed={!!pilih && i >= Math.min(...pilih) && i <= Math.max(...pilih)} onclick={(e) => klikKalimat(e, i)}>
                  <span class="angka redup">{jam(a)}</span><span>{teks}</span></button>
              {/each}
            </div>
          {:else}
            <p class="redup hampa">Tidak ada ucapan. Buat klip dari awal video, lalu geser batasnya di meja sunting.</p>
            <button class="tbl utama" onclick={() => buat(0, Math.min(60, p!.durasi!))}>Buat klip dari 60 detik pertama</button>
          {/if}
          {#if rentang}
            <div class="lembar pilihan" role="status">
              <span class="angka"><strong>{jam(rentang[0])}–{jam(rentang[1])}</strong> {lama(rentang[1] - rentang[0])}</span>
              <button class="tbl" onclick={() => { pilih = null }}>Batal pilih</button>
              <button class="tbl utama" onclick={() => buat(Math.max(0, rentang[0] - 0.1), rentang[1] + 0.2)}>Buat klip</button>
            </div>
          {/if}
        {/if}
      </section>
    </div>
  </main>
{/if}

<style>
  main { width: min(1240px, 100% - 64px); margin: 14px auto 90px; display: grid; gap: 26px; }
  .kosong { justify-items: start; margin-top: 60px; gap: 16px; }
  .judul { display: grid; gap: 4px; }
  .ikhtisar .bingkai { display: grid; grid-template-columns: repeat(12, 1fr); gap: 3px; padding: 0 3px; }
  .ikhtisar img { width: 100%; aspect-ratio: 16/9; object-fit: cover; display: block; border-radius: 2px; opacity: 0.62; }
  .skala { display: flex; justify-content: space-between; padding: 4px 6px 0; }
  .tanda { position: absolute; top: 14px; bottom: 34px; border: 3px solid var(--merah-terang); border-radius: 7px; background: rgb(240 70 42 / 0.16); cursor: pointer; padding: 0; filter: url(#lilin); }
  .tanda:hover, .tanda:focus-visible { background: rgb(240 70 42 / 0.42); z-index: 2; }
  .kolom { display: grid; grid-template-columns: 300px 1fr; gap: 34px; align-items: start; }
  form { padding: 18px; display: grid; gap: 15px; position: sticky; top: 18px; }
  .dua { display: grid; grid-template-columns: 1fr 1fr; gap: 12px; }
  .satuan { display: flex; align-items: center; gap: 7px; font-weight: 420; }
  .maju { display: grid; gap: 9px; }
  .kecil { font-size: 13px; }
  .salah { color: var(--merah); font-weight: 600; }
  .tab { display: flex; gap: 26px; border-bottom: 1px solid var(--garis); margin-bottom: 6px; }
  .tab button { border: 0; background: none; padding: 8px 0 10px; font-weight: 650; font-size: 16px; cursor: pointer; color: var(--tinta2); border-bottom: 4px solid transparent; margin-bottom: -2px; }
  .tab [aria-selected='true'] { color: var(--tinta); border-color: var(--merah-terang); }
  .hampa { padding: 26px 0; }
  ol { list-style: none; margin: 0; padding: 0; }
  li { display: grid; grid-template-columns: 232px 46px 1fr auto; gap: 14px; align-items: center; padding: 18px 0; border-bottom: 1px solid var(--garis); }
  .cuplik { display: grid; grid-template-columns: 1fr 1fr; gap: 4px; padding: 17px 4px; }
  .cuplik img { width: 100%; aspect-ratio: 4/3; object-fit: cover; border-radius: 2px; display: block; background: var(--film2); }
  .nomor { font-size: 25px; font-weight: 780; font-stretch: 85%; text-align: center; color: var(--merah); width: 44px; height: 44px; line-height: 42px; }
  .nomor { position: relative; }
  .nomor.pertama::before { content: ''; position: absolute; inset: 0; border: 3.5px solid var(--merah-terang); border-radius: 48% 52% 46% 54% / 52% 46% 54% 48%; filter: url(#lilin); }
  .teks { display: grid; gap: 4px; }
  .teks p { max-width: 68ch; }
  .jadi { color: var(--hijau); font-weight: 650; margin-left: 12px; }
  .aksi { display: grid; gap: 4px; justify-items: stretch; }
  .alat { display: flex; align-items: center; gap: 14px; padding: 12px 0; }
  .alat .isian { width: 210px; margin-left: auto; }
  .naskah { padding: 8px; }
  .naskah button { display: grid; grid-template-columns: 62px 1fr; width: 100%; text-align: left; border: 0; background: none; padding: 7px 10px; border-radius: 4px; cursor: pointer; content-visibility: auto; contain-intrinsic-size: auto 36px; }
  .naskah button:not(.pilih):hover { background: #eceFe8; }
  .naskah .cocok { background: #fdeecb; }
  .naskah .pilih { background: #d9e5fa; box-shadow: inset 4px 0 var(--biru); }
  .pilihan { position: sticky; bottom: 16px; display: flex; gap: 12px; align-items: center; padding: 12px 16px; margin-top: 14px; }
  .pilihan span { margin-right: auto; }
</style>
