<script lang="ts">
  import { kirim } from '../lib/api'
  import { keadaan, pesan } from '../lib/keadaan.svelte'
  import type { Pekerjaan } from '../lib/tipe'

  const nama = { impor: 'Impor video', cari: 'Cari klip', analisis: 'Siapkan klip', ekspor: 'Ekspor klip' }
  let buka = $state(false)
  const kini = $derived(keadaan.aktif.find((j) => j.status === 'jalan') ?? keadaan.aktif[0])
  const batal = (j: Pekerjaan) => kirim(`/pekerjaan/${j.id}/batal`).catch(pesan.salah)
</script>

<svelte:window onkeydown={(e) => { if (e.key === 'Escape') buka = false }} />
{#if kini}
  <div class="wadah">
    <button class="tbl kecil" aria-expanded={buka} onclick={() => { buka = !buka }}>
      <span class="titik" aria-hidden="true"></span>
      {nama[kini.jenis]} <span class="angka">{Math.floor(kini.bagian * 100)}%</span>
      {#if keadaan.aktif.length > 1}<span class="redup">+{keadaan.aktif.length - 1} antre</span>{/if}
    </button>
    {#if buka}
      <div class="lembar isi">
        {#each keadaan.aktif as j (j.id)}
          <div>
            <p><strong>{nama[j.jenis]}</strong>
              <span class="redup">{j.status === 'antre' ? 'Menunggu giliran' : j.tahap ?? 'Mulai'}</span></p>
            <button class="tbl kecil" onclick={() => batal(j)}>Batalkan</button>
            <div class="bar" role="progressbar" aria-label={nama[j.jenis]} aria-valuenow={Math.floor(j.bagian * 100)} aria-valuemin="0" aria-valuemax="100"><i style:width="{j.bagian * 100}%"></i></div>
          </div>
        {/each}
      </div>
    {/if}
  </div>
{/if}

<style>
  .wadah { position: relative; }
  .titik { width: 9px; height: 9px; border-radius: 50%; background: var(--merah-terang); }
  .isi { position: absolute; right: 0; top: calc(100% + 8px); width: 370px; padding: 6px 16px; z-index: 20; }
  .isi > div { display: grid; grid-template-columns: 1fr auto; gap: 8px 12px; align-items: center; padding: 12px 0; }
  .isi > div + div { border-top: 1px solid var(--garis); }
  .isi p { display: grid; }
  .isi .bar { grid-column: 1 / -1; }
</style>
