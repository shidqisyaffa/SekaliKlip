<script lang="ts">
  import { onMount } from 'svelte'
  import Atas from './bagian/Atas.svelte'
  import Beranda from './halaman/Beranda.svelte'
  import Klip from './halaman/Klip.svelte'
  import Proyek from './halaman/Proyek.svelte'
  import { keadaan, pesan, rute } from './lib/keadaan.svelte'

  let galat = $state<string | null>(null)
  onMount(() => { keadaan.mulai().catch((e) => { galat = e.message }) })
  const bagian = $derived(rute.jalur.split('/').filter(Boolean))
</script>

<svg width="0" height="0" style="position:absolute" aria-hidden="true">
  <filter id="lilin" x="-10%" y="-10%" width="120%" height="120%">
    <feTurbulence type="fractalNoise" baseFrequency="0.9" numOctaves="2" seed="4" result="n" />
    <feDisplacementMap in="SourceGraphic" in2="n" scale="2.6" />
  </filter>
</svg>

{#if keadaan.putus}
  <p class="putus" role="alert">Sambungan ke aplikasi terputus. Pastikan SekaliKlip masih berjalan; halaman ini menyambung sendiri.</p>
{/if}
{#if galat}
  <main class="kosong"><h1>Aplikasinya belum menjawab</h1><p>{galat}</p>
    <button class="tbl" onclick={() => location.reload()}>Coba lagi</button></main>
{:else if keadaan.status}
  {#if bagian[0] === 'klip' && bagian[1]}
    {#key bagian[1]}<Klip id={bagian[1]} />{/key}
  {:else}
    <Atas />
    {#if bagian[0] === 'proyek' && bagian[1]}
      {#key bagian[1]}<Proyek id={bagian[1]} />{/key}
    {:else}
      <Beranda />
    {/if}
  {/if}
{/if}

<div class="pesan" role="status" aria-live="polite">
  {#each pesan.daftar as p (p.id)}
    <div class={p.jenis}><span>{p.teks}</span>
      <button onclick={() => pesan.tutup(p.id)} aria-label="Tutup pesan">×</button></div>
  {/each}
</div>

<style>
  .putus { background: var(--merah); color: #fff; padding: 8px 20px; font-weight: 600; }
  .kosong { margin: auto; display: grid; gap: 14px; justify-items: start; padding: 40px; }
  .pesan { position: fixed; left: 50%; bottom: 22px; translate: -50% 0; display: grid; gap: 8px; z-index: 50; width: max-content; max-width: 640px; }
  .pesan > div { display: flex; gap: 14px; align-items: start; background: var(--film); color: #f4f5f1; padding: 11px 14px; border-radius: 6px; box-shadow: 0 12px 30px -10px rgb(23 24 27 / 0.7); }
  .pesan > .salah { background: #8f1c05; }
  .pesan button { border: 0; background: none; color: inherit; font-size: 20px; line-height: 1; cursor: pointer; padding: 0 2px; }
</style>
