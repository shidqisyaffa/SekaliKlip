<script lang="ts">
  import { rute } from '../lib/keadaan.svelte'
  import Antrean from './Antrean.svelte'
  import Pengaturan from './Pengaturan.svelte'
  let buka = $state(false)
  const pulang = (e: MouseEvent) => {
    if (e.ctrlKey || e.metaKey || e.shiftKey) return
    e.preventDefault()
    rute.ke('/')
  }
</script>

<header>
  <a class="merek" href="/" onclick={pulang} aria-label="SekaliKlip, ke daftar video">
    <img src="/ikon.svg" alt="" width="30" height="30" /><span>SekaliKlip</span>
  </a>
  <div class="kanan">
    <Antrean />
    <button class="tbl kecil polos" onclick={() => { buka = true }}>Pengaturan</button>
  </div>
</header>
{#if buka}<Pengaturan tutup={() => { buka = false }} />{/if}

<style>
  header { display: flex; justify-content: space-between; align-items: center; padding: 14px 32px; }
  .merek { display: flex; align-items: center; gap: 10px; text-decoration: none; font-weight: 800; font-stretch: 118%; font-size: 18px; letter-spacing: -0.02em; }
  .kanan { display: flex; gap: 6px; align-items: center; }
</style>
