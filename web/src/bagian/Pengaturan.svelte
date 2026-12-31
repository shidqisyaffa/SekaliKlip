<script lang="ts">
  import { minta } from '../lib/api'
  import { keadaan, pesan } from '../lib/keadaan.svelte'
  import Dialog from './Dialog.svelte'
  import type { Llm } from '../lib/tipe'

  let { tutup }: { tutup: () => void } = $props()
  const awal = keadaan.status!.llm
  let jenis = $state(awal.jenis)
  let alamat = $state(awal.alamat)
  let model = $state(awal.model)
  let kunci = $state('')
  let salah = $state<string | null>(null)

  async function simpan() {
    salah = null
    try {
      const r = await minta<{ llm: Llm }>('PUT', '/pengaturan', {
        llm: { jenis, alamat, model, ...(kunci ? { kunci } : {}) },
      })
      keadaan.status = { ...keadaan.status!, llm: r.llm }
      pesan.tampil('Pengaturan tersimpan.')
      tutup()
    } catch (e) { salah = e instanceof Error ? e.message : String(e) }
  }
</script>

<Dialog judul="Pengaturan" {tutup}>
  <fieldset>
    <legend>Model bahasa untuk mencari klip</legend>
    <label><input type="radio" bind:group={jenis} value="lokal" />
      <span><strong>Di komputer ini</strong><small>Qwen3.5-4B. Gratis, tanpa internet, dan transkrip tidak keluar dari komputer.</small></span></label>
    <label><input type="radio" bind:group={jenis} value="awan" />
      <span><strong>Layanan lain</strong><small>API bergaya OpenAI. Teks transkrip video akan dikirim ke layanan itu.</small></span></label>
  </fieldset>
  {#if jenis === 'awan'}
    <label class="baris">Alamat layanan<input class="isian" bind:value={alamat} placeholder="https://api.contoh.com/v1" spellcheck="false" /></label>
    <label class="baris">Nama model<input class="isian" bind:value={model} spellcheck="false" /></label>
    <label class="baris">Kunci API
      <input class="isian" type="password" bind:value={kunci} autocomplete="off" placeholder={awal.ada_kunci ? 'Sudah tersimpan. Isi hanya untuk mengganti.' : ''} />
      <small>Disimpan di folder data aplikasi di komputer ini dan tidak pernah ditampilkan lagi.</small></label>
  {/if}
  {#if salah}<p class="salah" role="alert">{salah}</p>{/if}
  <p class="redup versi">SekaliKlip {keadaan.status!.versi}</p>
  {#snippet kaki()}
    <button class="tbl" onclick={tutup}>Batal</button>
    <button class="tbl utama" onclick={simpan}>Simpan</button>
  {/snippet}
</Dialog>

<style>
  fieldset { border: 0; padding: 0; margin: 0; display: grid; gap: 10px; }
  legend { font-weight: 650; padding: 0 0 8px; }
  fieldset label { display: flex; gap: 11px; padding: 11px 13px; border: 1px solid var(--garis); border-radius: 6px; cursor: pointer; background: #fff; }
  fieldset label:has(:checked) { border-color: var(--biru); box-shadow: 0 0 0 1px var(--biru); }
  span { display: grid; gap: 2px; }
  small { color: var(--tinta2); font-size: 13.5px; }
  .salah { color: var(--merah); font-weight: 600; }
  .versi { font-size: 13px; }
</style>
