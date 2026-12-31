<script lang="ts">
  import { onMount, type Snippet } from 'svelte'
  let { judul, tutup, children, kaki, lebar = 540 }: {
    judul: string; tutup: () => void; children: Snippet; kaki?: Snippet; lebar?: number
  } = $props()
  let d: HTMLDialogElement
  onMount(() => { d.showModal() })
</script>

<dialog bind:this={d} onclose={tutup} aria-label={judul} style:max-width="min(94vw, {lebar}px)">
  <header><h2>{judul}</h2>
    <button class="tbl kecil polos" onclick={() => d.close()} aria-label="Tutup">✕</button></header>
  <div class="isi">{@render children()}</div>
  {#if kaki}<footer>{@render kaki()}</footer>{/if}
</dialog>

<style>
  header { display: flex; justify-content: space-between; align-items: center; padding: 18px 14px 6px 22px; }
  .isi { padding: 8px 22px 20px; display: grid; gap: 16px; }
  footer { display: flex; justify-content: flex-end; gap: 10px; padding: 14px 22px; border-top: 1px solid var(--garis); }
</style>
