<script lang="ts">
  import type { Kotak } from '../lib/tipe'
  import Dialog from './Dialog.svelte'

  let { gambar, awal, simpan, tutup }: {
    gambar: string; awal: Kotak | null; simpan: (k: Kotak) => void; tutup: () => void
  } = $props()
  // svelte-ignore state_referenced_locally
  let k = $state<Kotak>(awal ? [...awal] : [0.02, 0.62, 0.3, 0.98])
  let bidang: HTMLDivElement
  let seret: { jenis: 'baru' | 'pindah' | 'ujung'; x: number; y: number; k: Kotak } | null = null
  const jepit = (v: number, a = 0, b = 1) => Math.max(a, Math.min(b, v))
  const titik = (e: PointerEvent) => {
    const r = bidang.getBoundingClientRect()
    return [jepit((e.clientX - r.left) / r.width), jepit((e.clientY - r.top) / r.height)]
  }
  function mulai(e: PointerEvent, jenis: 'baru' | 'pindah' | 'ujung') {
    e.preventDefault()
    e.stopPropagation()
    bidang.setPointerCapture(e.pointerId)
    const [x, y] = titik(e)
    seret = { jenis, x, y, k: [...k] }
  }
  function geser(e: PointerEvent) {
    if (!seret) return
    const [x, y] = titik(e)
    const [x0, y0, x1, y1] = seret.k
    if (seret.jenis === 'baru') {
      if (Math.hypot(x - seret.x, y - seret.y) > 0.02) k = [Math.min(x, seret.x), Math.min(y, seret.y), Math.max(x, seret.x), Math.max(y, seret.y)]
    } else if (seret.jenis === 'pindah') {
      const dx = jepit(x - seret.x, -x0, 1 - x1), dy = jepit(y - seret.y, -y0, 1 - y1)
      k = [x0 + dx, y0 + dy, x1 + dx, y1 + dy]
    } else k = [x0, y0, jepit(x, x0 + 0.04), jepit(y, y0 + 0.04)]
  }
  function tombol(e: KeyboardEvent) {
    const arah: Record<string, [number, number]> = { ArrowLeft: [-0.01, 0], ArrowRight: [0.01, 0], ArrowUp: [0, -0.01], ArrowDown: [0, 0.01] }
    const d = arah[e.key]
    if (!d) return
    e.preventDefault()
    if (e.shiftKey) k = [k[0], k[1], jepit(k[2] + d[0], k[0] + 0.04), jepit(k[3] + d[1], k[1] + 0.04)]
    else {
      const dx = jepit(d[0], -k[0], 1 - k[2]), dy = jepit(d[1], -k[1], 1 - k[3])
      k = [k[0] + dx, k[1] + dy, k[2] + dx, k[3] + dy]
    }
  }
  const sah = $derived(k[2] - k[0] >= 0.03 && k[3] - k[1] >= 0.03)
</script>

<Dialog judul="Kotak wajah" {tutup} lebar={860}>
  <p class="redup">Tarik kotak di sekeliling kamera wajah. Bagian ini menjadi panel atas, sisanya menjadi panel bawah.</p>
  <!-- svelte-ignore a11y_no_static_element_interactions -->
  <div class="bidang" bind:this={bidang} onpointerdown={(e) => mulai(e, 'baru')} onpointermove={geser} onpointerup={() => { seret = null }}>
    <img src={gambar} alt="Gambar video saat ini" draggable="false" />
    <!-- svelte-ignore a11y_no_noninteractive_tabindex, a11y_no_noninteractive_element_interactions -->
    <div class="kotak" tabindex="0" role="application" aria-label="Kotak wajah. Panah memindahkan, Shift dan panah mengubah ukuran."
      style:left="{k[0] * 100}%" style:top="{k[1] * 100}%" style:width="{(k[2] - k[0]) * 100}%" style:height="{(k[3] - k[1]) * 100}%"
      onpointerdown={(e) => mulai(e, 'pindah')} onkeydown={tombol}><i onpointerdown={(e) => mulai(e, 'ujung')}></i></div>
  </div>
  {#snippet kaki()}
    <button class="tbl" onclick={tutup}>Batal</button>
    <button class="tbl utama" disabled={!sah} onclick={() => simpan(k.map((v) => Math.round(v * 1e4) / 1e4) as Kotak)}>Pakai kotak ini</button>
  {/snippet}
</Dialog>

<style>
  .bidang { position: relative; touch-action: none; cursor: crosshair; overflow: hidden; border-radius: 4px; }
  img { display: block; width: 100%; user-select: none; }
  .kotak { position: absolute; border: 4px solid var(--merah-terang); border-radius: 5px; box-shadow: 0 0 0 2000px rgb(23 24 27 / 0.45); cursor: move; }
  i { position: absolute; right: -9px; bottom: -9px; width: 18px; height: 18px; background: #fff; border: 4px solid var(--merah-terang); border-radius: 50%; cursor: nwse-resize; }
</style>
