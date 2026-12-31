<script lang="ts">
  import { keadaan } from '../lib/keadaan.svelte'
  import type { Sunting } from '../lib/sunting.svelte'

  let { s }: { s: Sunting } = $props()
  const nama: Record<string, string> = {
    tegas: 'Tegas', bersih: 'Bersih', poster: 'Poster', sorot: 'Sorot', hangat: 'Hangat', jepang: 'Jepang', minimal: 'Minimal',
  }
  const posisi = [['auto', 'Otomatis'], ['atas', 'Atas'], ['tengah', 'Tengah'], ['bawah', 'Bawah']] as const
  const contoh = (g: { nama: string; kapital: boolean }) => {
    const k = g.nama === 'jepang' ? ['字幕', 'きれい'] : ['sekali', 'klip']
    return g.kapital ? k.map((t) => t.toUpperCase()) : k
  }
</script>

<label class="saklar"><input type="checkbox" checked={s.dok.captions} onchange={(e) => s.atur({ captions: e.currentTarget.checked })} /> Tampilkan caption</label>
<fieldset disabled={!s.dok.captions}>
  <legend>Gaya</legend>
  <div class="daftar">
    {#each keadaan.status!.gaya as g (g.nama)}
      <label class="gaya">
        <input class="sr" type="radio" name="gaya" checked={s.dok.style === g.nama} onchange={() => s.atur({ style: g.nama })} />
        <span class={['contoh', g.kotak && 'kotak']} style:font-family="'klip-{g.nama}'" style:color={g.warna} style:--garis-teks={g.garis} aria-hidden="true">
          <span>{contoh(g)[0]}</span> <span style:color={g.per_kata ? g.aktif : undefined}>{contoh(g)[1]}</span></span>
        <span class="nama">{nama[g.nama] ?? g.nama}</span>
      </label>
    {/each}
  </div>
</fieldset>
<fieldset disabled={!s.dok.captions}>
  <legend>Posisi</legend>
  <div class="ruas">
    {#each posisi as [v, n] (v)}
      <label><input class="sr" type="radio" name="posisi" checked={s.dok.position === v} onchange={() => s.atur({ position: v })} /><span>{n}</span></label>
    {/each}
  </div>
</fieldset>

<style>
  .daftar { display: grid; grid-template-columns: 1fr 1fr; gap: 8px; }
  .gaya { display: grid; cursor: pointer; border-radius: 5px; border: 1px solid var(--garis); overflow: hidden; background: #fff; }
  .gaya:has(:checked) { border-color: var(--biru); box-shadow: 0 0 0 2px var(--biru); }
  .gaya:has(:focus-visible) { outline: 3px solid var(--biru); outline-offset: 3px; }
  .contoh { background: linear-gradient(140deg, #5b6470, #2b2f36); height: 54px; display: flex; align-items: center; justify-content: center; gap: 0.25em; font-size: 18px; line-height: 1; white-space: nowrap; }
  .contoh > span { paint-order: stroke fill; -webkit-text-stroke: 4px var(--garis-teks); }
  .contoh.kotak > span { -webkit-text-stroke: 0; }
  .contoh.kotak { gap: 0; }
  .contoh.kotak > span { background: rgb(0 0 0 / 0.55); padding: 6px 4px; }
  .nama { padding: 5px 9px 6px; font-size: 13.5px; font-weight: 620; }
</style>
