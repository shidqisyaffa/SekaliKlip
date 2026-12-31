// Kumpulkan lisensi paket yang ikut terbangun ke klip/web, dijalankan setelah `vite build`.
import { readdirSync, readFileSync, writeFileSync } from 'node:fs'

const paket = ['svelte', 'esm-env', 'jassub', 'abslink', 'lfa-ponyfill', 'throughput',
  '@fontsource-variable/archivo']
const bagian = paket.map((nama) => {
  const folder = `node_modules/${nama}`
  const p = JSON.parse(readFileSync(`${folder}/package.json`, 'utf8'))
  const asal = typeof p.repository === 'string' ? p.repository : p.repository?.url ?? p.homepage ?? ''
  const teks = readdirSync(folder).filter((f) => /^(licen[sc]e|copying)/i.test(f))
    .map((f) => readFileSync(`${folder}/${f}`, 'utf8').replaceAll('\r\n', '\n').trim())
  return `${nama} ${p.version}\nLisensi: ${p.license}\nSumber: ${asal}\n\n${teks.join('\n\n')}`
})
for (const f of readdirSync('lisensi').sort()) bagian.push(readFileSync(`lisensi/${f}`, 'utf8').replaceAll('\r\n', '\n').trim())
writeFileSync('../klip/web/LISENSI.txt',
  'Paket pihak ketiga di dalam halaman SekaliKlip. Kode sumber halaman ini ada di folder web/ dan\n' +
  'bisa dibangun ulang dengan versi JASSUB lain (npm ci, lalu npm run build).\n\n' +
  bagian.join(`\n\n${'='.repeat(80)}\n\n`) + '\n')
