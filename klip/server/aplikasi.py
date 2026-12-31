"""API lokal SekaliKlip. Browser hanya mengirim nomor proyek dan klip, tidak pernah jalur berkas,

kecuali pada `POST /api/proyek` yang memang bertugas mengimpor video pilihan pengguna.
"""

from __future__ import annotations

import asyncio
import importlib.util
import json
import math
import os
import re
import subprocess
import sys
import threading
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated, Literal
from urllib.parse import urlsplit

from fastapi import FastAPI, Query, Request, Response
from fastapi import Path as Jalur
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from pydantic import BaseModel, Field

from klip import __version__
from klip.caption import CAPTION_POSITIONS, FONTS_DIR, PRESETS
from klip.dokumen import MIN_CLIP_S, ClipDoc, DocError, compile_clip, extend_doc, new_doc
from klip.media import MediaInfo
from klip.naskah import build_sentences
from klip.proyek import Transcript
from klip.render import LAYOUTS
from klip.server.antrean import Antrean
from klip.server.gudang import Gudang, KonflikError
from klip.server.keamanan import Penjaga
from klip.youtube import YoutubeError, parse_url

ROOT = Path(__file__).resolve().parents[2]
WEB = ROOT / "web" / "dist"
AKHIRAN_VIDEO = {".mp4", ".mkv", ".webm", ".mov", ".m4v", ".avi", ".ts", ".mts", ".m2ts", ".flv",
                 ".wmv", ".mpg", ".mpeg"}
BANTALAN_S = 10.0  # rentang tambahan di kiri-kanan klip yang ikut dianalisis
MAKS_KLIP_S = 600.0
FON = {p.name for p in FONTS_DIR.iterdir() if p.suffix in (".ttf", ".otf")}
_MILIK_SERVER = ("plan", "silences", "analysis_start_s", "analysis_end_s")

Id = Annotated[str, Jalur(pattern=r"^[0-9a-f]{12}$")]


class SalahError(Exception):
    def __init__(self, status: int, pesan: str) -> None:
        self.status, self.pesan = status, pesan


class Impor(BaseModel):
    sumber: str = Field(min_length=1, max_length=2000)
    bahasa: Literal["id", "en", "ja"] | None = None


class Cari(BaseModel):
    jumlah: int | None = Field(None, ge=1, le=30)
    min_s: float = Field(20, ge=5, le=300)
    maks_s: float = Field(90, ge=10, le=300)
    kriteria: str = Field("", max_length=400)


class Rentang(BaseModel):
    mulai: float = Field(ge=0, allow_inf_nan=False)
    selesai: float = Field(gt=0, allow_inf_nan=False)


class Simpan(BaseModel):
    revisi: int
    dok: dict


class Judul(BaseModel):
    judul: str = Field(max_length=200)


class Llm(BaseModel):
    jenis: Literal["lokal", "awan"]
    alamat: str = Field("", max_length=300)
    model: str = Field("", max_length=200)
    kunci: str | None = Field(None, max_length=400)


class Pengaturan(BaseModel):
    llm: Llm


def _periksa_sumber(mentah: str) -> tuple[str, str]:
    """Kembalikan `(sumber, nama)`; hanya berkas video lokal atau tautan YouTube."""
    s = mentah.strip().strip('"').strip()
    if re.match(r"(?i)https?://", s):
        try:
            vid = parse_url(s)
        except YoutubeError as exc:
            raise SalahError(422, str(exc)) from None
        if importlib.util.find_spec("yt_dlp") is None:
            raise SalahError(422, "Impor YouTube belum dipasang. "
                                  "Jalankan: uv sync --extra youtube")
        return f"https://www.youtube.com/watch?v={vid}", "Video YouTube"
    if s.startswith(("\\\\", "//")):
        raise SalahError(422, "Berkas di jaringan belum didukung. Salin dulu ke komputer ini.")
    p = Path(s)
    try:
        if not s or "\0" in s or not p.is_absolute():
            raise SalahError(422, "Tulis lokasi lengkap videonya, misalnya C:\\Video\\obrolan.mp4.")
        if not p.is_file():
            raise SalahError(422, f"Berkas tidak ditemukan: {s}")
    except (OSError, ValueError):
        raise SalahError(422, "Lokasi berkas tidak sah.") from None
    if p.suffix.lower() not in AKHIRAN_VIDEO:
        raise SalahError(422, f"Jenis berkas {p.suffix or 'ini'} bukan video yang didukung.")
    return str(p), p.stem


def _periksa_alamat(alamat: str) -> str:
    u = urlsplit(alamat.strip())
    lokal = u.hostname in ("127.0.0.1", "localhost", "::1")
    if not u.hostname or not (u.scheme == "https" or (u.scheme == "http" and lokal)):
        raise SalahError(422, "Alamat layanan harus diawali https://")
    return alamat.strip().rstrip("/")


def _warna_css(bgr: str) -> str:
    """`&HAABBGGRR` milik ASS menjadi `#RRGGBB`."""
    h = bgr.removeprefix("&H").rstrip("&").zfill(8)
    return f"#{h[6:8]}{h[4:6]}{h[2:4]}"


def _ringkas_pekerjaan(j: dict) -> dict:
    return {k: v for k, v in j.items() if k != "param"}


def _ringkas_klip(k: dict) -> dict:
    d = {n: k[n] for n in ("id", "proyek_id", "judul", "alasan", "nilai", "mulai", "selesai",
                           "revisi", "hasil")}
    d["siap"] = bool(k["siap"] if "siap" in k else k["dok"])
    d["hasil_terbaru"] = k["hasil"] is not None and k["hasil_revisi"] == k["revisi"]
    return d


def _ringkas_proyek(p: dict) -> dict:
    info, r = p["info"], p["ringkasan"] or {}
    d = {n: p[n] for n in ("id", "nama", "sumber", "dibuat", "diubah")}
    d |= {"siap": bool(p["siap"]), "jumlah_klip": p.get("jumlah_klip"),
          "jumlah_hasil": p.get("jumlah_hasil"), "peringatan": r.get("peringatan") or [],
          "kata": r.get("kata"), "bahasa": r.get("bahasa")}
    if info:
        m = MediaInfo.from_dict(info)
        d |= {"durasi": m.duration_s, "lebar": m.display_width, "tinggi": m.display_height,
              "sumber_ada": Path(m.path).exists()}
    return d


def _pengaturan_umum(g: Gudang) -> dict:
    llm = g.pengaturan().get("llm") or {"jenis": "lokal"}
    return {"llm": {"jenis": llm["jenis"], "alamat": llm.get("alamat", ""),
                    "model": llm.get("model", ""), "ada_kunci": bool(llm.get("kunci"))}}


class Siaran:
    """Sebarkan kabar dari utas antrean ke semua halaman yang terbuka."""

    def __init__(self) -> None:
        self.loop: asyncio.AbstractEventLoop | None = None
        self._pendengar: set[asyncio.Queue] = set()

    def kirim(self, kabar: dict | None) -> None:
        if self.loop is not None and not self.loop.is_closed():
            self.loop.call_soon_threadsafe(self._bagikan, kabar)

    def _bagikan(self, kabar: dict | None) -> None:
        for q in list(self._pendengar):
            q.put_nowait(kabar)

    async def dengar(self):
        q: asyncio.Queue = asyncio.Queue()
        self._pendengar.add(q)
        try:
            yield ": tersambung\n\n"
            while True:
                try:
                    kabar = await asyncio.wait_for(q.get(), timeout=15)
                except TimeoutError:
                    yield ": masih di sini\n\n"
                    continue
                if kabar is None:
                    return
                yield f"data: {json.dumps(kabar, ensure_ascii=False)}\n\n"
        finally:
            self._pendengar.discard(q)


def buat_aplikasi(
    data: Path, web: Path = WEB, port: int = 8765, jalankan_antrean: bool = True
) -> FastAPI:
    g = Gudang(data)
    antrean = Antrean(g)
    siaran = Siaran()
    kunci_gambar = threading.Semaphore(3)

    def kabari_proyek(pid: str) -> None:
        siaran.kirim({"jenis": "proyek", "id": pid})

    def lingkungan(job: dict) -> dict[str, str]:
        llm = g.pengaturan().get("llm") or {}
        if job["jenis"] == "cari" and llm.get("jenis") == "awan" and llm.get("kunci"):
            return {"KLIP_LLM_KEY": llm["kunci"]}
        return {}

    def ambil_proyek(pid: str) -> dict:
        p = g.proyek(pid)
        if p is None:
            raise SalahError(404, "Proyek ini tidak ada atau sudah dihapus.")
        return p

    def ambil_klip(kid: str) -> dict:
        k = g.klip(kid)
        if k is None:
            raise SalahError(404, "Klip ini tidak ada atau sudah dihapus.")
        return k

    def transkrip(pid: str) -> Transcript:
        try:
            return Transcript.from_dict(
                json.loads((g.folder(pid) / "transkrip.json").read_text("utf-8")))
        except FileNotFoundError:
            raise SalahError(409, "Transkrip video ini belum siap.") from None

    def gabung(k: dict, dok: dict | None = None) -> ClipDoc:
        """Satukan bagian yang boleh disunting browser dengan hasil analisis milik server."""
        a = k["analisis"]
        if a is None or k["dok"] is None:
            raise SalahError(409, "Klip ini belum disiapkan.")
        isi = {n: v for n, v in (dok if dok is not None else k["dok"]).items()
               if n not in _MILIK_SERVER}
        return ClipDoc.from_dict(isi | {
            "plan": a["rencana"], "silences": a["jeda"],
            "analysis_start_s": a["awal"], "analysis_end_s": a["akhir"],
        })

    def simpanan(doc: ClipDoc) -> dict:
        return {n: v for n, v in doc.to_dict().items() if n not in _MILIK_SERVER}

    def terapkan(job: dict, h: dict) -> None:
        """Catat hasil pekerja ke basis data."""
        pid, kid, param = job["proyek_id"], job["klip_id"], job["param"]
        if job["jenis"] == "impor":
            ubah = {"info": h["info"], "sumber": h["sumber"], "siap": 1,
                    "ringkasan": {n: h[n] for n in ("kata", "kalimat", "bahasa")}}
            if h.get("nama"):
                ubah["nama"] = h["nama"][:200]
            g.ubah_proyek(pid, **ubah)
        elif job["jenis"] == "cari":
            g.hapus_klip_belum_disentuh(pid)
            g.tambah_klip(pid, h["klip"])
            r = ambil_proyek(pid)["ringkasan"] or {}
            g.ubah_proyek(pid, ringkasan=r | {"peringatan": h["peringatan"]})
        elif job["jenis"] == "analisis":
            _terapkan_analisis(pid, kid, param, h)
        elif job["jenis"] == "ekspor" and g.klip(kid) is not None:
            g.ubah_klip(kid, hasil=h["berkas"], hasil_revisi=h["revisi"])
        kabari_proyek(pid)
        if kid:
            siaran.kirim({"jenis": "klip", "id": kid})

    def _terapkan_analisis(pid: str, kid: str, param: dict, h: dict) -> None:
        tr = transkrip(pid)
        rentang = (h["awal"], h["akhir"])
        while (k := g.klip(kid)) is not None:
            mulai = max(rentang[0], float(param.get("mulai", k["mulai"])))
            selesai = min(rentang[1], float(param.get("selesai", k["selesai"])))
            if k["dok"] is None:
                doc = new_doc(tr, mulai, selesai, rentang)
                doc.style = g.pengaturan().get("gaya", doc.style)
            else:
                doc = extend_doc(gabung(k), tr, mulai, selesai, rentang)
            try:
                g.simpan_dok(kid, simpanan(doc), k["revisi"], analisis=h, mulai=mulai,
                             selesai=selesai)
                return
            except KonflikError:
                continue  # pengguna menyimpan suntingan tepat saat ini; pakai yang terbaru

    antrean.saat_hasil = terapkan
    antrean.saat_kabar = lambda k: siaran.kirim(
        k | {"pekerjaan": _ringkas_pekerjaan(k["pekerjaan"])} if "pekerjaan" in k else k)
    antrean.tambahan_env = lingkungan

    @asynccontextmanager
    async def hidup(_app: FastAPI):
        siaran.loop = asyncio.get_running_loop()
        if jalankan_antrean:
            antrean.mulai()
        yield
        siaran.kirim(None)
        await asyncio.to_thread(antrean.berhenti)
        g.tutup()

    app = FastAPI(lifespan=hidup, docs_url=None, redoc_url=None, openapi_url=None)
    app.state.gudang, app.state.antrean, app.state.terapkan = g, antrean, terapkan
    app.state.siaran = siaran
    app.add_middleware(Penjaga, port=port)

    @app.exception_handler(SalahError)
    async def _salah(_r: Request, exc: SalahError) -> JSONResponse:
        return JSONResponse({"pesan": exc.pesan}, exc.status)

    @app.exception_handler(DocError)
    async def _dok(_r: Request, exc: DocError) -> JSONResponse:
        return JSONResponse({"pesan": str(exc)}, 422)

    @app.exception_handler(KonflikError)
    async def _konflik(_r: Request, exc: KonflikError) -> JSONResponse:
        return JSONResponse({"pesan": str(exc)}, 409)

    @app.exception_handler(RequestValidationError)
    async def _isian(_r: Request, exc: RequestValidationError) -> JSONResponse:
        di_alamat = any(e["loc"][0] == "path" for e in exc.errors())
        nama = ", ".join(str(e["loc"][-1]) for e in exc.errors()[:3])
        return JSONResponse(
            {"pesan": "Tidak ditemukan." if di_alamat else f"Isian tidak sah: {nama}."},
            404 if di_alamat else 422)

    # Keadaan umum

    @app.get("/api/status")
    def status() -> dict:
        return {
            "versi": __version__,
            "pekerjaan": [_ringkas_pekerjaan(antrean.keadaan(j["id"]))
                          for j in g.pekerjaan_terakhir()],
            "gaya": [{"nama": p.name, "keterangan": p.description, "fon": p.font_file,
                      "kapital": p.uppercase, "warna": _warna_css(p.primary_bgr),
                      "aktif": _warna_css(p.active_bgr), "garis": _warna_css(p.outline_bgr),
                      "kotak": p.border_style != 1, "per_kata": p.mode == "kata"}
                     for p in PRESETS.values()],
            "fon": sorted(FON),
            "posisi": ["auto", *CAPTION_POSITIONS],
            "tata_letak": list(LAYOUTS),
            "youtube": importlib.util.find_spec("yt_dlp") is not None,
            **_pengaturan_umum(g),
        }

    @app.get("/api/peristiwa")
    async def peristiwa() -> StreamingResponse:
        return StreamingResponse(siaran.dengar(), media_type="text/event-stream",
                                 headers={"Cache-Control": "no-store"})

    @app.get("/api/fon/{nama}")
    def fon(nama: str) -> FileResponse:
        if nama not in FON:
            raise SalahError(404, "Huruf ini tidak ada.")
        return FileResponse(FONTS_DIR / nama, media_type="font/sfnt",
                            headers={"Cache-Control": "private, max-age=86400"})

    @app.get("/api/pengaturan")
    def baca_pengaturan() -> dict:
        return _pengaturan_umum(g)

    @app.put("/api/pengaturan")
    def ubah_pengaturan(isi: Pengaturan) -> dict:
        baru = isi.llm.model_dump(exclude={"kunci"})
        lama = g.pengaturan().get("llm") or {}
        if baru["jenis"] == "awan":
            baru["alamat"] = _periksa_alamat(baru["alamat"])
            if not baru["model"].strip():
                raise SalahError(422, "Nama model belum diisi.")
        elif lama:
            baru |= {n: lama.get(n, "") for n in ("alamat", "model")}
        if isi.llm.kunci:
            baru["kunci"] = isi.llm.kunci.strip()
        elif isi.llm.kunci is None and lama.get("alamat") == baru["alamat"] and lama.get("kunci"):
            baru["kunci"] = lama["kunci"]
        g.atur(llm=baru)
        return _pengaturan_umum(g)

    @app.post("/api/pilih-berkas")
    def pilih_berkas() -> dict:
        r = subprocess.run([sys.executable, "-X", "utf8", "-m", "klip.server.pilih"],
                           capture_output=True, text=True, encoding="utf-8")
        if r.returncode != 0:
            raise SalahError(500, "Jendela pemilih berkas tidak bisa dibuka. "
                                  "Tempel saja lokasi videonya.")
        return {"berkas": r.stdout.strip() or None}

    # Proyek

    @app.get("/api/proyek")
    def daftar_proyek() -> list[dict]:
        return [_ringkas_proyek(p) for p in g.daftar_proyek()]

    @app.post("/api/proyek", status_code=201)
    def buat_proyek(isi: Impor, res: Response) -> dict:
        sumber, nama = _periksa_sumber(isi.sumber)
        for p in g.daftar_proyek():
            if p["sumber"] == sumber:
                res.status_code = 200
                return _ringkas_proyek(p)
        p = g.buat_proyek(nama, sumber)
        antrean.tambah("impor", p["id"], param={"bahasa": isi.bahasa})
        return _ringkas_proyek(p)

    @app.get("/api/proyek/{pid}")
    def baca_proyek(pid: Id) -> dict:
        return _ringkas_proyek(ambil_proyek(pid)) | {
            "klip": [_ringkas_klip(k) for k in g.daftar_klip(pid)]}

    @app.patch("/api/proyek/{pid}")
    def ubah_proyek(pid: Id, isi: Judul) -> dict:
        ambil_proyek(pid)
        if not isi.judul.strip():
            raise SalahError(422, "Nama proyek tidak boleh kosong.")
        g.ubah_proyek(pid, nama=isi.judul.strip())
        return _ringkas_proyek(ambil_proyek(pid))

    @app.delete("/api/proyek/{pid}", status_code=204)
    def hapus_proyek(pid: Id) -> None:
        ambil_proyek(pid)
        antrean.batal_proyek(pid)
        g.hapus_proyek(pid)
        kabari_proyek(pid)

    @app.get("/api/proyek/{pid}/transkrip")
    def baca_transkrip(pid: Id) -> dict:
        ambil_proyek(pid)
        tr = transkrip(pid)
        return {"bahasa": tr.language, "kalimat": [
            [round(s.start_s, 2), round(s.end_s, 2), s.text] for s in build_sentences(tr)]}

    def berkas_proyek(pid: str, nama: str, jenis: str) -> FileResponse:
        ambil_proyek(pid)
        p = g.folder(pid) / nama
        if not p.is_file():
            raise SalahError(404, "Berkas ini belum dibuat.")
        return FileResponse(p, media_type=jenis, headers={"Cache-Control": "private, max-age=60"})

    @app.get("/api/proyek/{pid}/video")
    def video(pid: Id) -> FileResponse:
        return berkas_proyek(pid, "proksi.mp4", "video/mp4")

    @app.get("/api/proyek/{pid}/sampul")
    def sampul(pid: Id) -> FileResponse:
        return berkas_proyek(pid, "sampul.jpg", "image/jpeg")

    @app.get("/api/proyek/{pid}/gelombang")
    def gelombang(pid: Id) -> FileResponse:
        return berkas_proyek(pid, "gelombang.bin", "application/octet-stream")

    @app.get("/api/proyek/{pid}/gambar")
    def gambar(pid: Id, t: Annotated[float, Query(ge=0, le=1e6, allow_inf_nan=False)]):
        ambil_proyek(pid)
        folder = g.folder(pid) / "gambar"
        nama = f"{math.floor(t * 2)}.jpg"
        if not (folder / nama).exists():
            folder.mkdir(exist_ok=True)
            sementara = folder / f".{nama}.{threading.get_ident()}.jpg"
            with kunci_gambar:
                subprocess.run(
                    ["ffmpeg", "-nostdin", "-y", "-v", "error", "-ss", f"{math.floor(t * 2) / 2}",
                     "-i", str(g.folder(pid) / "proksi.mp4"), "-frames:v", "1", "-vf",
                     "scale=-2:270", "-q:v", "5", str(sementara)], capture_output=True)
            if not sementara.exists():
                raise SalahError(404, "Gambar di waktu ini tidak ada.")
            os.replace(sementara, folder / nama)
        return FileResponse(folder / nama, media_type="image/jpeg",
                            headers={"Cache-Control": "private, max-age=86400"})

    @app.post("/api/proyek/{pid}/cari", status_code=202)
    def cari(pid: Id, isi: Cari) -> dict:
        if not ambil_proyek(pid)["siap"]:
            raise SalahError(409, "Tunggu impor videonya selesai dulu.")
        if isi.maks_s < isi.min_s + 5:
            raise SalahError(422, "Durasi terpanjang harus lebih besar dari yang terpendek.")
        return _ringkas_pekerjaan(antrean.tambah("cari", pid, param=isi.model_dump()))

    @app.post("/api/proyek/{pid}/klip", status_code=201)
    def buat_klip(pid: Id, isi: Rentang) -> dict:
        p = ambil_proyek(pid)
        if not p["siap"]:
            raise SalahError(409, "Tunggu impor videonya selesai dulu.")
        selesai = min(isi.selesai, p["info"]["duration_s"])
        _periksa_rentang(isi.mulai, selesai)
        kata = [w.text for w in transkrip(pid).words
                if w.start_s >= isi.mulai - 0.05 and w.start_s < selesai][:7]
        (k,) = g.tambah_klip(pid, [{
            "judul": " ".join(kata).strip(" .,") or "Klip baru", "alasan": "", "nilai": None,
            "mulai": isi.mulai, "selesai": selesai}])
        kabari_proyek(pid)
        return _ringkas_klip(k)

    # Klip

    def _periksa_rentang(mulai: float, selesai: float) -> None:
        if selesai - mulai < MIN_CLIP_S:
            raise SalahError(422, "Klip terlalu pendek.")
        if selesai - mulai > MAKS_KLIP_S:
            raise SalahError(422, f"Klip paling panjang {MAKS_KLIP_S / 60:g} menit.")

    def _pratinjau(k: dict, doc: ClipDoc) -> dict:
        info = MediaInfo.from_dict(ambil_proyek(k["proyek_id"])["info"])
        return compile_clip(doc, info).preview

    @app.get("/api/klip/{kid}")
    def baca_klip(kid: Id) -> dict:
        k = ambil_klip(kid)
        d = _ringkas_klip(k)
        if k["dok"] is not None:
            a = k["analisis"]
            d |= {"dok": k["dok"], "jeda": a["jeda"], "lembar": a["lembar"],
                  "analisis": [a["awal"], a["akhir"]], "pratinjau": _pratinjau(k, gabung(k))}
        return d

    @app.post("/api/klip/{kid}/siapkan", status_code=202)
    def siapkan(kid: Id, isi: Rentang | None = None) -> dict:
        k = ambil_klip(kid)
        durasi = ambil_proyek(k["proyek_id"])["info"]["duration_s"]
        mulai, selesai = (isi.mulai, isi.selesai) if isi else (k["mulai"], k["selesai"])
        selesai = min(selesai, durasi)
        _periksa_rentang(mulai, selesai)
        param = {"awal": max(0.0, mulai - BANTALAN_S), "akhir": min(durasi, selesai + BANTALAN_S)}
        if isi:
            param |= {"mulai": mulai, "selesai": selesai}
        return _ringkas_pekerjaan(antrean.tambah("analisis", k["proyek_id"], kid, param))

    @app.put("/api/klip/{kid}")
    def simpan(kid: Id, isi: Simpan) -> dict:
        k = ambil_klip(kid)
        if isi.revisi != k["revisi"]:
            raise KonflikError("Klip ini sudah berubah di jendela lain. Muat ulang halamannya.")
        doc = gabung(k, isi.dok)
        pratinjau = _pratinjau(k, doc)
        revisi = g.simpan_dok(kid, simpanan(doc), isi.revisi, mulai=doc.start_s,
                              selesai=doc.end_s)
        if doc.style != k["dok"].get("style"):
            g.atur(gaya=doc.style)
        return {"revisi": revisi, "pratinjau": pratinjau}

    @app.patch("/api/klip/{kid}")
    def ubah_klip(kid: Id, isi: Judul) -> dict:
        ambil_klip(kid)
        if not isi.judul.strip():
            raise SalahError(422, "Judul klip tidak boleh kosong.")
        g.ubah_klip(kid, judul=isi.judul.strip())
        return _ringkas_klip(ambil_klip(kid))

    @app.delete("/api/klip/{kid}", status_code=204)
    def hapus_klip(kid: Id) -> None:
        k = ambil_klip(kid)
        for j in g.pekerjaan_aktif():
            if j["klip_id"] == kid:
                antrean.batal(j["id"])
        g.hapus_klip(kid)
        kabari_proyek(k["proyek_id"])

    @app.get("/api/klip/{kid}/lembar")
    def lembar(kid: Id) -> FileResponse:
        k = ambil_klip(kid)
        if k["analisis"] is None:
            raise SalahError(404, "Lembar film belum dibuat.")
        return berkas_proyek(k["proyek_id"], k["analisis"]["lembar"]["berkas"], "image/jpeg")

    @app.post("/api/klip/{kid}/ekspor", status_code=202)
    def ekspor(kid: Id) -> dict:
        k = ambil_klip(kid)
        param = {"dok": gabung(k).to_dict(), "judul": k["judul"], "revisi": k["revisi"],
                 "lama": k["hasil"]}
        return _ringkas_pekerjaan(antrean.tambah("ekspor", k["proyek_id"], kid, param))

    def _hasil(kid: str) -> Path:
        k = ambil_klip(kid)
        if not k["hasil"] or not (g.hasil / k["hasil"]).is_file():
            raise SalahError(404, "Hasil ekspor tidak ditemukan. Ekspor lagi klip ini.")
        return g.hasil / k["hasil"]

    @app.get("/api/klip/{kid}/hasil")
    def hasil(kid: Id, unduh: bool = False) -> FileResponse:
        p = _hasil(kid)
        return FileResponse(p, media_type="video/mp4", filename=p.name if unduh else None,
                            headers={"Cache-Control": "no-cache"})

    @app.post("/api/klip/{kid}/buka-folder", status_code=204)
    def buka_folder(kid: Id) -> None:
        p = _hasil(kid)
        if os.name == "nt":
            subprocess.Popen(f'explorer /select,"{p}"')
        else:
            subprocess.Popen(["open", "-R", str(p)] if sys.platform == "darwin"
                             else ["xdg-open", str(p.parent)])

    # Pekerjaan

    @app.post("/api/pekerjaan/{jid}/batal", status_code=202)
    def batal(jid: int) -> dict:
        if not antrean.batal(jid):
            raise SalahError(409, "Pekerjaan ini sudah selesai.")
        return {"id": jid}

    @app.post("/api/pekerjaan/{jid}/ulang", status_code=202)
    def ulang(jid: int) -> dict:
        j = antrean.ulang(jid)
        if j is None:
            raise SalahError(409, "Pekerjaan ini tidak bisa diulang.")
        return _ringkas_pekerjaan(j)

    @app.api_route("/api/{_sisa:path}", methods=["GET", "POST", "PUT", "PATCH", "DELETE"])
    def tidak_ada(_sisa: str) -> None:
        raise SalahError(404, "Tidak ditemukan.")

    # Halaman web

    dasar = web.resolve()

    @app.get("/{jalur:path}")
    def halaman(jalur: str) -> FileResponse:
        p = (dasar / jalur).resolve()
        if jalur and p.is_relative_to(dasar) and p.is_file():
            tetap = jalur.startswith("assets/")
            return FileResponse(p, headers={
                "Cache-Control": "public, max-age=31536000, immutable" if tetap else "no-cache"})
        if not re.fullmatch(r"(?:proyek|klip)/[0-9a-z]+|", jalur):
            raise SalahError(404, "Tidak ditemukan.")
        if not (dasar / "index.html").is_file():
            raise SalahError(503, "Tampilan web belum dibangun. Jalankan: npm --prefix web ci, "
                                  "lalu npm --prefix web run build")
        return FileResponse(dasar / "index.html", headers={"Cache-Control": "no-cache"})

    return app
