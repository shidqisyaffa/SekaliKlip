"""Fase 0c: Bandingkan render ASS antara JASSUB (libass WASM di browser) dan FFmpeg (libass).

Membuat satu berkas ASS dengan:
- Font sendiri (Montserrat ExtraBold, bukan font sistem)
- Highlight per kata (kuning #FFE026)
- Outline tebal
- Glow (layer belakang dengan \\blur)
- Animasi masuk (\\fad + \\t skala dari 80% ke 100%)

Merender 10 titik waktu tepat pada batas frame 30 fps (1080x1920), mengukur selisih posisi
kata aktif dan keseluruhan teks (target <= 2 px), IoU mask, dan menyimpan gambar berdampingan
di `reports/fase0c/`.
"""

from __future__ import annotations

import base64
import http.server
import io
import json
import mimetypes
import subprocess
import threading
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data" / "bench0c"
REPORTS_DIR = ROOT / "reports" / "fase0c"
FONTS_DIR = ROOT / "assets" / "fonts"
JASSUB_NM = ROOT / "bench" / "jassub_test" / "node_modules"
JASSUB_DIST = JASSUB_NM / "jassub" / "dist"
INDEX_HTML = ROOT / "bench" / "jassub_test" / "index.html"

JS_IMPORT_REWRITES = [
    ("from 'abslink/w3c'", "from '/nm/abslink/adapters/w3c.js'"),
    ('from "abslink/w3c"', 'from "/nm/abslink/adapters/w3c.js"'),
    ("from 'abslink'", "from '/nm/abslink/src/abslink.js'"),
    ('from "abslink"', 'from "/nm/abslink/src/abslink.js"'),
    ("from 'lfa-ponyfill'", "from '/nm/lfa-ponyfill/index.js'"),
    ('from "lfa-ponyfill"', 'from "/nm/lfa-ponyfill/index.js"'),
    ("from 'throughput'", "from '/nm/throughput/index.js'"),
    ('from "throughput"', 'from "/nm/throughput/index.js"'),
    ("import 'rvfc-polyfill'", "import '/nm/rvfc-polyfill/index.js'"),
    ('import "rvfc-polyfill"', 'import "/nm/rvfc-polyfill/index.js"'),
    ("from '../color-conversions'", "from '../color-conversions.js'"),
    ('from "../color-conversions"', 'from "../color-conversions.js"'),
    ("from './abslink'", "from '/nm/abslink/src/abslink.js'"),
    ("from '../src/abslink.js'", "from '/nm/abslink/src/abslink.js'"),
]

W, H = 1080, 1920
FPS = 30
BG_RGB = (0x14, 0x18, 0x24)  # #141824

# 10 titik waktu tepat pada batas frame 30 fps.
# Mencakup: animasi masuk (t=0.067, 0.133, 0.233), kata berbeda per kalimat, glow, outline.
FRAME_INDICES = [2, 4, 7, 15, 24, 38, 52, 66, 82, 100]
TIMESTAMPS = [round(fi / FPS, 6) for fi in FRAME_INDICES]


def ff_escape_path(p: Path) -> str:
    s = p.resolve().as_posix()
    return s.replace(":", "\\:").replace("'", "\\'")


def fmt_ass_time(sec: float) -> str:
    cs = round(sec * 100)
    h = cs // 360000
    cs %= 360000
    m = cs // 6000
    cs %= 6000
    s = cs // 100
    cs %= 100
    return f"{h}:{m:02d}:{s:02d}.{cs:02d}"


def build_test_ass() -> str:
    header = f"""[Script Info]
ScriptType: v4.00+
PlayResX: {W}
PlayResY: {H}
WrapStyle: 2
ScaledBorderAndShadow: yes
YCbCr Matrix: None

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Cap,Montserrat ExtraBold,86,&H00FFFFFF,&H0026E0FF,&H00000000,&H80000000,0,0,0,0,100,100,0,0,1,7,0,5,60,60,0,1
Style: Glow,Montserrat ExtraBold,86,&H0026E0FF,&H0026E0FF,&H0026E0FF,&H00000000,0,0,0,0,100,100,0,0,1,14,0,5,60,60,0,1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""  # noqa: E501
    # Dua frasa yang masing-masing menyorot kata demi kata.
    # Glow berada di Layer 0 (warna kuning blur lembut di belakang teks);
    # Teks tajam + outline hitam + highlight kata aktif berada di Layer 1.
    phrases = [
        {
            "words": ["SekaliKlip", "bikin", "caption", "presisi!"],
            "windows": [(0.00, 0.45), (0.45, 0.95), (0.95, 1.45), (1.45, 2.00)],
            "y": 1460,
        },
        {
            "words": ["Tanpa", "render", "ulang", "berkali-kali"],
            "windows": [(2.00, 2.45), (2.45, 2.95), (2.95, 3.30), (3.30, 3.80)],
            "y": 1240,
        },
    ]

    lines = [header]
    for ph in phrases:
        words = ph["words"]
        y = ph["y"]
        for active_idx, (t0, t1) in enumerate(ph["windows"]):
            anim = ""
            if active_idx == 0:
                # Animasi masuk pada awal frasa (durasi 240 ms)
                anim = r"\fad(160,0)\fscx80\fscy80\t(0,240,\fscx100\fscy100)"
            # Buat layer 0 (glow) dan layer 1 (foreground)
            fg_parts = []
            glow_parts = []
            for j, w in enumerate(words):
                if j == active_idx:
                    # Highlight kata aktif: kuning #FFE026 -> ASS BGR &H0026E0FF&
                    fg_parts.append(r"{\c&H0026E0FF&\bord7}" + w + r"{\c&H00FFFFFF&\bord7}")
                    glow_parts.append(
                        r"{\alpha&H55&\blur12\3c&H0026E0FF&}" + w + r"{\alpha&HFF&\blur0}"
                    )
                else:
                    fg_parts.append(w)
                    glow_parts.append(r"{\alpha&HFF&}" + w)
            fg_txt = rf"{{\an5\pos({W // 2},{y}){anim}}}" + " ".join(fg_parts)
            glow_txt = rf"{{\an5\pos({W // 2},{y}){anim}}}" + " ".join(glow_parts)
            ts0, ts1 = fmt_ass_time(t0), fmt_ass_time(t1)
            lines.append(f"Dialogue: 0,{ts0},{ts1},Glow,,0,0,0,,{glow_txt}\n")
            lines.append(f"Dialogue: 1,{ts0},{ts1},Cap,,0,0,0,,{fg_txt}\n")
    return "".join(lines)


class QuietCoopHandler(http.server.BaseHTTPRequestHandler):
    def log_message(self, format: str, *args) -> None:  # noqa: A002
        return

    def _send_file(
        self, path: Path, content_type: str | None = None, rewrite_js: bool = False
    ) -> None:
        if not path.is_file():
            self.send_error(404)
            return
        data = path.read_bytes()
        ctype = content_type or mimetypes.guess_type(path.name)[0] or "application/octet-stream"
        if path.suffix == ".wasm":
            ctype = "application/wasm"
        elif path.suffix == ".js":
            ctype = "text/javascript; charset=utf-8"
            if rewrite_js:
                txt = data.decode("utf-8")
                for old, new in JS_IMPORT_REWRITES:
                    txt = txt.replace(old, new)
                data = txt.encode("utf-8")
        elif path.suffix == ".ttf":
            ctype = "font/ttf"
        self.send_response(200)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cross-Origin-Opener-Policy", "same-origin")
        self.send_header("Cross-Origin-Embedder-Policy", "require-corp")
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self) -> None:  # noqa: N802
        route = self.path.split("?", 1)[0]
        if route == "/favicon.ico":
            self.send_response(204)
            self.end_headers()
            return
        if route in ("/", "/index.html"):
            return self._send_file(INDEX_HTML, "text/html; charset=utf-8")
        if route.startswith("/jassub/"):
            rel = route[len("/jassub/"):]
            target = (JASSUB_DIST / rel).resolve()
            if not target.is_relative_to(JASSUB_DIST.resolve()):
                self.send_error(403)
                return
            return self._send_file(target, rewrite_js=True)
        if route.startswith("/nm/"):
            rel = route[len("/nm/"):]
            target = (JASSUB_NM / rel).resolve()
            if not target.is_relative_to(JASSUB_NM.resolve()):
                self.send_error(403)
                return
            if rel == "throughput/index.js" and target.is_file():
                wrapped = (
                    "const module = { exports: {} }; const exports = module.exports;\n"
                    + target.read_text(encoding="utf-8")
                    + "\nexport default module.exports;\n"
                ).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/javascript; charset=utf-8")
                self.send_header("Content-Length", str(len(wrapped)))
                self.send_header("Cross-Origin-Opener-Policy", "same-origin")
                self.send_header("Cross-Origin-Embedder-Policy", "require-corp")
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(wrapped)
                return
            return self._send_file(target, rewrite_js=True)
        if route.startswith("/fonts/"):
            rel = route[len("/fonts/"):]
            target = (FONTS_DIR / rel).resolve()
            if not target.is_relative_to(FONTS_DIR.resolve()):
                self.send_error(403)
                return
            return self._send_file(target)
        self.send_error(404)


def start_server() -> tuple[http.server.ThreadingHTTPServer, int]:
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), QuietCoopHandler)
    port = server.server_address[1]
    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()
    return server, port


def find_chromium_executable() -> str | None:
    """Cari binary Chromium Playwright atau Chrome sistem agar tidak perlu unduh ulang."""
    local_app = Path.home() / "AppData" / "Local" / "ms-playwright"
    if local_app.exists():
        for exe in sorted(local_app.glob("chromium-*/chrome-win*/chrome.exe"), reverse=True):
            return str(exe)
    sys_chrome = Path(r"C:\Program Files\Google\Chrome\Application\chrome.exe")
    if sys_chrome.exists():
        return str(sys_chrome)
    return None


def render_ffmpeg_frames(ass_path: Path, out_dir: Path) -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    # Render video solid RGB -> ASS filter -> ekstrak frame PNG tepat pada indeks FRAME_INDICES.
    ass_esc = ff_escape_path(ass_path)
    fonts_esc = ff_escape_path(FONTS_DIR)
    max_t = (max(FRAME_INDICES) + 5) / FPS
    select_expr = "+".join(f"eq(n\\,{fi})" for fi in FRAME_INDICES)
    # Gunakan format=rgb24 SEBELUM filter ass? Tidak: libass menggambar di RGB/YUV;
    # konversi akhir ke PNG RGB. Karena FFmpeg color= menghasilkan yuv420p, gunakan BT.709
    # eksplisit agar warna #FFE026 dan #141824 akurat dan sama dengan browser.
    cmd = [
        "ffmpeg", "-y", "-hide_banner", "-loglevel", "warning",
        "-f", "lavfi",
        "-i", f"color=c=#141824:s={W}x{H}:r={FPS}:d={max_t:.4f}",
        "-vf",
        (
            f"format=rgb24,"
            f"ass=filename='{ass_esc}':fontsdir='{fonts_esc}',"
            f"select='{select_expr}'"
        ),
        "-fps_mode", "passthrough",
        str(out_dir / "ff_%02d.png"),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        raise RuntimeError(f"FFmpeg 0c gagal:\n{res.stderr}")
    files = sorted(out_dir.glob("ff_*.png"))
    if len(files) != len(FRAME_INDICES):
        raise RuntimeError(f"Jumlah frame FFmpeg {len(files)} != {len(FRAME_INDICES)}")
    return files


def render_jassub_frames(ass_text: str, out_dir: Path) -> tuple[list[Path], dict]:
    from playwright.sync_api import sync_playwright

    out_dir.mkdir(parents=True, exist_ok=True)
    server, port = start_server()
    font_urls = [
        "/fonts/Montserrat-Regular.ttf",
        "/fonts/Montserrat-Bold.ttf",
        "/fonts/Montserrat-ExtraBold.ttf",
    ]
    exe = find_chromium_executable()
    console_logs: list[str] = []
    files: list[Path] = []
    meta: dict = {"chromium_exe": exe}
    try:
        with sync_playwright() as p:
            launch_kwargs = {
                "headless": True,
                "args": [
                    "--use-gl=angle",
                    "--enable-webgl",
                    "--ignore-gpu-blocklist",
                    "--enable-unsafe-swiftshader",
                ],
            }
            if exe:
                launch_kwargs["executable_path"] = exe
            browser = p.chromium.launch(**launch_kwargs)
            page = browser.new_page(viewport={"width": W, "height": H}, device_scale_factor=1)
            page.on("console", lambda m: console_logs.append(f"[{m.type}] {m.text}"))
            page.on("pageerror", lambda e: console_logs.append(f"[pageerror] {e}"))
            page.goto(f"http://127.0.0.1:{port}/index.html", wait_until="networkidle")
            try:
                meta["init"] = page.evaluate(
                    "([ass, fonts, def]) => window.initJassub(ass, fonts, def)",
                    [ass_text, font_urls, "Montserrat ExtraBold"],
                )
            except Exception:
                print("Console logs browser:", "\n".join(console_logs))
                raise
            # Pastikan font selesai dimuat oleh libass dengan 1 render pemanasan.
            page.evaluate("(t) => window.renderFramePng(t)", 0.5)
            for idx, ts in enumerate(TIMESTAMPS, start=1):
                data_url = page.evaluate("(t) => window.renderFramePng(t)", ts)
                raw = base64.b64decode(data_url.split(",", 1)[1])
                img = Image.open(io.BytesIO(raw)).convert("RGB")
                out_p = out_dir / f"jassub_{idx:02d}.png"
                img.save(out_p)
                files.append(out_p)
            browser.close()
    finally:
        server.shutdown()
    meta["console_logs"] = console_logs[-20:]
    return files, meta


def bbox_from_mask(mask: np.ndarray) -> list[int] | None:
    ys, xs = np.nonzero(mask)
    if len(xs) == 0:
        return None
    return [int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())]


def centroid_from_mask(mask: np.ndarray) -> list[float] | None:
    ys, xs = np.nonzero(mask)
    if len(xs) == 0:
        return None
    return [round(float(xs.mean()), 2), round(float(ys.mean()), 2)]


def make_comparison_image(
    img_ff: Image.Image,
    img_js: Image.Image,
    ts: float,
    fi: int,
    metrics: dict,
    out_path: Path,
) -> None:
    """Buat gambar berdampingan: FFmpeg | JASSUB | Selisih x4 (dipotong di area teks)."""
    # Tentukan crop vertikal yang mencakup teks dengan margin
    a = np.asarray(img_ff, dtype=np.int16)
    b = np.asarray(img_js, dtype=np.int16)
    fg = (np.max(np.abs(a - BG_RGB), axis=2) > 20) | (np.max(np.abs(b - BG_RGB), axis=2) > 20)
    bb = bbox_from_mask(fg)
    if bb is None:
        y0, y1 = 1000, 1700
    else:
        y0 = max(0, bb[1] - 100)
        y1 = min(H, bb[3] + 100)
    crop_box = (0, y0, W, y1)
    cw, ch = W, y1 - y0

    ff_c = img_ff.crop(crop_box)
    js_c = img_js.crop(crop_box)
    diff = np.clip(np.abs(a[y0:y1] - b[y0:y1]) * 4, 0, 255).astype(np.uint8)
    diff_c = Image.fromarray(diff, mode="RGB")

    # Susun 3 panel vertikal kecil (lebar 1080) supaya label mudah dibaca
    pad = 44
    canvas = Image.new("RGB", (cw, ch * 3 + pad * 3), (24, 24, 28))
    draw = ImageDraw.Draw(canvas)
    max_d = metrics.get("highlight_bbox_max_diff_px")
    txt_d = metrics.get("fg_bbox_max_diff_px")
    labels = [
        f"FFmpeg libass  |  frame {fi} (t={ts:.4f}s)",
        f"JASSUB libass WASM  |  selisih bbox teks={txt_d}px, "
        f"highlight={max_d}px, IoU={metrics['fg_iou']}",
        f"Selisih piksel (x4)  |  mean_abs_diff={metrics['mean_abs_diff_rgb']}",
    ]
    for i, (panel, lbl) in enumerate(zip((ff_c, js_c, diff_c), labels)):
        oy = i * (ch + pad)
        draw.text((16, oy + 12), lbl, fill=(240, 240, 245))
        canvas.paste(panel, (0, oy + pad))
    canvas.save(out_path)


def compare_pair(ff_path: Path, js_path: Path, ts: float, fi: int, idx: int) -> dict:
    img_ff = Image.open(ff_path).convert("RGB")
    img_js = Image.open(js_path).convert("RGB")
    a = np.asarray(img_ff, dtype=np.int16)
    b = np.asarray(img_js, dtype=np.int16)

    # Mask teks keseluruhan (di luar latar #141824 dengan toleransi 24 untuk filter blur/AA)
    fg_ff = np.max(np.abs(a - BG_RGB), axis=2) > 24
    fg_js = np.max(np.abs(b - BG_RGB), axis=2) > 24

    # Mask teks tajam terang (putih atau kuning, memisahkan dari glow lembut)
    hi_ff = (a[:, :, 0] > 180) & (a[:, :, 1] > 150) & (a[:, :, 2] < 100)
    hi_js = (b[:, :, 0] > 180) & (b[:, :, 1] > 150) & (b[:, :, 2] < 100)

    # Mask inti huruf (putih atau kuning solid, luminance tinggi)
    core_ff = (a[:, :, 0] > 180) & (a[:, :, 1] > 150)
    core_js = (b[:, :, 0] > 180) & (b[:, :, 1] > 150)

    def iou(m1: np.ndarray, m2: np.ndarray) -> float:
        inter = int(np.sum(m1 & m2))
        union = int(np.sum(m1 | m2))
        return round(inter / union, 5) if union > 0 else 1.0

    def bbox_diff(b1: list[int] | None, b2: list[int] | None) -> int | None:
        if b1 is None or b2 is None:
            return None
        return max(abs(x - y) for x, y in zip(b1, b2))

    def cent_diff(c1: list[float] | None, c2: list[float] | None) -> float | None:
        if c1 is None or c2 is None:
            return None
        return round(float(np.hypot(c1[0] - c2[0], c1[1] - c2[1])), 3)

    bb_fg_ff, bb_fg_js = bbox_from_mask(fg_ff), bbox_from_mask(fg_js)
    bb_hi_ff, bb_hi_js = bbox_from_mask(hi_ff), bbox_from_mask(hi_js)
    bb_core_ff, bb_core_js = bbox_from_mask(core_ff), bbox_from_mask(core_js)

    metrics = {
        "index": idx,
        "frame_index": fi,
        "timestamp_s": ts,
        "fg_bbox_ffmpeg": bb_fg_ff,
        "fg_bbox_jassub": bb_fg_js,
        "fg_bbox_max_diff_px": bbox_diff(bb_fg_ff, bb_fg_js),
        "core_bbox_ffmpeg": bb_core_ff,
        "core_bbox_jassub": bb_core_js,
        "core_bbox_max_diff_px": bbox_diff(bb_core_ff, bb_core_js),
        "core_centroid_diff_px": cent_diff(
            centroid_from_mask(core_ff), centroid_from_mask(core_js)
        ),
        "highlight_bbox_ffmpeg": bb_hi_ff,
        "highlight_bbox_jassub": bb_hi_js,
        "highlight_bbox_max_diff_px": bbox_diff(bb_hi_ff, bb_hi_js),
        "highlight_centroid_diff_px": cent_diff(
            centroid_from_mask(hi_ff), centroid_from_mask(hi_js)
        ),
        "fg_iou": iou(fg_ff, fg_js),
        "core_iou": iou(core_ff, core_js),
        "highlight_iou": iou(hi_ff, hi_js),
        "mean_abs_diff_rgb": round(float(np.abs(a - b).mean()), 4),
    }

    comp_path = REPORTS_DIR / f"compare_{idx:02d}_f{fi:03d}.png"
    make_comparison_image(img_ff, img_js, ts, fi, metrics, comp_path)
    metrics["comparison_image"] = comp_path.relative_to(ROOT).as_posix()
    return metrics


def main() -> int:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    if not (FONTS_DIR / "Montserrat-ExtraBold.ttf").exists():
        raise FileNotFoundError("Font Montserrat belum ada. Jalankan bench/unduh_model.py fonts.")

    ass_text = build_test_ass()
    ass_path = DATA_DIR / "test_0c.ass"
    ass_path.write_text(ass_text, encoding="utf-8")

    print("1/3 Merender 10 frame lewat FFmpeg (libass) ...")
    t0 = time.perf_counter()
    ff_files = render_ffmpeg_frames(ass_path, DATA_DIR / "ffmpeg")
    ff_s = time.perf_counter() - t0

    print("2/3 Merender 10 frame lewat JASSUB (libass WASM) ...")
    t1 = time.perf_counter()
    js_files, js_meta = render_jassub_frames(ass_text, DATA_DIR / "jassub")
    js_s = time.perf_counter() - t1

    print("3/3 Membandingkan posisi piksel & membuat gambar berdampingan ...")
    rows = []
    for idx, (ff_p, js_p, ts, fi) in enumerate(
        zip(ff_files, js_files, TIMESTAMPS, FRAME_INDICES), start=1
    ):
        m = compare_pair(ff_p, js_p, ts, fi, idx)
        rows.append(m)
        print(
            f"  #{idx:02d} f={fi:03d} t={ts:.4f}s | "
            f"core_bbox_diff={m['core_bbox_max_diff_px']}px | "
            f"hi_bbox_diff={m['highlight_bbox_max_diff_px']}px | "
            f"core_cent={m['core_centroid_diff_px']}px | "
            f"core_IoU={m['core_iou']} | fg_IoU={m['fg_iou']}"
        )

    core_diffs = [
        r["core_bbox_max_diff_px"] for r in rows if r["core_bbox_max_diff_px"] is not None
    ]
    hi_diffs = [
        r["highlight_bbox_max_diff_px"]
        for r in rows
        if r["highlight_bbox_max_diff_px"] is not None
    ]
    cent_diffs = [
        r["core_centroid_diff_px"] for r in rows if r["core_centroid_diff_px"] is not None
    ]

    # Buat satu montase ringkasan 5x2 atau strip untuk dilihat cepat.
    summary = {
        "resolution": f"{W}x{H}",
        "fps": FPS,
        "font": "Montserrat ExtraBold (assets/fonts/Montserrat-ExtraBold.ttf)",
        "ffmpeg_render_s": round(ff_s, 3),
        "jassub_render_s": round(js_s, 3),
        "jassub_meta": js_meta,
        "max_core_bbox_diff_px": max(core_diffs) if core_diffs else None,
        "max_highlight_bbox_diff_px": max(hi_diffs) if hi_diffs else None,
        "max_core_centroid_diff_px": max(cent_diffs) if cent_diffs else None,
        "min_core_iou": min(r["core_iou"] for r in rows),
        "min_fg_iou": min(r["fg_iou"] for r in rows),
        "pass_le_2px": (
            bool(core_diffs)
            and max(core_diffs) <= 2
            and bool(hi_diffs)
            and max(hi_diffs) <= 2
        ),
        "frames": rows,
    }

    out_json = REPORTS_DIR.parent / "fase0c_caption.json"
    out_json.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(
        "Ringkasan:",
        json.dumps(
            {k: v for k, v in summary.items() if k not in ("frames", "jassub_meta")},
            indent=2,
        ),
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
