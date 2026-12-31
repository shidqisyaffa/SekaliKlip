"""Penjaga pintu server lokal: hanya halaman aplikasi ini yang boleh memakainya."""

from __future__ import annotations

import json

CSP = "; ".join((
    "default-src 'self'",
    "script-src 'self' 'wasm-unsafe-eval'",
    "worker-src 'self' blob:",
    "style-src 'self' 'unsafe-inline'",
    "img-src 'self' blob: data:",
    "media-src 'self' blob:",
    "connect-src 'self' blob: data:",
    "font-src 'self' data:",
    "object-src 'none'",
    "base-uri 'none'",
    "form-action 'none'",
    "frame-ancestors 'none'",
))
_KEPALA = [
    (b"content-security-policy", CSP.encode()),
    (b"x-content-type-options", b"nosniff"),
    (b"referrer-policy", b"no-referrer"),
    (b"cross-origin-opener-policy", b"same-origin"),
    (b"cross-origin-embedder-policy", b"require-corp"),
    (b"cross-origin-resource-policy", b"same-origin"),
]
_UBAH = {"POST", "PUT", "PATCH", "DELETE"}


class Penjaga:
    """Tolak `Host` dan `Origin` asing (termasuk DNS rebinding) dan pasang kepala pengaman."""

    def __init__(self, app, port: int) -> None:
        self.app = app
        self.hosts = {f"127.0.0.1:{port}", f"localhost:{port}"}

    def _alasan(self, scope: dict) -> tuple[int, str] | None:
        kepala: dict[str, str] = {}
        for k, v in scope["headers"]:
            nama = k.decode("latin-1").lower()
            if nama in kepala and nama in ("host", "origin"):
                return 400, "Kepala permintaan ganda."
            kepala[nama] = v.decode("latin-1")
        host = kepala.get("host", "")
        if host not in self.hosts:
            return 403, "Alamat ini bukan milik SekaliKlip."
        asal = kepala.get("origin")
        if asal is not None and asal != f"http://{host}":
            return 403, "Permintaan dari situs lain ditolak."
        api = scope["path"].startswith("/api")
        if api and kepala.get("sec-fetch-site") in ("cross-site", "same-site"):
            return 403, "Permintaan dari situs lain ditolak."
        if api and scope["method"] in _UBAH and kepala.get("content-length", "0") != "0":
            if kepala.get("content-type", "").split(";")[0].strip() != "application/json":
                return 415, "Isi permintaan harus JSON."
        return None

    async def __call__(self, scope, receive, send) -> None:
        if scope["type"] == "websocket":
            await send({"type": "websocket.close", "code": 1008})
            return
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        async def kirim(pesan: dict) -> None:
            if pesan["type"] == "http.response.start":
                pesan["headers"] = [*pesan.get("headers", []), *_KEPALA]
            await send(pesan)

        tolak = self._alasan(scope)
        if tolak is None:
            await self.app(scope, receive, kirim)
            return
        isi = json.dumps({"pesan": tolak[1]}).encode()
        await kirim({"type": "http.response.start", "status": tolak[0], "headers": [
            (b"content-type", b"application/json"), (b"content-length", str(len(isi)).encode())]})
        await kirim({"type": "http.response.body", "body": isi})
