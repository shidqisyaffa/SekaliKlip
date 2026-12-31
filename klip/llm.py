"""Satu antarmuka bergaya OpenAI untuk model bahasa lokal maupun cloud."""

from __future__ import annotations

import json
import urllib.error
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass, field


class LlmError(RuntimeError):
    """Kesalahan model bahasa dengan pesan yang bisa dibaca pengguna."""


class LlmUnavailableError(LlmError):
    """Server model tidak menjawab atau menolak permintaan."""


class LlmResponseError(LlmError):
    """Server menjawab, tetapi isinya tidak sesuai bentuk yang diminta."""


@dataclass
class LlmClient:
    base_url: str
    model: str
    api_key: str | None = field(default=None, repr=False)
    timeout_s: float = 180.0
    parallel: int = 1
    extra_body: dict = field(default_factory=dict)
    answers: int = 0  # semua jawaban yang diterima
    rejected: int = 0  # jawaban yang tidak sesuai bentuk dan harus diulang

    def _clean(self, text: str) -> str:
        """Pesan dari server bisa memuat ulang kunci; jangan sampai ikut tampil atau tercatat."""
        return text.replace(self.api_key, "***") if self.api_key else text

    def _post(self, body: dict) -> dict:
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        req = urllib.request.Request(
            self.base_url.rstrip("/") + "/chat/completions",
            data=json.dumps(body, ensure_ascii=False).encode("utf-8"),
            headers=headers,
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout_s) as r:
                raw = r.read().decode("utf-8", errors="replace")
        except urllib.error.HTTPError as exc:
            detail = self._clean(exc.read().decode("utf-8", errors="replace").strip()[:300])
            hint = {401: " Periksa kunci API.", 403: " Periksa kunci API.",
                    404: " Periksa alamat dan nama model.", 429: " Kuota atau batas laju habis."}
            raise LlmUnavailableError(
                f"Model bahasa menolak permintaan (HTTP {exc.code}).{hint.get(exc.code, '')} "
                f"{detail}".strip()
            ) from None
        except (urllib.error.URLError, OSError) as exc:
            reason = getattr(exc, "reason", exc)
            raise LlmUnavailableError(
                f"Model bahasa di {self.base_url} tidak bisa dihubungi ({reason}). "
                "Transkrip tetap tersimpan; coba lagi setelah modelnya menyala."
            ) from None
        try:
            return json.loads(raw)
        except ValueError:
            raise LlmResponseError("Jawaban model bahasa bukan JSON yang sah.") from None

    def chat_json(
        self,
        system: str,
        user: str,
        name: str,
        schema: dict,
        check: Callable[[object], str | None],
        max_tokens: int = 1200,
        retries: int = 2,
    ) -> dict:
        """Minta jawaban JSON sesuai `schema`.

        `check` mengembalikan alasan penolakan atau None. Jawaban yang ditolak dicoba lagi
        dengan menyebut kesalahannya.
        """
        note = ""
        for _attempt in range(retries + 1):
            body = {
                "model": self.model,
                "messages": [
                    {"role": "system", "content": system},
                    {"role": "user", "content": user + note},
                ],
                "response_format": {
                    "type": "json_schema",
                    "json_schema": {"name": name, "strict": True, "schema": schema},
                },
                "max_tokens": max_tokens,
                **self.extra_body,
            }
            data = self._post(body)
            try:
                text = data["choices"][0]["message"]["content"]
                parsed = json.loads(text)
                problem = check(parsed)
            except (KeyError, IndexError, TypeError, ValueError):
                problem = "jawaban bukan JSON yang diminta"
            self.answers += 1
            if problem is None:
                return parsed
            self.rejected += 1
            note = (
                f"\n\nJawabanmu sebelumnya ditolak: {problem}. "
                "Jawab lagi hanya dengan JSON yang benar."
            )
        raise LlmResponseError(
            f"Jawaban model bahasa tidak sesuai bentuk yang diminta ({problem})."
        )
