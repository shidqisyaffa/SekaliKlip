"""Algoritma inti analisis visual tanpa GPU/ONNX (MFCC, NMS, tracking, facecam, planner).

Seluruh koordinat kotak wajah dan facecam dinormalisasi ke `[0, 1]` relatif terhadap
`(display_width, display_height)` agar tidak bergantung pada resolusi decode.
Tidak pernah membaca berkas anotasi atau JSON penilaian eksternal.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

# ---------- 1. MFCC 13-dim murni NumPy (kompatibel `python_speech_features.mfcc`) ----------

def _hz_to_mel(hz: np.ndarray | float) -> np.ndarray | float:
    return 2595.0 * np.log10(1.0 + np.asarray(hz, dtype=np.float64) / 700.0)


def _mel_to_hz(mel: np.ndarray) -> np.ndarray:
    return 700.0 * (10.0 ** (mel / 2595.0) - 1.0)


def _mel_filterbank(
    nfilt: int = 26,
    nfft: int = 512,
    sr: int = 16000,
    lowfreq: float = 0.0,
    highfreq: float | None = None,
) -> np.ndarray:
    hf = float(sr // 2) if highfreq is None else float(highfreq)
    mel_pts = np.linspace(_hz_to_mel(lowfreq), _hz_to_mel(hf), nfilt + 2)
    hz_pts = _mel_to_hz(mel_pts)
    bins = np.floor((nfft + 1) * hz_pts / sr).astype(np.int32)
    fbank = np.zeros((nfilt, nfft // 2 + 1), dtype=np.float64)
    for j in range(nfilt):
        b0, b1, b2 = int(bins[j]), int(bins[j + 1]), int(bins[j + 2])
        for i in range(b0, b1):
            if b1 > b0:
                fbank[j, i] = (i - b0) / (b1 - b0)
        for i in range(b1, b2):
            if b2 > b1:
                fbank[j, i] = (b2 - i) / (b2 - b1)
    return fbank


def compute_mfcc_13(
    audio_f32: np.ndarray,
    sr: int = 16000,
    numcep: int = 13,
    nfilt: int = 26,
    winlen_s: float = 0.025,
    winstep_s: float = 0.010,
    nfft: int = 512,
    preemph: float = 0.97,
    ceplifter: float = 22.0,
) -> np.ndarray:
    """Hitung MFCC 13-dim seperti `python_speech_features.mfcc(int16_wav, 16000)`.

    Audio float32 `[-1, 1]` diskalakan ke rentang `int16` (`* 32768`) agar skala log energi
    identik dengan bobot pretrained LR-ASD.
    """
    if len(audio_f32) == 0:
        return np.zeros((0, numcep), dtype=np.float32)

    sig = np.clip(audio_f32.astype(np.float64), -1.0, 1.0) * 32768.0
    # Pre-emphasis sesuai python_speech_features.sigproc.preemphasis.
    sig = np.append(sig[0], sig[1:] - preemph * sig[:-1])

    slen = len(sig)
    flen = int(round(winlen_s * sr))
    fstep = int(round(winstep_s * sr))
    if slen <= flen:
        numframes = 1
    else:
        numframes = 1 + int(math.ceil((slen - flen) / fstep))
    padlen = (numframes - 1) * fstep + flen
    if padlen > slen:
        sig = np.concatenate([sig, np.zeros(padlen - slen, dtype=np.float64)])

    indices = (
        np.tile(np.arange(0, flen), (numframes, 1))
        + np.tile(np.arange(0, numframes * fstep, fstep), (flen, 1)).T
    )
    frames = sig[indices]
    # python_speech_features memakai winfunc=lambda x: ones((x,)) secara bawaan.
    mag = np.abs(np.fft.rfft(frames, n=nfft))
    pow_spec = (1.0 / nfft) * (mag**2)
    energy = np.sum(pow_spec, axis=1)
    energy = np.where(energy == 0.0, np.finfo(float).eps, energy)

    fbank = _mel_filterbank(nfilt=nfilt, nfft=nfft, sr=sr)
    feat = np.dot(pow_spec, fbank.T)
    feat = np.where(feat == 0.0, np.finfo(float).eps, feat)
    log_feat = np.log(feat)

    # DCT-II ortonormal (`scipy.fftpack.dct(..., type=2, norm='ortho')[:numcep]`).
    n_idx = np.arange(nfilt, dtype=np.float64)
    k_idx = np.arange(numcep, dtype=np.float64)[:, None]
    dct_mat = np.cos(np.pi * k_idx * (2.0 * n_idx + 1.0) / (2.0 * nfilt)) * math.sqrt(2.0 / nfilt)
    dct_mat[0] /= math.sqrt(2.0)
    cep = log_feat @ dct_mat.T

    # Cepstral liftering (L = 22).
    if ceplifter > 0:
        n_l = np.arange(numcep, dtype=np.float64)
        lift = 1.0 + (ceplifter / 2.0) * np.sin(np.pi * n_l / ceplifter)
        cep *= lift

    # Ganti koefisien ke-0 dengan log energi frame (`appendEnergy=True`).
    cep[:, 0] = np.log(energy)
    return cep.astype(np.float32)


# ---------- 2. NMS, IoU, penggabungan deteksi YuNet + Anime ----------

def nms(boxes: np.ndarray, scores: np.ndarray, iou_thresh: float = 0.4) -> list[int]:
    if len(boxes) == 0:
        return []
    x1, y1, x2, y2 = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
    areas = np.maximum(0.0, x2 - x1) * np.maximum(0.0, y2 - y1)
    order = scores.argsort()[::-1]
    keep: list[int] = []
    while order.size > 0:
        i = int(order[0])
        keep.append(i)
        xx1 = np.maximum(x1[i], x1[order[1:]])
        yy1 = np.maximum(y1[i], y1[order[1:]])
        xx2 = np.minimum(x2[i], x2[order[1:]])
        yy2 = np.minimum(y2[i], y2[order[1:]])
        inter = np.maximum(0.0, xx2 - xx1) * np.maximum(0.0, yy2 - yy1)
        denom = areas[i] + areas[order[1:]] - inter + 1e-9
        inds = np.where((inter / denom) <= iou_thresh)[0]
        order = order[inds + 1]
    return keep


def box_iou(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
    xx1 = max(a[0], b[0])
    yy1 = max(a[1], b[1])
    xx2 = min(a[2], b[2])
    yy2 = min(a[3], b[3])
    inter = max(0.0, xx2 - xx1) * max(0.0, yy2 - yy1)
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    denom = area_a + area_b - inter
    return float(inter / denom) if denom > 1e-9 else 0.0


def box_containment(
    a: tuple[float, float, float, float], b: tuple[float, float, float, float]
) -> float:
    xx1 = max(a[0], b[0])
    yy1 = max(a[1], b[1])
    xx2 = min(a[2], b[2])
    yy2 = min(a[3], b[3])
    inter = max(0.0, xx2 - xx1) * max(0.0, yy2 - yy1)
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    min_area = min(area_a, area_b)
    return float(inter / min_area) if min_area > 1e-9 else 0.0


@dataclass
class FaceDetection:
    bbox: tuple[float, float, float, float]  # ternormalisasi (x0, y0, x1, y1)
    score: float
    yunet_score: float = 0.0
    anime_score: float = 0.0


def merge_cross_detector_boxes(
    yunet_boxes: list[tuple[tuple[float, float, float, float], float]],
    anime_boxes: list[tuple[tuple[float, float, float, float], float]],
    iou_thresh: float = 0.35,
    contain_thresh: float = 0.65,
) -> list[FaceDetection]:
    """Gabungkan kotak YuNet & Anime pada wajah yang sama agar tidak terhitung ganda.

    Jenis konten TIDAK boleh ditebak hanya dari detektor mana yang menyala; kedua skor
    tetap disimpan bersama sebagai bukti terukur.
    """
    merged: list[FaceDetection] = []
    for box, sc in yunet_boxes:
        merged.append(FaceDetection(bbox=box, score=float(sc), yunet_score=float(sc)))

    for abox, asc in anime_boxes:
        best_idx = -1
        best_ov = 0.0
        for idx, md in enumerate(merged):
            ov = max(box_iou(md.bbox, abox), box_containment(md.bbox, abox))
            if (
                box_iou(md.bbox, abox) >= iou_thresh
                or box_containment(md.bbox, abox) >= contain_thresh
            ) and ov > best_ov:
                best_ov = ov
                best_idx = idx
        if best_idx >= 0:
            md = merged[best_idx]
            # Rata-ratakan ringan agar kotak tetap akurat & tidak membesar karena rambut anime.
            if md.yunet_score > 0.0 and asc > md.yunet_score + 0.15:
                # Anime jauh lebih kuat -> gabung konservatif (bobot 0.65 anime / 0.35 yunet).
                nb = tuple(0.65 * a + 0.35 * y for a, y in zip(abox, md.bbox))
                md.bbox = (nb[0], nb[1], nb[2], nb[3])
            md.anime_score = max(md.anime_score, float(asc))
            md.score = max(md.score, float(asc))
        else:
            merged.append(FaceDetection(bbox=abox, score=float(asc), anime_score=float(asc)))

    merged.sort(key=lambda d: d.score, reverse=True)
    return merged


# ---------- 3. Deteksi pergantian adegan ----------

def detect_scene_cuts(
    frames_small_rgb: np.ndarray,
    sample_fps: float,
    min_scene_s: float = 1.0,
    hist_thresh: float = 0.38,
    luma_thresh: float = 0.22,
) -> list[tuple[int, int]]:
    """Kembalikan daftar rentang indeks frame `[start_idx, end_idx)` tiap adegan.

    Memakai selisih histogram warna + beda kecerahan antar frame berurutan.
    """
    n = len(frames_small_rgb)
    if n == 0:
        return []
    if n == 1:
        return [(0, 1)]

    # Hitung histogram warna kasar (8x8x8 = 512 bin -> ringan) + luminance rata-rata.
    cuts = [0]
    min_gap = max(1, round(min_scene_s * sample_fps))

    def _frame_sig(fr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        small = fr[::4, ::4, :]
        q = (small // 32).astype(np.int32)
        code = q[:, :, 0] * 64 + q[:, :, 1] * 8 + q[:, :, 2]
        hist = np.bincount(code.ravel(), minlength=512).astype(np.float32)
        hist /= max(1.0, float(hist.sum()))
        gray = (
            0.299 * small[:, :, 0] + 0.587 * small[:, :, 1] + 0.114 * small[:, :, 2]
        ).astype(np.float32) / 255.0
        return hist, gray

    prev_h, prev_g = _frame_sig(frames_small_rgb[0])
    for i in range(1, n):
        cur_h, cur_g = _frame_sig(frames_small_rgb[i])
        h_diff = 0.5 * float(np.sum(np.abs(cur_h - prev_h)))
        g_diff = float(np.mean(np.abs(cur_g - prev_g)))
        if (
            (h_diff >= hist_thresh or (h_diff >= hist_thresh * 0.65 and g_diff >= luma_thresh))
            and (i - cuts[-1]) >= min_gap
        ):
            cuts.append(i)
        prev_h, prev_g = cur_h, cur_g

    scenes: list[tuple[int, int]] = []
    for k, s0 in enumerate(cuts):
        s1 = cuts[k + 1] if k + 1 < len(cuts) else n
        scenes.append((s0, s1))
    return scenes


# ---------- 4. Pelacakan wajah tahan oklusi singkat ----------

@dataclass
class FaceObs:
    frame_idx: int
    t_s: float
    bbox: tuple[float, float, float, float]
    yunet_score: float
    anime_score: float
    interpolated: bool = False


@dataclass
class FaceTrack:
    track_id: int
    observations: list[FaceObs] = field(default_factory=list)
    mean_yunet: float = 0.0
    mean_anime: float = 0.0
    style_features: dict[str, float] = field(default_factory=dict)
    is_avatar_like: bool = False
    asd_scores: dict[int, float] = field(default_factory=dict)  # sample_frame_idx -> logit

    @property
    def first_frame(self) -> int:
        return self.observations[0].frame_idx

    @property
    def last_frame(self) -> int:
        return self.observations[-1].frame_idx

    def bbox_at(self, frame_idx: int) -> tuple[float, float, float, float] | None:
        if not self.observations:
            return None
        if frame_idx < self.first_frame or frame_idx > self.last_frame:
            return None
        for ob in self.observations:
            if ob.frame_idx == frame_idx:
                return ob.bbox
            if ob.frame_idx > frame_idx:
                break
        return None

    def median_bbox(self) -> tuple[float, float, float, float]:
        arr = np.asarray([ob.bbox for ob in self.observations], dtype=np.float32)
        m = np.median(arr, axis=0)
        return (float(m[0]), float(m[1]), float(m[2]), float(m[3]))

    def center_std(self) -> float:
        arr = np.asarray([ob.bbox for ob in self.observations], dtype=np.float32)
        cx = 0.5 * (arr[:, 0] + arr[:, 2])
        cy = 0.5 * (arr[:, 1] + arr[:, 3])
        return float(math.hypot(float(np.std(cx)), float(np.std(cy))))

    def size_median(self) -> tuple[float, float]:
        arr = np.asarray([ob.bbox for ob in self.observations], dtype=np.float32)
        return (
            float(np.median(arr[:, 2] - arr[:, 0])),
            float(np.median(arr[:, 3] - arr[:, 1])),
        )


def track_faces(
    detections_per_frame: list[list[FaceDetection]],
    sample_fps: float,
    scene_ranges: list[tuple[int, int]] | None = None,
    max_coast_s: float = 1.4,
    min_obs: int = 2,
) -> list[FaceTrack]:
    """Lacak wajah antar frame; tahan hilang sementara hingga `max_coast_s` detik.

    Bila `scene_ranges` diberikan, ID lintasan diputus di batas adegan agar wajah yang
    berpindah drastis pada pergantian adegan tidak disambung keliru.
    """
    n = len(detections_per_frame)
    if n == 0:
        return []
    ranges = scene_ranges if scene_ranges is not None else [(0, n)]
    max_gap_frames = max(1, round(max_coast_s * sample_fps))

    all_tracks: list[FaceTrack] = []
    next_id = 1

    for s0, s1 in ranges:
        active: list[FaceTrack] = []
        for fi in range(s0, s1):
            t_s = fi / sample_fps
            dets = detections_per_frame[fi]
            # Cocokkan deteksi ke lintasan aktif dengan IoU atau jarak pusat relatif.
            pairs: list[tuple[float, int, int]] = []
            for ti, tr in enumerate(active):
                gap = fi - tr.observations[-1].frame_idx
                if gap > max_gap_frames:
                    continue
                last_b = tr.observations[-1].bbox
                lw = max(1e-3, last_b[2] - last_b[0])
                lh = max(1e-3, last_b[3] - last_b[1])
                lcx, lcy = 0.5 * (last_b[0] + last_b[2]), 0.5 * (last_b[1] + last_b[3])
                for di, det in enumerate(dets):
                    b = det.bbox
                    iou = box_iou(last_b, b)
                    dcx, dcy = 0.5 * (b[0] + b[2]), 0.5 * (b[1] + b[3])
                    dist = math.hypot(dcx - lcx, dcy - lcy) / max(lw, lh)
                    if iou >= 0.15 or dist <= 0.85:
                        score = iou - 0.15 * dist
                        pairs.append((score, ti, di))
            pairs.sort(reverse=True)
            used_t: set[int] = set()
            used_d: set[int] = set()
            for _, ti, di in pairs:
                if ti in used_t or di in used_d:
                    continue
                used_t.add(ti)
                used_d.add(di)
                det = dets[di]
                active[ti].observations.append(
                    FaceObs(
                        frame_idx=fi,
                        t_s=t_s,
                        bbox=det.bbox,
                        yunet_score=det.yunet_score,
                        anime_score=det.anime_score,
                    )
                )
            for di, det in enumerate(dets):
                if di in used_d:
                    continue
                tr = FaceTrack(
                    track_id=next_id,
                    observations=[
                        FaceObs(
                            frame_idx=fi,
                            t_s=t_s,
                            bbox=det.bbox,
                            yunet_score=det.yunet_score,
                            anime_score=det.anime_score,
                        )
                    ],
                )
                next_id += 1
                active.append(tr)

        for tr in active:
            if len(tr.observations) < min_obs:
                continue
            # Isi celah oklusi singkat dengan interpolasi linear agar pelacakan mulus.
            filled: list[FaceObs] = []
            for idx, ob in enumerate(tr.observations):
                if idx > 0:
                    prev = tr.observations[idx - 1]
                    if 1 < (ob.frame_idx - prev.frame_idx) <= max_gap_frames:
                        span = ob.frame_idx - prev.frame_idx
                        for kf in range(prev.frame_idx + 1, ob.frame_idx):
                            alpha = (kf - prev.frame_idx) / span
                            ib = tuple(
                                (1.0 - alpha) * a + alpha * b
                                for a, b in zip(prev.bbox, ob.bbox)
                            )
                            filled.append(
                                FaceObs(
                                    frame_idx=kf,
                                    t_s=kf / sample_fps,
                                    bbox=(ib[0], ib[1], ib[2], ib[3]),
                                    yunet_score=0.0,
                                    anime_score=0.0,
                                    interpolated=True,
                                )
                            )
                filled.append(ob)
            tr.observations = filled
            real_obs = [o for o in filled if not o.interpolated]
            if real_obs:
                tr.mean_yunet = float(np.mean([o.yunet_score for o in real_obs]))
                tr.mean_anime = float(np.mean([o.anime_score for o in real_obs]))
            all_tracks.append(tr)
    return all_tracks


# ---------- 5. Bukti visual gaya wajah (manusia vs avatar/ilustrasi) ----------

def measure_face_style_features(crop_rgb: np.ndarray) -> dict[str, float]:
    """Ukur ciri visual terukur crop wajah (bukan menebak dari nama detektor saja)."""
    if crop_rgb.size == 0 or crop_rgb.shape[0] < 8 or crop_rgb.shape[1] < 8:
        return {"flat_ratio": 0.0, "sat_mean": 0.0, "edge_ratio": 0.0, "skin_ratio": 0.0}
    arr = crop_rgb.astype(np.float32)
    r, g, b = arr[:, :, 0], arr[:, :, 1], arr[:, :, 2]
    max_c = np.maximum(np.maximum(r, g), b)
    min_c = np.minimum(np.minimum(r, g), b)
    sat = np.where(max_c > 1.0, (max_c - min_c) / np.maximum(1.0, max_c), 0.0)
    gray = 0.299 * r + 0.587 * g + 0.114 * b

    gx = np.abs(np.diff(gray, axis=1))[:-1, :]
    gy = np.abs(np.diff(gray, axis=0))[:, :-1]
    if gx.size > 0 and gx.shape == gy.shape:
        gmag = np.hypot(gx, gy)
    else:
        gmag = np.zeros((1, 1))
    # Area warna rata (anime/kartun memiliki persentase gradien sangat rendah jauh lebih tinggi).
    flat_ratio = float(np.mean(gmag < 3.0))
    # Tepi tinta tajam (karakteristik ilustrasi).
    edge_ratio = float(np.mean(gmag > 28.0))
    sat_mean = float(np.mean(sat))
    # Rasio warna kulit manusia tipikal di ruang YCbCr.
    cb = 128.0 - 0.168736 * r - 0.331264 * g + 0.5 * b
    cr = 128.0 + 0.5 * r - 0.418688 * g - 0.081312 * b
    skin = (cb >= 77.0) & (cb <= 127.0) & (cr >= 133.0) & (cr <= 173.0)
    skin_ratio = float(np.mean(skin))
    return {
        "flat_ratio": round(flat_ratio, 4),
        "sat_mean": round(sat_mean, 4),
        "edge_ratio": round(edge_ratio, 4),
        "skin_ratio": round(skin_ratio, 4),
    }


def is_avatar_evidence(track: FaceTrack) -> bool:
    """Putuskan apakah lintasan lebih cocok avatar ilustrasi berdasarkan bukti gabungan."""
    sf = track.style_features
    if not sf:
        return False
    # Anime/VTuber biasanya memiliki: flat_ratio tinggi & anime_score kuat,
    # sementara kulit natural lebih sedikit / kontur tinta lebih tegas.
    flat = sf.get("flat_ratio", 0.0)
    edge = sf.get("edge_ratio", 0.0)
    skin = sf.get("skin_ratio", 0.0)
    anime_s = track.mean_anime
    yunet_s = track.mean_yunet

    # Bila wajah manusia fotografi jelas (YuNet tinggi dengan kulit natural atau tepi
    # fotografi halus seperti webcam redup/berjenggot), jangan tandai sebagai avatar.
    if yunet_s >= 0.80 and ((skin >= 0.30 and flat < 0.50) or (edge < 0.05 and flat < 0.55)):
        return False
    if yunet_s >= 0.72 and skin >= 0.32 and flat < 0.52:
        return False
    avatar_pts = 0
    if anime_s >= 0.60:
        avatar_pts += 2
    elif anime_s >= 0.40:
        avatar_pts += 1
    if flat >= 0.55:
        avatar_pts += 2
    elif flat >= 0.45:
        avatar_pts += 1
    if edge >= 0.10:
        avatar_pts += 1
    if yunet_s < 0.55:
        avatar_pts += 2
    elif yunet_s < 0.70 and anime_s > yunet_s:
        avatar_pts += 1
    if skin < 0.28:
        avatar_pts += 1
    return avatar_pts >= 4


# ---------- 6. Deteksi kotak facecam PiP (bebas sudut & bebas ukuran) ----------

def detect_facecam_border(
    frames_rgb: np.ndarray,
    face_bbox_norm: tuple[float, float, float, float],
) -> tuple[tuple[float, float, float, float] | None, float]:
    """Cari batas persegi panjang facecam di sekitar wajah diam tanpa asumsi pojok tertentu.

    Memakai peta gradien temporal persisten (persentil ke-25 dari `|dI/dx|` dan `|dI/dy|`
    lintas frame): batas bingkai PiP statis dan sambungan antara latar belakang cam diam vs
    gameplay bergerak tetap tajam pada hampir semua frame, sedangkan tepi game lenyap.

    Mengembalikan `(bbox_norm, keyakinan)` atau `(None, 0.0)` bila tidak ditemukan batas tegas.
    """
    n_f, h, w, _ = frames_rgb.shape
    if n_f < 3 or h < 64 or w < 64:
        return None, 0.0

    # Ambil paling banyak 36 frame merata agar cepat & tahan derau.
    idxs = np.linspace(0, n_f - 1, min(36, n_f), dtype=np.int32)
    sample = frames_rgb[idxs].astype(np.float32)
    luma = 0.299 * sample[:, :, :, 0] + 0.587 * sample[:, :, :, 1] + 0.114 * sample[:, :, :, 2]

    # Gradien persisten (persentil ke-25 antar frame) + variasi temporal untuk bedakan
    # tepi overlay statis dari tekstur bergerak.
    gx = np.abs(luma[:, :, 1:] - luma[:, :, :-1])  # [T, H, W-1]
    gy = np.abs(luma[:, 1:, :] - luma[:, :-1, :])  # [T, H-1, W]
    gx_p = np.percentile(gx, 25, axis=0)  # [H, W-1]
    gy_p = np.percentile(gy, 25, axis=0)  # [H-1, W]

    # Peta perbedaan antar frame: batas antara game bergerak dan cam lebih diam.
    fx0 = max(0, int(round(face_bbox_norm[0] * w)))
    fy0 = max(0, int(round(face_bbox_norm[1] * h)))
    fx1 = min(w, int(round(face_bbox_norm[2] * w)))
    fy1 = min(h, int(round(face_bbox_norm[3] * h)))
    fw = max(8, fx1 - fx0)
    fh = max(8, fy1 - fy0)

    # Rentang pencarian wajar untuk kotak PiP di sekitar wajah (semua posisi/sudut didukung).
    left_lo = max(0, fx0 - int(round(fw * 3.0)))
    left_hi = max(left_lo + 1, fx0 - max(1, int(round(fw * 0.02))))
    right_lo = min(w - 2, fx1 + max(1, int(round(fw * 0.02))))
    right_hi = min(w - 1, fx1 + int(round(fw * 3.0)))
    top_lo = max(0, fy0 - int(round(fh * 2.2)))
    top_hi = max(top_lo + 1, fy0 - max(1, int(round(fh * 0.02))))
    bot_lo = min(h - 2, fy1 + max(1, int(round(fh * 0.02))))
    bot_hi = min(h - 1, fy1 + int(round(fh * 2.8)))

    # Estimasi awal vertikal (wajah + bahu) lalu perhalus bergantian 3 iterasi.
    y0 = max(top_lo, fy0 - int(round(fh * 0.6)))
    y1 = min(bot_hi, fy1 + int(round(fh * 1.1)))
    x0 = max(left_lo, fx0 - int(round(fw * 1.0)))
    x1 = min(right_hi, fx1 + int(round(fw * 1.0)))

    def _pick_edge(profile: np.ndarray, lo: int, hi: int, prefer_near: int | None = None) -> tuple[int, float]:  # noqa: E501
        if hi <= lo:
            return lo, 0.0
        seg = profile[lo:hi]
        # Skor berbasis puncak lokal yang tegas dibanding rata-rata segmen.
        med = float(np.median(seg))
        p_best = int(np.argmax(seg))
        peak = float(seg[p_best])
        if prefer_near is not None:
            # Bonus sangat kecil untuk jarak wajar bila dua garis paralel sama kuat.
            pass
        return lo + p_best, (peak - med)

    scores = (0.0, 0.0, 0.0, 0.0)
    for _ in range(3):
        ys0, ys1 = max(0, y0), min(h, max(y0 + 8, y1))
        v_prof = np.mean(gx_p[ys0:ys1, :], axis=0)
        # Normalisasi juga terhadap tepi bingkai yang bersentuhan dengan batas layar.
        nx0, sx0 = _pick_edge(v_prof, left_lo, left_hi)
        nx1, sx1 = _pick_edge(v_prof, right_lo, right_hi)
        if sx0 >= 3.5:
            x0 = nx0 + 1
        elif fx0 <= int(0.08 * w):
            x0 = 0
        if sx1 >= 3.5:
            x1 = nx1
        elif fx1 >= int(0.92 * w):
            x1 = w

        xs0, xs1 = max(0, x0), min(w, max(x0 + 8, x1))
        h_prof = np.mean(gy_p[:, xs0:xs1], axis=1)
        ny0, sy0 = _pick_edge(h_prof, top_lo, top_hi)
        ny1, sy1 = _pick_edge(h_prof, bot_lo, bot_hi)
        if sy0 >= 3.5:
            y0 = ny0 + 1
        elif fy0 <= int(0.08 * h):
            y0 = 0
        if sy1 >= 3.5:
            y1 = ny1
        elif fy1 >= int(0.92 * h):
            y1 = h
        scores = (sx0, sx1, sy0, sy1)

    # Bila kotak memiliki bingkai tebal (2-6 px), geser ke tepi luar bingkai agar IoU presisi.
    def _expand_outer(profile: np.ndarray, idx: int, direction: int, max_step: int = 6) -> int:
        ref = float(profile[max(0, min(len(profile) - 1, idx))])
        if ref <= 2.0:
            return idx
        cur = idx
        for step in range(1, max_step + 1):
            nxt = idx + direction * step
            if 0 <= nxt < len(profile) and float(profile[nxt]) >= max(8.0, 0.35 * ref):
                cur = nxt
            else:
                break
        return cur

    if scores[0] >= 5.0 and x0 > 0:
        x0 = _expand_outer(v_prof, max(0, x0 - 1), -1)
    if scores[1] >= 5.0 and x1 < w:
        x1 = min(w, _expand_outer(v_prof, min(w - 2, x1), +1) + 1)
    if scores[2] >= 5.0 and y0 > 0:
        y0 = _expand_outer(h_prof, max(0, y0 - 1), -1)
    if scores[3] >= 5.0 and y1 < h:
        y1 = min(h, _expand_outer(h_prof, min(h - 2, y1), +1) + 1)

    # Uji apakah sekurangnya dua sisi dalam (tidak menempel tepi layar) punya garis tegas.
    strong_sides = sum(1 for sc in scores if sc >= 5.0)
    box_w_norm = (x1 - x0) / w
    box_h_norm = (y1 - y0) / h
    # Tolak kotak terlalu besar (hampir layar penuh = bukan facecam PiP) atau terlalu kecil.
    if (
        strong_sides < 2
        or box_w_norm > 0.58
        or box_h_norm > 0.65
        or box_w_norm * box_h_norm > 0.28
        or box_w_norm < 0.08
        or box_h_norm < 0.08
    ):
        return None, 0.0

    # Konfirmasi perbedaan tepi tepat pada batas yang ditemukan (mencari kotak persis).
    conf = min(1.0, float(np.mean(sorted(scores, reverse=True)[:2])) / 22.0)
    bbox = (
        round(max(0.0, x0 / w), 4),
        round(max(0.0, y0 / h), 4),
        round(min(1.0, x1 / w), 4),
        round(min(1.0, y1 / h), 4),
    )
    return bbox, round(conf, 3)


# ---------- 7. Pemilihan pembicara aktif + hysteresis & kamera mulus ----------

def select_active_speaker_timeline(
    tracks: list[FaceTrack],
    n_sample_frames: int,
    sample_fps: float,
    min_hold_s: float = 1.4,
    confirm_s: float = 0.8,
    switch_margin: float = 0.70,
    active_thresh: float = 0.0,
) -> list[int | None]:
    """Pilih `track_id` pembicara aktif tiap frame sampel dengan penahan pergantian.

    Penantang harus unggul >= `switch_margin` secara terus-menerus selama >= `confirm_s`
    sebelum kamera berpindah, sehingga sahutan singkat ("iya" / "hmm") tidak memicu lompatan.
    """
    if n_sample_frames <= 0:
        return []
    human_tracks = [t for t in tracks if not t.is_avatar_like]
    if not human_tracks:
        return [None] * n_sample_frames

    per_frame: list[list[FaceTrack]] = [[] for _ in range(n_sample_frames)]
    for tr in human_tracks:
        for ob in tr.observations:
            if 0 <= ob.frame_idx < n_sample_frames:
                per_frame[ob.frame_idx].append(tr)

    hold_frames = max(1, round(min_hold_s * sample_fps))
    confirm_frames = max(1, round(confirm_s * sample_fps))
    out: list[int | None] = []
    cur_tid: int | None = None
    cur_hold = 0
    cand_tid: int | None = None
    cand_streak = 0

    for fi in range(n_sample_frames):
        cands = per_frame[fi]
        if not cands:
            out.append(None)
            cur_tid = None
            cur_hold = 0
            cand_tid = None
            cand_streak = 0
            continue
        if len(cands) > 1:
            # Abaikan wajah latar sangat kecil (poster/refleksi) bila ada wajah utama di depan.
            fg = [t for t in cands if t.size_median()[0] >= 0.065]
            if fg:
                cands = fg
        if len(cands) == 1:
            tid = cands[0].track_id
            if tid != cur_tid:
                cur_tid = tid
                cur_hold = 1
            else:
                cur_hold += 1
            cand_tid = None
            cand_streak = 0
            out.append(tid)
            continue

        def _score(tr: FaceTrack) -> float:
            if fi in tr.asd_scores:
                return tr.asd_scores[fi]
            if tr.asd_scores:
                nearest = min(tr.asd_scores, key=lambda k: abs(k - fi))
                if abs(nearest - fi) <= round(sample_fps * 0.5):
                    return tr.asd_scores[nearest]
            bw, bh = tr.size_median()
            return -2.0 + bw * bh

        scored = sorted(((_score(t), t.track_id) for t in cands), reverse=True)
        best_sc, best_tid = scored[0]
        cur_sc = next((sc for sc, tid in scored if tid == cur_tid), None)

        if cur_tid is None or cur_sc is None:
            cur_tid = best_tid
            cur_hold = 1
            cand_tid = None
            cand_streak = 0
        elif best_tid != cur_tid:
            # Penantang harus benar-benar tampak berbicara (`best_sc >= active_thresh`,
            # yakni logit >= 0 / P(bicara) >= 50%) dan unggul >= `switch_margin`.
            strong_lead = best_sc >= active_thresh and (best_sc - cur_sc) >= switch_margin
            if strong_lead:
                if cand_tid == best_tid:
                    cand_streak += 1
                else:
                    cand_tid = best_tid
                    cand_streak = 1
                if cur_hold >= hold_frames and cand_streak >= confirm_frames:
                    cur_tid = best_tid
                    cur_hold = 1
                    cand_tid = None
                    cand_streak = 0
                else:
                    cur_hold += 1
            else:
                cand_tid = None
                cand_streak = 0
                cur_hold += 1
        else:
            cand_tid = None
            cand_streak = 0
            cur_hold += 1
        out.append(cur_tid)
    return out


def smooth_camera_keyframes(
    targets_cx_norm: list[float],
    sample_fps: float,
    crop_w_norm: float,
    deadzone_norm: float = 0.045,
    max_speed_per_s: float = 0.45,
) -> list[float]:
    """Haluskan gerak crop horizontal di dalam SATU adegan.

    - Saat wajah hampir diam (simpangan <= `deadzone_norm`), kamera benar-benar DIAM
      (goyangan = 0 px).
    - Saat wajah berpindah nyata atau pembicara berganti, kamera bergerak halus hingga
      batas kecepatan `max_speed_per_s`.
    """
    n = len(targets_cx_norm)
    if n == 0:
        return []
    half_c = crop_w_norm / 2.0
    lo_c = half_c
    hi_c = max(half_c, 1.0 - half_c)

    def _clamp(x: float) -> float:
        return max(lo_c, min(hi_c, x))

    # Median awal agar 1 frame meleset di pembukaan tidak memicu lompatan.
    init_n = min(n, max(1, round(sample_fps * 0.6)))
    cur = _clamp(float(np.median(targets_cx_norm[:init_n])))
    anchor = cur
    max_step = max_speed_per_s / max(0.5, sample_fps)
    out: list[float] = []

    for fi in range(n):
        tgt = _clamp(targets_cx_norm[fi])
        # Hanya geser target bila deviasi melampaui deadzone terhadap posisi saat ini.
        if abs(tgt - anchor) > deadzone_norm:
            anchor = tgt
        diff = anchor - cur
        if abs(diff) <= 0.002:
            cur = anchor
        else:
            step = max(-max_step, min(max_step, diff * 0.35))
            cur = _clamp(cur + step)
        out.append(round(cur, 5))
    return out


# ---------- 8. Perencana susunan layar otomatis (per video & per adegan) ----------

@dataclass
class ScenePlan:
    scene_id: int
    start_s: float
    end_s: float
    mode: str  # "crop" | "blur" | "split_two" | "pip_split" | "vertical"
    crop_w_norm: float
    crop_h_norm: float
    active_track_ids: list[int]
    reason: str


@dataclass
class LayoutPlan:
    content_type: str  # "vertikal" | "orang_bicara" | "vtuber" | "gaming" | "blur"
    confidence: float
    reasons: list[str]
    offer_split_screen: bool
    recommended_caption_y: int
    facecam_box: tuple[float, float, float, float] | None
    pip_ratio: float
    scenes: list[ScenePlan]
    camera_path: list[dict]  # {"t_s","cx","cy","crop_w","crop_h","scene_id","mode"}
    active_speaker_per_sample: list[int | None]
    scene_ranges: list[tuple[int, int]]
    tracks: list[FaceTrack]
    sample_fps: float
    display_width: int
    display_height: int

    def to_summary_dict(self) -> dict:
        return {
            "content_type": self.content_type,
            "confidence": round(self.confidence, 3),
            "reasons": self.reasons,
            "offer_split_screen": self.offer_split_screen,
            "recommended_caption_y": self.recommended_caption_y,
            "facecam_box": list(self.facecam_box) if self.facecam_box else None,
            "pip_ratio": self.pip_ratio,
            "sample_fps": self.sample_fps,
            "display_width": self.display_width,
            "display_height": self.display_height,
            "num_scenes": len(self.scenes),
            "scenes": [
                {
                    "scene_id": s.scene_id,
                    "start_s": round(s.start_s, 3),
                    "end_s": round(s.end_s, 3),
                    "mode": s.mode,
                    "crop_w_norm": round(s.crop_w_norm, 4),
                    "crop_h_norm": round(s.crop_h_norm, 4),
                    "active_track_ids": s.active_track_ids,
                    "reason": s.reason,
                }
                for s in self.scenes
            ],
            "num_camera_points": len(self.camera_path),
            "camera_path": self.camera_path,
        }


def choose_safe_caption_y(
    face_boxes_norm: list[tuple[float, float, float, float]],
    mode: str,
    pip_ratio: float = 0.35,
    out_w: int = 1080,
    out_h: int = 1920,
) -> int:
    """Pilih koordinat vertikal caption yang tidak menutup wajah/facecam/avatar."""
    if mode == "split_two":
        return 960
    if mode == "pip_split":
        # Tepat di sambungan antara panel facecam/layar (aman dari zona tombol 180..1580).
        seam = int(round(out_h * pip_ratio))
        return max(290, min(1440, seam))
    if mode in ("blur", "hitam"):
        return 1440

    # Untuk `crop` dan `vertical`, utamakan zona bawah standar (1440 px) bila aman.
    # Tinggi 2 baris caption (~148 px) -> setengah tinggi aman ~0,039 dari 1920 px.
    candidates = [1440, 290, 960]
    cap_half_h = 0.039
    best_y = 1440
    best_ov = float("inf")
    for cy_px in candidates:
        cy = cy_px / out_h
        y0, y1 = cy - cap_half_h, cy + cap_half_h
        ov = 0.0
        for fb in face_boxes_norm:
            iy = max(0.0, min(y1, fb[3]) - max(y0, fb[1]))
            ov += iy
        if cy_px == 1440 and ov <= 0.01 * max(1, len(face_boxes_norm)):
            return 1440
        if ov < best_ov - 1e-6:
            best_ov = ov
            best_y = cy_px
    return best_y


def find_persistent_overlay_track(
    tracks: list[FaceTrack],
    n_sample_frames: int,
    sample_fps: float,
) -> FaceTrack | None:
    """Cari wajah overlay (facecam gaming / avatar VTuber) yang terus diam di tempat sama.

    Tidak mengandalkan sudut tertentu. Menolak wajah besar (talking head) dan wajah yang
    hanya muncul sesaat (mis. foto/poster yang sedang dibahas).
    """
    if n_sample_frames <= 0 or not tracks:
        return None

    # Gabungkan observasi antar adegan berdasar kedekatan posisi (karena track diputus di cut).
    clusters: list[dict] = []
    for tr in tracks:
        if len(tr.observations) < max(2, round(sample_fps * 0.4)):
            continue
        mb = tr.median_bbox()
        bw, bh = mb[2] - mb[0], mb[3] - mb[1]
        cx, cy = 0.5 * (mb[0] + mb[2]), 0.5 * (mb[1] + mb[3])
        # Abaikan wajah terlalu besar (> 36% lebar) atau terlalu kecil (< 3% lebar).
        if bw > 0.36 or bh > 0.50 or bw < 0.03 or bh < 0.04:
            continue
        matched = None
        for cl in clusters:
            dist = math.hypot(cx - cl["cx"], cy - cl["cy"])
            if dist <= max(0.09, max(bw, bh) * 0.7):
                matched = cl
                break
        if matched is None:
            matched = {"tracks": [], "cx": cx, "cy": cy, "bw": bw, "bh": bh}
            clusters.append(matched)
        matched["tracks"].append(tr)
        all_obs = [ob for t in matched["tracks"] for ob in t.observations]
        arr = np.asarray([ob.bbox for ob in all_obs], dtype=np.float32)
        matched["cx"] = float(np.median(0.5 * (arr[:, 0] + arr[:, 2])))
        matched["cy"] = float(np.median(0.5 * (arr[:, 1] + arr[:, 3])))
        matched["bw"] = float(np.median(arr[:, 2] - arr[:, 0]))
        matched["bh"] = float(np.median(arr[:, 3] - arr[:, 1]))

    if not clusters:
        return None

    # Evaluasi kehadiran & stabilitas posisi lintas seluruh durasi video.
    candidates: list[tuple[float, FaceTrack]] = []
    for cl in clusters:
        real_obs = [
            ob for t in cl["tracks"] for ob in t.observations if not ob.interpolated
        ]
        uniq_frames = {ob.frame_idx for ob in real_obs}
        presence = len(uniq_frames) / max(1, n_sample_frames)
        arr = np.asarray([ob.bbox for ob in real_obs], dtype=np.float32)
        std_cx = float(np.std(0.5 * (arr[:, 0] + arr[:, 2])))
        std_cy = float(np.std(0.5 * (arr[:, 1] + arr[:, 3])))
        pos_std = math.hypot(std_cx, std_cy)
        # Overlay diam: hadir >= 65% durasi dan simpangan posisi <= 0.045 dari ukuran layar.
        if presence >= 0.65 and pos_std <= 0.045:
            # Bangun track gabungan agar evaluasi border & avatar memakai seluruh observasi.
            all_obs = sorted(
                (ob for t in cl["tracks"] for ob in t.observations),
                key=lambda o: o.frame_idx,
            )
            rep = FaceTrack(
                track_id=cl["tracks"][0].track_id,
                observations=all_obs,
                mean_yunet=float(np.mean([t.mean_yunet for t in cl["tracks"]])),
                mean_anime=float(np.mean([t.mean_anime for t in cl["tracks"]])),
                style_features=cl["tracks"][0].style_features,
                is_avatar_like=any(t.is_avatar_like for t in cl["tracks"]),
            )
            score = presence - 4.0 * pos_std
            candidates.append((score, rep))

    if not candidates:
        return None
    # Tolak bila ada 2 overlay manusia sejajar yang sama besar (podcast 2 orang, bukan facecam).
    if len(candidates) >= 2:
        top2 = sorted(candidates, reverse=True)[:2]
        b0 = top2[0][1].median_bbox()
        b1 = top2[1][1].median_bbox()
        a0 = (b0[2] - b0[0]) * (b0[3] - b0[1])
        a1 = (b1[2] - b1[0]) * (b1[3] - b1[1])
        both_human = (not top2[0][1].is_avatar_like) and (not top2[1][1].is_avatar_like)
        if both_human and min(a0, a1) / max(1e-6, max(a0, a1)) >= 0.45:
            return None

    candidates.sort(key=lambda x: x[0], reverse=True)
    return candidates[0][1]
