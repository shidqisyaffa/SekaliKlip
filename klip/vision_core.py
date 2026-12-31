"""Algoritma inti analisis visual tanpa GPU/ONNX (MFCC, NMS, tracking, facecam, planner).

Seluruh koordinat kotak wajah dan facecam dinormalisasi ke `[0, 1]` relatif terhadap
`(display_width, display_height)` agar tidak bergantung pada resolusi decode.
Tidak pernah membaca berkas anotasi atau JSON penilaian eksternal.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field, replace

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
    mad_thresh: float = 0.14,
) -> list[tuple[int, int]]:
    """Kembalikan daftar rentang indeks frame `[start_idx, end_idx)` tiap adegan.

    Memakai selisih histogram warna + beda kecerahan + MAD piksel spasial sehingga
    potongan antar kamera berlatar sama tetap tertangkap.
    """
    n = len(frames_small_rgb)
    if n == 0:
        return []
    if n == 1:
        return [(0, 1)]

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
            (
                h_diff >= hist_thresh
                or g_diff >= mad_thresh
                or (h_diff >= hist_thresh * 0.65 and g_diff >= luma_thresh)
            )
            and (i - cuts[-1]) >= min_gap
        ):
            cuts.append(i)
        prev_h, prev_g = cur_h, cur_g

    scenes: list[tuple[int, int]] = []
    for k, s0 in enumerate(cuts):
        s1 = cuts[k + 1] if k + 1 < len(cuts) else n
        scenes.append((s0, s1))
    return scenes


def detect_cuts_from_scdet_mafd(
    mafd_per_frame: list[float],
    fps: float,
    min_scene_s: float = 0.8,
    min_hard_scene_s: float = 0.3,
    hard_thresh: float = 11.0,
    fade_thresh: float = 1.2,
    fade_min_frames: int = 5,
    fade_min_sum: float = 12.0,
) -> list[int]:
    """Deteksi indeks frame potong keras & pudar silang (sebagai 1 batas) dari kurva MAFD `scdet`.

    - Potong keras: puncak tajam lokal (`mafd[i] >= max(hard_thresh, 3.2 * local_med)` dan
      jauh lebih tinggi daripada tetangganya).
    - Pudar silang: dataran tinggi `mafd >= max(fade_thresh, 1.8 * baseline)` selama
      >= `fade_min_frames` frame dengan jumlah perubahan kumulatif >= `fade_min_sum`;
      digabung menjadi SATU titik potong tepat di titik puncak/tengah dataran.
    """
    n = len(mafd_per_frame)
    if n < 3:
        return []
    arr = np.asarray(mafd_per_frame, dtype=np.float32)
    min_gap = max(2, int(round(min_scene_s * fps)))
    # Potongan keras boleh lebih rapat; 0,3 dtk cukup untuk menyatukan kilat lampu kamera.
    min_hard_gap = max(2, int(round(min_hard_scene_s * fps)))
    global_med = float(np.median(arr[1:])) if n > 1 else 0.0
    baseline = max(0.5, global_med)

    cuts: list[int] = []
    # 1. Pindai dari frame 1; gunakan lokal median +-12 frame agar gerakan kamera biasa tak palsu.
    i = 1
    while i < n:
        lo = max(1, i - 12)
        hi = min(n, i + 13)
        neigh = np.concatenate([arr[lo:i], arr[i + 1 : hi]])
        loc_med = float(np.median(neigh)) if neigh.size > 0 else baseline
        loc_ref = max(baseline, loc_med)
        val = float(arr[i])

        # Cek potong keras: puncak tajam satu frame.
        left_v = float(arr[i - 1])
        right_v = float(arr[i + 1]) if i + 1 < n else 0.0
        is_spike = (
            val >= max(hard_thresh, loc_ref * 3.0)
            and val >= max(left_v, right_v) * 1.45
        )
        if is_spike:
            if not cuts or (i - cuts[-1]) >= min_hard_gap:
                cuts.append(i)
            elif val > float(arr[cuts[-1]]):
                cuts[-1] = i
            i += 1
            continue

        # Cek pudar silang: gunakan baseline GLOBAL (bukan median lokal +-12 frame,
        # karena dataran pudar silang sepanjang 10-20 frame ikut menaikkan median lokal!).
        # Hentikan pemindaian bila bertemu lonjakan potong keras (`>= hard_thresh`)
        # agar potong keras di tengah adegan gerak cepat tidak tertelan sebagai pudar silang.
        fade_hi = max(fade_thresh, global_med * 3.5)
        if val >= fade_hi and val >= 1.0:
            j = i
            hit_hard = False
            while j < n and float(arr[j]) >= max(0.8, fade_hi * 0.65):
                if j > i and float(arr[j]) >= hard_thresh:
                    hit_hard = True
                    break
                j += 1
            run_len = j - i
            run_sum = float(np.sum(arr[i:j]))
            run_med = float(np.median(arr[i:j])) if run_len > 0 else 0.0
            run_peak = float(np.max(arr[i:j])) if run_len > 0 else 0.0
            if (
                run_len >= fade_min_frames
                and run_sum >= fade_min_sum
                and run_med >= max(1.0, global_med * 4.0)
                and run_peak < hard_thresh * 2.2
                and not hit_hard
            ):
                mid = i + run_len // 2
                if not cuts or (mid - cuts[-1]) >= min_gap:
                    cuts.append(mid)
                i = j
                continue
            i = j
            continue
        i += 1
    return sorted(cuts)


def face_blocks(has_face: list[bool]) -> list[tuple[int, int, bool]]:
    """Bagi satu adegan menjadi blok `(awal, akhir, ada_wajah)`.

    Satu sampel tanpa wajah selalu ikut blok berwajah di sebelahnya, juga di awal adegan;
    kalau tidak, gambar berkedip ke latar blur selama sepersekian detik.
    """
    blocks: list[tuple[int, int, bool]] = []
    for i, ok in enumerate(has_face):
        if blocks and blocks[-1][2] == ok:
            blocks[-1] = (blocks[-1][0], i + 1, ok)
        else:
            blocks.append((i, i + 1, ok))
    if any(has_face):
        blocks = [(a, b, ok or b - a < 2) for a, b, ok in blocks]
    out: list[tuple[int, int, bool]] = []
    for a, b, ok in blocks:
        if out and out[-1][2] == ok:
            out[-1] = (out[-1][0], b, ok)
        else:
            out.append((a, b, ok))
    return out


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
        return {
            "flat_ratio": 0.0,
            "cheek_flat_ratio": 0.0,
            "sat_mean": 0.0,
            "edge_ratio": 0.0,
            "skin_ratio": 0.0,
        }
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
    # Area pipi/tengah wajah (menghindari rambut/latar): avatar rata-cel jauh lebih halus
    # daripada tekstur pori/derau sensor kulit manusia.
    gh, gw = gmag.shape
    cy0, cy1 = int(0.32 * gh), max(int(0.32 * gh) + 1, int(0.72 * gh))
    cx0, cx1 = int(0.22 * gw), max(int(0.22 * gw) + 1, int(0.78 * gw))
    cheek_flat = float(np.mean(gmag[cy0:cy1, cx0:cx1] < 2.5))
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
        "cheek_flat_ratio": round(cheek_flat, 4),
        "sat_mean": round(sat_mean, 4),
        "edge_ratio": round(edge_ratio, 4),
        "skin_ratio": round(skin_ratio, 4),
    }


def is_avatar_evidence(track: FaceTrack) -> bool:
    """Putuskan apakah lintasan lebih cocok avatar ilustrasi berdasarkan bukti gabungan.

    Tidak pernah menolak avatar hanya karena warna kulit cocok dengan manusia: gambar
    anime bernada kulit hangat tetap dikenali lewat kombinasi tepi tinta tajam, area
    pipi cel-shaded rata, dan skor detektor anime.
    """
    sf = track.style_features
    if not sf:
        return False
    flat = sf.get("flat_ratio", 0.0)
    cheek_flat = sf.get("cheek_flat_ratio", flat)
    edge = sf.get("edge_ratio", 0.0)
    skin = sf.get("skin_ratio", 0.0)
    anime_s = track.mean_anime
    yunet_s = track.mean_yunet

    # Wajah manusia bermasker/terhalang tanpa sinyal detektor anime tidak boleh
    # diklasifikasikan sebagai avatar hanya karena masker terlihat rata dan bertepi tegas.
    if anime_s < 0.40:
        return False
    # Bila YuNet sangat yakin manusia (>= 0,85), hanya tandai sebagai avatar jika
    # permukaan pipi BENAR-BENAR cel-shaded rata DAN bergaris tinta tajam (menghindari
    # salah deteksi wajah berkacamata/berjenggot/bermasker seperti Rachmat & Milo).
    if yunet_s >= 0.85 and not (edge >= 0.10 and cheek_flat >= 0.65 and flat >= 0.48):
        return False
    if yunet_s >= 0.80 and edge < 0.045 and cheek_flat < 0.65 and flat < 0.55:
        return False
    if yunet_s >= 0.82 and edge < 0.065 and anime_s < 0.65 and skin >= 0.30:
        return False

    avatar_pts = 0
    if anime_s >= 0.65:
        avatar_pts += 2
    elif anime_s >= 0.45:
        avatar_pts += 1
    if edge >= 0.11:
        avatar_pts += 2
    elif edge >= 0.075:
        avatar_pts += 1
    if flat >= 0.55 or cheek_flat >= 0.72:
        avatar_pts += 2
    elif flat >= 0.45 or cheek_flat >= 0.58:
        avatar_pts += 1
    if yunet_s < 0.55:
        avatar_pts += 2
    elif yunet_s < 0.75 and anime_s > yunet_s:
        avatar_pts += 1
    # Warna kulit tidak dipakai sebagai syarat gugur; hanya penambah kecil bila non-kulit.
    if skin < 0.22 and edge >= 0.06:
        avatar_pts += 1
    return avatar_pts >= 4


# ---------- 6. Deteksi kotak facecam PiP (bebas sudut & bebas ukuran) ----------

def detect_facecam_border(
    frames_rgb: np.ndarray,
    face_bbox_norm: tuple[float, float, float, float],
) -> tuple[tuple[float, float, float, float] | None, float]:
    """Cari batas persegi panjang facecam di sekitar wajah diam tanpa asumsi pojok tertentu.

    Perbaikan Fase 2b (anti-melar ke HUD statis & akurat untuk cam tanpa bingkai):
    - Tiap sisi dinilai dari **cakupan panjang sisi** (`coverage`: fraksi piksel sepanjang
      sisi yang benar-benar berupa garis tepi persisten) dan **median** gradien (bukan
      rata-rata yang mudah dikecoh oleh beberapa tombol HUD kontras).
    - Memadukan **lompatan gerak temporal** & **diskontinuitas warna median** antara bagian
      dalam webcam dan luar (gameplay), sehingga sisi cam tanpa bingkai tetap berhenti
      tepat di sambungan dan tidak melar memuat tombol HUD di sebelahnya.
    """
    n_f, h, w, _ = frames_rgb.shape
    if n_f < 3 or h < 64 or w < 64:
        return None, 0.0

    idxs = np.linspace(0, n_f - 1, min(36, n_f), dtype=np.int32)
    sample = frames_rgb[idxs].astype(np.float32)
    luma = 0.299 * sample[:, :, :, 0] + 0.587 * sample[:, :, :, 1] + 0.114 * sample[:, :, :, 2]

    # Gradien persisten antar frame (persentil ke-25 & median).
    gx = np.abs(luma[:, :, 1:] - luma[:, :, :-1])  # [T, H, W-1]
    gy = np.abs(luma[:, 1:, :] - luma[:, :-1, :])  # [T, H-1, W]
    gx_p = np.percentile(gx, 25, axis=0)
    gy_p = np.percentile(gy, 25, axis=0)

    # Diskontinuitas warna median lintas frame: dinding/latar webcam hampir statis
    # sementara gameplay bergerak merata ke warna yang berbeda.
    med_rgb = np.median(sample, axis=0)  # [H, W, 3]
    dx_med = np.mean(np.abs(med_rgb[:, 1:, :] - med_rgb[:, :-1, :]), axis=2)  # [H, W-1]
    dy_med = np.mean(np.abs(med_rgb[1:, :, :] - med_rgb[:-1, :, :]), axis=2)  # [H-1, W]

    # Peta gerak temporal (std luma antar frame): biasanya jauh lebih rendah di latar cam
    # dibanding gameplay di luarnya.
    luma_std = np.std(luma, axis=0)  # [H, W]
    diff_std_x = np.abs(luma_std[:, 1:] - luma_std[:, :-1])
    diff_std_y = np.abs(luma_std[1:, :] - luma_std[:-1, :])

    # Gabungkan sinyal kekuatan tepi per piksel tanpa didominasi beberapa benda terang.
    ex_pix = np.maximum(gx_p, 0.7 * dx_med)
    ey_pix = np.maximum(gy_p, 0.7 * dy_med)

    fx0 = max(0, int(round(face_bbox_norm[0] * w)))
    fy0 = max(0, int(round(face_bbox_norm[1] * h)))
    fx1 = min(w, int(round(face_bbox_norm[2] * w)))
    fy1 = min(h, int(round(face_bbox_norm[3] * h)))
    fw = max(8, fx1 - fx0)
    fh = max(8, fy1 - fy0)

    # Izinkan pencarian dimulai sedikit di dalam pinggir kotak wajah karena detektor
    # wajah (mis. dagu/jenggot) kadang melampaui tepi bawah facecam yang ketat.
    left_lo = max(0, fx0 - int(round(fw * 3.0)))
    left_hi = min(w - 2, max(left_lo + 1, fx0 + int(round(fw * 0.08))))
    right_lo = max(1, fx1 - int(round(fw * 0.08)))
    right_hi = min(w - 1, max(right_lo + 1, fx1 + int(round(fw * 3.0))))
    top_lo = max(0, fy0 - int(round(fh * 2.2)))
    top_hi = min(h - 2, max(top_lo + 1, fy0 + int(round(fh * 0.10))))
    bot_lo = max(1, fy1 - int(round(fh * 0.18)))
    bot_hi = min(h - 1, max(bot_lo + 1, fy1 + int(round(fh * 2.6))))

    def _side_scores(
        e_map: np.ndarray,
        m_map: np.ndarray,
        lo: int,
        hi: int,
        span0: int,
        span1: int,
        is_vert: bool,
        outward_dir: int,
        perp_edge_map: np.ndarray | None = None,
        perp_rows: tuple[int, int] | None = None,
    ) -> tuple[int, float, float]:
        """Nilai setiap kandidat garis dari `coverage`, `median` gradien, & lompatan gerak.

        Perbaikan Fase 2c (tahan garis tegak kuat di dalam facecam seperti rak buku,
        kusen pintu, gorden, dan lemari):
        - Tidak berhenti dini pada garis solid pertama bila kedua sisinya sama-sama diam
          (bukan batas antara webcam statis dan gameplay bergerak) dan masih ada garis
          solid lebih luar yang memisahkan gerak temporal atau tempat tepi tegak lurus
          berakhir.
        """
        if hi <= lo or span1 <= span0 + 4:
            return lo, 0.0, 0.0
        if is_vert:
            strip_e = e_map[span0:span1, lo:hi]  # [span, K]
            strip_m = m_map[span0:span1, lo:hi]
            axis = 0
        else:
            strip_e = e_map[lo:hi, span0:span1]  # [K, span]
            strip_m = m_map[lo:hi, span0:span1]
            axis = 1
        cov_strong = np.mean(strip_e >= 6.0, axis=axis)
        cov_soft = np.mean(strip_e >= 3.2, axis=axis)
        med_e = np.median(strip_e, axis=axis)
        med_m = np.median(strip_m, axis=axis)
        score = (
            18.0 * cov_strong
            + 7.0 * cov_soft
            + np.minimum(14.0, med_e) * 0.65
            + np.minimum(10.0, med_m) * 0.35
        )
        k_len = len(score)
        order = range(k_len - 1, -1, -1) if outward_dir < 0 else range(k_len)
        best_i = int(np.argmax(score))
        best_sc = float(score[best_i])

        # Kumpulkan semua kandidat garis solid penuh (dari dalam ke luar).
        solid_cands: list[int] = [
            idx for idx in order
            if float(cov_strong[idx]) >= 0.85
            and float(med_e[idx]) >= 8.0
            and float(score[idx]) >= 21.5
        ]
        if not solid_cands:
            return lo + best_i, best_sc, float(cov_strong[best_i])

        def _is_real_outer_boundary(idx: int) -> tuple[bool, bool]:
            """Kembalikan `(has_motion_jump, perp_terminates)` di sekitar posisi kandidat."""
            pos = lo + idx
            # Bandingkan gerak temporal sisi dalam vs luar (webcam diam, gameplay bergerak).
            if is_vert:
                in_a, in_b = (
                    (pos + 3, min(w, pos + 16))
                    if outward_dir < 0
                    else (max(0, pos - 15), max(0, pos - 2))
                )
                out_a, out_b = (
                    (max(0, pos - 15), max(0, pos - 2))
                    if outward_dir < 0
                    else (pos + 3, min(w, pos + 16))
                )
                in_blk = luma_std[span0:span1, in_a:in_b] if in_b > in_a else None
                out_blk = luma_std[span0:span1, out_a:out_b] if out_b > out_a else None
            else:
                in_a, in_b = (
                    (pos + 3, min(h, pos + 16))
                    if outward_dir < 0
                    else (max(0, pos - 15), max(0, pos - 2))
                )
                out_a, out_b = (
                    (max(0, pos - 15), max(0, pos - 2))
                    if outward_dir < 0
                    else (pos + 3, min(h, pos + 16))
                )
                in_blk = luma_std[in_a:in_b, span0:span1] if in_b > in_a else None
                out_blk = luma_std[out_a:out_b, span0:span1] if out_b > out_a else None

            if in_blk is not None and out_blk is not None and in_blk.size > 0 and out_blk.size > 0:
                in_s = float(np.median(in_blk))
                out_s = float(np.median(out_blk))
                out_p75 = float(np.percentile(out_blk, 75))
                has_motion = (
                    out_s >= max(4.2, in_s * 1.45 + 1.8)
                    or out_p75 >= max(7.0, in_s * 1.85 + 2.5)
                )
            else:
                # Sisi menempel tepi layar -> anggap sah sebagai batas luar.
                has_motion = True

            # Cek apakah garis tegak lurus (tepi atas & bawah) terus berlanjut melewati `pos`
            # (ciri garis interior seperti rak buku/kusen/gorden/lemari) atau berhenti di `pos`.
            perp_terminates = True
            is_closed_border = False
            if perp_edge_map is not None and perp_rows is not None and is_vert:
                pr0, pr1 = perp_rows
                vals_in: list[float] = []
                vals_out: list[float] = []
                for py in (pr0, pr1):
                    py_a, py_b = max(0, py - 3), min(perp_edge_map.shape[0], py + 4)
                    if py_b <= py_a:
                        continue
                    p_in_a, p_in_b = (
                        (pos + 5, min(perp_edge_map.shape[1], pos + 16))
                        if outward_dir < 0
                        else (max(0, pos - 15), max(0, pos - 4))
                    )
                    p_out_a, p_out_b = (
                        (max(0, pos - 15), max(0, pos - 4))
                        if outward_dir < 0
                        else (pos + 5, min(perp_edge_map.shape[1], pos + 16))
                    )
                    if p_in_b > p_in_a and p_out_b > p_out_a:
                        sub_in = np.median(perp_edge_map[py_a:py_b, p_in_a:p_in_b], axis=1)
                        sub_out = np.median(perp_edge_map[py_a:py_b, p_out_a:p_out_b], axis=1)
                        vals_in.append(float(np.max(sub_in)))
                        vals_out.append(float(np.max(sub_out)))
                if vals_in and vals_out:
                    e_in = float(np.mean(vals_in))
                    e_out = float(np.mean(vals_out))
                    # Tepi atas dan bawah yang sama-sama masih terlihat di luar garis ini berarti
                    # kotaknya belum habis, walau di sana kontrasnya jauh lebih lemah (dinding
                    # terang di belakang orang, lalu panel kayu gelap di sampingnya).
                    both_continue = len(vals_out) == 2 and min(vals_out) >= 7.0
                    if e_in >= 6.0 and (both_continue or e_out >= max(5.5, 0.55 * e_in)):
                        perp_terminates = False

                # Deteksi bingkai warna solid tertutup (mis. facecam berbingkai yang menempel
                # ke HUD statis di sampingnya seperti `tl_hud_beside`), tidak aktif untuk cam
                # tanpa bingkai atau garis lemari/rak buku di dalam bingkai putih.
                bi_a, bi_b = (
                    (min(w - 2, pos + 4), min(w, pos + 28))
                    if outward_dir < 0
                    else (max(0, pos - 28), max(1, pos - 4))
                )
                bo_a, bo_b = (
                    (max(0, pos - 16), max(1, pos - 4))
                    if outward_dir < 0
                    else (min(w - 2, pos + 4), min(w, pos + 16))
                )
                if bi_b - bi_a >= 8 and bo_b - bo_a >= 6:
                    def _frame_row_cands(
                        r_ctr: int, wall_y: int
                    ) -> list[tuple[np.ndarray, float, int, float]]:
                        wall_med = np.median(med_rgb[wall_y, bi_a:bi_b, :], axis=0)
                        cands_r: list[tuple[np.ndarray, float, int, float]] = []
                        for ry in range(max(0, r_ctr - 2), min(h, r_ctr + 3)):
                            rw = med_rgb[ry, bi_a:bi_b, :]
                            rs = float(np.mean(np.std(rw, axis=0)))
                            if rs > 18.0:
                                continue
                            rm = np.median(rw, axis=0)
                            om = np.median(med_rgb[ry, bo_a:bo_b, :], axis=0)
                            wd = float(np.linalg.norm(rm - wall_med))
                            od = float(np.linalg.norm(rm - om))
                            if wd >= 45.0 and od >= 65.0:
                                cands_r.append((rm, rs, ry, min(wd, od)))
                        return cands_r

                    top_cands = _frame_row_cands(pr0, min(h - 1, pr0 + 9))
                    bot_cands = _frame_row_cands(pr1, max(0, pr1 - 9))
                    best_pair = None
                    for tc in top_cands:
                        for bc in bot_cands:
                            tb_dist = float(np.linalg.norm(tc[0] - bc[0]))
                            if tb_dist <= 65.0:
                                sc_p = min(tc[3], bc[3]) - 0.2 * tb_dist
                                if best_pair is None or sc_p > best_pair[0]:
                                    best_pair = (sc_p, tc[0], bc[0])
                    if best_pair is not None:
                        _, t_med, b_med = best_pair
                        for col_x in range(max(0, pos - 1), min(w, pos + 2)):
                            col = med_rgb[span0:span1, col_x, :]
                            if col.shape[0] < 8:
                                continue
                            col_std = float(np.mean(np.std(col, axis=0)))
                            col_med = np.median(col, axis=0)
                            if (
                                col_std <= 32.0
                                and float(np.linalg.norm(col_med - t_med)) <= 115.0
                                and float(np.linalg.norm(col_med - b_med)) <= 115.0
                            ):
                                is_closed_border = True
                                break
            return has_motion, perp_terminates, is_closed_border

        # Pilih kandidat paling dalam yang benar-benar batas luar:
        # - HORIZONTAL: berhenti di garis solid pertama agar tidak melar ke HUD atas/bawah.
        # - VERTIKAL: utamakan bingkai tertutup / tepi berhentinya gerak, sehingga garis
        #   interior (rak buku, kusen, gorden, lemari) selalu dilewati.
        chosen: int | None = None
        if not is_vert:
            chosen = solid_cands[0]
        else:
            evals = [(idx, *_is_real_outer_boundary(idx)) for idx in solid_cands]
            closed = [idx for idx, _, _, cb in evals if cb]
            if closed:
                chosen = closed[0]
            else:
                both = [idx for idx, hm, pe, _ in evals if hm and pe]
                end_only = [idx for idx, _, pe, _ in evals if pe]
                mot_only = [idx for idx, hm, _, _ in evals if hm]
                # Prioritaskan `perp_end=True` (tepi atas & bawah benar-benar berakhir di
                # sudut kotak) di atas gerak lokal saja agar garis kusen di samping bahu
                # bergerak tidak pernah dikira tepi luar facecam.
                chosen = (
                    both[0]
                    if both
                    else (
                        end_only[0]
                        if end_only
                        else (mot_only[0] if mot_only else solid_cands[0])
                    )
                )

        nb_lo = max(0, chosen - 6)
        nb_hi = min(k_len, chosen + 7)
        loc_best = nb_lo + int(np.argmax(score[nb_lo:nb_hi]))
        if float(cov_strong[loc_best]) >= 0.80:
            return lo + loc_best, float(score[loc_best]), float(cov_strong[loc_best])
        return lo + chosen, float(score[chosen]), float(cov_strong[chosen])

    # Estimasi awal wajah + bahu lalu perhalus 3 iterasi.
    # Iterasi 0: cari x0/x1 lebih dulu (menghindari meleset pada `br_noborder`), lalu y0/y1.
    # Iterasi 1-2: gunakan baris y0/y1 yang sudah akurat sebagai `perp_rows` saat menyaring
    # garis tegak interior (rak buku, kusen, gorden, lemari) di kiri/kanan.
    y0 = max(top_lo, fy0 - int(round(fh * 0.55)))
    y1 = min(bot_hi, fy1 + int(round(fh * 1.0)))
    x0 = max(left_lo, fx0 - int(round(fw * 1.0)))
    x1 = min(right_hi, fx1 + int(round(fw * 1.0)))

    scores = (0.0, 0.0, 0.0, 0.0)
    covs = (0.0, 0.0, 0.0, 0.0)
    for it in range(3):
        ys0, ys1 = max(0, y0 + 2), min(h, max(y0 + 10, y1 - 2))
        perp_arg = ey_pix if it > 0 else None
        perp_rows = (max(0, y0 - 1), min(h - 2, y1)) if it > 0 else None
        nx0, sx0, cx0 = _side_scores(
            ex_pix, diff_std_x, left_lo, left_hi, ys0, ys1, True, -1, perp_arg, perp_rows
        )
        nx1, sx1, cx1 = _side_scores(
            ex_pix, diff_std_x, right_lo, right_hi, ys0, ys1, True, +1, perp_arg, perp_rows
        )
        if sx0 >= 9.0:
            x0 = nx0 + 1
        elif fx0 <= int(0.08 * w):
            x0 = 0
        if sx1 >= 9.0:
            x1 = nx1
        elif fx1 >= int(0.92 * w):
            x1 = w

        xs0, xs1 = max(0, x0 + 2), min(w, max(x0 + 10, x1 - 2))
        ny0, sy0, cy0 = _side_scores(ey_pix, diff_std_y, top_lo, top_hi, xs0, xs1, False, -1)
        ny1, sy1, cy1 = _side_scores(ey_pix, diff_std_y, bot_lo, bot_hi, xs0, xs1, False, +1)
        if sy0 >= 9.0:
            y0 = ny0 + 1
        elif fy0 <= int(0.08 * h):
            y0 = 0
        if sy1 >= 9.0:
            y1 = ny1
        elif fy1 >= int(0.92 * h):
            y1 = h
        scores = (sx0, sx1, sy0, sy1)
        covs = (cx0, cx1, cy0, cy1)

    # Geser keluar melewati bingkai solid (2-6 px) hanya jika cakupan tepi tetap tinggi (>= 0,70).
    ys0, ys1 = max(0, y0 + 2), min(h, max(y0 + 10, y1 - 2))
    xs0, xs1 = max(0, x0 + 2), min(w, max(x0 + 10, x1 - 2))
    v_cov = np.mean(ex_pix[ys0:ys1, :] >= 5.0, axis=0)
    h_cov = np.mean(ey_pix[:, xs0:xs1] >= 5.0, axis=1)
    v_med = np.median(ex_pix[ys0:ys1, :], axis=0)
    h_med = np.median(ey_pix[:, xs0:xs1], axis=1)

    def _expand_outer_cov(cov_p: np.ndarray, med_p: np.ndarray, idx: int, direction: int, max_step: int = 6) -> int:  # noqa: E501
        ref = float(med_p[max(0, min(len(med_p) - 1, idx))])
        if ref <= 3.5:
            return idx
        cur = idx
        for step in range(1, max_step + 1):
            nxt = idx + direction * step
            if (
                0 <= nxt < len(cov_p)
                and float(cov_p[nxt]) >= 0.72
                and float(med_p[nxt]) >= max(5.0, 0.35 * ref)
            ):
                cur = nxt
            else:
                break
        return cur

    # Hanya perluas bila sisi benar-benar dekat tepi luar wajah (bukan memanjang ke HUD).
    if scores[0] >= 12.0 and x0 > 0:
        x0 = _expand_outer_cov(v_cov, v_med, max(0, x0 - 1), -1)
    if scores[1] >= 12.0 and x1 < w:
        x1 = min(w, _expand_outer_cov(v_cov, v_med, min(w - 2, x1), +1) + 1)
    if scores[2] >= 12.0 and y0 > 0:
        y0 = _expand_outer_cov(h_cov, h_med, max(0, y0 - 1), -1)
    if scores[3] >= 12.0 and y1 < h:
        y1 = min(h, _expand_outer_cov(h_cov, h_med, min(h - 2, y1), +1) + 1)

    # Uji apakah sekurangnya dua sisi dalam memiliki cakupan tepi persisten kuat.
    strong_sides = sum(1 for sc, cv in zip(scores, covs) if sc >= 11.0 and cv >= 0.50)
    box_w_norm = (x1 - x0) / w
    box_h_norm = (y1 - y0) / h
    if (
        strong_sides < 2
        or box_w_norm > 0.58
        or box_h_norm > 0.65
        or box_w_norm * box_h_norm > 0.28
        or box_w_norm < 0.08
        or box_h_norm < 0.08
    ):
        return None, 0.0

    # Pemeriksaan kontras gerak dalam vs luar sebagai penambah keyakinan.
    in_std = float(np.median(luma_std[y0:y1, x0:x1]))
    pad_m = 16
    oy0, oy1 = max(0, y0 - pad_m), min(h, y1 + pad_m)
    ox0, ox1 = max(0, x0 - pad_m), min(w, x1 + pad_m)
    ring_mask = np.ones((oy1 - oy0, ox1 - ox0), dtype=bool)
    ring_mask[(y0 - oy0) : (y1 - oy0), (x0 - ox0) : (x1 - ox0)] = False
    motion_bonus = 0.0
    if np.any(ring_mask):
        out_std = float(np.median(luma_std[oy0:oy1, ox0:ox1][ring_mask]))
        if out_std > in_std * 1.25 + 2.0:
            motion_bonus = 0.15

    conf = min(1.0, float(np.mean(sorted(covs, reverse=True)[:2])) * 0.90 + motion_bonus)
    bbox = (
        round(max(0.0, x0 / w), 4),
        round(max(0.0, y0 / h), 4),
        round(min(1.0, x1 / w), 4),
        round(min(1.0, y1 / h), 4),
    )
    return bbox, round(conf, 3)


def measure_solid_border_px(
    frames_rgb: np.ndarray,
    box_norm: tuple[float, float, float, float],
    disp_w: int,
    disp_h: int,
    max_scan_small_px: int = 8,
) -> int:
    """Ukur ketebalan bingkai warna solid facecam (piksel video asli) agar terbuang bersih.

    Mengembalikan jumlah piksel inset aman per sisi (termasuk margin kecil untuk chroma bleed
    4:2:0) dengan batas wajar agar kepala tidak ikut terpotong.
    """
    n_f, h, w, _ = frames_rgb.shape
    if n_f < 1 or h < 32 or w < 32:
        return 0
    bx0 = max(0, int(round(box_norm[0] * w)))
    by0 = max(0, int(round(box_norm[1] * h)))
    bx1 = min(w, int(round(box_norm[2] * w)))
    by1 = min(h, int(round(box_norm[3] * h)))
    bw, bh = bx1 - bx0, by1 - by0
    if bw < 24 or bh < 24:
        return 0

    idxs = np.linspace(0, n_f - 1, min(12, n_f), dtype=np.int32)
    med = np.median(frames_rgb[idxs].astype(np.float32), axis=0)
    max_k = min(max_scan_small_px, bw // 10, bh // 10)
    if max_k < 2:
        return 0

    def _side_thickness(strip: np.ndarray) -> int:
        # `strip` berdimensi [max_k + 4, span, 3], indeks 0 paling luar.
        ref = np.median(strip[max_k : max_k + 3], axis=(0, 1))
        thick = 0
        # Cek warna seragam pada setiap baris/kolom dari luar ke dalam.
        for d in range(max_k):
            line = strip[d]  # [span, 3]
            line_med = np.median(line, axis=0)
            line_std = float(np.mean(np.std(line, axis=0)))
            diff_ref = float(np.linalg.norm(line_med - ref))
            # Bingkai warna solid: seragam sepanjang sisi & jelas berbeda dari isi webcam.
            is_solid = (line_std <= 26.0 and diff_ref >= 30.0)
            if not is_solid:
                if d == 0:
                    # Toleransi 1 px pertama jika tercampur anti-alias/kompresi di luar bingkai.
                    continue
                break
            thick = d + 1
        return thick

    sides = [
        med[by0 + 2 : by1 - 2, bx0 : bx0 + max_k + 4, :].transpose(1, 0, 2),          # kiri
        med[by0 + 2 : by1 - 2, bx1 - 1 : bx1 - max_k - 5 : -1, :].transpose(1, 0, 2),  # kanan
        med[by0 : by0 + max_k + 4, bx0 + 2 : bx1 - 2, :],                              # atas
        med[by1 - 1 : by1 - max_k - 5 : -1, bx0 + 2 : bx1 - 2, :],                     # bawah
    ]
    # Gunakan sisi valid (indeks negatif bisa kosong di tepi layar).
    thicks = [
        _side_thickness(st) for st in sides
        if st.shape[0] >= max_k + 3 and st.shape[1] >= 8
    ]
    bpx_small = max(thicks) if thicks else 0
    scale = max(disp_w / max(1, w), disp_h / max(1, h))
    box_min_orig = min((box_norm[2] - box_norm[0]) * disp_w, (box_norm[3] - box_norm[1]) * disp_h)
    max_safe = max(6, int(round(box_min_orig * 0.045)))
    if bpx_small <= 0:
        # Tidak ada bingkai warna solid; cukup inset kecil 2 px genap (hindari garis tipis).
        return min(max_safe, max(2, int(round(scale)) & ~1))
    # Tambahkan margin 4 px (untuk chroma bleed 4:2:0 + pembulatan piksel genap crop/scale).
    inset = int(math.ceil(bpx_small * scale)) + 4
    inset = (inset + 1) & ~1
    return min(max_safe, inset)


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
    content_type: str = ""
    facecam_box: tuple[float, float, float, float] | None = None
    screen_box: tuple[float, float, float, float] | None = None
    pip_ratio: float = 0.35
    pip_content_mode: str = "utuh"
    facecam_inset_px: int = 0
    face_box: tuple[float, float, float, float] | None = None  # rentang wajah di frame sumber
    caption_y: int | None = None
    text_bands: list[tuple[float, float]] = field(default_factory=list)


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
    screen_box: tuple[float, float, float, float] | None = None
    pip_content_mode: str = "utuh"  # "utuh" | "penuh"
    facecam_inset_px: int = 0
    has_burned_in_text: bool = False
    text_bands: list[tuple[float, float]] = field(default_factory=list)

    def to_summary_dict(self) -> dict:
        fc_px = None
        if self.facecam_box is not None:
            bx0, by0, bx1, by1 = self.facecam_box
            fc_px = {
                "x": int(round(bx0 * self.display_width)),
                "y": int(round(by0 * self.display_height)),
                "w": int(round((bx1 - bx0) * self.display_width)),
                "h": int(round((by1 - by0) * self.display_height)),
            }
        return {
            "content_type": self.content_type,
            "confidence": round(self.confidence, 3),
            "reasons": self.reasons,
            "offer_split_screen": self.offer_split_screen,
            "recommended_caption_y": self.recommended_caption_y,
            "facecam_box": list(self.facecam_box) if self.facecam_box else None,
            "facecam_box_px": fc_px,
            "screen_box": list(self.screen_box) if self.screen_box else None,
            "pip_ratio": self.pip_ratio,
            "pip_content_mode": self.pip_content_mode,
            "facecam_inset_px": self.facecam_inset_px,
            "has_burned_in_text": self.has_burned_in_text,
            "text_bands": [list(b) for b in self.text_bands],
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
                    "content_type": s.content_type,
                    "facecam_box": list(s.facecam_box) if s.facecam_box else None,
                    "screen_box": list(s.screen_box) if s.screen_box else None,
                    "pip_ratio": s.pip_ratio,
                    "pip_content_mode": s.pip_content_mode,
                    "facecam_inset_px": s.facecam_inset_px,
                    "face_box": [round(v, 4) for v in s.face_box] if s.face_box else None,
                    "caption_y": s.caption_y,
                    "text_bands": [list(b) for b in s.text_bands],
                }
                for s in self.scenes
            ],
            "num_camera_points": len(self.camera_path),
            "camera_path": self.camera_path,
        }


def detect_burned_text_bands(
    frames_rgb: np.ndarray,
    num_bands: int = 24,
) -> tuple[list[tuple[float, float]], bool]:
    """Deteksi pita horizontal berisi teks bawaan (lower-third, papan nama, subtitle bakar).

    Mengembalikan `(text_bands_norm, has_burned_in_subtitles)`.
    - `text_bands_norm`: daftar `(y0, y1)` pita padat goresan huruf kontras tinggi.
    - `has_burned_in_subtitles`: True bila terdeteksi teks putih berbingkai hitam yang
      berubah antar frame (khas subtitle ucapan terbakar) di bagian tengah/bawah layar.
    """
    n_f, h, w, _ = frames_rgb.shape
    if n_f < 2 or h < 48 or w < 48:
        return [], False

    arr = frames_rgb.astype(np.float32)
    luma = 0.299 * arr[:, :, :, 0] + 0.587 * arr[:, :, :, 1] + 0.114 * arr[:, :, :, 2]
    sat = (
        np.max(arr, axis=3) - np.min(arr, axis=3)
    ) / np.maximum(1.0, np.max(arr, axis=3))

    # Goresan huruf: gradien horizontal tajam (|dx| > 26) di dalam lebar teks [8%..92%].
    x0, x1 = int(0.08 * w), int(0.92 * w)
    dx = np.abs(luma[:, :, 1:] - luma[:, :, :-1])[:, :, x0 : max(x0 + 1, x1 - 1)]
    dy = np.abs(luma[:, 1:, :] - luma[:, :-1, :])[:, :, x0:x1]
    stroke_density = np.mean(dx >= 26.0, axis=2)  # [T, H]

    # Ciri subtitle bakar: piksel putih terang (luma >= 220, sat <= 0.20) bersebelahan
    # dengan outline/latar gelap (luma <= 55) dalam jarak +-4 px horizontal.
    is_white = (luma >= 218.0) & (sat <= 0.22)
    is_dark = luma <= 65.0
    sub_edge = np.zeros((n_f, h, w), dtype=bool)
    for sh in (-4, -3, -2, -1, 1, 2, 3, 4):
        if sh > 0:
            sub_edge[:, :, sh:] |= is_white[:, :, sh:] & is_dark[:, :, :-sh]
        else:
            sub_edge[:, :, :sh] |= is_white[:, :, :sh] & is_dark[:, :, -sh:]
    sub_row = np.mean(sub_edge[:, :, x0:x1], axis=2)  # [T, H]

    # Periksa variasi temporal (subtitle berubah antar kalimat, papan nama tetap diam).
    t_diff = np.mean(np.abs(luma[1:, :, x0:x1] - luma[:-1, :, x0:x1]), axis=2)  # [T-1, H]

    bands: list[tuple[float, float]] = []
    has_subs = False
    bh = h / num_bands
    for bi in range(num_bands):
        y0 = int(round(bi * bh))
        y1 = min(h, max(y0 + 1, int(round((bi + 1) * bh))))
        # 1. Pita teks umum (goresan huruf persisten atau garis kotak papan nama kontras).
        row_stroke_per_f = np.mean(stroke_density[:, y0:y1], axis=1)
        row_stroke_p50 = float(np.median(row_stroke_per_f))
        row_sub_per_f = np.mean(sub_row[:, y0:y1], axis=1)
        sub_frac = float(np.mean(row_sub_per_f >= 0.008))
        # Papan nama / lower-third biasanya punya kontras warna datar tajam + huruf putih.
        row_sub_p50 = float(np.median(row_sub_per_f))
        dy_y1 = min(dy.shape[1], y1)
        dy_y0 = min(dy_y1 - 1, y0) if dy_y1 > 0 else 0
        bar_horiz = float(np.mean(dy[:, dy_y0:dy_y1, :] >= 30.0)) if dy_y1 > dy_y0 else 0.0

        is_text_band = (
            row_stroke_p50 >= 0.042
            or (row_sub_p50 >= 0.006 and bar_horiz >= 0.025)
            or sub_frac >= 0.40
        )
        # Filter tepi layar paling atas/bawah tempat dekorasi/border sering berada.
        yn0, yn1 = y0 / h, y1 / h
        if is_text_band and yn0 >= 0.05 and yn1 <= 0.96:
            if bands and yn0 <= bands[-1][1] + 0.01:
                bands[-1] = (bands[-1][0], round(yn1, 4))
            else:
                bands.append((round(yn0, 4), round(yn1, 4)))

        # Deteksi khusus subtitle ucapan terbakar (bagian bawah/tengah, berubah antar frame).
        td_band = float(np.mean(t_diff[:, y0:y1]))
        if 0.45 <= yn0 <= 0.90 and sub_frac >= 0.45 and td_band >= 3.0 and row_stroke_p50 >= 0.032:
            has_subs = True

    return bands, has_subs


def choose_safe_caption_y(
    face_boxes_norm: list[tuple[float, float, float, float]],
    mode: str,
    pip_ratio: float = 0.35,
    out_w: int = 1080,
    out_h: int = 1920,
    text_bands_norm: list[tuple[float, float]] | None = None,
    pip_gap_y_px: int | None = None,
) -> int:
    """Pilih koordinat vertikal caption yang bebas wajah, facecam/avatar, dan teks bawaan."""
    if mode == "split_two":
        return 960
    if mode == "pip_split":
        if pip_gap_y_px is not None:
            return max(290, min(1440, int(pip_gap_y_px)))
        seam = int(round(out_h * pip_ratio))
        return max(290, min(1440, seam))

    # Untuk `crop`, `vertical`, `blur`, dan `hitam`, hindari wajah DAN pita teks bawaan.
    # Tinggi 2 baris caption (~148 px) -> setengah tinggi aman ~0,042 dari 1920 px.
    candidates = [1440, 290, 960, 1180, 460]
    cap_half_h = 0.042
    t_bands = text_bands_norm or []
    best_y = 1440
    best_cost = float("inf")
    for cy_px in candidates:
        cy = cy_px / out_h
        y0, y1 = cy - cap_half_h, cy + cap_half_h
        face_ov = 0.0
        for fb in face_boxes_norm:
            iy = max(0.0, min(y1, fb[3]) - max(y0, fb[1]))
            face_ov += iy
        text_ov = 0.0
        for tb0, tb1 in t_bands:
            iy = max(0.0, min(y1, tb1) - max(y0, tb0))
            text_ov += iy
        cost = face_ov * 3.0 + text_ov * 2.5
        if cy_px == 1440 and face_ov <= 0.008 * max(1, len(face_boxes_norm)) and text_ov <= 0.006:
            return 1440
        # Prioritaskan posisi bawah -> atas -> tengah bila sama-sama bersih.
        pref_pen = {1440: 0.0, 290: 0.005, 1180: 0.009, 460: 0.011, 960: 0.015}.get(cy_px, 0.02)
        total = cost + pref_pen
        if total < best_cost - 1e-6:
            best_cost = total
            best_y = cy_px
    return best_y


# Lebar minimum terhadap subjek terbesar agar wajah kedua dianggap orang/avatar sungguhan,
# bukan boneka, poster, atau sampul buku yang kebetulan mirip wajah.
PROMINENT_WIDTH_RATIO = 0.45


def prominent_tracks(tracks: list[FaceTrack]) -> list[FaceTrack]:
    """Buang lintasan yang jauh lebih kecil dari subjek terbesar."""
    if not tracks:
        return []
    widths = [t.size_median()[0] for t in tracks]
    limit = PROMINENT_WIDTH_RATIO * max(widths)
    return [t for t, w in zip(tracks, widths) if w >= limit]


def face_range(track: FaceTrack) -> tuple[float, float, float, float]:
    """Kotak yang memuat wajah hampir sepanjang adegan (persentil 5-95 tiap sisi)."""
    obs = [o for o in track.observations if not o.interpolated] or track.observations
    arr = np.asarray([o.bbox for o in obs], dtype=np.float32)
    lo = np.percentile(arr[:, :2], 5, axis=0)
    hi = np.percentile(arr[:, 2:], 95, axis=0)
    return (float(lo[0]), float(lo[1]), float(hi[0]), float(hi[1]))


@dataclass(frozen=True)
class OverlayCandidate:
    """Facecam atau avatar yang ditemukan di satu adegan."""

    kind: str  # "gaming" | "vtuber"
    box: tuple[float, float, float, float]  # kotak panel (facecam / area avatar)
    face: tuple[float, float, float, float]
    duration_s: float
    conf: float
    inset_px: int = 0


def _center_dist(
    a: tuple[float, float, float, float], b: tuple[float, float, float, float]
) -> float:
    return math.hypot(0.5 * (a[0] + a[2] - b[0] - b[2]), 0.5 * (a[1] + a[3] - b[1] - b[3]))


def relative_box(
    inner: tuple[float, float, float, float], outer: tuple[float, float, float, float]
) -> tuple[float, float, float, float]:
    """Nyatakan `inner` relatif terhadap `outer` (0..1), dijepit ke dalamnya."""
    w, h = max(1e-6, outer[2] - outer[0]), max(1e-6, outer[3] - outer[1])

    def _c(v: float) -> float:
        return max(0.0, min(1.0, v))

    return (
        _c((inner[0] - outer[0]) / w), _c((inner[1] - outer[1]) / h),
        _c((inner[2] - outer[0]) / w), _c((inner[3] - outer[1]) / h),
    )


def same_overlay(a: OverlayCandidate, b: OverlayCandidate) -> bool:
    return (
        a.kind == b.kind
        and box_iou(a.box, b.box) >= 0.45
        and _center_dist(a.face, b.face) <= 0.06
    )


def stabilize_overlays(cands: list[OverlayCandidate | None]) -> list[OverlayCandidate | None]:
    """Samakan kotak overlay yang sama di semua adegan.

    Pergantian isi layar memecah video menjadi banyak adegan, padahal facecam/avatarnya diam.
    Kotak per adegan dipilih dari adegan yang paling lama dan paling yakin supaya panelnya
    tidak berganti ukuran, dan rentang wajahnya digabung supaya wajah muat di semua adegan.
    """
    order = sorted(
        (i for i, c in enumerate(cands) if c is not None),
        key=lambda i: -cands[i].duration_s,  # type: ignore[union-attr]
    )
    groups: list[list[int]] = []
    for i in order:
        for g in groups:
            if same_overlay(cands[g[0]], cands[i]):  # type: ignore[arg-type]
                g.append(i)
                break
        else:
            groups.append([i])

    out: list[OverlayCandidate | None] = list(cands)
    for g in groups:
        mem = [cands[i] for i in g]
        weight = [max(0.05, m.duration_s) * max(0.05, m.conf) for m in mem]  # type: ignore[union-attr]
        rep = max(
            mem,
            key=lambda m: sum(w * box_iou(m.box, n.box) for w, n in zip(weight, mem)),  # type: ignore[union-attr]
        )
        assert rep is not None
        rw, rh = rep.box[2] - rep.box[0], rep.box[3] - rep.box[1]
        faces = []
        for i, m in zip(g, mem):
            assert m is not None
            mw, mh = m.box[2] - m.box[0], m.box[3] - m.box[1]
            # Ukuran sama tetapi letaknya bergeser = facecam memang dipindah, bukan salah ukur.
            moved = (
                m.kind == "gaming"
                and abs(mw / rw - 1.0) <= 0.08
                and abs(mh / rh - 1.0) <= 0.08
                and _center_dist(m.box, rep.box) > 0.015
            )
            if not moved:
                out[i] = replace(m, box=rep.box, inset_px=rep.inset_px)
                faces.append(m.face)
        if faces:
            arr = np.asarray(faces, dtype=np.float32)
            union = (
                float(max(rep.box[0], arr[:, 0].min())), float(max(rep.box[1], arr[:, 1].min())),
                float(min(rep.box[2], arr[:, 2].max())), float(min(rep.box[3], arr[:, 3].max())),
            )
            for i in g:
                if out[i] is not None and out[i].box == rep.box:  # type: ignore[union-attr]
                    out[i] = replace(out[i], face=union)  # type: ignore[type-var]
    return out


# ---------- Panel facecam dan posisi caption untuk susunan dua panel ----------

PIP_RATIO_MIN, PIP_RATIO_DEFAULT, PIP_RATIO_MAX = 0.30, 0.35, 0.50
# Ruang untuk rambut di atas kotak wajah dan dagu di bawahnya.
FACE_MARGIN_TOP, FACE_MARGIN_BOTTOM = 0.14, 0.06


def choose_facecam_pip_ratio(
    cam_w: int, cam_h: int, face: tuple[float, float, float, float],
    out_w: int = 1080, out_h: int = 1920,
) -> float:
    """Tinggi panel atas yang cukup untuk menampilkan wajah utuh (wajah relatif ke facecam)."""
    y0 = max(0.0, face[1] - FACE_MARGIN_TOP * (face[3] - face[1]))
    y1 = min(1.0, face[3] + FACE_MARGIN_BOTTOM * (face[3] - face[1]))
    need = (y1 - y0) * cam_h / max(1, cam_w) * out_w / out_h
    ratio = math.ceil(max(PIP_RATIO_DEFAULT, need) * 1000 - 1e-6) / 1000
    return max(PIP_RATIO_MIN, min(PIP_RATIO_MAX, ratio))


def facecam_panel_crop(
    cam_w: int, cam_h: int, panel_w: int, panel_h: int,
    face: tuple[float, float, float, float] | None,
) -> tuple[int, int, int, int]:
    """Potongan `(x, y, w, h)` terbesar berperbandingan panel yang memuat wajah."""
    ar = panel_w / panel_h
    cw, ch = (cam_h * ar, float(cam_h)) if cam_w / cam_h > ar else (float(cam_w), cam_w / ar)
    if face is None:
        cx, cy = 0.5 * cam_w, 0.42 * cam_h
    else:
        fh = face[3] - face[1]
        cx = 0.5 * (face[0] + face[2]) * cam_w
        cy = 0.5 * (face[1] + face[3] + (FACE_MARGIN_BOTTOM - FACE_MARGIN_TOP) * fh) * cam_h
    x = max(0.0, min(cam_w - cw, cx - cw / 2))
    y = max(0.0, min(cam_h - ch, cy - ch / 2))
    w_px, h_px = min(cam_w, max(2, round(cw))), min(cam_h, max(2, round(ch)))
    return min(cam_w - w_px, round(x)), min(cam_h - h_px, round(y)), w_px, h_px


def pip_caption_y(content_type: str, pip_ratio: float, disp_w: int, disp_h: int) -> int:
    """Posisi caption untuk susunan dua panel, bebas dari wajah di kedua panel."""
    seam = int(round(1920 * pip_ratio))
    fit_h = int(round(1080 * disp_h / max(1, disp_w)))  # tinggi isi layar yang tampil utuh
    y = seam
    if content_type == "gaming":
        # Tepat di bawah sambungan: dua baris caption tidak menutup mulut di panel facecam.
        y = seam + 100
    elif content_type == "vtuber":
        # Celah blur antara isi layar (atas) dan avatar (bawah).
        fg_bottom = (seam + min(seam, fit_h)) // 2
        y = (fg_bottom + seam) // 2 if seam - fg_bottom >= 140 else seam - 140
    elif content_type == "screenshare":
        # Celah blur antara wajah (atas) dan dokumen (bawah).
        bottom_h = 1920 - seam
        gap = (bottom_h - min(bottom_h, fit_h)) // 2
        y = seam + gap // 2 if gap >= 150 else seam
    return max(290, min(1440, y))


def find_persistent_overlay_tracks(
    tracks: list[FaceTrack],
    n_sample_frames: int,
    sample_fps: float,
) -> list[FaceTrack]:
    """Kembalikan semua lintasan overlay diam (facecam gaming atau avatar VTuber).

    Mendukung deteksi lebih dari satu avatar atau campuran avatar + manusia agar
    aplikasi tidak menyembunyikan subjek lain.
    """
    if n_sample_frames <= 0 or not tracks:
        return []

    clusters: list[dict] = []
    for tr in tracks:
        if len(tr.observations) < max(2, round(sample_fps * 0.4)):
            continue
        mb = tr.median_bbox()
        bw, bh = mb[2] - mb[0], mb[3] - mb[1]
        cx, cy = 0.5 * (mb[0] + mb[2]), 0.5 * (mb[1] + mb[3])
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
        return []

    candidates: list[tuple[float, FaceTrack]] = []
    for cl in clusters:
        real_obs = [ob for t in cl["tracks"] for ob in t.observations if not ob.interpolated]
        uniq_frames = {ob.frame_idx for ob in real_obs}
        presence = len(uniq_frames) / max(1, n_sample_frames)
        arr = np.asarray([ob.bbox for ob in real_obs], dtype=np.float32)
        std_cx = float(np.std(0.5 * (arr[:, 0] + arr[:, 2])))
        std_cy = float(np.std(0.5 * (arr[:, 1] + arr[:, 3])))
        pos_std = math.hypot(std_cx, std_cy)
        if presence >= 0.65 and pos_std <= 0.045:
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
            candidates.append((presence - 4.0 * pos_std, rep))

    keep = {id(t) for t in prominent_tracks([c[1] for c in candidates])}
    candidates = [c for c in candidates if id(c[1]) in keep]
    candidates.sort(key=lambda x: x[0], reverse=True)
    return [c[1] for c in candidates]


def find_persistent_overlay_track(
    tracks: list[FaceTrack],
    n_sample_frames: int,
    sample_fps: float,
) -> FaceTrack | None:
    """Cari SATU wajah overlay tunggal (menolak 2 pembicara podcast sejajar & campuran)."""
    cands = find_persistent_overlay_tracks(tracks, n_sample_frames, sample_fps)
    if not cands:
        return None
    if len(cands) >= 2:
        b0 = cands[0].median_bbox()
        b1 = cands[1].median_bbox()
        a0 = (b0[2] - b0[0]) * (b0[3] - b0[1])
        a1 = (b1[2] - b1[0]) * (b1[3] - b1[1])
        any_avatar = any(c.is_avatar_like for c in cands)
        both_human = (not cands[0].is_avatar_like) and (not cands[1].is_avatar_like)
        # Tolak bila 2 pembicara podcast/video call hadir bersamaan (walau ukuran berbeda),
        # ATAU bila ada >= 2 avatar / campuran manusia+avatar.
        if any_avatar or (both_human and min(a0, a1) / max(1e-6, max(a0, a1)) >= 0.20):
            return None
    return cands[0]
