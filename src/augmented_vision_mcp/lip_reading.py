"""100% Local CPU Lip-Reading & Visual Speech Candidate Lattice Extractor.

Architecture (strictly vision-only; language rescoring happens in the Applet -> LLM):
- Extracts normalized mouth geometry & an aligned 88x88 grayscale mouth ROI per
  tracked speaker using MediaPipe FaceLandmarker lip contours (AGPL-3.0-only).
- Tier 1 (Built-in, zero extra weights): Classifies temporal lip geometry into a
  12-viseme stream, runs lip-motion VAD segmentation, and beam-matches each
  speech slot against a configurable vocabulary/lexicon to produce a timestamped
  Top-K candidate word lattice (`event: lip_candidates`).
- Tier 2 (Optional ONNX VSR backend via `LIP_VSR_ONNX_MODEL` + `onnxruntime`):
  Feeds the aligned 88x88 mouth ROI sequence into any user-supplied permissive
  ONNX visual speech recognition model and decodes CTC logits into the identical
  lattice schema.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
import difflib
import hashlib
import json
import logging
import math
import os
from pathlib import Path
import queue
import re
import threading
import time
from typing import Any, Callable
from urllib import request as urllib_request

import numpy as np

from augmented_vision_mcp.rppg_opencv import (
    LatestFrameGrabber,
    _open_opencv_capture,
    apply_normalized_crop_bgr,
    resolve_video_capture_target,
)

logger = logging.getLogger("augmented_vision_mcp.lip_reading")

# MediaPipe 468/478 FaceMesh outer & inner lip landmark indices
OUTER_LIP_INDICES = (61, 146, 91, 181, 84, 17, 314, 405, 321, 375, 291, 409, 270, 269, 267, 0, 37, 39, 40, 185)
INNER_LIP_INDICES = (78, 95, 88, 178, 87, 14, 317, 402, 318, 324, 308, 415, 310, 311, 312, 13, 82, 81, 80, 191)

# Optional Research-Only Tier-2 ONNX VSR model (NOT bundled; user must explicitly opt in & confirm non-commercial research use)
RESEARCH_VSR_REPO = "eschmechel/auto-avsr-lrs3-vsr-int8-onnx"
RESEARCH_VSR_LICENSE = "lrs3-research-non-commercial (NOT for commercial/production use)"
RESEARCH_VSR_MODEL_URL = f"https://huggingface.co/{RESEARCH_VSR_REPO}/resolve/main/lipread_ctc.int8.onnx"
RESEARCH_VSR_TOKENS_URL = f"https://huggingface.co/{RESEARCH_VSR_REPO}/resolve/main/tokens.json"
RESEARCH_VSR_MODEL_SHA256 = "da02d72ee472eb3d7d50f7dd309bfe81973acb4cac8bb770dd86aa97872f195b"
RESEARCH_VSR_TOKENS_SHA256 = "97f0f20cfebadaf51f7cdb9e7a26835fa0fbd6a956701434e899a4f9934d979c"
DEFAULT_VSR_CACHE_DIR = Path.home() / ".cache" / "realtime-vision-mcp" / "models" / "vsr"

# Exact Auto-AVSR 256x256 canonical reference keypoints derived from mpc001/auto_avsr 20words_mean_face.npy:
# right_eye center (mean 36:42), left_eye center (mean 42:48), nose base (mean 31:36), mouth center (mean 48:68)
_AUTO_AVSR_REF_PTS = np.array(
    [
        [102.0739, 94.2723],   # viewer-left eye center (subject right eye)
        [156.3613, 93.5782],   # viewer-right eye center (subject left eye)
        [129.0037, 135.9034],  # nose base center (MediaPipe 2)
        [129.3134, 157.8230],  # mouth center (mean outer+inner lips)
    ],
    dtype=np.float32,
)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def get_research_vsr_model_status(cache_dir: Path | None = None) -> dict[str, Any]:
    """Returns installation status of the optional research-only ONNX VSR model."""
    explicit = os.environ.get("LIP_VSR_ONNX_MODEL", "").strip()
    if explicit:
        p = Path(explicit)
        return {
            "installed": p.exists(),
            "modelPath": str(p),
            "source": "env:LIP_VSR_ONNX_MODEL",
            "license": "user-supplied",
        }
    target_dir = cache_dir or DEFAULT_VSR_CACHE_DIR
    model_path = target_dir / "lipread_ctc.int8.onnx"
    tokens_path = target_dir / "tokens.json"
    return {
        "installed": model_path.exists() and tokens_path.exists(),
        "modelPath": str(model_path),
        "tokensPath": str(tokens_path),
        "repo": RESEARCH_VSR_REPO,
        "sizeMb": 203.4,
        "license": RESEARCH_VSR_LICENSE,
        "researchOnly": True,
    }


def download_research_vsr_model(
    accept_non_commercial_research_only: bool = False,
    cache_dir: Path | None = None,
    force: bool = False,
) -> dict[str, Any]:
    """Downloads the optional Auto-AVSR INT8 ONNX model ONLY after explicit non-commercial research confirmation."""
    if not accept_non_commercial_research_only:
        return {
            "downloaded": False,
            "status": "confirmation_required",
            "repo": RESEARCH_VSR_REPO,
            "sizeMb": 203.4,
            "license": RESEARCH_VSR_LICENSE,
            "message": (
                "The Auto-AVSR LRS3 INT8 ONNX model (203 MB) is licensed strictly for non-commercial research use only "
                "(not for commercial/production use). Call again with accept_non_commercial_research_only=True to confirm "
                "and download it locally."
            ),
        }

    target_dir = cache_dir or DEFAULT_VSR_CACHE_DIR
    target_dir.mkdir(parents=True, exist_ok=True)
    tokens_path = target_dir / "tokens.json"
    model_path = target_dir / "lipread_ctc.int8.onnx"

    def _fetch(url: str, dest: Path, expected_sha: str) -> None:
        if not force and dest.exists() and _sha256_file(dest) == expected_sha:
            return
        tmp = dest.with_suffix(dest.suffix + ".part")
        req = urllib_request.Request(url, headers={"User-Agent": "realtime-vision-mcp/0.2"})
        with urllib_request.urlopen(req, timeout=300) as resp, tmp.open("wb") as out:
            while True:
                chunk = resp.read(1024 * 1024)
                if not chunk:
                    break
                out.write(chunk)
        actual = _sha256_file(tmp)
        if expected_sha and actual != expected_sha:
            tmp.unlink(missing_ok=True)
            raise ValueError(f"SHA-256 mismatch for {dest.name}: expected {expected_sha}, got {actual}")
        tmp.replace(dest)

    _fetch(RESEARCH_VSR_TOKENS_URL, tokens_path, RESEARCH_VSR_TOKENS_SHA256)
    _fetch(RESEARCH_VSR_MODEL_URL, model_path, RESEARCH_VSR_MODEL_SHA256)
    return {
        "downloaded": True,
        "status": "ready",
        "modelPath": str(model_path),
        "tokensPath": str(tokens_path),
        "repo": RESEARCH_VSR_REPO,
        "license": RESEARCH_VSR_LICENSE,
        "researchOnly": True,
    }

# 12 canonical MPEG-4 / Lee & Yook viseme clusters
VISEME_CLASSES = (
    "SIL",          # Closed / resting lips
    "BILABIAL",     # P, B, M (tight lip closure then release)
    "LABIODENTAL",  # F, V (narrow aperture, lower lip tuck)
    "ROUND_CLOSE",  # O, U, W, OO (narrow width, protruding/rounded)
    "OPEN_WIDE",    # A, AA, AW (large vertical opening)
    "SPREAD_HIGH",  # E, I, EE (wide stretched corners, small aperture)
    "MID_OPEN",     # EH, UH, AH (medium vertical & width)
    "ALVEOLAR",     # T, D, N, L, S, Z
    "POST_ALV",     # SH, CH, J, R
    "VELAR",        # K, G, NG
    "DENTAL",       # TH
    "GLIDE",        # Y, H
)

# Built-in default conversational + YPipe assistant lexicon (always extendable live via set_lip_reading_vocabulary)
DEFAULT_LIP_VOCABULARY: tuple[str, ...] = (
    "hello", "hi", "hey", "yes", "no", "please", "thanks", "thank", "you", "okay", "stop", "start",
    "open", "close", "show", "hide", "check", "run", "test", "save", "help", "wait", "next", "back",
    "pipeline", "python", "ypipe", "heartbeat", "stress", "focus", "camera", "screen", "window",
    "region", "stream", "video", "audio", "model", "agent", "chat", "search", "summary", "report",
    "status", "alert", "monitor", "pause", "resume", "zoom", "meeting", "notes", "email", "send",
    "call", "read", "write", "file", "data", "server", "local", "good", "bad", "high", "low",
    "more", "less", "now", "later", "today", "what", "where", "when", "why", "how", "can", "will",
    "we", "need", "want", "make", "build", "fix", "work", "time", "break", "water", "coffee",
)

# Coarse grapheme-cluster to viseme signature mapping for zero-weight English/general lexicon matching
_DIGRAPH_VISEMES: dict[str, str] = {
    "th": "DENTAL",
    "sh": "POST_ALV",
    "ch": "POST_ALV",
    "ph": "LABIODENTAL",
    "wh": "ROUND_CLOSE",
    "oo": "ROUND_CLOSE",
    "ee": "SPREAD_HIGH",
    "ea": "SPREAD_HIGH",
    "ou": "ROUND_CLOSE",
    "ow": "ROUND_CLOSE",
    "ai": "OPEN_WIDE",
    "ay": "SPREAD_HIGH",
    "ng": "VELAR",
    "ck": "VELAR",
}

_CHAR_VISEMES: dict[str, str] = {
    "p": "BILABIAL", "b": "BILABIAL", "m": "BILABIAL",
    "f": "LABIODENTAL", "v": "LABIODENTAL",
    "o": "ROUND_CLOSE", "u": "ROUND_CLOSE", "w": "ROUND_CLOSE",
    "a": "OPEN_WIDE",
    "e": "SPREAD_HIGH", "i": "SPREAD_HIGH", "y": "GLIDE",
    "t": "ALVEOLAR", "d": "ALVEOLAR", "n": "ALVEOLAR", "l": "ALVEOLAR", "s": "ALVEOLAR", "z": "ALVEOLAR",
    "j": "POST_ALV", "r": "POST_ALV",
    "k": "VELAR", "g": "VELAR", "c": "VELAR", "q": "VELAR", "x": "VELAR",
    "h": "GLIDE",
}

# Soft viseme confusion similarity matrix (1.0 = exact match, 0.55 = confusable homophene family)
_VISEME_FAMILIES: dict[str, set[str]] = {
    "BILABIAL": {"BILABIAL", "LABIODENTAL", "SIL"},
    "LABIODENTAL": {"LABIODENTAL", "BILABIAL", "DENTAL"},
    "ROUND_CLOSE": {"ROUND_CLOSE", "POST_ALV", "MID_OPEN"},
    "OPEN_WIDE": {"OPEN_WIDE", "MID_OPEN"},
    "SPREAD_HIGH": {"SPREAD_HIGH", "ALVEOLAR", "GLIDE"},
    "MID_OPEN": {"MID_OPEN", "OPEN_WIDE", "VELAR", "GLIDE"},
    "ALVEOLAR": {"ALVEOLAR", "DENTAL", "SPREAD_HIGH", "VELAR"},
    "POST_ALV": {"POST_ALV", "ROUND_CLOSE", "ALVEOLAR"},
    "VELAR": {"VELAR", "MID_OPEN", "ALVEOLAR"},
    "DENTAL": {"DENTAL", "ALVEOLAR", "LABIODENTAL"},
    "GLIDE": {"GLIDE", "SPREAD_HIGH", "MID_OPEN"},
    "SIL": {"SIL", "BILABIAL"},
}


def word_to_viseme_sequence(word: str) -> tuple[str, ...]:
    """Converts a vocabulary word into its collapsed canonical viseme sequence."""
    clean = re.sub(r"[^a-z]", "", (word or "").lower())
    if not clean:
        return ()
    seq: list[str] = []
    i = 0
    while i < len(clean):
        if i + 1 < len(clean) and clean[i : i + 2] in _DIGRAPH_VISEMES:
            vis = _DIGRAPH_VISEMES[clean[i : i + 2]]
            i += 2
        else:
            vis = _CHAR_VISEMES.get(clean[i], "MID_OPEN")
            i += 1
        if not seq or seq[-1] != vis:
            seq.append(vis)
    return tuple(seq[:6])


def _viseme_pair_cost(a: str, b: str) -> float:
    if a == b:
        return 0.0
    if b in _VISEME_FAMILIES.get(a, set()):
        return 0.42
    return 1.0


def viseme_sequence_similarity(observed: list[str], reference: tuple[str, ...]) -> float:
    """Computes normalized viseme-confusion-weighted similarity in [0.0, 1.0]."""
    if not observed or not reference:
        return 0.0
    n, m = len(observed), len(reference)
    dp = [[0.0] * (m + 1) for _ in range(n + 1)]
    for i in range(1, n + 1):
        dp[i][0] = float(i) * 0.85
    for j in range(1, m + 1):
        dp[0][j] = float(j) * 0.85
    for i in range(1, n + 1):
        oi = observed[i - 1]
        for j in range(1, m + 1):
            rj = reference[j - 1]
            sub = dp[i - 1][j - 1] + _viseme_pair_cost(oi, rj)
            ins = dp[i][j - 1] + 0.85
            dele = dp[i - 1][j] + 0.85
            dp[i][j] = min(sub, ins, dele)
    denom = float(max(n, m))
    return max(0.0, 1.0 - (dp[n][m] / max(denom, 1.0)))


@dataclass
class MouthFrameObservation:
    """Normalized mouth kinematics + aligned 88x88 grayscale mouth ROI for one face frame."""

    track_id: str
    t_s: float
    mar: float                  # Inner vertical opening / outer mouth width
    width_ratio: float          # Outer mouth width / inter-ocular distance
    open_norm: float            # Inner vertical opening / inter-ocular distance
    rounding_ratio: float       # High when lips are pursed/rounded (O/U/W)
    lip_bbox: tuple[int, int, int, int] = (0, 0, 0, 0)
    mouth_roi_88: np.ndarray | None = None
    person_label: str = ""


def classify_mouth_viseme(obs: MouthFrameObservation, prev_open_norm: float | None = None) -> str:
    """Classifies a single normalized mouth-geometry observation into one of 12 viseme clusters."""
    open_v = float(obs.open_norm)
    mar = float(obs.mar)
    wr = float(obs.width_ratio)
    rr = float(obs.rounding_ratio)

    # Tight lip closure / bilabial plosive release
    if open_v < 0.045 and mar < 0.08:
        if prev_open_norm is not None and abs(open_v - prev_open_norm) >= 0.035:
            return "BILABIAL"
        return "SIL"
    if prev_open_norm is not None and prev_open_norm < 0.05 and open_v >= 0.085 and wr < 0.74:
        return "BILABIAL"
    if open_v >= 0.24 or mar >= 0.38:
        return "OPEN_WIDE"
    if wr <= 0.56 and (rr >= 0.34 or open_v >= 0.07):
        return "ROUND_CLOSE"
    if wr >= 0.78 and open_v <= 0.14:
        return "SPREAD_HIGH"
    if open_v <= 0.095 and wr >= 0.64:
        return "LABIODENTAL"
    if open_v >= 0.14 and wr >= 0.64:
        return "MID_OPEN"
    if wr <= 0.62 and open_v >= 0.10:
        return "POST_ALV"
    return "ALVEOLAR"


def extract_mouth_observation_from_landmarks(
    frame_bgr: np.ndarray,
    landmarks: Any,
    track_id: str,
    t_s: float,
    person_label: str = "",
) -> MouthFrameObservation | None:
    """Extracts normalized lip geometry + aligned 88x88 grayscale mouth ROI from MediaPipe landmarks."""
    import cv2

    if frame_bgr is None or frame_bgr.size == 0 or not landmarks or len(landmarks) < 310:
        return None
    h_img, w_img = frame_bgr.shape[:2]

    def pt(idx: int) -> tuple[float, float]:
        lm = landmarks[idx]
        return (float(lm.x) * w_img, float(lm.y) * h_img)

    eye_l = pt(33)
    eye_r = pt(263)
    inter_ocular = max(8.0, math.hypot(eye_r[0] - eye_l[0], eye_r[1] - eye_l[1]))

    left_c = pt(61)
    right_c = pt(291)
    top_in = pt(13)
    bot_in = pt(14)
    top_out = pt(0)
    bot_out = pt(17)

    mouth_w = max(4.0, math.hypot(right_c[0] - left_c[0], right_c[1] - left_c[1]))
    inner_h = max(0.0, math.hypot(bot_in[0] - top_in[0], bot_in[1] - top_in[1]))
    outer_h = max(2.0, math.hypot(bot_out[0] - top_out[0], bot_out[1] - top_out[1]))

    mar = inner_h / mouth_w
    width_ratio = mouth_w / inter_ocular
    open_norm = inner_h / inter_ocular
    rounding_ratio = outer_h / mouth_w

    lip_pts = [pt(idx) for idx in OUTER_LIP_INDICES if idx < len(landmarks)]
    xs = [p[0] for p in lip_pts]
    ys = [p[1] for p in lip_pts]
    pad_x = max(8.0, mouth_w * 0.35)
    pad_y = max(8.0, outer_h * 0.55)
    x0 = max(0, int(round(min(xs) - pad_x)))
    y0 = max(0, int(round(min(ys) - pad_y)))
    x1 = min(w_img, int(round(max(xs) + pad_x)))
    y1 = min(h_img, int(round(max(ys) + pad_y)))

    roi_88: np.ndarray | None = None
    # Exact Auto-AVSR preprocessing: similarity-align eye centers + nose base + mouth center onto 256x256
    # 20words_mean_face.npy reference, cut 96x96 patch centered on transformed mouth, center-crop 88x88 gray.
    try:
        r_eye_in = pt(133)
        l_eye_in = pt(362)
        right_eye_center = (0.5 * (eye_l[0] + r_eye_in[0]), 0.5 * (eye_l[1] + r_eye_in[1]))
        left_eye_center = (0.5 * (eye_r[0] + l_eye_in[0]), 0.5 * (eye_r[1] + l_eye_in[1]))
        nose_base = pt(2)
        mouth_center = (float(np.mean(xs)), float(np.mean(ys)))
        src_pts = np.array(
            [right_eye_center, left_eye_center, nose_base, mouth_center],
            dtype=np.float32,
        )
        M, _ = cv2.estimateAffinePartial2D(src_pts, _AUTO_AVSR_REF_PTS, method=cv2.LMEDS)
        if M is not None:
            gray_full = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY) if frame_bgr.ndim == 3 else frame_bgr
            warped = cv2.warpAffine(
                gray_full,
                M,
                (256, 256),
                flags=cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_CONSTANT,
                borderValue=0,
            )
            mc_x = float(M[0, 0] * mouth_center[0] + M[0, 1] * mouth_center[1] + M[0, 2])
            mc_y = float(M[1, 0] * mouth_center[0] + M[1, 1] * mouth_center[1] + M[1, 2])
            x_min = max(0, min(256 - 96, int(round(mc_x - 48.0))))
            y_min = max(0, min(256 - 96, int(round(mc_y - 48.0))))
            patch96 = warped[y_min : y_min + 96, x_min : x_min + 96]
            if patch96.shape[0] == 96 and patch96.shape[1] == 96:
                roi_88 = patch96[4:92, 4:92].copy()
    except Exception:
        roi_88 = None

    if roi_88 is None and x1 > x0 + 4 and y1 > y0 + 4:
        crop = frame_bgr[y0:y1, x0:x1]
        if crop.size > 0:
            gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY) if crop.ndim == 3 else crop
            roi_88 = cv2.resize(gray, (88, 88), interpolation=cv2.INTER_AREA)

    return MouthFrameObservation(
        track_id=track_id,
        t_s=t_s,
        mar=float(mar),
        width_ratio=float(width_ratio),
        open_norm=float(open_norm),
        rounding_ratio=float(rounding_ratio),
        lip_bbox=(x0, y0, max(1, x1 - x0), max(1, y1 - y0)),
        mouth_roi_88=roi_88,
        person_label=person_label or track_id,
    )


def _log_add(a: float, b: float) -> float:
    if a == -math.inf:
        return b
    if b == -math.inf:
        return a
    if a > b:
        return a + math.log1p(math.exp(b - a))
    return b + math.log1p(math.exp(a - b))


def ctc_prefix_beam_search(
    log_probs: np.ndarray,
    tokens: list[str],
    beam_width: int = 10,
    top_tokens_per_frame: int = 16,
    blank_id: int = 0,
    eos_id: int | None = None,
) -> list[tuple[str, float]]:
    """Fast CTC prefix beam search over SentencePiece log-probabilities [T, V].

    Returns up to `beam_width` decoded lowercase hypotheses with normalized probabilities.
    """
    if log_probs.ndim != 2 or log_probs.shape[0] == 0 or not tokens:
        return []

    n_frames, vocab_size = log_probs.shape
    resolved_eos = (len(tokens) - 1) if eos_id is None else eos_id

    # prefix tuple -> (p_blank, p_non_blank) in log space
    beams: dict[tuple[int, ...], tuple[float, float]] = {(): (0.0, -math.inf)}

    k_step = min(max(4, top_tokens_per_frame), vocab_size)
    for t in range(n_frames):
        row = log_probs[t]
        top_idx = np.argpartition(row, -k_step)[-k_step:]
        next_beams: dict[tuple[int, ...], tuple[float, float]] = {}

        for prefix, (pb, pnb) in beams.items():
            p_total = _log_add(pb, pnb)
            last_tok = prefix[-1] if prefix else None

            for raw_idx in top_idx:
                idx = int(raw_idx)
                lp = float(row[idx])
                if lp < -14.0:
                    continue

                if idx == blank_id or idx == resolved_eos:
                    cur_pb, cur_pnb = next_beams.get(prefix, (-math.inf, -math.inf))
                    next_beams[prefix] = (_log_add(cur_pb, p_total + lp), cur_pnb)
                    continue

                if idx == last_tok:
                    # Repeat without intervening blank extends same prefix
                    cur_pb, cur_pnb = next_beams.get(prefix, (-math.inf, -math.inf))
                    next_beams[prefix] = (cur_pb, _log_add(cur_pnb, pnb + lp))
                    # Repeat after blank appends new token
                    new_pref = prefix + (idx,)
                    n_pb, n_pnb = next_beams.get(new_pref, (-math.inf, -math.inf))
                    next_beams[new_pref] = (n_pb, _log_add(n_pnb, pb + lp))
                else:
                    new_pref = prefix + (idx,)
                    n_pb, n_pnb = next_beams.get(new_pref, (-math.inf, -math.inf))
                    next_beams[new_pref] = (n_pb, _log_add(n_pnb, p_total + lp))

        if not next_beams:
            break
        ranked = sorted(
            next_beams.items(),
            key=lambda kv: _log_add(kv[1][0], kv[1][1]),
            reverse=True,
        )[:beam_width]
        beams = dict(ranked)

    scored_texts: dict[str, float] = {}
    for prefix, (pb, pnb) in beams.items():
        if not prefix:
            continue
        pieces = []
        for idx in prefix:
            if 0 <= idx < len(tokens):
                tok = tokens[idx]
                if tok in ("<blank>", "<unk>", "<eos>", "<pad>"):
                    continue
                pieces.append(tok)
        text = "".join(pieces).replace("\u2581", " ").strip().lower()
        text = re.sub(r"\s+", " ", text)
        if not text:
            continue
        lp = _log_add(pb, pnb)
        if text not in scored_texts or lp > scored_texts[text]:
            scored_texts[text] = lp

    if not scored_texts:
        return []
    ordered = sorted(scored_texts.items(), key=lambda kv: kv[1], reverse=True)[:beam_width]
    max_lp = ordered[0][1]
    exps = [(txt, math.exp(max(-40.0, lp - max_lp))) for txt, lp in ordered]
    total = sum(v for _, v in exps) or 1.0
    return [(txt, round(v / total, 4)) for txt, v in exps]


def _clean_ctc_words(text: str) -> list[str]:
    """Normalizes CTC SentencePiece text: repairs apostrophe splits, merges 'o k'->'ok', drops noise."""
    fixed = re.sub(r"\s+'\s*", "'", (text or "").strip().lower())
    fixed = re.sub(r"\bo\s+k\b", "ok", fixed)
    raw_words = [w.strip("'") for w in fixed.split() if w.strip("'")]
    out: list[str] = []
    for w in raw_words:
        if len(w) == 1 and w not in ("a", "i"):
            continue
        if out and out[-1] == w:
            continue
        out.append(w)
    return out


def _hypotheses_to_word_slots(
    hypotheses: list[tuple[str, float]],
    t0: float,
    t1: float,
    top_k: int = 4,
) -> list[dict[str, Any]]:
    """Aligns Top-K CTC phrase hypotheses via SequenceMatcher into ordered word-candidate slots."""
    if not hypotheses:
        return []
    tokenized: list[tuple[list[str], float]] = []
    for txt, prob in hypotheses:
        words = _clean_ctc_words(txt)
        if words:
            tokenized.append((words, prob))
    if not tokenized:
        return []

    base_words = tokenized[0][0]
    n_slots = len(base_words)
    if n_slots == 0:
        return []

    dur = max(0.12, t1 - t0)
    per_slot_scores: list[dict[str, float]] = [{} for _ in range(n_slots)]

    for words, prob in tokenized:
        if words == base_words:
            for pos, w in enumerate(base_words):
                per_slot_scores[pos][w] = per_slot_scores[pos].get(w, 0.0) + prob
            continue
        matcher = difflib.SequenceMatcher(a=base_words, b=words, autojunk=False)
        for tag, i1, i2, j1, j2 in matcher.get_opcodes():
            if tag == "equal":
                for offset in range(i2 - i1):
                    w = words[j1 + offset]
                    per_slot_scores[i1 + offset][w] = per_slot_scores[i1 + offset].get(w, 0.0) + prob
            elif tag == "replace":
                span_a = max(1, i2 - i1)
                span_b = max(1, j2 - j1)
                for offset in range(span_a):
                    b_idx = j1 + min(span_b - 1, int(offset * span_b / span_a))
                    w = words[b_idx]
                    per_slot_scores[i1 + offset][w] = per_slot_scores[i1 + offset].get(w, 0.0) + prob

    slots: list[dict[str, Any]] = []
    for pos in range(n_slots):
        word_scores = per_slot_scores[pos]
        if not word_scores:
            word_scores[base_words[pos]] = 1.0
        ranked = sorted(word_scores.items(), key=lambda kv: (-kv[1], kv[0]))[: max(1, top_k)]
        tot = sum(s for _, s in ranked) or 1.0
        st0 = t0 + (pos / n_slots) * dur
        st1 = t0 + ((pos + 1) / n_slots) * dur
        slots.append(
            {
                "t0": round(st0, 2),
                "t1": round(st1, 2),
                "viseme": "ONNX_VSR",
                "candidates": [
                    {"word": w, "score": round(s / tot, 3)}
                    for w, s in ranked
                ],
            }
        )
    return slots


class OptionalOnnxVsrBackend:
    """Optional Tier-2 ONNX Visual Speech Recognition (VSR) backend.

    Loads either `LIP_VSR_ONNX_MODEL` or a previously user-downloaded research checkpoint in
    `~/.cache/realtime-vision-mcp/models/vsr/lipread_ctc.int8.onnx` (never auto-downloads without
    explicit user non-commercial research confirmation).
    """

    def __init__(self, model_path: str | None = None) -> None:
        explicit = (model_path or os.environ.get("LIP_VSR_ONNX_MODEL", "")).strip()
        if not explicit:
            cached = DEFAULT_VSR_CACHE_DIR / "lipread_ctc.int8.onnx"
            if cached.exists() and (DEFAULT_VSR_CACHE_DIR / "tokens.json").exists():
                explicit = str(cached)
        self._model_path = explicit
        self._session: Any | None = None
        self._vocab: list[str] = []
        self._load_error: str | None = None

        if self._model_path:
            self._try_load()

    @property
    def is_ready(self) -> bool:
        return self._session is not None

    @property
    def load_error(self) -> str | None:
        return self._load_error

    def _try_load(self) -> None:
        p = Path(self._model_path)
        if not p.exists():
            self._load_error = f"LIP_VSR_ONNX_MODEL not found at {p}"
            logger.warning("%s", self._load_error)
            return
        try:
            import onnxruntime as ort  # type: ignore[import-not-found]

            opts = ort.SessionOptions()
            opts.intra_op_num_threads = max(1, min(4, os.cpu_count() or 2))
            self._session = ort.InferenceSession(str(p), sess_options=opts, providers=["CPUExecutionProvider"])
            tokens_json = p.parent / "tokens.json"
            vocab_txt = p.with_suffix(".vocab.txt")
            if tokens_json.exists():
                parsed = json.loads(tokens_json.read_text(encoding="utf-8"))
                if isinstance(parsed, list):
                    self._vocab = [str(x) for x in parsed]
            elif vocab_txt.exists():
                self._vocab = [line.strip() for line in vocab_txt.read_text(encoding="utf-8").splitlines() if line.strip()]
            logger.info("Loaded optional ONNX VSR backend from %s (%d tokens)", p, len(self._vocab))
        except Exception as exc:
            self._load_error = f"Could not load optional ONNX VSR backend ({exc}); falling back to Tier-1 viseme lattice."
            logger.warning("%s", self._load_error)

    @staticmethod
    def _resample_rois_to_25fps(
        rois: list[np.ndarray],
        timestamps: list[float],
    ) -> list[np.ndarray]:
        """Resamples variable-FPS webcam mouth ROIs onto a uniform 25 fps grid matching Auto-AVSR training."""
        if len(rois) < 2 or len(timestamps) != len(rois):
            return rois[-500:]
        t0 = float(timestamps[0])
        t1 = float(timestamps[-1])
        dur = t1 - t0
        if dur <= 0.08:
            return rois[-500:]
        measured_fps = (len(rois) - 1) / dur
        # Skip resampling if already close to 25 fps (21..29 fps)
        if 21.0 <= measured_fps <= 29.0:
            return rois[-500:]
        n_target = min(500, max(4, int(round(dur * 25.0)) + 1))
        ts_arr = np.asarray(timestamps, dtype=np.float64)
        grid = np.linspace(t0, t1, n_target)
        idx = np.searchsorted(ts_arr, grid, side="left")
        idx = np.clip(idx, 0, len(rois) - 1)
        prev_idx = np.clip(idx - 1, 0, len(rois) - 1)
        choose_prev = np.abs(grid - ts_arr[prev_idx]) < np.abs(ts_arr[idx] - grid)
        nearest = np.where(choose_prev, prev_idx, idx)
        return [rois[int(i)] for i in nearest]

    def predict_slots_and_hypotheses(
        self,
        rois: list[np.ndarray],
        timestamps: list[float],
        top_k: int = 4,
    ) -> tuple[list[dict[str, Any]] | None, list[dict[str, Any]]]:
        """Runs Auto-AVSR / CTC ONNX VSR over 88x88 grayscale mouth frames and returns (word_slots, phrase_hypotheses)."""
        if self._session is None or len(rois) < 4:
            return None, []
        try:
            # Resample variable-FPS webcam clips to uniform 25fps (capped at 500 frames = 20s)
            clipped_rois = self._resample_rois_to_25fps(rois[-250:], timestamps[-250:] if timestamps else [])
            clipped_ts = timestamps[-250:] if timestamps else []
            stack = np.stack(
                [(r.astype(np.float32) / 255.0 - 0.421) / 0.165 for r in clipped_rois],
                axis=0,
            )  # (T, 88, 88)
            inp = stack[None, None, :, :, :]  # (1, 1, T, 88, 88)
            in_name = self._session.get_inputs()[0].name
            outputs = self._session.run(None, {in_name: inp})
            logits = np.asarray(outputs[0], dtype=np.float32)
            if logits.ndim == 3:
                logits = logits[0]  # (T', V)
            if logits.ndim != 2 or logits.shape[0] == 0:
                return None, []

            # Ensure valid log-probabilities (Auto-AVSR outputs log_probs; apply log_softmax if raw logits)
            row_max = np.max(logits, axis=-1, keepdims=True)
            if float(np.max(row_max)) > 0.05:
                shifted = logits - row_max
                log_probs = shifted - np.log(np.maximum(np.sum(np.exp(shifted), axis=-1, keepdims=True), 1e-12))
            else:
                log_probs = logits

            t0 = clipped_ts[0] if clipped_ts else 0.0
            t1 = clipped_ts[-1] if clipped_ts else t0 + len(clipped_rois) / 25.0

            if self._vocab:
                hyps = ctc_prefix_beam_search(
                    log_probs=log_probs,
                    tokens=self._vocab,
                    beam_width=10,
                    top_tokens_per_frame=16,
                    blank_id=0,
                    eos_id=len(self._vocab) - 1 if self._vocab[-1] in ("<eos>", "</s>") else None,
                )
                cleaned_hyps: list[tuple[str, float]] = []
                seen_h: dict[str, float] = {}
                for txt, prob in hyps:
                    clean_txt = " ".join(_clean_ctc_words(txt))
                    if clean_txt:
                        seen_h[clean_txt] = seen_h.get(clean_txt, 0.0) + prob
                if seen_h:
                    tot_h = sum(seen_h.values()) or 1.0
                    cleaned_hyps = sorted(
                        [(t, round(p / tot_h, 3)) for t, p in seen_h.items()],
                        key=lambda kv: -kv[1],
                    )[:5]
                slots = _hypotheses_to_word_slots(cleaned_hyps, t0=t0, t1=t1, top_k=top_k)
                if slots:
                    return slots, [{"text": t, "score": s} for t, s in cleaned_hyps]

            return None, []
        except Exception as exc:
            logger.debug("Optional ONNX VSR inference skipped: %s", exc)
            return None, []

    def predict_slots(
        self,
        rois: list[np.ndarray],
        timestamps: list[float],
        top_k: int = 4,
    ) -> list[dict[str, Any]] | None:
        slots, _ = self.predict_slots_and_hypotheses(rois, timestamps, top_k=top_k)
        return slots


@dataclass
class _SpeakerLipBuffer:
    track_id: str
    person_label: str = ""
    utterance_seq: int = 1
    in_speech: bool = False
    speech_start_t: float = 0.0
    last_motion_t: float = 0.0
    last_emit_t: float = 0.0
    prev_open_norm: float | None = None
    open_history: deque[tuple[float, float]] = field(default_factory=lambda: deque(maxlen=40))
    viseme_frames: list[tuple[float, str]] = field(default_factory=list)
    roi_frames: list[tuple[float, np.ndarray]] = field(default_factory=list)


class LipReadingLatticeDecoder:
    """Stateful multi-speaker lip-reading lattice generator (Tier-1 viseme + optional Tier-2 ONNX VSR)."""

    def __init__(
        self,
        monitor_id: str,
        vocabulary: list[str] | None = None,
        cooldown_ms: int = 350,
        top_k: int = 4,
        onnx_model_path: str | None = None,
    ) -> None:
        self.monitor_id = monitor_id
        self.cooldown_s = max(0.12, float(cooldown_ms) / 1000.0)
        self.top_k = max(2, min(8, int(top_k)))
        self._lock = threading.Lock()
        self._speakers: dict[str, _SpeakerLipBuffer] = {}
        self._custom_words: list[str] = []
        self._lexicon: dict[str, tuple[str, ...]] = {}
        self._onnx_backend = OptionalOnnxVsrBackend(onnx_model_path)
        self._rebuild_lexicon(vocabulary or [])

    @property
    def backend_name(self) -> str:
        return "onnx_vsr" if self._onnx_backend.is_ready else "mediapipe_viseme_lattice"

    def set_vocabulary(self, words: list[str]) -> list[str]:
        with self._lock:
            self._rebuild_lexicon(words)
            return list(self._custom_words)

    def get_domain_hints(self) -> list[str]:
        with self._lock:
            return list(self._custom_words)

    def _rebuild_lexicon(self, custom_words: list[str]) -> None:
        cleaned_custom: list[str] = []
        seen: set[str] = set()
        for raw in custom_words:
            for part in re.split(r"[\s,;]+", str(raw or "").strip()):
                w = re.sub(r"[^a-zA-Z0-9'-]", "", part).lower()
                if w and w not in seen:
                    seen.add(w)
                    cleaned_custom.append(w)
        self._custom_words = cleaned_custom

        lex: dict[str, tuple[str, ...]] = {}
        for w in list(DEFAULT_LIP_VOCABULARY) + cleaned_custom:
            seq = word_to_viseme_sequence(w)
            if seq:
                lex[w] = seq
        self._lexicon = lex

    def score_viseme_slot(self, visemes: list[str], top_k: int | None = None) -> list[dict[str, Any]]:
        """Ranks lexicon words against an observed collapsed viseme run."""
        k = top_k or self.top_k
        collapsed: list[str] = []
        for v in visemes:
            if v == "SIL":
                continue
            if not collapsed or collapsed[-1] != v:
                collapsed.append(v)
        if not collapsed:
            return []

        custom_set = set(self._custom_words)
        scored: list[tuple[float, str]] = []
        for word, ref_seq in self._lexicon.items():
            sim = viseme_sequence_similarity(collapsed, ref_seq)
            if word in custom_set:
                sim = min(1.0, sim + 0.14)
            if sim >= 0.35:
                scored.append((sim, word))

        scored.sort(key=lambda item: (-item[0], len(item[1]), item[1]))
        top = scored[:k]
        if not top:
            return []
        total = sum(max(0.05, s) for s, _ in top)
        return [
            {"word": w, "score": round(max(0.05, s) / max(total, 1e-6), 3)}
            for s, w in top
        ]

    def _segment_viseme_slots(self, viseme_frames: list[tuple[float, str]]) -> list[dict[str, Any]]:
        """Segments continuous speech viseme frames into word-sized temporal slots (~0.35-0.75s)."""
        if not viseme_frames:
            return []

        # Split on brief SIL dips or fixed ~0.55s word-rhythm boundaries
        chunks: list[list[tuple[float, str]]] = []
        cur: list[tuple[float, str]] = []
        for t_s, vis in viseme_frames:
            if vis == "SIL":
                if cur and (cur[-1][0] - cur[0][0]) >= 0.14:
                    chunks.append(cur)
                    cur = []
                continue
            if cur and (t_s - cur[0][0]) >= 0.58 and len(cur) >= 3:
                chunks.append(cur)
                cur = []
            cur.append((t_s, vis))
        if cur:
            chunks.append(cur)

        slots: list[dict[str, Any]] = []
        for ch in chunks[-10:]:
            t0 = ch[0][0]
            t1 = max(t0 + 0.12, ch[-1][0])
            vis_list = [v for _, v in ch]
            candidates = self.score_viseme_slot(vis_list)
            if not candidates:
                continue
            # Dominant non-SIL viseme label for UI inspection
            dom_vis = max(set(vis_list), key=vis_list.count)
            slots.append(
                {
                    "t0": round(float(t0), 2),
                    "t1": round(float(t1), 2),
                    "viseme": dom_vis,
                    "candidates": candidates,
                }
            )
        return slots

    def update_capture(self, obs: MouthFrameObservation) -> dict[str, Any] | None:
        """Fast (<1ms) VAD + mouth-ROI buffering step for the real-time capture thread.

        Returns a lightweight snapshot dict when ONNX/viseme decoding should run (on a worker thread).
        """
        with self._lock:
            buf = self._speakers.get(obs.track_id)
            if buf is None:
                buf = _SpeakerLipBuffer(track_id=obs.track_id, person_label=obs.person_label or obs.track_id)
                self._speakers[obs.track_id] = buf
            if obs.person_label:
                buf.person_label = obs.person_label

            vis = classify_mouth_viseme(obs, buf.prev_open_norm)
            buf.prev_open_norm = obs.open_norm
            buf.open_history.append((obs.t_s, obs.open_norm))

            # Lip-motion VAD over last 0.65s
            cutoff = obs.t_s - 0.65
            recent = [v for ts, v in buf.open_history if ts >= cutoff]
            motion_span = (max(recent) - min(recent)) if len(recent) >= 3 else 0.0
            active_now = (vis != "SIL") or (motion_span >= 0.045)

            if active_now:
                if not buf.in_speech:
                    buf.in_speech = True
                    buf.speech_start_t = obs.t_s
                    buf.viseme_frames = []
                    buf.roi_frames = []
                buf.last_motion_t = obs.t_s
                buf.viseme_frames.append((obs.t_s, vis))
                if obs.mouth_roi_88 is not None and len(buf.roi_frames) < 250:
                    buf.roi_frames.append((obs.t_s, obs.mouth_roi_88))

                # Emit incremental draft snapshot respecting cooldown_s
                if (obs.t_s - buf.last_emit_t) >= self.cooldown_s and len(buf.viseme_frames) >= 3:
                    buf.last_emit_t = obs.t_s
                    return {
                        "track_id": buf.track_id,
                        "person_label": buf.person_label or buf.track_id,
                        "utterance_seq": buf.utterance_seq,
                        "is_final": False,
                        "now_t": obs.t_s,
                        "viseme_frames": list(buf.viseme_frames),
                        "roi_frames": list(buf.roi_frames),
                    }
            elif buf.in_speech:
                buf.viseme_frames.append((obs.t_s, "SIL"))
                silence_dur = obs.t_s - buf.last_motion_t
                if silence_dur >= 1.10:
                    buf.last_emit_t = obs.t_s
                    snap = {
                        "track_id": buf.track_id,
                        "person_label": buf.person_label or buf.track_id,
                        "utterance_seq": buf.utterance_seq,
                        "is_final": True,
                        "now_t": obs.t_s,
                        "viseme_frames": list(buf.viseme_frames),
                        "roi_frames": list(buf.roi_frames),
                    }
                    buf.in_speech = False
                    buf.utterance_seq += 1
                    buf.viseme_frames = []
                    buf.roi_frames = []
                    return snap
            return None

    def decode_snapshot(self, snap: dict[str, Any]) -> dict[str, Any] | None:
        """Runs ONNX VSR (or viseme fallback) on a captured utterance snapshot without holding the capture lock."""
        roi_frames: list[tuple[float, np.ndarray]] = snap["roi_frames"]
        viseme_frames: list[tuple[float, str]] = snap["viseme_frames"]
        slots: list[dict[str, Any]] | None = None
        hypotheses: list[dict[str, Any]] = []

        if self._onnx_backend.is_ready and roi_frames:
            rois = [r for _, r in roi_frames]
            ts = [t for t, _ in roi_frames]
            slots, hypotheses = self._onnx_backend.predict_slots_and_hypotheses(rois, ts, top_k=self.top_k)

        if not slots:
            slots = self._segment_viseme_slots(viseme_frames)
        if not slots:
            return None

        collapsed_vis: list[str] = []
        for _, v in viseme_frames:
            if v != "SIL" and (not collapsed_vis or collapsed_vis[-1] != v):
                collapsed_vis.append(v)

        top1_words = [s["candidates"][0]["word"] for s in slots if s.get("candidates")]
        avg_conf = float(
            np.mean([float(s["candidates"][0]["score"]) for s in slots if s.get("candidates")])
        )
        roi_count = len(roi_frames)
        utt_dur = round(max(0.0, (roi_frames[-1][0] - roi_frames[0][0]) if roi_count >= 2 else 0.0), 2)
        with self._lock:
            domain_hints = list(self._custom_words[:32])
        return {
            "event": "lip_candidates",
            "monitorId": self.monitor_id,
            "backend": self.backend_name,
            "trackId": snap["track_id"],
            "personLabel": snap["person_label"],
            "utteranceId": f"utt_{snap['track_id']}_{snap['utterance_seq']:03d}",
            "isFinal": bool(snap["is_final"]),
            "confidence": round(avg_conf, 3),
            "frameCount": roi_count,
            "durationSec": utt_dur,
            "top1Text": " ".join(top1_words),
            "hypotheses": hypotheses,
            "visemeSequence": collapsed_vis[:24],
            "slots": slots,
            "domainHints": domain_hints,
        }

    def update(self, obs: MouthFrameObservation) -> dict[str, Any] | None:
        """Ingests one MouthFrameObservation and returns a `lip_candidates` event synchronously when ready."""
        snap = self.update_capture(obs)
        if snap is None:
            return None
        return self.decode_snapshot(snap)

    def flush_all(self, now_t: float) -> list[dict[str, Any]]:
        """Finalizes any open speech buffers (used at end of batch video or stream shutdown)."""
        events: list[dict[str, Any]] = []
        with self._lock:
            for buf in self._speakers.values():
                if buf.in_speech and buf.viseme_frames:
                    ev = self._build_event_unlocked(buf, is_final=True, now_t=now_t)
                    if ev is not None:
                        events.append(ev)
                    buf.in_speech = False
                    buf.utterance_seq += 1
                    buf.viseme_frames = []
                    buf.roi_frames = []
        return events

    def _build_event_unlocked(
        self,
        buf: _SpeakerLipBuffer,
        is_final: bool,
        now_t: float,
    ) -> dict[str, Any] | None:
        slots: list[dict[str, Any]] | None = None
        hypotheses: list[dict[str, Any]] = []
        if self._onnx_backend.is_ready and buf.roi_frames:
            rois = [r for _, r in buf.roi_frames]
            ts = [t for t, _ in buf.roi_frames]
            slots, hypotheses = self._onnx_backend.predict_slots_and_hypotheses(rois, ts, top_k=self.top_k)

        if not slots:
            slots = self._segment_viseme_slots(buf.viseme_frames)
        if not slots:
            return None

        buf.last_emit_t = now_t
        collapsed_vis: list[str] = []
        for _, v in buf.viseme_frames:
            if v != "SIL" and (not collapsed_vis or collapsed_vis[-1] != v):
                collapsed_vis.append(v)

        top1_words = [s["candidates"][0]["word"] for s in slots if s.get("candidates")]
        avg_conf = float(
            np.mean([float(s["candidates"][0]["score"]) for s in slots if s.get("candidates")])
        )
        roi_count = len(buf.roi_frames)
        utt_dur = round(max(0.0, (buf.roi_frames[-1][0] - buf.roi_frames[0][0]) if roi_count >= 2 else 0.0), 2)
        return {
            "event": "lip_candidates",
            "monitorId": self.monitor_id,
            "backend": self.backend_name,
            "trackId": buf.track_id,
            "personLabel": buf.person_label or buf.track_id,
            "utteranceId": f"utt_{buf.track_id}_{buf.utterance_seq:03d}",
            "isFinal": bool(is_final),
            "confidence": round(avg_conf, 3),
            "frameCount": roi_count,
            "durationSec": utt_dur,
            "top1Text": " ".join(top1_words),
            "hypotheses": hypotheses,
            "visemeSequence": collapsed_vis[:24],
            "slots": slots,
            "domainHints": list(self._custom_words[:32]),
        }


def _draw_lip_hud(
    frame_bgr: np.ndarray,
    observations: list[MouthFrameObservation],
    latest_event: dict[str, Any] | None,
) -> np.ndarray:
    import cv2

    canvas = frame_bgr.copy()
    h, w = canvas.shape[:2]
    for obs in observations:
        x, y, bw, bh = obs.lip_bbox
        if bw > 2 and bh > 2:
            cv2.rectangle(canvas, (x, y), (x + bw, y + bh), (235, 195, 45), 2)
            cv2.putText(
                canvas,
                f"{obs.person_label or obs.track_id} MAR:{obs.mar:.2f}",
                (x, max(16, y - 6)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                (235, 195, 45),
                1,
                cv2.LINE_AA,
            )

    bar_h = max(44, int(0.13 * h))
    overlay = canvas.copy()
    cv2.rectangle(overlay, (0, h - bar_h), (w, h), (16, 20, 26), -1)
    cv2.addWeighted(overlay, 0.80, canvas, 0.20, 0, canvas)
    if latest_event:
        txt = f"LIP LATTICE [{latest_event.get('personLabel', 'P1')}]: {latest_event.get('top1Text', '')}"
    else:
        txt = "LIP READING MONITOR: watching mouth movement..."
    cv2.putText(
        canvas,
        txt[:96],
        (12, h - bar_h + int(0.62 * bar_h)),
        cv2.FONT_HERSHEY_SIMPLEX,
        max(0.38, min(0.56, w / 1000.0)),
        (80, 230, 240),
        1,
        cv2.LINE_AA,
    )
    return canvas


def _create_face_landmarker(
    max_people: int = 4,
    video_mode: bool = False,
) -> tuple[Any | None, Any | None]:
    """Creates a MediaPipe FaceLandmarker (VIDEO tracking mode for live streams, IMAGE for batch)."""
    try:
        import mediapipe as mp
        from mediapipe.tasks.python import BaseOptions, vision
        from augmented_vision_mcp.biometric_sentinel import FACE_LANDMARKER_URL, _ensure_mediapipe_model

        model_path = _ensure_mediapipe_model("face_landmarker.task", FACE_LANDMARKER_URL)
        if model_path is None:
            return None, None
        opts = vision.FaceLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(model_path)),
            running_mode=vision.RunningMode.VIDEO if video_mode else vision.RunningMode.IMAGE,
            num_faces=max(1, min(6, int(max_people))),
            output_face_blendshapes=False,
            output_facial_transformation_matrixes=False,
            min_face_detection_confidence=0.35,
            min_face_presence_confidence=0.35,
        )
        return vision.FaceLandmarker.create_from_options(opts), mp
    except Exception as exc:
        logger.warning("MediaPipe FaceLandmarker unavailable for lip reading: %s", exc)
        return None, None


def _detect_mouth_observations_in_frame(
    frame_bgr: np.ndarray,
    landmarker: Any | None,
    mp_mod: Any | None,
    t_s: float,
    video_timestamp_ms: int | None = None,
) -> list[MouthFrameObservation]:
    import cv2

    if landmarker is None or mp_mod is None:
        return []
    rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    mp_img = mp_mod.Image(image_format=mp_mod.ImageFormat.SRGB, data=rgb)
    if video_timestamp_ms is not None:
        res = landmarker.detect_for_video(mp_img, int(video_timestamp_ms))
    else:
        res = landmarker.detect(mp_img)
    if not res or not res.face_landmarks:
        return []

    # Sort faces deterministically left-to-right so P1/P2 stay consistent
    faces = sorted(res.face_landmarks, key=lambda lms: float(lms[1].x))
    out: list[MouthFrameObservation] = []
    for idx, lms in enumerate(faces, start=1):
        tid = f"P{idx}"
        obs = extract_mouth_observation_from_landmarks(frame_bgr, lms, track_id=tid, t_s=t_s, person_label=tid)
        if obs is not None:
            out.append(obs)
    return out


def extract_lip_reading_candidates_from_video(
    stream_url: str,
    window_ms: int = 8000,
    vocabulary: list[str] | None = None,
    crop_region: tuple[float, float, float, float] | None = None,
    max_people: int = 4,
    top_k: int = 4,
) -> dict[str, Any]:
    """Batch/one-shot lip-reading lattice extractor for video files, clips, or timed streams."""
    import cv2

    target = resolve_video_capture_target(stream_url)
    decoder = LipReadingLatticeDecoder(
        monitor_id="lip_batch",
        vocabulary=vocabulary,
        cooldown_ms=350,
        top_k=top_k,
    )
    landmarker, mp_mod = _create_face_landmarker(max_people=max_people)
    cap = _open_opencv_capture(target)
    events: list[dict[str, Any]] = []
    frames_processed = 0
    faces_detected_frames = 0
    max_dur_s = max(1.0, float(window_ms) / 1000.0)
    t_last = 0.0

    try:
        src_fps = float(cap.get(cv2.CAP_PROP_FPS) or 20.0)
        if not (5.0 <= src_fps <= 120.0):
            src_fps = 20.0
        start_wall = time.monotonic()

        while True:
            ok, frame = cap.read()
            if not ok or frame is None:
                break
            if crop_region is not None:
                frame = apply_normalized_crop_bgr(frame, crop_region)
            pos_msec = float(cap.get(cv2.CAP_PROP_POS_MSEC) or 0.0)
            t_s = (pos_msec / 1000.0) if (pos_msec > 0 and frames_processed > 0) else (frames_processed / src_fps)
            t_last = t_s
            frames_processed += 1

            obs_list = _detect_mouth_observations_in_frame(frame, landmarker, mp_mod, t_s)
            if obs_list:
                faces_detected_frames += 1
            for obs in obs_list:
                ev = decoder.update(obs)
                if ev is not None and ev.get("isFinal"):
                    events.append(ev)

            if t_s >= max_dur_s or (time.monotonic() - start_wall) >= (max_dur_s + 8.0):
                break

        events.extend(decoder.flush_all(t_last + 0.7))
    finally:
        cap.release()
        if landmarker is not None:
            try:
                landmarker.close()
            except Exception:
                pass

    all_slots: list[dict[str, Any]] = []
    for ev in events:
        all_slots.extend(ev.get("slots", []))
    top1_transcript = " ".join(
        s["candidates"][0]["word"] for s in all_slots if s.get("candidates")
    ).strip()

    return {
        "mode": "lip_reading_batch",
        "backend": decoder.backend_name,
        "framesProcessed": frames_processed,
        "facesDetectedFrames": faces_detected_frames,
        "durationSeconds": round(t_last, 2),
        "utterances": events,
        "slots": all_slots,
        "top1Transcript": top1_transcript,
        "domainHints": decoder.get_domain_hints(),
    }


def run_lip_reading_stream(
    stream_url: str,
    stop_event: threading.Event,
    decoder: LipReadingLatticeDecoder,
    max_people: int = 4,
    overlay_interval_ms: int = 90,
    on_lip_event: Callable[[dict[str, Any]], None] | None = None,
    on_overlay_jpeg: Callable[[bytes, int], None] | None = None,
    get_crop_region: Callable[[], tuple[float, float, float, float] | None] | None = None,
) -> None:
    """Continuous real-time lip-reading loop with decoupled background ONNX inference so capture stays ~25fps."""
    import cv2

    target = resolve_video_capture_target(stream_url)
    cap = _open_opencv_capture(target)
    grabber = LatestFrameGrabber(cap, stop_event)
    landmarker, mp_mod = _create_face_landmarker(max_people=max_people, video_mode=True)
    overlay_s = max(0.11, float(overlay_interval_ms) / 1000.0)
    last_grab_seq = 0
    last_overlay_wall = 0.0
    overlay_seq = 0
    no_frame_timeouts = 0
    latest_event_box: list[dict[str, Any] | None] = [None]
    last_t_s = 0.0
    last_mp_ts_ms = 0

    # Dedicated background ONNX inference worker so heavy Conformer+CTC never stalls 25fps frame capture
    work_lock = threading.Lock()
    work_cond = threading.Condition(work_lock)
    pending_finals: deque[dict[str, Any]] = deque(maxlen=8)
    pending_draft: list[dict[str, Any] | None] = [None]
    worker_done = threading.Event()

    def _enqueue_snapshot(snap: dict[str, Any]) -> None:
        with work_cond:
            if snap.get("is_final"):
                pending_finals.append(snap)
                pending_draft[0] = None
            else:
                pending_draft[0] = snap
            work_cond.notify()

    def _inference_worker() -> None:
        while True:
            snap: dict[str, Any] | None = None
            with work_cond:
                while not pending_finals and pending_draft[0] is None and not worker_done.is_set():
                    work_cond.wait(timeout=0.5)
                if pending_finals:
                    snap = pending_finals.popleft()
                elif pending_draft[0] is not None:
                    snap = pending_draft[0]
                    pending_draft[0] = None
                elif worker_done.is_set():
                    break
            if snap is None:
                continue
            try:
                ev = decoder.decode_snapshot(snap)
                if ev is not None:
                    latest_event_box[0] = ev
                    if on_lip_event is not None:
                        on_lip_event(ev)
            except Exception as exc:
                logger.debug("Background lip inference error: %s", exc)

    inf_thread = threading.Thread(
        target=_inference_worker,
        name=f"lip-onnx-worker-{decoder.monitor_id}",
        daemon=True,
    )
    inf_thread.start()

    try:
        while not stop_event.is_set():
            seq, t_s, frame, eof = grabber.wait_latest(last_grab_seq, timeout_s=1.0)
            if frame is None:
                no_frame_timeouts += 1
                if eof or no_frame_timeouts >= 12:
                    break
                continue
            no_frame_timeouts = 0
            last_grab_seq = seq
            last_t_s = t_s
            if get_crop_region is not None:
                frame = apply_normalized_crop_bgr(frame, get_crop_region())

            ts_ms = max(last_mp_ts_ms + 1, int(round(t_s * 1000.0)))
            last_mp_ts_ms = ts_ms
            obs_list = _detect_mouth_observations_in_frame(
                frame, landmarker, mp_mod, t_s, video_timestamp_ms=ts_ms
            )
            for obs in obs_list:
                snap = decoder.update_capture(obs)
                if snap is not None:
                    _enqueue_snapshot(snap)

            now_wall = time.monotonic()
            if on_overlay_jpeg is not None and (now_wall - last_overlay_wall) >= overlay_s:
                last_overlay_wall = now_wall
                overlay_seq += 1
                canvas = _draw_lip_hud(frame, obs_list, latest_event_box[0])
                ok_enc, buf = cv2.imencode(".jpg", canvas, [int(cv2.IMWRITE_JPEG_QUALITY), 78])
                if ok_enc:
                    on_overlay_jpeg(buf.tobytes(), overlay_seq)

        with work_cond:
            worker_done.set()
            work_cond.notify_all()
        inf_thread.join(timeout=3.0)

        for ev in decoder.flush_all(last_t_s + 0.7):
            if on_lip_event is not None:
                on_lip_event(ev)
    finally:
        stop_event.set()
        with work_cond:
            worker_done.set()
            work_cond.notify_all()
        grabber.close_and_release()
        if landmarker is not None:
            try:
                landmarker.close()
            except Exception:
                pass
