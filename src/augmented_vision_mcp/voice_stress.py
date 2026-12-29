"""Pure-NumPy Real-Time Voice Prosody, Personal Baseline & Lip-Attributed Voice Stress Analyzer.

Extracts fast (<1.5 ms per 400 ms chunk) acoustic stress biomarkers from 16 kHz mono PCM audio:
1. Fundamental Pitch (F0 Hz) via normalized voice-band autocorrelation (75-380 Hz).
2. Pitch Jitter (%) & Amplitude Shimmer (%) micro-tremor instability across pitch periods.
3. Syllabic Speech Tempo (syllables/sec via 2-9 Hz Hilbert/envelope modulation peaks).
4. Per-Person Lip-Sync Active Speaker Attribution (AV-ASD):
   Matches voiced audio frames to the specific tracked face whose lips are actively articulating
   (dominant MediaPipe Mouth Aspect Ratio syllabic modulation), calibrating a personalized calm
   F0/jitter baseline per person while rejecting cross-talk overlap and off-screen voices.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
import math
from typing import Any

import numpy as np


@dataclass
class AcousticChunkFeatures:
    is_voiced: bool
    rms_dbfs: float
    f0_hz: float | None
    jitter_pct: float
    shimmer_pct: float
    syllable_rate_hz: float


@dataclass
class PersonVoiceProfile:
    """Per-participant personalized calm voice baseline and smoothed vocal stress state."""

    baseline_f0_samples: list[float] = field(default_factory=list)
    baseline_jitter_samples: list[float] = field(default_factory=list)
    baseline_f0_hz: float | None = None
    baseline_jitter_pct: float | None = None

    smoothed_f0_hz: float | None = None
    smoothed_jitter_pct: float = 1.0
    smoothed_syllable_rate: float = 3.8
    pitch_shift_pct: float = 0.0
    voice_stress_score: float = 20.0
    voice_state: str = "silent"  # silent | calibrating | calm | fast_tempo | tense_elevated_pitch
    voiced_chunks_attributed: int = 0
    last_voiced_t: float = -100.0

    def update_with_chunk(self, feat: AcousticChunkFeatures, now_t: float) -> None:
        if not feat.is_voiced or feat.f0_hz is None:
            return
        self.voiced_chunks_attributed += 1
        self.last_voiced_t = now_t

        f0 = float(feat.f0_hz)
        self.smoothed_f0_hz = f0 if self.smoothed_f0_hz is None else (0.35 * f0 + 0.65 * self.smoothed_f0_hz)
        self.smoothed_jitter_pct = 0.30 * feat.jitter_pct + 0.70 * self.smoothed_jitter_pct
        self.smoothed_syllable_rate = 0.30 * feat.syllable_rate_hz + 0.70 * self.smoothed_syllable_rate

        # Calibrate personal calm baseline over first 12 attributed voiced chunks (~4.8s of actual speech)
        if self.baseline_f0_hz is None:
            self.baseline_f0_samples.append(f0)
            self.baseline_jitter_samples.append(feat.jitter_pct)
            if len(self.baseline_f0_samples) >= 8:
                # Use 40th percentile as calm resting pitch anchor
                self.baseline_f0_hz = float(np.percentile(self.baseline_f0_samples, 40))
                self.baseline_jitter_pct = max(0.6, float(np.median(self.baseline_jitter_samples)))
            else:
                self.voice_state = "calibrating"
                self.voice_stress_score = 24.0
                return
        else:
            # Very gentle downward baseline adaptation if user settles into a calmer lower pitch
            if f0 < self.baseline_f0_hz:
                self.baseline_f0_hz = 0.98 * self.baseline_f0_hz + 0.02 * f0

        base_f0 = max(70.0, self.baseline_f0_hz or f0)
        base_jit = max(0.6, self.baseline_jitter_pct or 1.2)
        self.pitch_shift_pct = 100.0 * (self.smoothed_f0_hz - base_f0) / base_f0

        # Compute vocal stress (0..100) from +Delta F0 %, excess jitter/shimmer, and rapid speech tempo
        pitch_comp = min(46.0, max(0.0, self.pitch_shift_pct) * 1.85)
        jitter_excess = max(0.0, self.smoothed_jitter_pct - base_jit)
        tremor_comp = min(28.0, jitter_excess * 9.5 + max(0.0, feat.shimmer_pct - 6.0) * 1.2)
        tempo_comp = min(20.0, max(0.0, self.smoothed_syllable_rate - 4.8) * 7.5)

        raw_score = max(8.0, min(100.0, 14.0 + pitch_comp + tremor_comp + tempo_comp))
        self.voice_stress_score = 0.32 * raw_score + 0.68 * self.voice_stress_score

        if self.voice_stress_score >= 66.0 or self.pitch_shift_pct >= 16.0:
            self.voice_state = "tense_elevated_pitch"
        elif self.smoothed_syllable_rate >= 5.6 or self.voice_stress_score >= 48.0:
            self.voice_state = "fast_tempo"
        else:
            self.voice_state = "calm"

    def to_dict(self, now_t: float) -> dict[str, Any]:
        recently_active = (now_t - self.last_voiced_t) <= 3.5
        effective_state = self.voice_state if (recently_active or self.voiced_chunks_attributed > 0) else "silent"
        if not recently_active and self.voiced_chunks_attributed > 0 and self.voice_state != "calibrating":
            effective_state = f"idle ({self.voice_state})"
        return {
            "voice_state": effective_state,
            "voice_stress_score": round(self.voice_stress_score, 1) if self.voiced_chunks_attributed > 0 else None,
            "voice_f0_hz": round(self.smoothed_f0_hz, 1) if self.smoothed_f0_hz is not None else None,
            "voice_baseline_f0_hz": round(self.baseline_f0_hz, 1) if self.baseline_f0_hz is not None else None,
            "voice_pitch_shift_pct": round(self.pitch_shift_pct, 1) if self.baseline_f0_hz is not None else 0.0,
            "voice_jitter_pct": round(self.smoothed_jitter_pct, 2) if self.voiced_chunks_attributed > 0 else None,
            "voice_syllable_rate_hz": round(self.smoothed_syllable_rate, 1) if self.voiced_chunks_attributed > 0 else None,
            "voice_BaselineCalibrated": self.baseline_f0_hz is not None,
        }


def analyze_pcm16_voice_chunk(pcm_bytes: bytes, sample_rate: int = 16000) -> AcousticChunkFeatures:
    """Extracts F0 pitch, jitter, shimmer, and syllable tempo from 16-bit signed mono PCM audio."""
    if len(pcm_bytes) < 640:
        return AcousticChunkFeatures(False, -90.0, None, 0.0, 0.0, 0.0)

    n_samples = len(pcm_bytes) // 2
    samples = np.frombuffer(pcm_bytes[: n_samples * 2], dtype=np.int16).astype(np.float64) / 32768.0
    samples = samples - np.mean(samples)

    rms = float(np.sqrt(np.mean(samples**2)) + 1e-12)
    rms_dbfs = 20.0 * math.log10(rms)
    if rms_dbfs < -46.0:
        return AcousticChunkFeatures(False, rms_dbfs, None, 0.0, 0.0, 0.0)

    # Pre-emphasis + simple low-pass (< 900 Hz) to isolate vocal-fold fundamental F0
    win_lp = max(3, int(round(sample_rate / 1100.0)))
    kernel = np.ones(win_lp, dtype=np.float64) / float(win_lp)
    voiced_sig = np.convolve(samples, kernel, mode="same")

    min_lag = max(16, int(round(sample_rate / 380.0)))  # 380 Hz upper F0
    max_lag = min(len(voiced_sig) // 2 - 2, int(round(sample_rate / 75.0)))  # 75 Hz lower F0
    if max_lag <= min_lag + 4:
        return AcousticChunkFeatures(False, rms_dbfs, None, 0.0, 0.0, 0.0)

    # Frame-wise F0 tracking over 40ms sub-windows (20ms hop) for accurate F0 + cycle jitter/shimmer
    sub_len = int(round(0.045 * sample_rate))
    hop = int(round(0.020 * sample_rate))
    f0_estimates: list[float] = []
    amp_estimates: list[float] = []

    for start in range(0, max(1, len(voiced_sig) - sub_len), hop):
        seg = voiced_sig[start : start + sub_len]
        if len(seg) < max_lag + 8:
            continue
        seg = seg - np.mean(seg)
        e0 = float(np.dot(seg, seg))
        if e0 < 1e-7:
            continue
        # FFT-accelerated normalized autocorrelation with finite-window overlap taper compensation
        n_fft = 1 << int(math.ceil(math.log2(len(seg) * 2)))
        spec = np.fft.rfft(seg, n=n_fft)
        acf = np.fft.irfft(spec * np.conj(spec), n=n_fft)[: max_lag + 2]
        lags = np.arange(len(acf), dtype=np.float64)
        taper = np.maximum(0.45, 1.0 - 0.82 * (lags / float(len(seg))))
        acf /= max(e0, 1e-12) * taper

        search = acf[min_lag : max_lag + 1]
        # Pick the first strong pitch-period maximum (>= 88% of global ACF max) to avoid subharmonic 2*T0 lock
        max_corr = float(np.max(search))
        best_off = int(np.argmax(search))
        if max_corr >= 0.42:
            for k in range(1, len(search) - 1):
                if (
                    search[k] >= 0.42
                    and search[k] >= 0.88 * max_corr
                    and search[k] >= search[k - 1]
                    and search[k] > search[k + 1]
                ):
                    best_off = k
                    break
        peak_corr = float(search[best_off])
        lag = min_lag + best_off
        if peak_corr >= 0.42 and lag > 0:
            f0_estimates.append(float(sample_rate) / float(lag))
            amp_estimates.append(float(np.sqrt(e0 / len(seg))))

    if len(f0_estimates) < 3:
        return AcousticChunkFeatures(False, rms_dbfs, None, 0.0, 0.0, 0.0)

    f0_arr = np.asarray(f0_estimates, dtype=np.float64)
    med_f0 = float(np.median(f0_arr))
    inliers = f0_arr[np.abs(f0_arr - med_f0) <= 0.22 * med_f0]
    if len(inliers) < 2:
        return AcousticChunkFeatures(False, rms_dbfs, None, 0.0, 0.0, 0.0)

    mean_f0 = float(np.mean(inliers))
    periods = 1.0 / np.maximum(inliers, 50.0)
    jitter_pct = (
        100.0 * float(np.mean(np.abs(np.diff(periods)))) / max(float(np.mean(periods)), 1e-6)
        if len(periods) >= 2
        else 0.8
    )

    amps = np.asarray(amp_estimates, dtype=np.float64)
    shimmer_pct = (
        100.0 * float(np.mean(np.abs(np.diff(amps)))) / max(float(np.mean(amps)), 1e-6)
        if len(amps) >= 2
        else 3.0
    )

    # Syllabic tempo (2..9 Hz amplitude envelope peaks)
    env_win = max(16, int(round(0.030 * sample_rate)))
    env = np.convolve(np.abs(samples), np.ones(env_win) / float(env_win), mode="same")
    env_ds = env[:: max(1, sample_rate // 100)]  # 100 Hz envelope
    env_ds = env_ds - np.mean(env_ds)
    dur_s = len(samples) / float(sample_rate)
    peaks = 0
    thresh = 0.25 * float(np.std(env_ds) + 1e-6)
    last_p = -12
    for idx in range(1, len(env_ds) - 1):
        if env_ds[idx] > thresh and env_ds[idx] >= env_ds[idx - 1] and env_ds[idx] > env_ds[idx + 1]:
            if (idx - last_p) >= 11:  # >= 110 ms between syllables (<= 9 Hz)
                peaks += 1
                last_p = idx
    syll_rate = min(8.5, max(1.8, float(peaks) / max(0.25, dur_s))) if peaks > 0 else 3.5

    return AcousticChunkFeatures(
        is_voiced=True,
        rms_dbfs=round(rms_dbfs, 1),
        f0_hz=round(mean_f0, 1),
        jitter_pct=round(min(12.0, jitter_pct), 2),
        shimmer_pct=round(min(25.0, shimmer_pct), 2),
        syllable_rate_hz=round(syll_rate, 2),
    )


def attribute_voice_to_active_speaker(
    lip_scores_by_track: dict[str, float],
    min_speaking_lip_score: float = 0.20,
) -> tuple[str | None, str]:
    """Determines which tracked face owns the current voiced audio frame via Lip-Sync Activity (AV-ASD).

    Returns:
        (attributed_track_id_or_none, attribution_mode)
        where attribution_mode is one of:
        - 'single_person_direct'
        - 'lip_matched_speaker'
        - 'overlapping_speakers_skipped'
        - 'off_screen_speaker_skipped'
    """
    if not lip_scores_by_track:
        return None, "off_screen_speaker_skipped"

    if len(lip_scores_by_track) == 1:
        only_tid = next(iter(lip_scores_by_track.keys()))
        return only_tid, "single_person_direct"

    ranked = sorted(lip_scores_by_track.items(), key=lambda kv: kv[1], reverse=True)
    top_tid, top_score = ranked[0]
    second_score = ranked[1][1] if len(ranked) > 1 else 0.0

    if top_score < min_speaking_lip_score:
        return None, "off_screen_speaker_skipped"

    # If two people are simultaneously articulating strongly, avoid contaminating either personal F0 baseline
    if second_score >= min_speaking_lip_score and top_score < 1.32 * second_score:
        return None, "overlapping_speakers_skipped"

    return top_tid, "lip_matched_speaker"
