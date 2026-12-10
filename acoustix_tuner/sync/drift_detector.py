"""Fits one straight timeline through the matches, or explains why it cannot."""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Sequence

import numpy as np

from .models import MatchWindow, SyncConfig, TimeMap


@dataclass
class TimelineFit:
    time_map: TimeMap
    inliers: np.ndarray            # boolean per match
    residuals: np.ndarray          # seconds per match
    residual_rms: float
    drift_std_ppm: float
    drift_detected: bool
    end_uncertainty: float         # worst 1-sigma timeline error over the video


def _least_squares(t: np.ndarray, off: np.ndarray, weight: np.ndarray):
    """Weighted line fit; returns (value at mean time, slope, mean time, slope spread)."""
    weight = weight / weight.sum()
    mean_t = float(np.sum(weight * t))
    mean_o = float(np.sum(weight * off))
    var_t = float(np.sum(weight * (t - mean_t) ** 2))
    slope = float(np.sum(weight * (t - mean_t) * (off - mean_o)) / var_t) if var_t > 0 else 0.0
    return mean_o, slope, mean_t, var_t


def _consensus_line(t: np.ndarray, off: np.ndarray, config: SyncConfig) -> np.ndarray:
    """Inliers of the line (through any two matches) that most matches agree with."""
    n = len(t)
    pick = np.unique(np.linspace(0, n - 1, min(n, 80)).astype(int))
    i, j = np.triu_indices(pick.size, 1)
    i, j = pick[i], pick[j]
    far = np.abs(t[j] - t[i]) >= 0.2 * np.ptp(t)
    i, j = i[far], j[far]
    slopes = (off[j] - off[i]) / (t[j] - t[i])
    starts = off[i] - slopes * t[i]
    plausible = np.abs(slopes) <= config.max_drift_ppm * 1e-6
    slopes, starts = slopes[plausible], starts[plausible]
    # Constant offsets are candidates too.
    slopes = np.concatenate((slopes, np.zeros(pick.size)))
    starts = np.concatenate((starts, off[pick]))
    best, best_key = None, (-1, 0.0)
    for s, o in zip(slopes, starts):
        res = np.abs(off - (o + s * t))
        inside = res <= config.inlier_tolerance_s
        key = (int(inside.sum()), -float(res[inside].sum()))
        if key > best_key:
            best, best_key = inside, key
    return best


def fit_timeline(matches: Sequence[MatchWindow], video_start: float, video_end: float,
                 config: SyncConfig) -> Optional[TimelineFit]:
    """
    Robustly fit ``audio_time = offset + rate * video_time``.

    Drift is only reported (and corrected) when it is statistically clear and large
    enough to matter over this video; otherwise the rate stays exactly 1.
    """
    if len(matches) < 2:
        return None
    t = np.array([m.video_time for m in matches])
    off = np.array([m.offset for m in matches])
    weight = np.clip([m.score for m in matches], 1.0, 40.0)

    inliers = _consensus_line(t, off, config)
    trust = weight.copy()
    for _ in range(12):
        mean_o, slope, mean_t, var_t = _least_squares(t[inliers], off[inliers], trust[inliers])
        residuals = off - (mean_o + slope * (t - mean_t))
        updated = np.abs(residuals) <= config.inlier_tolerance_s
        if updated.sum() < 2:
            break
        inliers = updated
        # Now and then a window locks onto a wall reflection, some ms late. Let such
        # matches count for less than the many that agree closely.
        scale = max(5e-4, 2.0 * float(np.median(np.abs(residuals[inliers]))))
        trust = weight / (1.0 + (residuals / scale) ** 2)

    n = int(inliers.sum())
    # Never believe the matches are better than 0.2 ms, however neat they look.
    spread = np.sum(trust[inliers] * residuals[inliers] ** 2) / np.sum(trust[inliers])
    sigma = max(float(np.sqrt(spread * n / max(1, n - 2))), 2e-4)
    slope_std = sigma / np.sqrt(n * var_t) if var_t > 0 else np.inf

    duration = max(video_end - video_start, 1e-9)
    drift = (
        n >= 5
        and np.ptp(t[inliers]) >= 0.3 * duration
        and abs(slope) > 3 * slope_std
        and abs(slope) * duration > config.min_correction_s
    )
    if drift:
        farthest = max(abs(video_start - mean_t), abs(video_end - mean_t))
        uncertainty = float(np.sqrt(sigma ** 2 / n + (slope_std * farthest) ** 2))
    else:
        mean_o, slope = float(np.average(off[inliers], weights=trust[inliers])), 0.0
        residuals = off - mean_o
        # Undetected drift could still be hiding inside the measurement noise.
        farthest = max(abs(video_start - mean_t), abs(video_end - mean_t))
        hidden = min(slope_std, config.max_drift_ppm * 1e-6) * farthest
        uncertainty = float(np.hypot(sigma / np.sqrt(n), hidden))

    time_map = TimeMap(offset=mean_o - slope * mean_t if drift else mean_o, rate=1.0 + slope)
    return TimelineFit(
        time_map=time_map,
        inliers=inliers,
        residuals=residuals,
        residual_rms=float(np.sqrt(np.mean(residuals[inliers] ** 2))),
        drift_std_ppm=float(slope_std * 1e6),
        drift_detected=bool(drift),
        end_uncertainty=uncertainty,
    )


def find_discontinuity(matches: Sequence[MatchWindow], fit: TimelineFit,
                       config: SyncConfig) -> Optional[List[MatchWindow]]:
    """
    Detect a pause or lost section: several *neighbouring* good matches that agree
    with each other but not with the timeline. Isolated outliers are ignored.
    """
    order = np.argsort([m.video_time for m in matches])
    run: List[int] = []
    for k in order:
        residual = fit.residuals[k]
        if abs(residual) > config.discontinuity_s:
            if run and abs(fit.residuals[run[-1]] - residual) > config.inlier_tolerance_s:
                run = []
            run.append(k)
            if len(run) >= 3:
                return [matches[i] for i in run]
        else:
            run = []
    return _find_step(matches, fit, config)


def _find_step(matches: Sequence[MatchWindow], fit: TimelineFit,
               config: SyncConfig) -> Optional[List[MatchWindow]]:
    """
    A small jump can hide behind a tilted line: the fit calls it drift. Compare the
    single line with two parallel lines, and report a jump if those explain the
    matches far better.
    """
    order = np.argsort([m.video_time for m in matches])
    order = order[np.abs(fit.residuals[order]) < 0.2]
    if order.size < 8:
        return None
    t = np.array([matches[k].video_time for k in order])
    off = np.array([matches[k].offset for k in order])
    t = (t - t.mean()) / max(np.ptp(t), 1e-9)

    def misfit(columns):
        """Sum of absolute errors of a robust (reweighted) linear model."""
        a = np.column_stack(columns)
        w = np.ones(off.size)
        for _ in range(8):
            coef = np.linalg.lstsq(a * w[:, None], off * w, rcond=None)[0]
            err = np.abs(off - a @ coef)
            w = 1.0 / np.sqrt(np.maximum(err, 5e-4))
        return float(err.sum()), coef

    ones = np.ones(off.size)
    single, _ = misfit([ones, t])
    best = None
    for cut in range(3, off.size - 2):
        step = (np.arange(off.size) >= cut).astype(float)
        total, coef = misfit([ones, t, step])
        if best is None or total < best[0]:
            best = (total, float(coef[2]), cut)
    noise = 5e-4 * off.size
    if best and abs(best[1]) > config.min_step_s and best[0] + noise < 0.35 * (single + noise):
        return [matches[k] for k in order[best[2]:]]
    return None
