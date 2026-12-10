"""
The synchronization engine.

1. Reduce both recordings to speech-band fingerprints and find a dozen one-minute
   pieces of the video inside the microphone recording (coarse, 10 ms).
2. Keep the offset that independent pieces agree on.
3. Measure the exact delay at many points across the whole overlap (fine, <1 ms).
4. Fit one straight timeline - offset plus clock drift - and check that the
   evidence really supports it. If it does not, say so instead of guessing.
"""

from __future__ import annotations

import logging
from typing import Callable, List, Optional, Tuple

import numpy as np

from . import audio_analyzer as analyzer
from .alignment import match_window
from .drift_detector import TimelineFit, find_discontinuity, fit_timeline
from .fingerprint import Anchor, Consensus, FingerprintSearcher, find_consensus
from .models import (
    Confidence,
    Gap,
    MatchWindow,
    SyncConfig,
    SyncResult,
    SyncStatus,
    TimeMap,
)

log = logging.getLogger(__name__)

Progress = Callable[[float], None]
Check = Callable[[], None]


def _noop(*_args) -> None:
    pass


class SyncEngine:
    """Lines up a microphone recording with the camera's own sound."""

    def __init__(self, config: Optional[SyncConfig] = None):
        self.config = config or SyncConfig()

    # ------------------------------------------------------------------ public

    def synchronize(self, camera: np.ndarray, microphone: np.ndarray, sample_rate: int,
                    video_start: float = 0.0, video_end: Optional[float] = None,
                    progress: Progress = _noop, check_cancel: Check = _noop) -> SyncResult:
        """
        Args:
            camera: mono camera sound; sample 0 is time 0 of the video timeline.
            microphone: mono microphone recording (arrays may be memory-mapped).
            sample_rate: rate of both arrays; 8000 is plenty.
            video_start, video_end: span of the picture on the video timeline.
        """
        cam = analyzer.analyze(camera, sample_rate)
        progress(0.15)
        check_cancel()
        mic = analyzer.analyze(microphone, sample_rate)
        progress(0.30)
        check_cancel()
        return self.synchronize_tracks(cam, mic, video_start, video_end,
                                       lambda f: progress(0.30 + 0.70 * f), check_cancel)

    def synchronize_tracks(self, cam: analyzer.TrackAnalysis, mic: analyzer.TrackAnalysis,
                           video_start: float = 0.0, video_end: Optional[float] = None,
                           progress: Progress = _noop,
                           check_cancel: Check = _noop) -> SyncResult:
        """Same as :meth:`synchronize` for recordings that are already analysed."""
        cfg = self.config
        if video_end is None:
            video_end = cam.duration

        if analyzer.is_silent(cam, cfg.silence_dbfs):
            return SyncResult(SyncStatus.NO_REFERENCE)
        if analyzer.is_silent(mic, cfg.silence_dbfs):
            return SyncResult(SyncStatus.NO_MICROPHONE)

        searcher = FingerprintSearcher(cam, mic)
        consensus = self._coarse(searcher, cam, mic, cfg.coarse_windows, check_cancel)
        split = self._split_recording(consensus)
        retried = False
        if not split and not self._trustworthy(consensus):
            log.info("coarse search unsure; testing the best candidates closely")
            retried = True
            consensus = self._confirm_candidates(searcher, cam, mic, check_cancel)
            if consensus is None:
                return SyncResult(SyncStatus.NO_MATCH, used_retry=True)
            split = self._split_recording(consensus)
        if split:
            return SyncResult(SyncStatus.DISCONTINUITY, used_retry=retried, warnings=[split])
        progress(0.35)

        guess = self._line_through(consensus)
        result = self._refine(cam, mic, guess, video_start, video_end,
                              cfg.fine_window_s, lambda f: progress(0.35 + 0.35 * f),
                              check_cancel)
        if result.status is not SyncStatus.DISCONTINUITY and \
                result.confidence is not Confidence.HIGH:
            log.info("first pass confidence %s; retrying with longer windows",
                     result.confidence.value)
            second = self._refine(cam, mic, guess, video_start, video_end,
                                  cfg.retry_window_s, lambda f: progress(0.70 + 0.30 * f),
                                  check_cancel)
            if second.status is SyncStatus.DISCONTINUITY or \
                    second.confidence_score >= result.confidence_score:
                result = second
            retried = True
        result.used_retry = retried
        progress(1.0)
        return result

    # ------------------------------------------------------------------ coarse

    def _coarse(self, searcher: FingerprintSearcher, cam: analyzer.TrackAnalysis,
                mic: analyzer.TrackAnalysis, count: int,
                check_cancel: Check) -> Optional[Consensus]:
        cfg = self.config
        return find_consensus(
            self._anchors(searcher, cam, mic, count, cfg.coarse_min_score, check_cancel),
            cfg.max_drift_ppm)

    def _anchors(self, searcher: FingerprintSearcher, cam: analyzer.TrackAnalysis,
                 mic: analyzer.TrackAnalysis, count: int, min_score: float,
                 check_cancel: Check) -> List[Anchor]:
        shortest = min(cam.duration, mic.duration)
        length = min(self.config.coarse_window_s, max(4.0, shortest / 3))
        # Independent windows only: do not slice a short clip into overlapping copies.
        count = max(3, min(count, int(cam.duration / length)))
        windows = searcher.pick_windows(0.0, cam.duration, count, length)
        return searcher.search(windows, min_score, check_cancel)

    @staticmethod
    def _trustworthy(consensus: Optional[Consensus]) -> bool:
        """Enough independent windows agree, and nothing else explains them as well."""
        if consensus is None:
            return False
        scores = sorted((a.score for a in consensus.members), reverse=True)
        if len(scores) >= 3 and consensus.rival_support < 0.7:
            return True
        return len(scores) >= 2 and consensus.rival_support < 0.5 and scores[1] > 9

    def _confirm_candidates(self, searcher: FingerprintSearcher, cam: analyzer.TrackAnalysis,
                            mic: analyzer.TrackAnalysis,
                            check_cancel: Check) -> Optional[Consensus]:
        """
        For short, noisy or interrupted recordings: collect weaker candidates from more
        windows, and let the far more selective fine matcher decide between them.
        """
        cfg = self.config
        anchors = self._anchors(searcher, cam, mic, cfg.coarse_windows * 3, 5.0, check_cancel)
        best: Tuple[int, float, Optional[Consensus]] = (0, 0.0, None)
        for _ in range(8):
            group = find_consensus(anchors, cfg.max_drift_ppm)
            if group is None:
                break
            guess = self._line_through(group)
            centres, length = self._fine_centres(cam, mic, guess, cfg.fine_window_s)
            hits = self._match_all(cam, mic, centres[::max(1, centres.size // 12)], length, guess,
                                   cfg.search_margin_s, _noop, check_cancel)
            fit = fit_timeline(hits, 0.0, cam.duration, cfg)
            count = int(fit.inliers.sum()) if fit else 0
            strength = sum(a.score for a in group.members)
            if count >= 3 and (count, strength) > best[:2]:
                best = (count, strength, group)
            members = set(group.members)
            anchors = [a for a in anchors if a not in members]
        return best[2]

    def _split_recording(self, consensus: Optional[Consensus]) -> Optional[str]:
        """Clear matches elsewhere that agree with each other mean a pause or a cut."""
        if consensus is None or sum(a.score >= 12.0 for a in consensus.members) < 2:
            return None
        strong = [a for a in consensus.dissenters if a.score >= 12.0]
        slope = self.config.max_drift_ppm * 1e-6
        for a in strong:
            partners = [b for b in strong
                        if b.window != a.window
                        and abs(b.offset - a.offset) < 0.06 + slope * abs(b.video_time -
                                                                          a.video_time)]
            if partners:
                main = consensus.members[0].offset
                return (f"recordings jump by {a.offset - main:+.2f}s "
                        f"near video time {a.video_time:.0f}s")
        return None

    def _line_through(self, consensus: Consensus) -> TimeMap:
        """Median offset and a first drift estimate from the coarse matches."""
        t = np.array([a.video_time for a in consensus.members])
        off = np.array([a.offset for a in consensus.members])
        if len(t) >= 4 and np.ptp(t) > 600:
            i, j = np.triu_indices(len(t), 1)
            slope = float(np.median((off[j] - off[i]) / (t[j] - t[i])))
            limit = self.config.max_drift_ppm * 1e-6
            slope = min(max(slope, -limit), limit)
        else:
            slope = 0.0
        return TimeMap(float(np.median(off - slope * t)), 1.0 + slope)

    # -------------------------------------------------------------------- fine

    def _fine_centres(self, cam: analyzer.TrackAnalysis, mic: analyzer.TrackAnalysis,
                      guess: TimeMap, length: float) -> Tuple[np.ndarray, float]:
        """Evenly spread window centres over the part both recordings share."""
        cfg = self.config
        lo = max(0.0, guess.to_video(0.0))
        hi = min(cam.duration, guess.to_video(mic.duration))
        shared = hi - lo
        if shared < 3.0:
            return np.array([]), 0.0
        length = min(length, max(2.0, shared / 5))
        count = int(np.clip(shared / cfg.fine_spacing_s, cfg.fine_min_windows,
                            cfg.fine_max_windows))
        return np.linspace(lo + length / 2, hi - length / 2, count), length

    def _match_all(self, cam, mic, centres, length, guess, margin,
                   progress: Progress, check_cancel: Check) -> List[MatchWindow]:
        found = []
        for i, centre in enumerate(centres):
            check_cancel()
            match = match_window(cam, mic, float(centre), length, guess, margin)
            if match and match.score >= self.config.fine_min_score:
                found.append(match)
            progress((i + 1) / len(centres))
        return found

    @staticmethod
    def _sharpest_rate(cam: analyzer.TrackAnalysis, mic: analyzer.TrackAnalysis,
                       matches: List[MatchWindow], rough: TimelineFit, length: float,
                       check_cancel: Check) -> TimeMap:
        """
        In a short clip drift moves the timeline too little to see at first, yet it
        still blurs every match. Try a few clock rates and keep the one that makes the
        matches sharpest. This only improves the measurements; whether drift is
        corrected is still decided by the timeline fit.
        """
        good = [m for m, used in zip(matches, rough.inliers) if used]
        good = sorted(good, key=lambda m: -m.score)[:6]

        def sharpness(ppm: float) -> float:
            check_cancel()
            total = 0.0
            for m in good:
                rate = 1.0 + ppm * 1e-6
                local = TimeMap(m.audio_time - rate * m.video_time, rate)
                found = match_window(cam, mic, m.video_time, length, local, 0.1)
                total += found.score if found else 0.0
            return total

        rates = np.arange(-200.0, 201.0, 25.0)
        best = float(max(rates, key=sharpness))
        rate = 1.0 + best * 1e-6
        offset = float(np.median([m.audio_time - rate * m.video_time for m in good]))
        return TimeMap(offset, rate)

    def _refine(self, cam: analyzer.TrackAnalysis, mic: analyzer.TrackAnalysis,
                guess: TimeMap, video_start: float, video_end: float, length: float,
                progress: Progress, check_cancel: Check) -> SyncResult:
        cfg = self.config
        centres, length = self._fine_centres(cam, mic, guess, length)
        if centres.size == 0:
            return SyncResult(SyncStatus.NO_MATCH)

        # A light first pass settles the drift, so the second can be exact.
        sparse = centres[:: max(1, centres.size // 24)]
        first = self._match_all(cam, mic, sparse, length, guess, cfg.search_margin_s,
                                lambda f: progress(0.3 * f), check_cancel)
        rough = fit_timeline(first, video_start, video_end, cfg)
        if rough and rough.inliers.sum() >= 3:
            guess = rough.time_map
            if not rough.drift_detected:
                guess = self._sharpest_rate(cam, mic, first, rough, length, check_cancel)
        matches = self._match_all(cam, mic, centres, length, guess, cfg.search_margin_s,
                                  lambda f: progress(0.3 + 0.7 * f), check_cancel)

        result = SyncResult(SyncStatus.NO_MATCH, windows=matches, windows_tried=len(centres))
        fit = fit_timeline(matches, video_start, video_end, cfg)
        if fit is None:
            return result
        for match, residual, used in zip(matches, fit.residuals, fit.inliers):
            match.residual, match.used = float(residual), bool(used)

        jump = find_discontinuity(matches, fit, cfg)
        if jump:
            result.status = SyncStatus.DISCONTINUITY
            result.warnings.append(
                f"{len(jump)} neighbouring matches from video time {jump[0].video_time:.0f}s "
                f"are off by {jump[0].residual * 1000:+.0f} ms")
            return result
        hidden = self._hidden_jump(cam, mic, centres, matches, fit, length, check_cancel)
        if hidden:
            result.status = SyncStatus.DISCONTINUITY
            result.warnings.append(hidden)
            return result

        self._fill_result(result, fit, cam, mic, centres, video_start, video_end)
        return result

    def _hidden_jump(self, cam: analyzer.TrackAnalysis, mic: analyzer.TrackAnalysis,
                     centres: np.ndarray, matches: List[MatchWindow], fit: TimelineFit,
                     length: float, check_cancel: Check) -> Optional[str]:
        """
        Look closely wherever the expected match is missing. A pause close to the end
        leaves only one or two silent failures, so every such stretch is searched
        again, densely and over a much wider range.
        """
        cfg = self.config
        good = np.array(sorted(m.video_time for m in matches if m.used))
        missing = [c for c in centres if good.size == 0 or np.min(np.abs(good - c)) > 0.01]
        regions = set()
        for c in missing:
            before, after = good[good < c], good[good > c]
            regions.add((float(before[-1]) if before.size else float(centres[0] - length / 2),
                         float(after[0]) if after.size else float(centres[-1] + length / 2)))
        for a, b in sorted(regions):
            size = min(length, max(2.0, (b - a) / 3))
            far = []
            for centre in np.linspace(a + size / 2, b - size / 2, 8):
                check_cancel()
                m = match_window(cam, mic, float(centre), size, fit.time_map,
                                 cfg.wide_margin_s)
                if m and m.score >= cfg.wide_min_score:
                    m.residual = m.audio_time - fit.time_map.to_audio(m.video_time)
                    if abs(m.residual) > cfg.discontinuity_s:
                        far.append(m)
            for m in far:
                if sum(abs(o.residual - m.residual) < cfg.inlier_tolerance_s for o in far) >= 2:
                    return (f"video {a:.0f}s-{b:.0f}s matches the microphone recording "
                            f"{m.residual:+.2f}s away from the expected place")
        return None

    # ----------------------------------------------------------------- verdict

    def _fill_result(self, result: SyncResult, fit: TimelineFit, cam: analyzer.TrackAnalysis,
                     mic: analyzer.TrackAnalysis, centres: np.ndarray, video_start: float,
                     video_end: float) -> None:
        cfg = self.config
        used = int(fit.inliers.sum())
        lively = max(used, self._lively_windows(cam, mic, centres, fit.time_map))
        times = [m.video_time for m in result.matches]
        span = (max(times) - min(times)) / max(centres[-1] - centres[0], 1e-9)

        agreement = used / max(1, len(result.windows))
        result.confidence_score = float(
            0.35 * min(1.0, used / 10)
            + 0.25 * agreement
            + 0.20 * min(1.0, span / 0.8)
            + 0.10 * min(1.0, 2 * used / lively)
            + 0.10 * max(0.0, 1.0 - fit.end_uncertainty / cfg.max_end_uncertainty_s)
        )
        usable = (used >= cfg.min_matches and agreement >= 0.6
                  and fit.end_uncertainty <= cfg.max_end_uncertainty_s)
        if usable and used >= 8 and agreement >= 0.8 and span >= 0.5:
            result.confidence = Confidence.HIGH
        elif usable:
            result.confidence = Confidence.MODERATE
        else:
            result.confidence = Confidence.LOW
        if not usable:
            result.warnings.append(
                f"not enough evidence: {used} matches, {agreement:.0%} agreement, "
                f"end uncertainty {fit.end_uncertainty * 1000:.1f} ms")

        result.status = SyncStatus.OK if usable else SyncStatus.NO_MATCH
        result.time_map = fit.time_map
        result.drift_detected = fit.drift_detected
        result.drift_uncertainty_ppm = fit.drift_std_ppm
        result.residual_rms_s = fit.residual_rms
        result.end_uncertainty_s = fit.end_uncertainty
        if not usable:
            return

        begin = fit.time_map.to_video(0.0)
        finish = fit.time_map.to_video(mic.duration)
        result.overlap_s = max(0.0, min(video_end, finish) - max(video_start, begin))
        if begin > video_start + 0.001:
            result.uncovered.append(Gap(video_start, min(begin, video_end)))
        if finish < video_end - 0.001:
            result.uncovered.append(Gap(max(finish, video_start), video_end))

        lo, hi = max(video_start, begin), min(video_end, finish)
        for name, gap in (("start", min(times) - lo), ("end", hi - max(times))):
            if gap > max(300.0, 0.15 * (hi - lo)):
                result.warnings.append(
                    f"no matching sound in the {gap / 60:.0f} minutes at the {name}; "
                    f"timing there is extrapolated")
        result.microphone_silences = self._dead_microphone(cam, mic, fit.time_map, lo, hi)

    @staticmethod
    def _lively_windows(cam, mic, centres, time_map: TimeMap) -> int:
        """How many windows had sound in both recordings, so could have matched."""
        def loud(track, when):
            level = track.level_db
            threshold = np.percentile(level, 50)
            i = (np.asarray(when) * analyzer.FEATURE_RATE).astype(int)
            return level[np.clip(i, 0, level.size - 1)] >= threshold
        mic_times = time_map.offset + time_map.rate * centres
        return int(np.count_nonzero(loud(cam, centres) & loud(mic, mic_times)))

    def _dead_microphone(self, cam, mic, time_map: TimeMap, lo: float,
                         hi: float) -> List[Gap]:
        """Microphone delivered nothing (flat battery, muted) while the camera heard sound."""
        live_level = float(np.median(cam.level_db))
        dead = []
        for a, b in analyzer.silent_runs(mic.level_db, self.config.silence_dbfs, 10.0):
            start, end = max(lo, time_map.to_video(a)), min(hi, time_map.to_video(b))
            if end - start < 10.0:
                continue
            i, j = int(start * analyzer.FEATURE_RATE), int(end * analyzer.FEATURE_RATE)
            heard = cam.level_db[i:j]
            if heard.size and np.percentile(heard, 75) >= live_level:
                dead.append(Gap(start, end))
        return dead
