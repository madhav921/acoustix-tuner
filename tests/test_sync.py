"""Synchronization engine: accuracy against ground truth, and refusing to guess."""

import numpy as np
import pytest

import synth
from acoustix_tuner.sync import Confidence, MatchWindow, SyncConfig, SyncEngine, SyncStatus, TimeMap
from acoustix_tuner.sync.alignment import phase_correlate
from acoustix_tuner.sync.audio_analyzer import analyze, silent_runs, voice_quality
from acoustix_tuner.sync.drift_detector import fit_timeline

SR = 8000


def sync(camera, mic, **kw):
    return SyncEngine().synchronize(camera, mic, SR, **kw)


def worst_error(result, offset, ppm, duration):
    """Largest timeline error (seconds) at the beginning, middle and end."""
    truth = TimeMap(offset, 1 + ppm * 1e-6)
    return max(abs(result.time_map.to_audio(t) - truth.to_audio(t))
               for t in (0.0, duration / 2, duration))


# ------------------------------------------------------------------- accuracy

@pytest.mark.parametrize("offset,ppm,snr,rt60", [
    (0.0, 0, 15, 0.5),
    (-10.0, 0, 15, 0.5),       # microphone started 10 s late
    (15.0, 0, 10, 0.8),        # microphone started 15 s early
    (3.3, 80, 10, 0.5),
    (-4.2, -150, 5, 0.6),
    (7.0, 40, -5, 0.6),        # camera hears more noise than speech
    (7.0, 900, 10, 0.5),
])
def test_offset_and_drift(scene, offset, ppm, snr, rt60):
    result = sync(synth.render_camera(scene, SR, snr, rt60),
                  synth.render_microphone(scene, SR, offset, ppm))
    assert result.ok and result.confidence is Confidence.HIGH
    assert worst_error(result, offset, ppm, 600) < 0.005
    assert result.drift_detected == (ppm != 0)
    if ppm:
        assert result.drift_ppm == pytest.approx(ppm, abs=2)
        assert result.drift_ms_per_hour == pytest.approx(ppm * 3.6, abs=8)


def test_different_lengths_do_not_look_like_drift(scene, camera):
    """The microphone ran 70 s longer. That is not a clock error."""
    longer = np.concatenate((scene, synth.speech_like(60, SR, seed=8)))
    result = sync(camera, synth.render_microphone(longer, SR, 10.0))
    assert result.ok and not result.drift_detected
    assert result.time_map.rate == 1.0


def test_walking_teacher_is_not_a_discontinuity(scene):
    """Moving between 1 m and 6 m from the camera shifts the sound by up to 15 ms."""
    n = scene.size
    delay = 0.0075 * (1 + np.sin(2 * np.pi * np.arange(n) / SR / 170)) * SR
    moved = synth.sample_at(scene, np.arange(n) - delay)
    result = sync(synth.render_camera(moved, SR), synth.render_microphone(scene, SR, 4.0, 20))
    assert result.ok
    assert worst_error(result, 4.0, 20, 600) < 0.025


def test_long_silences(scene):
    quiet = scene.copy()
    quiet[100 * SR:400 * SR] = 0
    result = sync(synth.render_camera(quiet, SR), synth.render_microphone(quiet, SR, -3.0, 50))
    assert result.ok
    assert worst_error(result, -3.0, 50, 600) < 0.010


def test_very_quiet_camera(scene, camera):
    faint = np.round(camera * 32767 * 0.01).astype(np.int16)      # -40 dB, 16-bit steps
    result = sync(faint, synth.render_microphone(scene, SR, 6.0))
    assert result.ok and worst_error(result, 6.0, 0, 600) < 0.005


def test_short_clip(scene):
    clip = scene[:30 * SR]
    result = sync(synth.render_camera(clip, SR), synth.render_microphone(clip, SR, 2.5))
    assert result.ok and worst_error(result, 2.5, 0, 30) < 0.005


# ------------------------------------------------------------------- coverage

def test_coverage_is_reported(scene, camera):
    mic = synth.render_microphone(scene, SR, -100.0, 30, duration=250.0)
    result = sync(camera, mic)
    assert result.ok
    head, tail = result.uncovered
    assert (head.start, tail.end) == (0.0, pytest.approx(600, abs=0.01))
    assert head.end == pytest.approx(100, abs=0.02)
    assert tail.start == pytest.approx(350, abs=0.02)
    assert result.overlap_s == pytest.approx(250, abs=0.05)


def test_full_coverage_reports_no_gap(scene, camera):
    longer = np.concatenate((scene, np.zeros(5 * SR, dtype=np.float32)))
    result = sync(camera, synth.render_microphone(longer, SR, 5.0))
    assert result.ok and result.uncovered == []


def test_dead_microphone_is_noticed(scene, camera):
    mic = synth.render_microphone(scene, SR, 5.0)
    mic[200 * SR:260 * SR] = 0          # battery died for a minute
    result = sync(camera, mic)
    assert result.ok
    (gap,) = result.microphone_silences
    assert gap.start == pytest.approx(195, abs=0.2) and gap.end == pytest.approx(255, abs=0.2)


# ----------------------------------------------------------- refusing to guess

@pytest.mark.parametrize("cut,at", [
    (60, 400), (20, 300), (3, 560), (1.5, 20), (0.5, 300), (0.1, 150), (0.08, 400),
])
def test_pause_is_detected(scene, camera, cut, at):
    mic = synth.render_microphone(scene, SR, 5.0, 30)
    mic = np.delete(mic, slice(int(at * SR), int((at + cut) * SR)))
    assert sync(camera, mic).status is SyncStatus.DISCONTINUITY


@pytest.mark.parametrize("seed", range(20, 32))
def test_unrelated_recordings_never_match(camera, seed):
    other = synth.render_microphone(synth.speech_like(400, SR, seed=seed), SR)
    result = sync(camera, other)
    assert result.status is SyncStatus.NO_MATCH and result.time_map is None


def test_shared_mains_hum_is_not_a_match(scene, camera):
    t = np.arange(scene.size) / SR
    hum = (0.05 * np.sign(np.sin(2 * np.pi * 50 * t)) + 0.05 * np.sin(2 * np.pi * 250 * t))
    other = synth.render_microphone(synth.speech_like(600, SR, seed=77), SR)
    result = sync((camera + hum).astype(np.float32), (other + hum).astype(np.float32))
    assert result.status is SyncStatus.NO_MATCH


def test_silent_and_noise_only_recordings(scene):
    mic = synth.render_microphone(scene, SR)
    zeros = np.zeros(scene.size, dtype=np.int16)
    noise = (np.random.default_rng(1).standard_normal(scene.size) * 0.01).astype(np.float32)
    assert sync(zeros, mic).status is SyncStatus.NO_REFERENCE
    assert sync(mic, zeros).status is SyncStatus.NO_MICROPHONE
    assert sync(noise, mic).status is SyncStatus.NO_MATCH
    assert sync(np.zeros(0, dtype=np.int16), mic).status is SyncStatus.NO_REFERENCE


def test_uncertain_first_pass_retries(scene):
    result = sync(synth.render_camera(scene, SR, snr_db=-14), synth.render_microphone(scene, SR))
    assert result.used_retry
    assert not result.ok or worst_error(result, 0, 0, 600) < 0.02


def test_cancellation_stops_the_engine(scene, camera):
    class Stop(Exception):
        pass

    calls = []

    def check():
        calls.append(1)
        if len(calls) > 4:
            raise Stop

    with pytest.raises(Stop):
        sync(camera, synth.render_microphone(scene, SR), check_cancel=check)


# -------------------------------------------------------------- building blocks

def test_phase_correlation_is_sub_sample():
    x = synth.speech_like(6, SR, seed=3)
    margin = 400
    for shift in (0.0, 37.0, -120.4):
        target = synth.sample_at(x, np.arange(8000 - margin, 32000 + margin) - shift)
        lag, score = phase_correlate(x[8000:32000], target, SR, margin)
        assert lag == pytest.approx(shift, abs=0.1)
        assert score > 20


def _matches(offset, ppm, times, noise=0.001, seed=0):
    rng = np.random.default_rng(seed)
    return [MatchWindow(t, offset + (1 + ppm * 1e-6) * t + rng.normal(0, noise), 20.0)
            for t in times]


def test_fit_rejects_outliers():
    matches = _matches(5.0, 45, np.linspace(0, 7200, 60))
    for i in range(3, 60, 4):                       # a quarter are badly wrong
        matches[i].audio_time += 0.3 if i % 8 == 3 else -0.7
    fit = fit_timeline(matches, 0, 7200, SyncConfig())
    assert fit.inliers.sum() == 45
    assert fit.time_map.drift_ppm == pytest.approx(45, abs=0.5)
    assert fit.time_map.offset == pytest.approx(5.0, abs=0.002)


def test_insignificant_drift_is_not_corrected():
    fit = fit_timeline(_matches(1.0, 2, np.linspace(0, 300, 20), noise=0.004), 0, 300, SyncConfig())
    assert not fit.drift_detected and fit.time_map.rate == 1.0


def test_matches_in_one_corner_leave_the_other_end_uncertain():
    fit = fit_timeline(_matches(1.0, 60, np.linspace(0, 120, 8), noise=0.004), 0, 7200, SyncConfig())
    assert fit.end_uncertainty > SyncConfig().max_end_uncertainty_s


def test_time_map_round_trip():
    tm = TimeMap(-12.5, 1 + 70e-6)
    assert tm.to_video(tm.to_audio(5400.0)) == pytest.approx(5400.0, abs=1e-9)
    assert tm.drift_ppm == pytest.approx(70)


def test_voice_quality_tells_clean_from_noisy(scene):
    part = scene[:120 * SR]
    clean = voice_quality(analyze(synth.render_microphone(part, SR, snr_db=45), SR))
    noisy = voice_quality(analyze(synth.render_microphone(part, SR, snr_db=8), SR))
    assert clean.snr_db > noisy.snr_db + 15
    assert clean.quietest_start_s is not None


def test_silent_runs():
    level = np.full(3000, -20.0)
    level[500:1800] = -90
    level[2000:2100] = -90
    assert silent_runs(level, -70, 10) == [(5.0, 18.0)]
