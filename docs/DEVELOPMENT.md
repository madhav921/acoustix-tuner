# Developer notes

## Layout

```
acoustix_tuner/
  sync/                      pure NumPy; knows nothing about files or FFmpeg
    models.py                SyncConfig, SyncResult, TimeMap, MatchWindow, Gap
    audio_analyzer.py        band energies and levels at 100 frames/s, voice quality
    fingerprint.py           coarse search over the whole recording (10 ms)
    alignment.py             fine phase-correlation match of one window (<1 ms)
    drift_detector.py        robust timeline fit, drift decision, jump detection
    sync_engine.py           orchestration, retries, confidence, coverage
  media/
    tools.py                 finds bundled or system ffmpeg/ffprobe
    probe.py                 FFprobe -> MediaInfo (tolerant of missing fields)
    runner.py                FFmpeg with -progress pipe:1 and cancellation (Job)
    audio_io.py              8 kHz analysis decoding; retiming filter graph
    muxer.py                 final FFmpeg command (picture copied)
    validator.py             structural, decoding and sync verification
  class_video.py             the whole job: ClassVideoMaker.create()
  class_video_gui.py         the window; talks to the job only through a queue
  processor.py               existing enhancement engine, plus enhance_stream()
```

## The timeline

Everything is expressed on the **video file's timeline**, where 0 is the earliest
timestamp in the file:

- The camera's sound is decoded with `aresample=async=1:first_pts=0`, so sample *n* is
  time *n*/8000 on that timeline, whatever its own start time and any timestamp gaps.
- The microphone file's own timestamps are ignored (`asetpts=N/SR/TB`): sample *n* is
  *n*/rate. Only its sample clock matters.
- The engine returns `TimeMap(offset, rate)`: `mic_time = offset + rate * video_time`.
- `timeline_filters()` turns that into: trim `offset` (if positive), resample by `rate`
  (a whole-number `aresample`/`asetrate` pair chosen so the error stays below 8 ms over
  three hours), delay (if the microphone started late), and pad/trim to exactly the
  number of 48 kHz samples that reach the end of the picture.
- The muxer copies the picture with its original timestamps and writes the sound from
  time 0, so the relative position is preserved. `verify_structure` checks this.

## Synchronization algorithm

1. **Features.** 8 speech bands (200–3600 Hz) at 100 frames/s, floored at the band's
   15th percentile (removes steady noise), high-passed over 2 s, normalised.
2. **Coarse search.** 12 one-minute windows (the liveliest minute in each twelfth of the
   video) are cross-correlated with the whole microphone feature track via FFT. Up to 4
   peaks each, scored in robust standard deviations. The offset with the greatest
   combined support (allowing for up to 1000 ppm drift between windows) wins.
   Rival offsets with comparable support make the result untrustworthy.
3. **Uncertain?** More, weaker candidates are collected, and each candidate offset is
   tested with the fine matcher, which is far more selective. Only a candidate that the
   fine matcher confirms at 3+ places survives.
4. **Fine matching.** Up to 240 windows of 12 s (30 s on retry), evenly spread over the
   overlap. Each is phase-correlated (GCC with 0.85 whitening, 200–3600 Hz) against the
   microphone *read along the current timeline estimate*, so drift does not smear the
   peak. Parabolic interpolation gives sub-sample delay.
5. **Fit.** A consensus line (best of all pairwise lines) picks inliers within 25 ms;
   then iteratively reweighted least squares. Drift is accepted only if there are 5+
   inliers spanning 30 % of the video, the slope is 3σ significant, and it moves the
   timeline more than 5 ms. Otherwise rate = 1 and the uncertainty includes any drift
   that could hide in the noise.
6. **Jumps.** A pause is reported if 3+ neighbouring matches agree with each other but
   not the line, if a step model fits far better than one line, or if a stretch without
   matches matches strongly elsewhere (searched ±120 s).
7. **Verdict.** `OK` needs 4+ inliers, 60 % agreement and an end-of-video uncertainty
   below 20 ms. Coverage gaps and dead-microphone stretches are reported.

## Tests

```bash
pip install -e . pytest psutil
pytest                                   # ~8 minutes; needs ffmpeg on PATH
pytest tests/test_sync.py                # engine only, ~1 minute, no ffmpeg
xvfb-run pytest tests/test_gui.py        # drives the real window (Linux CI)
python tests/long/run_two_hour_test.py /path/with/35GB  # 15 GB phone-style video, ~15-30 min
```

- `tests/synth.py` builds speech-like signals and "records" them with two devices that
  have their own clock, start time, room and noise. Ground truth is exact.
- `tests/media_factory.py` turns them into real files with FFmpeg, and measures finished
  videos against the clean source with plain cross-correlation, independently of the
  engine under test.
- `test_real_speech_through_phone_codecs` uses FFmpeg's built-in `flite` speech
  synthesizer when available.

## Things that bit us

- `ffprobe` reports Matroska lengths that include a negative start: use packet times.
- MKV audio encoded with AAC starts at −21 ms (encoder priming); the picture is the
  reference, so tests measure against the picture's first frame.
- `CTk` has an internal attribute called `_options`; a window attribute of that name
  breaks every widget. `test_window_does_not_shadow_tk_internals` guards this.
- FFmpeg blocks if nobody reads its stderr: `FFmpegProcess` drains it in a thread.
- Windows cannot delete a memory-mapped file: drop the arrays before removing temp files.
