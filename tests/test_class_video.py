"""End-to-end tests with real media files made by FFmpeg."""

import os
import tempfile
import threading
import time
from pathlib import Path

import numpy as np
import pytest

import synth
from acoustix_tuner import (ClassVideoMaker, ClassVideoOptions, ProcessingCancelled, Remedy,
                            UserError)
from acoustix_tuner import class_video
from acoustix_tuner.class_video import describe_time, suggest_output_path
from acoustix_tuner.media import tools
from acoustix_tuner.media.audio_io import plan_channels, speed_ratio
from acoustix_tuner.media.probe import parse, probe
from media_factory import (SCENE_RATE, decode, make_mic, make_video, sync_errors,
                           video_packets_md5)

pytestmark = pytest.mark.skipif(not tools.find_tool("ffmpeg"), reason="needs FFmpeg")
TARGET = 0.050


@pytest.fixture(scope="module")
def talk():
    return synth.speech_like(90, SCENE_RATE, seed=5)


@pytest.fixture(scope="module")
def video(talk, tmp_path_factory):
    return make_video(tmp_path_factory.mktemp("video") / "Class_11_December.mp4", talk)


def create(video, mic, tmp_path, **options):
    options.setdefault("output_dir", str(tmp_path))
    return ClassVideoMaker(ClassVideoOptions(**options)).create(str(video), str(mic))


def assert_in_sync(result, talk, limit=TARGET, **kw):
    errors = sync_errors(Path(result.output_path), talk, **kw)
    assert max(map(abs, errors)) < limit, errors


def leftovers(folder):
    return [f for f in os.listdir(folder) if f.endswith(class_video.PART_SUFFIX)]


# --------------------------------------------------------- the twelve listed cases

@pytest.mark.parametrize("offset,ppm,extra", [
    (0.0, 0, 0),            # 1. both started together
    (15.0, 0, 0),           # 3. microphone started 15 s early
    (4.0, 120, 0),          # 4. clock drift
    (4.0, -120, 0),
    (2.0, 0, 45),           # 5. microphone ran much longer
])
def test_offsets_drift_and_lengths(video, talk, tmp_path, offset, ppm, extra):
    longer = np.concatenate((talk, synth.speech_like(extra + 1, SCENE_RATE, seed=6)))
    mic = make_mic(tmp_path / "mic.wav", longer, offset=offset, ppm=ppm)
    result = create(video, mic, tmp_path)
    assert_in_sync(result, talk, limit=0.005)
    assert video_packets_md5(video) == video_packets_md5(result.output_path)
    info = probe(result.output_path)
    assert len(info.audio) == 1 and info.audio[0].codec == "aac"
    assert info.audio[0].duration == pytest.approx(90, abs=0.05)
    assert info.video.duration == pytest.approx(90, abs=0.05)
    assert leftovers(tmp_path) == []


def test_microphone_started_late(video, talk, tmp_path):
    """2. Stops and explains first; continues with the camera's sound once agreed."""
    mic = make_mic(tmp_path / "mic.wav", talk, offset=-10.0)
    with pytest.raises(UserError) as stop:
        create(video, mic, tmp_path)
    assert stop.value.remedy is Remedy.FILL_FROM_CAMERA
    assert "first 10 seconds" in stop.value.message
    assert not list(tmp_path.glob("*.mp4"))

    result = create(video, mic, tmp_path, fill_from_camera=True, enhance=False)
    assert_in_sync(result, talk)
    assert any("first 10 seconds" in note for note in result.notes)
    # The camera sound is there before 10 s and gone after it.
    sound, camera = decode(result.output_path)[:, 0], decode(video)[:, 0]
    a, b = 2 * SCENE_RATE, 9 * SCENE_RATE
    assert np.corrcoef(sound[a:b], camera[a:b])[0, 1] > 0.95
    a, b = 11 * SCENE_RATE, 18 * SCENE_RATE
    assert np.corrcoef(sound[a:b], talk[a:b])[0, 1] > 0.95


def test_microphone_ends_early(video, talk, tmp_path):
    """10. Audio that ends before the video."""
    mic = make_mic(tmp_path / "mic.wav", talk, offset=3.0, duration=70.0)
    with pytest.raises(UserError) as stop:
        create(video, mic, tmp_path)
    assert "last 23 seconds" in stop.value.message
    result = create(video, mic, tmp_path, fill_from_camera=True)
    assert_in_sync(result, talk)
    assert probe(result.output_path).audio[0].duration == pytest.approx(90, abs=0.05)


def test_tiny_gap_is_tolerated_and_reported(video, talk, tmp_path):
    mic = make_mic(tmp_path / "mic.wav", talk, offset=-0.3)
    result = create(video, mic, tmp_path)
    assert_in_sync(result, talk, limit=0.005)
    assert any("silence" in w for w in result.sync.warnings)


@pytest.mark.parametrize("name,rate,layout,codec", [
    ("mic.wav", 44100, "mono", ()),
    ("mic.wav", 22050, "stereo", ()),
    ("mic.wav", 8000, "mono", ()),
    ("mic.wav", 96000, "mono", ("-c:a", "pcm_s24le")),
    ("mic.mp3", 44100, "stereo", ("-b:a", "128k")),
    ("mic.m4a", 48000, "mono", ("-c:a", "aac")),
    ("mic.aac", 44100, "mono", ("-c:a", "aac")),
    ("mic.flac", 48000, "stereo", ()),
    ("mic.ogg", 48000, "stereo", ("-c:a", "libvorbis")),
])
def test_audio_formats_and_rates(video, talk, tmp_path, name, rate, layout, codec):
    """6. Different sample rates, and every supported microphone format."""
    mic = make_mic(tmp_path / name, np.concatenate((talk, talk[:SCENE_RATE])), offset=3.0, ppm=50,
                   rate=rate, layout=layout, codec_args=codec)
    result = create(video, mic, tmp_path, enhance=False)
    assert_in_sync(result, talk, limit=0.030)       # .aac and .mp3 may carry encoder delay


def test_mono_microphone_with_stereo_camera(talk, tmp_path):
    """7."""
    video = make_video(tmp_path / "v.mp4", talk, channels=2, rate=44100)
    result = create(video, make_mic(tmp_path / "m.wav", talk, offset=5.0), tmp_path)
    assert_in_sync(result, talk, limit=0.005)
    assert probe(result.output_path).audio[0].channels == 1


def test_one_sided_stereo_is_heard_on_both_sides(video, talk, tmp_path):
    mic = make_mic(tmp_path / "m.wav", talk, offset=5.0, layout="left")
    result = create(video, mic, tmp_path)
    assert_in_sync(result, talk, limit=0.005)
    assert probe(result.output_path).audio[0].channels == 1


def test_true_stereo_is_kept(video, talk, tmp_path):
    """Out-of-phase channels must not cancel each other, in analysis or output."""
    mic = make_mic(tmp_path / "m.wav", talk, offset=5.0, layout="inverted")
    result = create(video, mic, tmp_path)
    assert probe(result.output_path).audio[0].channels == 2
    assert_in_sync(result, talk, limit=0.005, channel=0, channels=2)


def test_very_noisy_camera(talk, tmp_path):
    """8."""
    video = make_video(tmp_path / "v.mp4", talk, snr_db=-3)
    result = create(video, make_mic(tmp_path / "m.wav", talk, offset=5.0), tmp_path)
    assert_in_sync(result, talk)


def test_long_silence(tmp_path):
    """9."""
    quiet = synth.speech_like(180, SCENE_RATE, seed=9)
    quiet[50 * SCENE_RATE:130 * SCENE_RATE] = 0
    video = make_video(tmp_path / "v.mp4", quiet)
    result = create(video, make_mic(tmp_path / "m.wav", quiet, offset=5.0, ppm=40), tmp_path)
    assert_in_sync(result, quiet, at=(0.1, 0.8, 0.95))


def test_video_without_sound(talk, tmp_path):
    """11."""
    video = make_video(tmp_path / "v.mp4", talk[:20 * SCENE_RATE], sound=False)
    with pytest.raises(UserError, match="no sound of its own"):
        create(video, make_mic(tmp_path / "m.wav", talk), tmp_path)


def test_corrupted_files(video, talk, tmp_path):
    """12."""
    mic = make_mic(tmp_path / "m.wav", talk)
    broken = tmp_path / "broken.mp4"
    broken.write_bytes(video.read_bytes()[:20000])
    junk = tmp_path / "junk.mp3"
    junk.write_bytes(bytes(range(256)) * 50)
    empty = tmp_path / "empty.mp4"
    empty.touch()
    for v, m in ((broken, mic), (video, junk), (empty, mic), (video, tmp_path / "gone.wav")):
        with pytest.raises(UserError) as stop:
            create(v, m, tmp_path)
        assert "Traceback" not in stop.value.message and "ffmpeg" not in stop.value.message
    assert leftovers(tmp_path) == []


# ------------------------------------------------------------------ wrong choices

def test_unrelated_recording_is_refused(video, tmp_path):
    mic = make_mic(tmp_path / "m.wav", synth.speech_like(100, SCENE_RATE, seed=44))
    with pytest.raises(UserError, match="Could not reliably synchronize"):
        create(video, mic, tmp_path)
    assert not list(tmp_path.glob("*.mp4"))


def test_swapped_and_identical_files(video, talk, tmp_path):
    mic = make_mic(tmp_path / "m.wav", talk)
    with pytest.raises(UserError, match="swapped"):
        create(mic, video, tmp_path)
    with pytest.raises(UserError, match="same file"):
        create(video, video, tmp_path)


def test_paused_recording_is_refused(video, talk, tmp_path):
    cut = np.delete(talk, slice(40 * SCENE_RATE, 48 * SCENE_RATE))
    with pytest.raises(UserError, match="paused"):
        create(video, make_mic(tmp_path / "m.wav", cut, offset=9.0), tmp_path)


# ------------------------------------------------------------- pictures and timing

def test_delayed_camera_sound_track(talk, tmp_path):
    """Many phones start the sound a moment after the picture."""
    video = make_video(tmp_path / "v.mp4", talk, audio_delay=0.4)
    assert probe(str(video)).audio[0].start_time == pytest.approx(0.4, abs=0.03)
    result = create(video, make_mic(tmp_path / "m.wav", talk, offset=2.0), tmp_path)
    assert_in_sync(result, talk, limit=0.005)


def test_picture_starting_after_the_sound(talk, tmp_path):
    video = make_video(tmp_path / "v.mkv", talk, video_delay=0.6)
    assert probe(str(video)).video_start == pytest.approx(0.6 + 0.021, abs=0.03)
    result = create(video, make_mic(tmp_path / "m.wav", talk, offset=2.0), tmp_path)
    assert_in_sync(result, talk, limit=0.005, picture_starts=0.6)
    assert probe(result.output_path).video_start == pytest.approx(0.621, abs=0.03)


def test_camera_clock_not_starting_at_zero(talk, tmp_path):
    video = make_video(tmp_path / "v.mkv", talk)
    shifted = tmp_path / "shifted.mkv"
    from media_factory import run
    run("-i", video, "-c", "copy", "-output_ts_offset", "37.5", shifted)
    assert probe(str(shifted)).start_time == pytest.approx(37.5, abs=0.05)
    result = create(shifted, make_mic(tmp_path / "m.wav", talk, offset=2.0), tmp_path)
    assert_in_sync(result, talk, limit=0.005)


def test_rotation_survives(video, talk, tmp_path):
    from media_factory import run
    turned = tmp_path / "turned.mp4"
    run("-display_rotation", "90", "-i", video, "-c", "copy", turned)
    assert probe(str(turned)).video.rotation != 0
    result = create(turned, make_mic(tmp_path / "m.wav", talk), tmp_path)
    assert probe(result.output_path).video.rotation == probe(str(turned)).video.rotation


@pytest.mark.parametrize("name,video_args,audio_args", [
    ("v.mov", ("-c:v", "libx265", "-preset", "ultrafast", "-x265-params", "log-level=error"),
     ("-c:a", "aac")),
    ("v.mkv", ("-c:v", "libx264", "-preset", "veryfast", "-bf", "3"), ("-c:a", "ac3")),
    ("v.avi", ("-c:v", "mpeg4", "-q:v", "5", "-bf", "0"), ("-c:a", "mp3")),
    ("v.webm", ("-c:v", "libvpx-vp9", "-deadline", "realtime", "-cpu-used", "8"),
     ("-c:a", "libopus")),
])
def test_video_formats_are_copied(talk, tmp_path, name, video_args, audio_args):
    video = make_video(tmp_path / name, talk, video_args=video_args, audio_args=audio_args)
    result = create(video, make_mic(tmp_path / "m.wav", talk, offset=2.0), tmp_path)
    assert_in_sync(result, talk, limit=0.035)
    assert result.output_path.endswith("v_Final.mp4")
    assert probe(result.output_path).video.codec == probe(str(video)).video.codec


def test_conversion_needs_consent(talk, tmp_path):
    clip = talk[:30 * SCENE_RATE]
    video = make_video(tmp_path / "v.webm", clip, audio_args=("-c:a", "libvorbis"),
                       video_args=("-c:v", "libvpx", "-deadline", "realtime", "-b:v", "500k"))
    mic = make_mic(tmp_path / "m.wav", clip)
    with pytest.raises(UserError) as stop:
        create(video, mic, tmp_path)
    assert stop.value.remedy is Remedy.CONVERT_VIDEO
    result = create(video, mic, tmp_path, convert_video=True)
    assert probe(result.output_path).video.codec == "h264"
    assert_in_sync(result, clip, at=(0.2, 0.5, 0.8))


# -------------------------------------------------------------- files and safety

def test_names_never_overwrite(video, talk, tmp_path):
    folder = tmp_path / "मेरी क्लास & 100% (नया)"
    folder.mkdir()
    copy = folder / "Class's 11 [Dec].mp4"
    copy.write_bytes(video.read_bytes())
    mic = make_mic(folder / "mic; rec #1.wav", talk)
    before = copy.read_bytes(), mic.read_bytes()
    names = [Path(create(copy, mic, tmp_path, output_dir=None).output_path).name
             for _ in range(3)]
    assert names == ["Class's 11 [Dec]_Final.mp4", "Class's 11 [Dec]_Final_2.mp4",
                     "Class's 11 [Dec]_Final_3.mp4"]
    assert (copy.read_bytes(), mic.read_bytes()) == before


def test_suggested_name(tmp_path):
    video = tmp_path / "Class_11_December.mp4"
    assert suggest_output_path(str(video)) == str(tmp_path / "Class_11_December_Final.mp4")


@pytest.fixture
def windows_file_locking(monkeypatch):
    """Like Windows: a file cannot be deleted while a live array maps it."""
    import gc
    import weakref
    live = []                   # weak references; arrays are not hashable
    real_memmap = np.memmap

    def tracked_memmap(*args, **kwargs):
        array = real_memmap(*args, **kwargs)
        live.append(weakref.ref(array))
        return array

    def mapped(path):
        gc.collect()
        arrays = [ref() for ref in live]
        return any(a is not None and a.filename and os.path.exists(a.filename)
                   and os.path.exists(path) and os.path.samefile(str(a.filename), path)
                   for a in arrays)

    real_unlink, real_rmtree = os.unlink, class_video.shutil.rmtree

    def unlink(path, *a, **k):
        if mapped(path):
            raise PermissionError(13, "file is mapped", path)
        return real_unlink(path, *a, **k)

    def rmtree(path, ignore_errors=False, **k):
        for name in os.listdir(path) if os.path.isdir(path) else []:
            if mapped(os.path.join(path, name)):
                if ignore_errors:
                    return None
                raise PermissionError(13, "file is mapped", name)
        return real_rmtree(path, ignore_errors=ignore_errors, **k)

    monkeypatch.setattr(class_video.audio_io.np, "memmap", tracked_memmap)
    monkeypatch.setattr(class_video.os, "unlink", unlink)
    monkeypatch.setattr(class_video.shutil, "rmtree", rmtree)
    yield
    gc.collect()


@pytest.mark.parametrize("when", ["Checking", "Finding", "Enhancing", "Creating", "Verifying"])
def test_cancel_leaves_nothing_behind(video, talk, tmp_path, when, windows_file_locking):
    mic = make_mic(tmp_path / "m.wav", talk)
    maker = ClassVideoMaker(ClassVideoOptions(output_dir=str(tmp_path)))
    temp_before = set(Path(tempfile.gettempdir()).glob(class_video.TEMP_PREFIX + "*"))

    def progress(_percent, message):
        if message.startswith(when):
            threading.Thread(target=maker.cancel).start()
            time.sleep(0.05)

    started = time.time()
    with pytest.raises(ProcessingCancelled):
        maker.create(str(video), str(mic), progress)
    assert time.time() - started < 30
    assert sorted(os.listdir(tmp_path)) == ["m.wav"]
    assert set(Path(tempfile.gettempdir()).glob(class_video.TEMP_PREFIX + "*")) == temp_before


def test_failed_verification_publishes_nothing(video, talk, tmp_path, monkeypatch):
    """If the sound were ever placed wrongly, the user must not receive the file."""
    real = class_video.audio_io.timeline_filters

    def shifted(time_map, *args):
        from acoustix_tuner.sync import TimeMap
        return real(TimeMap(time_map.offset + 0.12, time_map.rate), *args)

    monkeypatch.setattr(class_video.audio_io, "timeline_filters", shifted)
    mic = make_mic(tmp_path / "m.wav", talk, offset=3.0)
    with pytest.raises(UserError, match="did not pass the final check"):
        create(video, mic, tmp_path)
    assert os.listdir(tmp_path) == ["m.wav"]


def test_camera_sound_would_fail_verification(video, talk, tmp_path, monkeypatch):
    """The camera's track must never be mistaken for the microphone."""
    real = class_video.muxer.build_command

    def wrong(video_info, audio, *args):
        audio.path, audio.input_options = video_info.path, []
        audio.stream, audio.filters = "a:0", "aresample=48000"
        return real(video_info, audio, *args)

    monkeypatch.setattr(class_video.muxer, "build_command", wrong)
    with pytest.raises(UserError, match="did not pass the final check"):
        create(video, make_mic(tmp_path / "m.wav", talk, offset=3.0), tmp_path)


def test_disk_full_is_explained(video, talk, tmp_path, monkeypatch):
    mic = make_mic(tmp_path / "m.wav", talk)
    usage = class_video.shutil.disk_usage(tmp_path)
    monkeypatch.setattr(class_video.shutil, "disk_usage", lambda _p: usage._replace(free=1000))
    with pytest.raises(UserError, match="not enough free space"):
        create(video, mic, tmp_path)


def test_missing_ffmpeg_is_explained(video, talk, tmp_path, monkeypatch):
    mic = make_mic(tmp_path / "m.wav", talk)
    tools.find_tool.cache_clear()
    monkeypatch.setattr(tools.shutil, "which", lambda _n: None)
    monkeypatch.delenv(tools.ENV_DIR, raising=False)
    try:
        with pytest.raises(UserError, match="install the program again"):
            create(video, mic, tmp_path)
    finally:
        tools.find_tool.cache_clear()


def test_progress_rises_to_100(video, talk, tmp_path):
    seen = []
    mic = make_mic(tmp_path / "m.wav", talk)
    ClassVideoMaker(ClassVideoOptions(output_dir=str(tmp_path))).create(
        str(video), str(mic), lambda p, m: seen.append((p, m)))
    percents = [p for p, _ in seen]
    assert percents == sorted(percents) and percents[-1] == 100
    stages = list(dict.fromkeys(m for _, m in seen))
    assert stages == ["Preparing your recordings...", "Checking microphone and video...",
                      "Finding matching audio...", "Synchronizing recordings...",
                      "Enhancing voice...", "Creating final video...", "Verifying output...",
                      "Your class video is ready!"]


def test_stale_leftovers_are_removed(video, talk, tmp_path):
    old, new = (tmp_path / f"{n}{class_video.PART_SUFFIX}" for n in ("old", "new"))
    old.touch(), new.touch()
    os.utime(old, (time.time() - 3 * 86400,) * 2)
    create(video, make_mic(tmp_path / "m.wav", talk), tmp_path)
    assert not old.exists() and new.exists()


# ---------------------------------------------------------------------- functions

@pytest.mark.parametrize("ppm", [1, 3, 7.7, 20, 33.3, 80, 250, 1000])
@pytest.mark.parametrize("sign", [1, -1])
@pytest.mark.parametrize("rate", [8000, 44100, 48000, 96000])
def test_speed_ratio_is_accurate_over_three_hours(ppm, sign, rate):
    wanted = 1 + sign * ppm * 1e-6
    a, b = speed_ratio(wanted, rate)
    assert a >= rate and abs(b / a - wanted) * 3 * 3600 < 0.008


def test_speed_ratio_ignores_nothing_to_correct():
    assert speed_ratio(1.0, 48000) is None


def test_channel_planning():
    x = (np.random.default_rng(0).normal(0, 3000, 8000)).astype(np.int16)
    zero = np.zeros_like(x)
    assert plan_channels(x[:, None]).channels == 1
    assert plan_channels(np.stack([x, x], 1)).channels == 1
    assert plan_channels(np.stack([zero, x], 1)).source == 1
    assert plan_channels(np.stack([x, x[::-1]], 1)).channels == 2


def test_probe_tolerates_missing_fields():
    info = parse("x", {"streams": [
        {"index": 0, "codec_type": "video", "codec_name": "mjpeg",
         "disposition": {"attached_pic": 1}},
        {"index": 1, "codec_type": "data"},
        {"index": 2, "codec_type": "audio", "codec_name": "aac", "sample_rate": "N/A"},
        {"index": 3, "codec_type": "video", "codec_name": "h264", "start_time": "N/A",
         "tags": {"DURATION-eng": "01:00:01.500000000"}},
    ], "format": {}})
    assert info.video.index == 3 and info.video.duration == 3601.5
    assert info.audio[0].index == 2 and info.audio[0].duration is None
    assert parse("x", {}).video is None


def test_describe_time():
    assert [describe_time(s) for s in (1, 45, 60, 185, 900, 3600, 5400)] == [
        "1 second", "45 seconds", "1 minute", "3 minutes 5 seconds", "15 minutes", "1 hour",
        "1 hour 30 minutes"]


# ------------------------------------------------------------------- real speech

def _has_flite():
    import subprocess
    out = subprocess.run([tools.ffmpeg(), "-hide_banner", "-filters"], capture_output=True)
    return b" flite " in out.stdout


LESSON = (
    "Good morning everyone. Today we will continue with chapter seven, on the water cycle. "
    "Water from rivers, lakes and the sea is warmed by the sun and rises into the air as "
    "vapour. High in the sky it cools and forms clouds. When the drops become heavy they fall "
    "back as rain, hail or snow. Please write this down in your notebooks. "
    "Now, can anybody tell me where the rain water goes after it falls? Yes, some of it soaks "
    "into the ground, and some of it flows back into the rivers. "
    "Plants also play a part. Their roots take up water, and their leaves give it back to the "
    "air. We call this transpiration. On a hot afternoon a single large tree can give away "
    "hundreds of litres. Look at the diagram on page ninety two. The arrows show the path of "
    "the water. Follow them with your finger, starting from the ocean on the left. "
    "For homework, please answer questions one to five at the end of the chapter, and draw "
    "the diagram neatly in your own words. We will check it together on Monday. "
    "Before we finish, does anybody have a question? No? Very good. See you tomorrow. "
)


@pytest.mark.skipif(not tools.find_tool("ffmpeg") or not _has_flite(),
                    reason="needs FFmpeg built with the flite speech synthesizer")
def test_real_speech_through_phone_codecs(tmp_path):
    """Synthesized human speech, a reverberant noisy camera, AAC on both sides, drift."""
    from media_factory import run
    import soundfile as sf
    text = tmp_path / "lesson.txt"
    text.write_text(LESSON)
    voice = tmp_path / "voice.wav"
    run("-f", "lavfi", "-i", f"flite=textfile='{text.as_posix()}':voice=slt", "-ar", SCENE_RATE,
        voice)
    speech, _ = sf.read(voice, dtype="float32")
    assert speech.size / SCENE_RATE > 50
    video = make_video(tmp_path / "phone.mp4", speech, snr_db=6)
    mic = make_mic(tmp_path / "VELOMAX.m4a", speech, offset=7.25, ppm=-85,
                   codec_args=("-c:a", "aac", "-b:a", "128k"))
    result = create(video, mic, tmp_path)
    assert result.sync.drift_detected
    assert result.sync.drift_ppm == pytest.approx(-85, abs=5)
    assert_in_sync(result, speech, limit=0.025)


def test_window_does_not_shadow_tk_internals():
    """An attribute named like a Tk method once broke the window on start-up."""
    import re
    import customtkinter as ctk
    source = (Path(class_video.__file__).parent / "class_video_gui.py").read_text(encoding="utf-8")
    ours = set(re.findall(r"self\.(_\w+)\s*=", source)) | set(re.findall(r"def (_\w+)", source))
    assert ours & set(dir(ctk.CTk)) - {"__init__"} == set()
    assert ours & set(dir(ctk.CTkToplevel)) - {"__init__"} == set()


def test_file_too_large_is_explained(video, talk, tmp_path, monkeypatch):
    """A FAT32 USB stick cannot hold a video over 4 GB."""
    from acoustix_tuner.media.runner import FFmpegError

    def too_large(*_args, **_kwargs):
        raise FFmpegError("ffmpeg exited with code 1: Error writing trailer: File too large")

    monkeypatch.setattr(class_video.muxer, "mux", too_large)
    with pytest.raises(UserError, match="too big for this drive"):
        create(video, make_mic(tmp_path / "m.wav", talk), tmp_path)
    assert leftovers(tmp_path) == []
