"""Drives the real Class Video Maker window: choose files, click, wait, check."""

import os
import time

import pytest

import synth
from acoustix_tuner.media import tools
from media_factory import SCENE_RATE, make_mic, make_video


def _display_available() -> bool:
    try:
        import tkinter
        root = tkinter.Tk()
        root.destroy()
        return True
    except Exception:       # no tkinter, or no screen
        return False


pytestmark = pytest.mark.skipif(not (_display_available() and tools.find_tool("ffmpeg")),
                                reason="needs a display and FFmpeg")


@pytest.fixture
def app(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "state"))
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "state"))
    from acoustix_tuner import class_video_gui as gui
    opened = []
    monkeypatch.setattr(gui, "open_path", lambda path, reveal=False: opened.append((path, reveal)))
    window = gui.ClassVideoApp(gui.Settings())
    window.opened = opened
    yield window
    window.destroy()


def wait_for(app, condition, seconds=120):
    end = time.time() + seconds
    while time.time() < end:
        app.update()
        if condition():
            return True
        time.sleep(0.05)
    return False


def visible_text(widget):
    texts = []
    for child in widget.winfo_children():
        try:
            texts.append(str(child.cget("text")))
        except Exception:
            pass
        texts.extend(visible_text(child))
    return texts


def test_three_clicks_make_a_video(app, tmp_path):
    talk = synth.speech_like(40, SCENE_RATE, seed=12)
    video = make_video(tmp_path / "Class 9.mp4", talk)
    mic = make_mic(tmp_path / "mic.wav", talk, offset=4.0)

    assert str(app.create_button.cget("state")) == "disabled"
    app.video, app.audio = str(video), str(mic)
    app._refresh_choices()
    assert "✓  Class 9.mp4" in visible_text(app.card)
    assert str(app.create_button.cget("state")) == "normal"

    app.create_button.invoke()
    seen = set()
    assert wait_for(app, lambda: seen.add(app.stage_label.cget("text"))
                    if app.stage_label.winfo_exists() else "Your class video is ready!"
                    in visible_text(app.card))
    assert (tmp_path / "Class 9_Final.mp4").exists()
    assert app.opened == [(str(tmp_path / "Class 9_Final.mp4"), True)]   # folder opened
    assert {"Creating final video...", "Verifying output..."} <= seen


def test_problem_is_shown_in_plain_words(app, tmp_path):
    talk = synth.speech_like(30, SCENE_RATE, seed=13)
    app.video = str(make_video(tmp_path / "v.mp4", talk))
    app.audio = str(make_mic(tmp_path / "m.wav", talk, offset=-8.0))
    app._refresh_choices()
    app.create_button.invoke()
    assert wait_for(app, lambda: "Use the camera's sound there" in visible_text(app.card))
    assert any("first 8 seconds" in t for t in visible_text(app.card))
    assert not any("Traceback" in t for t in visible_text(app.card))

    button = next(c for c in app.card.winfo_children()[1].winfo_children()
                  if c.cget("text") == "Use the camera's sound there")
    button.invoke()
    assert wait_for(app, lambda: "Your class video is ready!" in visible_text(app.card))
    assert any("camera's own sound" in t for t in visible_text(app.card))


def test_cancel_returns_to_the_start(app, tmp_path):
    talk = synth.speech_like(60, SCENE_RATE, seed=14)
    app.video = str(make_video(tmp_path / "v.mp4", talk))
    app.audio = str(make_mic(tmp_path / "m.wav", talk))
    app._refresh_choices()
    app.create_button.invoke()
    assert wait_for(app, lambda: app._percent > 1)
    app.cancel_button.invoke()
    assert wait_for(app, lambda: "1.  SELECT CLASS VIDEO" in " ".join(visible_text(app.card)), 30)
    assert sorted(set(os.listdir(tmp_path)) - {"state"}) == ["m.wav", "v.mp4"]


def test_settings_are_remembered(app):
    from acoustix_tuner import class_video_gui as gui
    window = gui.SettingsWindow(app)
    window.enhance.set(False)
    window._save()
    window.destroy()
    assert gui.Settings.load().enhance_voice is False


def test_time_left_is_only_shown_when_known():
    from acoustix_tuner.class_video_gui import time_left
    assert time_left(5, 50) is None and time_left(100, 2) is None
    assert time_left(60, 50) == "About 1 minute left"
    assert time_left(300, 25) == "About 15 minutes left"
    assert time_left(100, 90) == "Less than a minute left"
