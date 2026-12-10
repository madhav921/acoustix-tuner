"""Shared fixtures."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent))

import synth  # noqa: E402

SR = 8000


@pytest.fixture(scope="session")
def scene():
    """Ten minutes of speech-like sound."""
    return synth.speech_like(600, SR)


@pytest.fixture(scope="session")
def camera(scene):
    return synth.render_camera(scene, SR)
