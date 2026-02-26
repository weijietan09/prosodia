import math

from prosodia.control.controls import SynthesisControls
from prosodia.control.emotion import anchor, emotion_index, emotion_names, nearest_emotion, vad_for
from prosodia.control.vad import VADPoint


def test_controls_clamp_and_duration():
    c = SynthesisControls(speed=100.0, pitch=0.0)
    assert c.speed <= 4.0
    assert c.pitch >= 0.1
    assert math.isclose(c.duration_control, 1.0 / c.speed)


def test_controls_merged_is_immutable():
    c = SynthesisControls(emotion="happy")
    c2 = c.merged(speed=1.5)
    assert c.speed == 1.0 and c2.speed == 1.5
    assert c2.emotion == "happy"


def test_vad_clip_and_spherical_roundtrip():
    p = VADPoint(0.8, 0.6, 0.4)
    sph = p.to_spherical()
    back = VADPoint.from_spherical(sph)
    assert math.isclose(back.valence, p.valence, abs_tol=1e-5)
    assert math.isclose(back.arousal, p.arousal, abs_tol=1e-5)
    assert math.isclose(back.dominance, p.dominance, abs_tol=1e-5)


def test_vad_scaled_reduces_radius():
    strong = anchor("happy")
    weak = strong.scaled(0.25)
    assert weak.to_spherical().radius < strong.to_spherical().radius


def test_emotion_catalog_indices_unique_and_stable():
    names = emotion_names()
    assert names[0] == "neutral"
    idx = [emotion_index(n) for n in names]
    assert idx == list(range(len(names)))


def test_nearest_emotion_recovers_anchor():
    for name in emotion_names():
        assert nearest_emotion(anchor(name)) == name


def test_vad_for_none_is_neutral():
    assert vad_for(None).as_tuple() == (0.0, 0.0, 0.0)
