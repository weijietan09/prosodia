import numpy as np

from prosodia.stream import StreamingSynthesizer


def test_stream_yields_finite_chunks(tiny_synth):
    streamer = StreamingSynthesizer(synthesizer=tiny_synth)
    chunks = list(streamer.stream("你好，世界。今天天气很好。", prompt="开心"))
    assert len(chunks) >= 1
    assert all(np.isfinite(c).all() for c in chunks)
    assert sum(c.size for c in chunks) > 0


def test_stream_texts_from_iterator(tiny_synth):
    streamer = StreamingSynthesizer(synthesizer=tiny_synth)
    chunks = list(streamer.stream_texts(iter(["你好，", "世界。", "再见。"])))
    assert len(chunks) >= 1
    assert all(np.isfinite(c).all() for c in chunks)


def test_stream_matches_config_hop(tiny_synth):
    streamer = StreamingSynthesizer(synthesizer=tiny_synth)
    assert streamer.hop_length == tiny_synth.config.audio.hop_length
    assert streamer.overlap_samples == (
        tiny_synth.config.streaming.overlap_frames * streamer.hop_length
    )
