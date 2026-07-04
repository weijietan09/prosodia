import numpy as np

from prosodia.stream.chunker import ChunkScheduler
from prosodia.stream.overlap import OverlapAdder, hann_fades


def test_hann_fades_sum_to_one():
    fade_in, fade_out = hann_fades(8)
    assert np.allclose(fade_in + fade_out, 1.0)


def test_overlap_adder_reconstruction_length():
    adder = OverlapAdder(overlap=4)
    emitted = [adder.process(np.full(20, float(i), dtype=np.float32)) for i in (1, 2, 3)]
    emitted.append(adder.flush())
    total = np.concatenate(emitted)
    # 3 段各 20，2 个边界各消耗 4 帧重叠 -> 60 - 2*4 = 52
    assert total.size == 52
    assert np.isfinite(total).all()


def test_overlap_zero_is_passthrough():
    adder = OverlapAdder(overlap=0)
    out = adder.process(np.ones(10, dtype=np.float32))
    assert out.size == 10


def test_scheduler_covers_all_frames_contiguously():
    scheduler = ChunkScheduler(chunk_frames=8, lookahead_frames=2)
    spans = scheduler.schedule(20)
    assert spans[0].start == 0
    assert spans[-1].end == 20
    for a, b in zip(spans, spans[1:]):
        assert b.start == a.end
    assert spans[0].context_end == 10  # 含 2 帧前瞻
