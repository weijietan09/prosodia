import torch

from prosodia.models.vocoder import VOCODERS, GriffinLimVocoder, Vocoder


def test_griffinlim_output_shape_and_finite():
    voc = GriffinLimVocoder(8000, 256, 64, 256, 20, 0.0, 4000.0, n_iters=4)
    mel = torch.randn(1, 20, 10) * 0.1
    wav = voc(mel)
    assert wav.dim() == 2
    assert wav.shape[0] == 1
    assert torch.isfinite(wav).all()


def test_griffinlim_handles_single_frame():
    voc = GriffinLimVocoder(8000, 256, 64, 256, 20, 0.0, 4000.0, n_iters=2)
    wav = voc(torch.randn(1, 20, 1) * 0.1)
    assert wav.shape[-1] >= 256


def test_registry_contains_griffinlim():
    assert "griffinlim" in VOCODERS
    assert VOCODERS.get("griffinlim") is GriffinLimVocoder


def test_griffinlim_satisfies_protocol():
    voc = GriffinLimVocoder(8000, 256, 64, 256, 20, 0.0, 4000.0, n_iters=2)
    assert isinstance(voc, Vocoder)
