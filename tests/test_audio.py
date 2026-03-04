import numpy as np
import torch

from prosodia.audio.io import load_wav, save_wav
from prosodia.audio.mel import MelSpectrogram, mel_filterbank
from prosodia.audio.stft import istft, stft


def test_mel_filterbank_shape_nonnegative():
    fb = mel_filterbank(8000, 256, 20, 0.0, 4000.0)
    assert fb.shape == (20, 129)
    assert torch.all(fb >= 0)


def test_mel_spectrogram_shape():
    mel = MelSpectrogram(8000, 256, 64, 256, 20, 0.0, 4000.0)
    out = mel(torch.randn(1, 8000))
    assert out.shape[0] == 1
    assert out.shape[1] == 20
    assert torch.isfinite(out).all()


def test_wav_roundtrip(tmp_path):
    wav = (np.sin(np.linspace(0, 50, 4000)) * 0.5).astype(np.float32)
    path = tmp_path / "a.wav"
    save_wav(path, wav, 8000)
    back, sr = load_wav(path)
    assert sr == 8000
    assert back.shape[0] == 4000
    assert np.max(np.abs(back - wav)) < 1e-2


def test_stft_istft_roundtrip():
    wav = torch.randn(1, 2048)
    spec = stft(wav, 256, 64, 256)
    rec = istft(spec, 256, 64, 256, length=2048)
    assert rec.shape[-1] == 2048
