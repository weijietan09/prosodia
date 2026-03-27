import torch

from prosodia.models.acoustic import AcousticModel


def _build() -> AcousticModel:
    return AcousticModel(
        n_symbols=40,
        n_mels=20,
        hidden_dim=16,
        n_heads=2,
        n_enc_layers=2,
        n_dec_layers=2,
        ffn_dim=32,
        conv_kernel=3,
        dropout=0.0,
        n_emotions=8,
        style_dim=16,
        var_filter_size=16,
        n_bins=16,
    )


def _conditions(batch: int = 1):
    emotion = torch.zeros(batch, dtype=torch.long)
    intensity = torch.ones(batch)
    vad = torch.zeros(batch, 3)
    style = torch.randn(batch, 16)
    return emotion, intensity, vad, style


def test_infer_produces_mel():
    model = _build()
    ids = torch.randint(1, 40, (1, 6))
    emo, inten, vad, style = _conditions()
    mel, lengths, _ = model.infer(ids, emo, inten, vad, style_embed=style)
    assert mel.shape[0] == 1
    assert mel.shape[2] == 20
    assert mel.shape[1] == lengths.item()
    assert torch.isfinite(mel).all()


def test_cfg_path_runs_and_is_finite():
    model = _build()
    ids = torch.randint(1, 40, (1, 6))
    emo, inten, vad, style = _conditions()
    mel, _, _ = model.infer(ids, emo, inten, vad, style_embed=style, cfg_scale=2.0)
    assert torch.isfinite(mel).all()


def test_prosody_controls_change_length():
    model = _build()
    ids = torch.randint(1, 40, (1, 8))
    emo, inten, vad, style = _conditions()
    mel_slow, _, _ = model.infer(ids, emo, inten, vad, style_embed=style, d_control=2.0)
    mel_fast, _, _ = model.infer(ids, emo, inten, vad, style_embed=style, d_control=1.0)
    assert mel_slow.shape[1] >= mel_fast.shape[1]
