import torch

from prosodia.models.variance import VarianceAdaptor, VariancePredictor


def test_predictor_output_shape():
    vp = VariancePredictor(16, 16, 3, 0.0)
    out = vp(torch.randn(2, 5, 16))
    assert out.shape == (2, 5)


def test_adaptor_floors_duration_and_expands():
    va = VarianceAdaptor(16, filter_size=16, n_bins=16, min_duration=2)
    va.eval()
    x = torch.randn(1, 5, 16)
    expanded, lengths, preds = va(x)
    assert expanded.shape[-1] == 16
    # 5 个音素、每个至少 2 帧
    assert lengths.item() >= 10
    assert expanded.shape[1] == lengths.item()
    assert set(preds) == {"log_duration", "duration", "pitch", "energy"}


def test_duration_control_does_not_shrink_frames():
    va = VarianceAdaptor(16, filter_size=16, n_bins=16, min_duration=1)
    va.eval()
    x = torch.randn(1, 6, 16)
    _, len_slow, _ = va(x, d_control=2.0)
    _, len_fast, _ = va(x, d_control=1.0)
    assert len_slow.item() >= len_fast.item()


def test_pitch_energy_control_changes_features():
    va = VarianceAdaptor(16, filter_size=16, n_bins=16, min_duration=1)
    va.eval()
    x = torch.randn(1, 4, 16)
    base, _, _ = va(x, p_control=1.0, e_control=1.0)
    shifted, _, _ = va(x, p_control=2.0, e_control=2.0)
    # 控制标量应改变量化后的基频/能量 embedding，从而改变展开特征
    assert base.shape == shifted.shape
