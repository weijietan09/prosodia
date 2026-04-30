import wave

from prosodia.cli import main


def test_prompt_command_reports_controls(capsys):
    rc = main(["prompt", "非常开心而快速地说"])
    out = capsys.readouterr().out
    assert rc == 0
    assert "happy" in out
    assert "VAD" in out


def test_emotions_command_lists_catalog(capsys):
    rc = main(["emotions"])
    out = capsys.readouterr().out
    assert rc == 0
    assert "neutral" in out
    assert "happy" in out


def test_no_subcommand_returns_2():
    assert main([]) == 2


def test_synth_writes_playable_wav(tmp_path):
    out = tmp_path / "o.wav"
    rc = main(["synth", "你好世界", "-o", str(out), "--seed", "0", "--no-cfg"])
    assert rc == 0
    assert out.exists()
    with wave.open(str(out)) as w:
        assert w.getframerate() > 0
        assert w.getnframes() > 0
