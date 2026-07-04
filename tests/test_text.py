from prosodia.text.frontend import TextFrontend
from prosodia.text.normalize import normalize_text, split_scripts
from prosodia.text.symbols import BOS, EOS, default_symbols


def test_normalize_collapses_whitespace_and_fullwidth():
    assert normalize_text("  你好   world  ") == "你好 world"
    # 全角字符经 NFKC 归一为半角
    assert normalize_text("ＡＢＣ") == "ABC"


def test_split_scripts_segments_mixed_text():
    segs = split_scripts("你好abc，123")
    scripts = [s for s, _ in segs]
    assert "zh" in scripts and "en" in scripts and "other" in scripts


def test_symbols_roundtrip():
    sym = default_symbols()
    ids = sym.encode(["b", "a", "tone1", EOS])
    assert sym.decode(ids) == ["b", "a", "tone1", EOS]
    # 未登录符号回退到 <unk>
    assert sym.index("no_such_symbol") == sym.unk_id


def test_frontend_wraps_with_bos_eos():
    fe = TextFrontend()
    tokens = fe.g2p("你好")
    assert tokens[0] == BOS and tokens[-1] == EOS
    assert len(tokens) > 2


def test_frontend_encode_returns_ids():
    fe = TextFrontend()
    ids = fe.encode("你好，world")
    assert isinstance(ids, list)
    assert all(isinstance(i, int) for i in ids)
    assert len(ids) >= 3
