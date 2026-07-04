from prosodia.prompt.parser import PromptParser, parse_prompt
from prosodia.prompt.tokenizer import tokenize


def test_parse_emotion_and_speed_chinese():
    c = parse_prompt("用非常开心而快速的语气说")
    assert c.emotion == "happy"
    assert c.speed > 1.0
    assert c.intensity > 1.0  # “非常” 放大强度


def test_parse_slow_and_gentle():
    c = parse_prompt("温柔缓慢地讲述")
    assert c.emotion == "gentle"
    assert c.speed < 1.0


def test_parse_english_prompt():
    c = parse_prompt("speak slow with a sad tone")
    assert c.emotion == "sad"
    assert c.speed < 1.0


def test_tokenizer_word_vs_substring():
    tp = tokenize("slowly gentle")
    # 英文按整词匹配：low 不应命中 slowly
    assert not tp.contains("low")
    assert tp.contains("gentle")


def test_neutral_prompt_defaults():
    c = PromptParser().parse("请说一句话")
    assert c.emotion is None
    assert c.speed == 1.0 and c.pitch == 1.0 and c.energy == 1.0
