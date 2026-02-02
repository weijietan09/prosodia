"""示例 01：把风格 / 情感提示解析成可控量。

这一步不依赖 torch，纯规则解析，适合快速理解提示系统如何工作。
"""

from prosodia import parse_prompt

PROMPTS = [
    "用非常开心而快速的语气说",
    "温柔缓慢地讲述一个故事",
    "生气地、大声地质问",
    "speak slowly in a gentle, soft voice",
    "有点难过，声音低沉",
]


def main() -> None:
    for prompt in PROMPTS:
        controls = parse_prompt(prompt)
        print(f"提示：{prompt}")
        print(f"  -> {controls.describe()}")
        print(f"  -> 时长控制 d_control={controls.duration_control:.2f}")
        print()


if __name__ == "__main__":
    main()
