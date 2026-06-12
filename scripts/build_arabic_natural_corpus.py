from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

from datasets import Dataset
from transformers import AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent))

from arabic_token_distillation_smoke import default_model_path, normalize_text  # noqa: E402


ARABIC_RE = re.compile(r"[\u0600-\u06ff]+")


def arabic_chars(text: str) -> int:
    return sum(len(match.group(0)) for match in ARABIC_RE.finditer(text))


def default_arrow_path() -> Path:
    return (
        Path.home()
        / ".cache/huggingface/datasets/generator/default-b4b5b59f0e5575aa/0.0.0/generator-train.arrow"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Decode a cached token-id corpus into Arabic JSONL text.")
    parser.add_argument("--arrow-path", type=Path, default=default_arrow_path())
    parser.add_argument("--out-jsonl", type=Path, default=Path("outputs/corpora/arabic-natural-qwen-generator.jsonl"))
    parser.add_argument("--model-path", default=default_model_path())
    parser.add_argument("--max-docs", type=int, default=2500)
    parser.add_argument("--max-source-tokens", type=int, default=900)
    parser.add_argument("--min-arabic-chars", type=int, default=160)
    args = parser.parse_args()

    dataset = Dataset.from_file(str(args.arrow_path))
    tokenizer = AutoTokenizer.from_pretrained(args.model_path, legacy=False, add_prefix_space=False)
    args.out_jsonl.parent.mkdir(parents=True, exist_ok=True)

    written = 0
    seen: set[str] = set()
    with args.out_jsonl.open("w", encoding="utf-8") as handle:
        for row_idx, row in enumerate(dataset):
            token_ids = row.get("tokens")
            if not token_ids:
                continue
            text = tokenizer.decode(token_ids[: args.max_source_tokens], skip_special_tokens=True)
            text = normalize_text(text)
            if arabic_chars(text) < args.min_arabic_chars:
                continue
            dedupe_key = text[:500]
            if dedupe_key in seen:
                continue
            seen.add(dedupe_key)
            handle.write(json.dumps({"id": row_idx, "text": text}, ensure_ascii=False) + "\n")
            written += 1
            if written >= args.max_docs:
                break

    print(
        json.dumps(
            {
                "arrow_path": str(args.arrow_path),
                "out_jsonl": str(args.out_jsonl),
                "written_docs": written,
                "max_source_tokens": args.max_source_tokens,
                "min_arabic_chars": args.min_arabic_chars,
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
