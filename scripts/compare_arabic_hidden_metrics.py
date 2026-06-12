from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "token_distillation"))

from arabic_token_distillation_smoke import (  # noqa: E402
    EVAL_TEXTS,
    build_text_snippets,
    corpus_texts_for_mode,
    evaluate_hidden_mse,
    load_corpus_file,
    load_extended_model,
    select_torch_device,
    split_external_corpus,
)


EVAL_SPECS = {
    "last_layer": {"hidden_layers": "target", "hidden_aggregation": "mean_state"},
    "all_mean_state": {"hidden_layers": "all", "hidden_aggregation": "mean_state"},
    "all_mean_loss": {"hidden_layers": "all", "hidden_aggregation": "mean_loss"},
}


def read_metrics(checkpoint: Path) -> dict:
    metrics_path = checkpoint / "metrics.json"
    if not metrics_path.exists():
        raise FileNotFoundError(f"Missing metrics.json at {metrics_path}")
    return json.loads(metrics_path.read_text(encoding="utf-8"))


def build_eval_payload(
    metrics: dict,
    retrieval_mode: str,
    eval_snippet_len: int,
    eval_snippets_per_token: int,
    eval_seed: int,
    semantic_candidates: int,
    semantic_alpha: float,
    semantic_min_tokens: int,
    mixed_exact_ratio: float,
    mixed_exact_snippet_len: int | None,
    mixed_duplicate_strategy: str,
    corpus_file: str | None,
    corpus_text_field: str,
    corpus_file_max_docs: int | None,
    corpus_file_eval_ratio: float,
    corpus_file_min_arabic_chars: int,
):
    model_path = metrics["model_path"]
    source_tokenizer = AutoTokenizer.from_pretrained(model_path, legacy=False, add_prefix_space=False)
    resolved_corpus_file = corpus_file or metrics.get("corpus_file")
    if resolved_corpus_file:
        texts = load_corpus_file(
            Path(resolved_corpus_file),
            text_field=corpus_text_field,
            max_docs=corpus_file_max_docs,
            min_arabic_chars=corpus_file_min_arabic_chars,
        )
        _, eval_texts = split_external_corpus(
            texts,
            eval_ratio=corpus_file_eval_ratio,
            seed=eval_seed,
            max_train_docs=None,
            max_eval_docs=None,
        )
    else:
        corpus_mode = metrics.get("corpus_mode", "expanded")
        if corpus_mode == "base":
            eval_texts = list(EVAL_TEXTS)
        else:
            _, eval_texts = corpus_texts_for_mode(corpus_mode)

    tokens = metrics["tokens"]
    todo_tokens = [(token, index) for index, token in enumerate(tokens)]
    random.seed(eval_seed)
    embedding_weight = None
    if retrieval_mode in {"semantic_mmr", "mixed"}:
        source_model = AutoModelForCausalLM.from_pretrained(model_path, device_map="cpu", dtype=torch.float32)
        embedding_weight = source_model.get_input_embeddings().weight.detach()
    eval_phrase_ids, eval_snippets, skipped = build_text_snippets(
        retrieval_mode,
        model_path,
        source_tokenizer,
        todo_tokens,
        snippet_len=eval_snippet_len,
        snippets_per_token=eval_snippets_per_token,
        texts=eval_texts,
        embedding_weight=embedding_weight,
        semantic_candidates=semantic_candidates,
        semantic_alpha=semantic_alpha,
        semantic_min_tokens=semantic_min_tokens,
        mixed_exact_ratio=mixed_exact_ratio,
        mixed_exact_snippet_len=mixed_exact_snippet_len,
        mixed_duplicate_strategy=mixed_duplicate_strategy,
    )
    if skipped:
        raise RuntimeError(f"Could not rebuild eval snippets for all tokens: {skipped}")

    assigned_eval = [tuple(ids.tolist()) for ids in eval_phrase_ids]
    return eval_snippets, assigned_eval


def eval_payload_cache_key(
    metrics: dict,
    retrieval_mode: str,
    eval_snippet_len: int,
    eval_snippets_per_token: int,
    eval_seed: int,
    semantic_candidates: int,
    semantic_alpha: float,
    semantic_min_tokens: int,
    mixed_exact_ratio: float,
    mixed_exact_snippet_len: int | None,
    mixed_duplicate_strategy: str,
    corpus_file: str | None,
    corpus_text_field: str,
    corpus_file_max_docs: int | None,
    corpus_file_eval_ratio: float,
    corpus_file_min_arabic_chars: int,
) -> str:
    return json.dumps(
        {
            "model_path": metrics["model_path"],
            "corpus_mode": metrics.get("corpus_mode", "expanded"),
            "corpus_file": corpus_file or metrics.get("corpus_file"),
            "corpus_text_field": corpus_text_field,
            "corpus_file_max_docs": corpus_file_max_docs,
            "corpus_file_eval_ratio": corpus_file_eval_ratio,
            "corpus_file_min_arabic_chars": corpus_file_min_arabic_chars,
            "tokens": metrics["tokens"],
            "retrieval_mode": retrieval_mode,
            "snippet_len": eval_snippet_len,
            "eval_snippets_per_token": eval_snippets_per_token,
            "seed": eval_seed,
            "semantic_candidates": semantic_candidates,
            "semantic_alpha": semantic_alpha,
            "semantic_min_tokens": semantic_min_tokens,
            "mixed_exact_ratio": mixed_exact_ratio,
            "mixed_exact_snippet_len": mixed_exact_snippet_len,
            "mixed_duplicate_strategy": mixed_duplicate_strategy,
        },
        ensure_ascii=False,
        sort_keys=True,
    )


def evaluate_checkpoint(
    checkpoint: Path,
    metrics: dict,
    eval_payload,
    device: str,
    attn_impl: str | None,
    batch_size: int | None,
) -> dict:
    eval_snippets, assigned_eval = eval_payload
    model, tokenizer = load_extended_model(checkpoint, device, attn_impl)
    phrase_to_new_id = {
        phrase: tokenizer.convert_tokens_to_ids(token)
        for phrase, token in zip(assigned_eval, metrics["tokens"])
    }
    effective_batch_size = batch_size or metrics.get("batch_size", 1)

    hidden_mse = {}
    for name, spec in EVAL_SPECS.items():
        value, layer_indices = evaluate_hidden_mse(
            model,
            tokenizer,
            eval_snippets,
            phrase_to_new_id,
            assigned_eval,
            target_layer=metrics.get("target_layer", -1),
            hidden_layers=spec["hidden_layers"],
            hidden_aggregation=spec["hidden_aggregation"],
            batch_size=effective_batch_size,
        )
        hidden_mse[name] = {
            "value": value,
            "hidden_layers": spec["hidden_layers"],
            "hidden_aggregation": spec["hidden_aggregation"],
            "resolved_hidden_layer_indices": layer_indices,
            "num_hidden_layers_used": len(layer_indices),
        }

    return {
        "path": str(checkpoint),
        "training_hidden_layers": metrics.get("hidden_layers", "target"),
        "training_hidden_aggregation": metrics.get("hidden_aggregation", "mean_state"),
        "num_new_tokens": metrics["num_new_tokens"],
        "tokens": metrics["tokens"],
        "elapsed_seconds": metrics.get("elapsed_seconds"),
        "token_reduction_pct": metrics.get("token_reduction_pct"),
        "hidden_mse": hidden_mse,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare Arabic hidden-state metrics for trained checkpoints.")
    parser.add_argument("checkpoints", nargs="+", type=Path)
    parser.add_argument("--labels", default=None, help="Comma-separated labels aligned with checkpoints.")
    parser.add_argument("--out-path", default=None)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--attn-impl", default="sdpa")
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--eval-retrieval-mode", choices=["exact", "semantic_mmr", "mixed"], default="exact")
    parser.add_argument("--eval-snippet-len", type=int, default=10)
    parser.add_argument("--eval-snippets-per-token", type=int, default=2)
    parser.add_argument("--eval-seed", type=int, default=42)
    parser.add_argument("--semantic-candidates", type=int, default=24)
    parser.add_argument("--semantic-alpha", type=float, default=0.65)
    parser.add_argument("--semantic-min-tokens", type=int, default=4)
    parser.add_argument("--mixed-exact-ratio", type=float, default=0.5)
    parser.add_argument("--mixed-exact-snippet-len", type=int, default=None)
    parser.add_argument("--mixed-duplicate-strategy", choices=["keep", "drop", "semantic_topup"], default="keep")
    parser.add_argument("--eval-corpus-file", default=None, help="Optional TXT/JSONL corpus for shared eval.")
    parser.add_argument("--eval-corpus-text-field", default="text")
    parser.add_argument("--eval-corpus-file-max-docs", type=int, default=None)
    parser.add_argument("--eval-corpus-file-ratio", type=float, default=0.2)
    parser.add_argument("--eval-corpus-file-min-arabic-chars", type=int, default=80)
    args = parser.parse_args()

    labels = [path.name for path in args.checkpoints]
    if args.labels:
        labels = [label.strip() for label in args.labels.split(",") if label.strip()]
        if len(labels) != len(args.checkpoints):
            raise ValueError("--labels must contain the same number of entries as checkpoints")

    device = select_torch_device(args.device)
    attn_impl = args.attn_impl if args.attn_impl and args.attn_impl != "none" else None
    metrics_by_label = {label: read_metrics(checkpoint) for label, checkpoint in zip(labels, args.checkpoints)}
    payload_cache = {}
    for metrics in metrics_by_label.values():
        key = eval_payload_cache_key(
            metrics,
            args.eval_retrieval_mode,
            args.eval_snippet_len,
            args.eval_snippets_per_token,
            args.eval_seed,
            args.semantic_candidates,
            args.semantic_alpha,
            args.semantic_min_tokens,
            args.mixed_exact_ratio,
            args.mixed_exact_snippet_len,
            args.mixed_duplicate_strategy,
            args.eval_corpus_file,
            args.eval_corpus_text_field,
            args.eval_corpus_file_max_docs,
            args.eval_corpus_file_ratio,
            args.eval_corpus_file_min_arabic_chars,
        )
        if key not in payload_cache:
            payload_cache[key] = build_eval_payload(
                metrics,
                args.eval_retrieval_mode,
                args.eval_snippet_len,
                args.eval_snippets_per_token,
                args.eval_seed,
                args.semantic_candidates,
                args.semantic_alpha,
                args.semantic_min_tokens,
                args.mixed_exact_ratio,
                args.mixed_exact_snippet_len,
                args.mixed_duplicate_strategy,
                args.eval_corpus_file,
                args.eval_corpus_text_field,
                args.eval_corpus_file_max_docs,
                args.eval_corpus_file_ratio,
                args.eval_corpus_file_min_arabic_chars,
            )

    results = {
        "device": device,
        "eval_specs": EVAL_SPECS,
        "eval_payload": {
            "retrieval_mode": args.eval_retrieval_mode,
            "snippet_len": args.eval_snippet_len,
            "snippets_per_token": args.eval_snippets_per_token,
            "seed": args.eval_seed,
            "semantic_candidates": args.semantic_candidates,
            "semantic_alpha": args.semantic_alpha,
            "semantic_min_tokens": args.semantic_min_tokens,
            "mixed_exact_ratio": args.mixed_exact_ratio,
            "mixed_exact_snippet_len": args.mixed_exact_snippet_len,
            "mixed_duplicate_strategy": args.mixed_duplicate_strategy,
            "corpus_file": args.eval_corpus_file,
            "corpus_text_field": args.eval_corpus_text_field,
            "corpus_file_max_docs": args.eval_corpus_file_max_docs,
            "corpus_file_eval_ratio": args.eval_corpus_file_ratio,
            "corpus_file_min_arabic_chars": args.eval_corpus_file_min_arabic_chars,
        },
        "checkpoints": {
            label: evaluate_checkpoint(
                checkpoint,
                metrics_by_label[label],
                payload_cache[
                    eval_payload_cache_key(
                        metrics_by_label[label],
                        args.eval_retrieval_mode,
                        args.eval_snippet_len,
                        args.eval_snippets_per_token,
                        args.eval_seed,
                        args.semantic_candidates,
                        args.semantic_alpha,
                        args.semantic_min_tokens,
                        args.mixed_exact_ratio,
                        args.mixed_exact_snippet_len,
                        args.mixed_duplicate_strategy,
                        args.eval_corpus_file,
                        args.eval_corpus_text_field,
                        args.eval_corpus_file_max_docs,
                        args.eval_corpus_file_ratio,
                        args.eval_corpus_file_min_arabic_chars,
                    )
                ],
                device,
                attn_impl,
                args.batch_size,
            )
            for label, checkpoint in zip(labels, args.checkpoints)
        },
    }

    text = json.dumps(results, ensure_ascii=False, indent=2) + "\n"
    print(text)
    if args.out_path:
        out_path = Path(args.out_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(text, encoding="utf-8")
        print(f"[arabic-compare] metrics saved to {out_path}")


if __name__ == "__main__":
    main()
