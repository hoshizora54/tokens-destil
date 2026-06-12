from __future__ import annotations

import argparse
import gc
import json
import math
import sys
from pathlib import Path
from typing import Any

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "token_distillation"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from arabic_token_distillation_smoke import (  # noqa: E402
    EVAL_TEXTS,
    corpus_texts_for_mode,
    default_model_path,
    load_corpus_file,
    select_torch_device,
    split_external_corpus,
)


DEFAULT_COMPARISONS = [
    "outputs/arabic-hidden-layer-comparison-24tok-best-vs-mixed50-4ep.json",
    "outputs/arabic-hidden-layer-comparison-24tok-best-vs-mixed50-4ep-mixed-eval.json",
    "outputs/arabic-hidden-layer-comparison-24tok-all-mean-state-sweep.json",
    "outputs/arabic-hidden-layer-comparison-24tok-with-mixed-exact67.json",
]

DEFAULT_LM_CHECKPOINTS = [
    "exact_all_mean_state_4ep_lr1e4=outputs/qwen3-0.6b-arabic-tokdist-expanded-24tok-all-mean-state-4ep-lr1e4",
    "mixed50_all_mean_state_4ep_lr1e4=outputs/qwen3-0.6b-arabic-tokdist-expanded-24tok-mixed50-all-mean-state-4ep-lr1e4",
]

SOURCE_LINKS = [
    {
        "label": "Token Distillation, ICLR 2026 OpenReview",
        "url": "https://openreview.net/forum?id=n20ml5nGEo",
    },
    {
        "label": "AlGhafa Evaluation Benchmark for Arabic Language Models",
        "url": "https://aclanthology.org/2023.arabicnlp-1.21/",
    },
    {
        "label": "HELM Arabic leaderboard",
        "url": "https://crfm.stanford.edu/helm/arabic/latest/",
    },
    {
        "label": "lm-evaluation-harness releases with Open Arabic LLM Leaderboard tasks",
        "url": "https://github.com/EleutherAI/lm-evaluation-harness/releases",
    },
]


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def format_float(value: Any, digits: int = 4) -> str:
    if value is None:
        return "-"
    return f"{float(value):.{digits}f}"


def format_percent(value: Any, digits: int = 1) -> str:
    if value is None:
        return "-"
    return f"{100.0 * float(value):.{digits}f}%"


def parse_label_path(values: list[str]) -> dict[str, Path]:
    parsed: dict[str, Path] = {}
    for value in values:
        if "=" not in value:
            path = Path(value)
            parsed[path.name] = path
            continue
        label, raw_path = value.split("=", 1)
        parsed[label.strip()] = Path(raw_path.strip())
    return parsed


def metrics_for_checkpoint(checkpoint_path: Path) -> dict[str, Any]:
    metrics_path = checkpoint_path / "metrics.json"
    if not metrics_path.exists():
        return {}
    return read_json(metrics_path)


def checkpoint_has_weights(checkpoint_path: Path) -> bool:
    if not checkpoint_path.exists():
        return False
    weight_names = {
        "model.safetensors",
        "pytorch_model.bin",
        "model.safetensors.index.json",
        "pytorch_model.bin.index.json",
    }
    return any((checkpoint_path / name).exists() for name in weight_names) or any(
        checkpoint_path.glob("model-*.safetensors")
    )


def get_metric(hidden_mse: dict[str, Any], name: str) -> float | None:
    value = hidden_mse.get(name, {}).get("value")
    return float(value) if value is not None else None


def is_baseline_label(label: str) -> bool:
    return label == "baseline_last_layer" or label.startswith("baseline_last_layer_")


def load_comparison(path: Path) -> dict[str, Any]:
    payload = read_json(path)
    rows: list[dict[str, Any]] = []
    baseline_all_mean_state: float | None = None
    for label, checkpoint in payload.get("checkpoints", {}).items():
        if is_baseline_label(label):
            baseline_all_mean_state = get_metric(checkpoint.get("hidden_mse", {}), "all_mean_state")
            break

    for label, checkpoint in payload.get("checkpoints", {}).items():
        checkpoint_path = Path(checkpoint.get("path", ""))
        metrics = metrics_for_checkpoint(checkpoint_path)
        hidden_mse = checkpoint.get("hidden_mse", {})
        all_mean_state = get_metric(hidden_mse, "all_mean_state")
        improvement = None
        if baseline_all_mean_state is not None and all_mean_state is not None:
            improvement = (baseline_all_mean_state - all_mean_state) / baseline_all_mean_state
        rows.append(
            {
                "label": label,
                "path": str(checkpoint_path),
                "has_weights": checkpoint_has_weights(checkpoint_path),
                "training_hidden_layers": checkpoint.get("training_hidden_layers"),
                "training_hidden_aggregation": checkpoint.get("training_hidden_aggregation"),
                "retrieval_mode": metrics.get("retrieval_mode"),
                "epochs": metrics.get("epochs"),
                "learning_rate": metrics.get("learning_rate"),
                "seed": metrics.get("seed"),
                "num_new_tokens": checkpoint.get("num_new_tokens") or metrics.get("num_new_tokens"),
                "hidden_mse": {
                    "last_layer": get_metric(hidden_mse, "last_layer"),
                    "all_mean_state": all_mean_state,
                    "all_mean_loss": get_metric(hidden_mse, "all_mean_loss"),
                },
                "token_reduction_pct": checkpoint.get("token_reduction_pct"),
                "all_mean_state_improvement_vs_baseline": improvement,
            }
        )

    rows.sort(
        key=lambda row: (
            math.inf if row["hidden_mse"]["all_mean_state"] is None else row["hidden_mse"]["all_mean_state"],
            row["label"],
        )
    )
    return {
        "path": str(path),
        "eval_payload": payload.get("eval_payload", {}),
        "rows": rows,
    }


def load_model_and_tokenizer(model_path: str | Path, device: str, attn_impl: str | None):
    kwargs: dict[str, Any] = {"device_map": device if device.startswith("cuda") else "cpu", "dtype": torch.float32}
    if attn_impl:
        kwargs["attn_implementation"] = attn_impl
    model = AutoModelForCausalLM.from_pretrained(model_path, **kwargs)
    if not device.startswith("cuda") and device != "cpu":
        model.to(device)
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    if tokenizer.pad_token_id is None and tokenizer.eos_token_id is not None:
        tokenizer.pad_token_id = tokenizer.eos_token_id
    model.eval()
    return model, tokenizer


@torch.no_grad()
def evaluate_causal_lm(
    model,
    tokenizer,
    texts: list[str],
    device: str,
    max_length: int | None,
) -> dict[str, Any]:
    total_nll = 0.0
    total_pred_tokens = 0
    total_input_tokens = 0
    total_chars = 0
    total_bytes = 0
    docs_used = 0

    for text in texts:
        encoded = tokenizer(
            text,
            add_special_tokens=False,
            return_tensors="pt",
            truncation=max_length is not None,
            max_length=max_length,
        )
        input_ids = encoded["input_ids"]
        if input_ids.shape[1] < 2:
            continue
        attention_mask = encoded.get("attention_mask")
        input_ids = input_ids.to(device)
        labels = input_ids.clone()
        if attention_mask is not None:
            attention_mask = attention_mask.to(device)
        outputs = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
        pred_tokens = int(input_ids.shape[1]) - 1
        total_nll += float(outputs.loss.item()) * pred_tokens
        total_pred_tokens += pred_tokens
        total_input_tokens += int(input_ids.shape[1])
        total_chars += len(text)
        total_bytes += len(text.encode("utf-8"))
        docs_used += 1

    nll_per_pred_token = total_nll / total_pred_tokens if total_pred_tokens else None
    return {
        "docs_used": docs_used,
        "input_tokens": total_input_tokens,
        "pred_tokens": total_pred_tokens,
        "chars": total_chars,
        "utf8_bytes": total_bytes,
        "total_nll": total_nll,
        "nll_per_pred_token": nll_per_pred_token,
        "perplexity_per_pred_token": math.exp(nll_per_pred_token) if nll_per_pred_token is not None else None,
        "nll_per_char": total_nll / total_chars if total_chars else None,
        "nll_per_utf8_byte": total_nll / total_bytes if total_bytes else None,
        "input_tokens_per_char": total_input_tokens / total_chars if total_chars else None,
        "input_tokens_per_utf8_byte": total_input_tokens / total_bytes if total_bytes else None,
    }


def release_model(model) -> None:
    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    mps_backend = getattr(torch.backends, "mps", None)
    if mps_backend is not None and mps_backend.is_available() and hasattr(torch, "mps") and hasattr(torch.mps, "empty_cache"):
        try:
            torch.mps.empty_cache()
        except RuntimeError:
            pass


def infer_model_path(comparisons: list[dict[str, Any]]) -> str:
    for comparison in comparisons:
        for row in comparison["rows"]:
            metrics = metrics_for_checkpoint(Path(row["path"]))
            if metrics.get("model_path"):
                return str(metrics["model_path"])
    return default_model_path()


def eval_texts_for_mode(
    corpus_mode: str,
    max_eval_texts: int | None,
    corpus_file: str | None = None,
    corpus_text_field: str = "text",
    corpus_file_max_docs: int | None = None,
    corpus_file_eval_ratio: float = 0.2,
    corpus_file_min_arabic_chars: int = 80,
    seed: int = 42,
) -> list[str]:
    if corpus_file:
        texts = load_corpus_file(
            Path(corpus_file),
            text_field=corpus_text_field,
            max_docs=corpus_file_max_docs,
            min_arabic_chars=corpus_file_min_arabic_chars,
        )
        _, eval_texts = split_external_corpus(
            texts,
            eval_ratio=corpus_file_eval_ratio,
            seed=seed,
            max_train_docs=None,
            max_eval_docs=max_eval_texts,
        )
        return eval_texts

    if corpus_mode == "base":
        eval_texts = list(EVAL_TEXTS)
    else:
        _, eval_texts = corpus_texts_for_mode(corpus_mode)
    if max_eval_texts is not None:
        return eval_texts[:max_eval_texts]
    return eval_texts


def evaluate_lm_suite(
    source_model_path: str,
    checkpoints: dict[str, Path],
    texts: list[str],
    device: str,
    attn_impl: str | None,
    max_length: int | None,
    include_base: bool,
) -> dict[str, Any]:
    results: dict[str, Any] = {}
    if include_base:
        model, tokenizer = load_model_and_tokenizer(source_model_path, device, attn_impl)
        try:
            results["base_source_tokenizer"] = {
                "path": source_model_path,
                "kind": "base",
                "metrics": evaluate_causal_lm(model, tokenizer, texts, device, max_length),
            }
        finally:
            release_model(model)

    for label, checkpoint in checkpoints.items():
        if not checkpoint_has_weights(checkpoint):
            results[label] = {
                "path": str(checkpoint),
                "kind": "extended",
                "error": "checkpoint has no saved model weights",
            }
            continue
        model, tokenizer = load_model_and_tokenizer(checkpoint, device, attn_impl)
        try:
            results[label] = {
                "path": str(checkpoint),
                "kind": "extended",
                "metrics": evaluate_causal_lm(model, tokenizer, texts, device, max_length),
            }
        finally:
            release_model(model)
    return results


def best_row(rows: list[dict[str, Any]], metric: str) -> dict[str, Any] | None:
    candidates = [row for row in rows if row["hidden_mse"].get(metric) is not None]
    if not candidates:
        return None
    return min(candidates, key=lambda row: row["hidden_mse"][metric])


def markdown_table(headers: list[str], rows: list[list[str]]) -> str:
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    for row in rows:
        lines.append("| " + " | ".join(row) + " |")
    return "\n".join(lines)


def render_comparison_table(comparison: dict[str, Any]) -> str:
    table_rows = []
    for row in comparison["rows"]:
        table_rows.append(
            [
                row["label"],
                row.get("retrieval_mode") or "-",
                str(row.get("epochs") or "-"),
                format_float(row.get("learning_rate"), digits=5),
                str(row.get("training_hidden_layers") or "-"),
                str(row.get("training_hidden_aggregation") or "-"),
                format_float(row["hidden_mse"]["last_layer"]),
                format_float(row["hidden_mse"]["all_mean_state"]),
                format_float(row["hidden_mse"]["all_mean_loss"]),
                format_percent(row.get("all_mean_state_improvement_vs_baseline")),
            ]
        )
    return markdown_table(
        [
            "Checkpoint",
            "retrieval",
            "ep",
            "lr",
            "train layers",
            "aggregation",
            "last",
            "all mean state",
            "all mean loss",
            "vs baseline",
        ],
        table_rows,
    )


def render_lm_table(lm_results: dict[str, Any]) -> str:
    rows = []
    for label, payload in lm_results.items():
        metrics = payload.get("metrics")
        if not metrics:
            rows.append([label, payload.get("kind", "-"), "-", "-", "-", "-", payload.get("error", "-")])
            continue
        rows.append(
            [
                label,
                payload.get("kind", "-"),
                str(metrics["input_tokens"]),
                format_float(metrics["input_tokens_per_char"], digits=4),
                format_float(metrics["nll_per_pred_token"], digits=4),
                format_float(metrics["nll_per_utf8_byte"], digits=4),
                format_float(metrics["nll_per_char"], digits=4),
            ]
        )
    return markdown_table(
        ["Model", "kind", "tokens", "tokens/char", "NLL/token", "NLL/byte", "NLL/char"],
        rows,
    )


def lm_result_for_label(lm_results: dict[str, Any], label: str | None) -> dict[str, Any] | None:
    if label and label in lm_results and lm_results[label].get("metrics"):
        return lm_results[label]
    for payload in lm_results.values():
        if payload.get("kind") == "extended" and payload.get("metrics"):
            return payload
    return None


def render_lm_takeaway(lm_results: dict[str, Any], preferred_label: str | None) -> str | None:
    base = lm_results.get("base_source_tokenizer")
    extended = lm_result_for_label(lm_results, preferred_label)
    if not base or not base.get("metrics") or not extended:
        return None

    base_metrics = base["metrics"]
    extended_metrics = extended["metrics"]
    token_reduction = None
    if base_metrics.get("input_tokens"):
        token_reduction = (base_metrics["input_tokens"] - extended_metrics["input_tokens"]) / base_metrics["input_tokens"]
    byte_delta = extended_metrics["nll_per_utf8_byte"] - base_metrics["nll_per_utf8_byte"]
    char_delta = extended_metrics["nll_per_char"] - base_metrics["nll_per_char"]
    mean_abs_delta = (abs(byte_delta) + abs(char_delta)) / 2.0
    if mean_abs_delta < 0.005:
        loss_direction = "nearly flat"
    elif byte_delta > 0 and char_delta > 0:
        loss_direction = "worse"
    elif byte_delta < 0 and char_delta < 0:
        loss_direction = "better"
    else:
        loss_direction = "mixed"
    return (
        f"The preferred extended tokenizer reduces eval tokens from {base_metrics['input_tokens']} to "
        f"{extended_metrics['input_tokens']} ({format_percent(token_reduction)}), and normalized LM loss is {loss_direction}: "
        f"NLL/byte {format_float(base_metrics['nll_per_utf8_byte'])} -> "
        f"{format_float(extended_metrics['nll_per_utf8_byte'])} "
        f"(delta {format_float(byte_delta)}), and NLL/char {format_float(base_metrics['nll_per_char'])} -> "
        f"{format_float(extended_metrics['nll_per_char'])} (delta {format_float(char_delta)})."
    )


def infer_summary_token_count(summary: dict[str, Any]) -> int | None:
    for comparison in summary.get("hidden_comparisons", []):
        for row in comparison.get("rows", []):
            token_count = row.get("num_new_tokens")
            if token_count is not None:
                return int(token_count)
    return None


def has_mixed_retrieval(summary: dict[str, Any]) -> bool:
    for comparison in summary.get("hidden_comparisons", []):
        payload = comparison.get("eval_payload", {})
        if payload.get("retrieval_mode") == "mixed":
            return True
        for row in comparison.get("rows", []):
            if row.get("retrieval_mode") == "mixed" or "mixed" in row.get("label", ""):
                return True
    return False


def render_markdown(summary: dict[str, Any]) -> str:
    comparisons = summary["hidden_comparisons"]
    primary = comparisons[0] if comparisons else None
    primary_best = best_row(primary["rows"], "all_mean_state") if primary else None
    primary_baseline = (
        next((row for row in primary["rows"] if is_baseline_label(row["label"])), None) if primary else None
    )
    token_count = infer_summary_token_count(summary)
    corpus_mode = summary.get("lm_eval", {}).get("corpus_mode")
    token_scope = f"{token_count} Arabic tokens" if token_count is not None else "a small selected Arabic token set"
    corpus_scope = f", corpus_mode=`{corpus_mode}`" if corpus_mode else ""

    lines = [
        "# Arabic Token Distillation Research Summary",
        "",
        "## Scope",
        "",
        (
            "This is a lightweight research artifact for the local Qwen3-0.6B Arabic token-distillation runs. "
            "It summarizes hidden-state MSE ablations and an optional causal LM-loss check over the same Arabic eval corpus."
        ),
        "",
        f"Caveat: the current evidence is a pilot setup with {token_scope}, one selected seed{corpus_scope}, "
        "a compact local corpus, and surrogate metrics. It is useful for method development, but it does not replace "
        "a full Arabic benchmark run.",
        "",
        "## External Context",
        "",
    ]
    for source in SOURCE_LINKS:
        lines.append(f"- [{source['label']}]({source['url']})")
    lines.extend(["", "## Main Result", ""])

    if primary_best and primary_baseline:
        base_value = primary_baseline["hidden_mse"]["all_mean_state"]
        best_value = primary_best["hidden_mse"]["all_mean_state"]
        improvement = (base_value - best_value) / base_value if base_value else None
        lines.extend(
            [
                (
                    f"On the primary exact-eval comparison, the best checkpoint is `{primary_best['label']}` "
                    f"with all-layer mean-state MSE {format_float(best_value)} versus "
                    f"{format_float(base_value)} for the last-layer baseline "
                    f"({format_percent(improvement)} relative improvement)."
                ),
                "",
            ]
        )
    elif primary_best:
        lines.extend([f"Best all-layer mean-state checkpoint: `{primary_best['label']}`.", ""])

    lines.extend(["## Hidden-MSE Comparisons", ""])
    for comparison in comparisons:
        payload = comparison.get("eval_payload", {})
        title = Path(comparison["path"]).name
        lines.extend(
            [
                f"### {title}",
                "",
                (
                    "Eval payload: "
                    f"retrieval={payload.get('retrieval_mode', '-')}, "
                    f"snippet_len={payload.get('snippet_len', '-')}, "
                    f"snippets/token={payload.get('snippets_per_token', '-')}, "
                    f"seed={payload.get('seed', '-')}"
                ),
                "",
                render_comparison_table(comparison),
                "",
            ]
        )

    lm_results = summary.get("lm_eval", {}).get("models", {})
    if lm_results:
        lm_takeaway = render_lm_takeaway(lm_results, primary_best["label"] if primary_best else None)
        lines.extend(
            [
                "## Causal LM Loss",
                "",
                (
                    "LM loss is computed on the eval texts under each model's own tokenizer. "
                    "NLL/byte and NLL/char are included because vocabulary expansion changes token counts."
                ),
                "",
                render_lm_table(lm_results),
                "",
            ]
        )
        if lm_takeaway:
            lines.extend([lm_takeaway, ""])
    else:
        lines.extend(["## Causal LM Loss", "", "Skipped for this run.", ""])

    lines.extend(["## Interpretation", ""])
    lines.extend(
        [
            "- The strongest current result comes from multi-layer hidden-state aggregation (`hidden_layers=all`, "
            "`hidden_aggregation=mean_state`).",
        ]
    )
    if has_mixed_retrieval(summary):
        lines.extend(
            [
                "- Mixed retrieval is implemented and ablated, but among the compared runs it does not improve over "
                "the exact-retrieval all-mean-state checkpoint.",
            ]
        )
    else:
        lines.extend(
            [
                "- This expanded-token run keeps the same preferred recipe from the earlier pilot: exact retrieval plus "
                "all-layer mean-state training.",
            ]
        )
    lines.extend(
        [
            "- The artifact is ready to be strengthened with more seeds, a larger Arabic corpus, and a full Arabic "
            "benchmark such as AlGhafa/HELM Arabic via lm-evaluation-harness.",
            "",
        ]
    )
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Build a research summary for Arabic Token Distillation runs.")
    parser.add_argument("--comparison-json", action="append", default=None, help="Comparison JSON to include.")
    parser.add_argument("--out-json", default="outputs/arabic-research-summary-24tok.json")
    parser.add_argument("--out-md", default="reports/arabic-token-distillation-24tok.md")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--attn-impl", default="sdpa")
    parser.add_argument("--corpus-mode", choices=["base", "expanded", "expanded_large"], default="expanded")
    parser.add_argument("--lm-corpus-file", default=None, help="Optional TXT/JSONL corpus for LM eval.")
    parser.add_argument("--lm-corpus-text-field", default="text", help="JSONL field to read for --lm-corpus-file.")
    parser.add_argument("--lm-corpus-file-max-docs", type=int, default=None)
    parser.add_argument("--lm-corpus-file-eval-ratio", type=float, default=0.2)
    parser.add_argument("--lm-corpus-file-min-arabic-chars", type=int, default=80)
    parser.add_argument("--lm-checkpoint", action="append", default=None, help="label=checkpoint path for LM eval.")
    parser.add_argument("--lm-max-texts", type=int, default=None)
    parser.add_argument("--lm-max-length", type=int, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--skip-lm-eval", action="store_true")
    parser.add_argument("--skip-base-lm", action="store_true")
    args = parser.parse_args()

    comparison_paths = [Path(path) for path in (args.comparison_json or DEFAULT_COMPARISONS)]
    comparisons = [load_comparison(path) for path in comparison_paths if path.exists()]
    missing_comparisons = [str(path) for path in comparison_paths if not path.exists()]

    device = select_torch_device(args.device)
    attn_impl = args.attn_impl if args.attn_impl and args.attn_impl != "none" else None
    summary: dict[str, Any] = {
        "device": device,
        "attn_impl": attn_impl,
        "source_links": SOURCE_LINKS,
        "missing_comparisons": missing_comparisons,
        "hidden_comparisons": comparisons,
    }

    if not args.skip_lm_eval:
        lm_checkpoint_values = args.lm_checkpoint or DEFAULT_LM_CHECKPOINTS
        lm_checkpoints = parse_label_path(lm_checkpoint_values)
        source_model_path = infer_model_path(comparisons)
        eval_texts = eval_texts_for_mode(
            args.corpus_mode,
            args.lm_max_texts,
            corpus_file=args.lm_corpus_file,
            corpus_text_field=args.lm_corpus_text_field,
            corpus_file_max_docs=args.lm_corpus_file_max_docs,
            corpus_file_eval_ratio=args.lm_corpus_file_eval_ratio,
            corpus_file_min_arabic_chars=args.lm_corpus_file_min_arabic_chars,
            seed=args.seed,
        )
        summary["lm_eval"] = {
            "source_model_path": source_model_path,
            "corpus_mode": "external_file" if args.lm_corpus_file else args.corpus_mode,
            "corpus_file": args.lm_corpus_file,
            "corpus_file_max_docs": args.lm_corpus_file_max_docs,
            "corpus_file_eval_ratio": args.lm_corpus_file_eval_ratio,
            "seed": args.seed,
            "num_eval_texts": len(eval_texts),
            "max_length": args.lm_max_length,
            "models": evaluate_lm_suite(
                source_model_path=source_model_path,
                checkpoints=lm_checkpoints,
                texts=eval_texts,
                device=device,
                attn_impl=attn_impl,
                max_length=args.lm_max_length,
                include_base=not args.skip_base_lm,
            ),
        }

    write_json(Path(args.out_json), summary)
    out_md = Path(args.out_md)
    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_md.write_text(render_markdown(summary), encoding="utf-8")
    print(f"[arabic-research] JSON summary saved to {args.out_json}")
    print(f"[arabic-research] Markdown report saved to {args.out_md}")


if __name__ == "__main__":
    main()
