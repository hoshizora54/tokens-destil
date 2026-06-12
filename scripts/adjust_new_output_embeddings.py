from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "token_distillation"))

from arabic_token_distillation_smoke import default_model_path  # noqa: E402
from token_distillation.tokdist import save_model_and_tokenizer, select_torch_device  # noqa: E402
from token_distillation.utils import get_new_phrase_tokenized_ids  # noqa: E402


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, payload: dict) -> None:
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def load_model_and_tokenizer(path: str | Path, device: str, attn_impl: str | None):
    kwargs = {"device_map": device if device.startswith("cuda") else "cpu", "dtype": torch.float32}
    if attn_impl:
        kwargs["attn_implementation"] = attn_impl
    model = AutoModelForCausalLM.from_pretrained(path, **kwargs)
    if not device.startswith("cuda") and device != "cpu":
        model.to(device)
    tokenizer = AutoTokenizer.from_pretrained(path)
    return model, tokenizer


def pooled_output_embedding(
    token: str,
    source_model,
    source_tokenizer,
    source_model_path: str,
    method: str,
) -> torch.Tensor:
    token_ids = get_new_phrase_tokenized_ids(token, source_tokenizer, source_model_path).to(source_model.device)
    output_weight = source_model.get_output_embeddings().weight
    if method == "adapti-vocab":
        weights = torch.exp(-2 * torch.arange(1, len(token_ids) + 1, device=source_model.device, dtype=torch.float32))
        weights = weights / weights.sum()
        return torch.sum(output_weight.index_select(0, token_ids).float() * weights.unsqueeze(1), dim=0)
    return output_weight.index_select(0, token_ids).float().mean(dim=0)


@torch.no_grad()
def adjust_output_embeddings(
    checkpoint: Path,
    out_path: Path,
    source_model_path: str,
    device: str,
    attn_impl: str | None,
    mode: str,
    subtoken_mean_method: str,
    blend_current_weight: float,
) -> dict:
    metrics_path = checkpoint / "metrics.json"
    metrics = read_json(metrics_path) if metrics_path.exists() else {}
    tokens = metrics.get("tokens")
    if not tokens:
        raise RuntimeError(f"Missing token list in {metrics_path}")
    if not 0.0 <= blend_current_weight <= 1.0:
        raise ValueError("--blend-current-weight must be between 0 and 1")

    t0 = time.perf_counter()
    target_model, target_tokenizer = load_model_and_tokenizer(checkpoint, device, attn_impl)
    source_model, source_tokenizer = load_model_and_tokenizer(source_model_path, device, attn_impl)
    target_weight = target_model.get_output_embeddings().weight.data
    adjusted_token_ids: list[int] = []

    for token in tokens:
        new_token_id = target_tokenizer.convert_tokens_to_ids(token)
        if new_token_id is None or new_token_id < 0:
            raise RuntimeError(f"Token {token!r} is missing from checkpoint tokenizer")
        current = target_weight[new_token_id].float()
        if mode == "zero":
            adjusted = torch.zeros_like(current)
        else:
            pooled = pooled_output_embedding(
                token,
                source_model=source_model,
                source_tokenizer=source_tokenizer,
                source_model_path=source_model_path,
                method=subtoken_mean_method,
            ).to(current.device)
            if mode == "subtoken_mean":
                adjusted = pooled
            elif mode == "blend":
                adjusted = blend_current_weight * current + (1.0 - blend_current_weight) * pooled
            else:
                raise ValueError(f"Unsupported mode: {mode}")
        target_weight[new_token_id] = adjusted.to(dtype=target_weight.dtype, device=target_weight.device)
        adjusted_token_ids.append(int(new_token_id))

    target_model.get_output_embeddings().weight.data = target_weight
    out_path.mkdir(parents=True, exist_ok=True)
    save_model_and_tokenizer(str(out_path), target_model, target_tokenizer)

    adjusted_metrics = dict(metrics)
    adjusted_metrics.update(
        {
            "out_path": str(out_path),
            "weights_saved": True,
            "derived_from_checkpoint": str(checkpoint),
            "output_embedding_adjustment": {
                "mode": mode,
                "source_model_path": source_model_path,
                "subtoken_mean_method": subtoken_mean_method,
                "blend_current_weight": blend_current_weight if mode == "blend" else None,
                "num_adjusted_tokens": len(adjusted_token_ids),
            },
            "elapsed_seconds_output_embedding_adjustment": time.perf_counter() - t0,
        }
    )
    write_json(out_path / "metrics.json", adjusted_metrics)
    return adjusted_metrics


def main() -> None:
    parser = argparse.ArgumentParser(description="Adjust output embeddings for new tokens in an extended checkpoint.")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--out-path", type=Path, required=True)
    parser.add_argument("--source-model-path", default=None)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--attn-impl", default="sdpa")
    parser.add_argument("--mode", choices=["subtoken_mean", "zero", "blend"], default="subtoken_mean")
    parser.add_argument("--subtoken-mean-method", choices=["fvt", "adapti-vocab"], default="fvt")
    parser.add_argument("--blend-current-weight", type=float, default=0.5)
    args = parser.parse_args()

    checkpoint_metrics_path = args.checkpoint / "metrics.json"
    checkpoint_metrics = read_json(checkpoint_metrics_path) if checkpoint_metrics_path.exists() else {}
    source_model_path = args.source_model_path or checkpoint_metrics.get("model_path") or default_model_path()
    device = select_torch_device(args.device)
    attn_impl = args.attn_impl if args.attn_impl and args.attn_impl != "none" else None
    metrics = adjust_output_embeddings(
        checkpoint=args.checkpoint,
        out_path=args.out_path,
        source_model_path=source_model_path,
        device=device,
        attn_impl=attn_impl,
        mode=args.mode,
        subtoken_mean_method=args.subtoken_mean_method,
        blend_current_weight=args.blend_current_weight,
    )
    print(json.dumps(metrics, ensure_ascii=False, indent=2))
    print(f"[arabic-output-emb] adjusted checkpoint saved to {args.out_path}")


if __name__ == "__main__":
    main()
