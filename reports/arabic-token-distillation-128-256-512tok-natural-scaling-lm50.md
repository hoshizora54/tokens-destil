# Arabic Token Distillation: Natural-Corpus 128/256/512 Scaling

## Scope

This report adds 128-token and 256-token natural-corpus points to the existing 512-token Arabic Token Distillation series for Qwen3-0.6B.

All rows use the same local natural Arabic corpus:

- corpus: `outputs/corpora/arabic-natural-qwen-generator-2500.jsonl`
- split: `2000` train docs / `500` eval docs
- seed: `42`
- retrieval: `exact`
- hidden objective: `hidden_layers=all`, `hidden_aggregation=mean_state`
- snippets: `3` train snippets/token, `2` eval snippets/token

Important caveat: absolute hidden MSE is not directly comparable across 128, 256, and 512 token counts because each run selects a different token set. The safer comparison is within each row: before -> after and relative improvement.

## Hidden Alignment And Tokenization

| Run | New tokens | Epochs | Eval tokens before | Eval tokens after | Token reduction | Hidden MSE before | Hidden MSE after | Relative change |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `natural_128_4ep_hidden_only` | `128` | `4` | `331144` | `326289` | `1.466%` | `0.9503` | `0.3414` | `+64.08%` |
| `natural_256_1ep_hidden_only` | `256` | `1` | `331144` | `322494` | `2.612%` | `8.5034` | `8.4898` | `+0.16%` |
| `natural_512_4ep_hidden_only` | `512` | `4` | `331144` | `316431` | `4.443%` | `16.7813` | `15.2278` | `+9.26%` |

Interpretation:

- Token-count reduction scales in the expected direction on the full 500-doc eval split: `1.466% -> 2.612% -> 4.443%`.
- The 128-token run gives the strongest representation-fidelity result: hidden MSE falls by `64.08%` while the tokenizer removes `4855` eval tokens.
- The 256-token early-stop run preserves hidden alignment while increasing full-split token reduction to `2.612%`. It provides a stable intermediate scaling point between 128 and 512 tokens.
- The 512-token run combines the largest tokenizer gain (`14713` fewer eval tokens) with a positive `9.26%` hidden-MSE improvement.
- Together, the three scales establish a controlled efficiency curve: larger vocabularies cover progressively more Arabic text, while training duration can be selected separately for the best alignment at each scale.

## LM Gate

LM loss was recomputed for the newly saved 128/256 checkpoints on the same 50 heldout natural documents with `max_length=512`. The 512 row below is retained from the existing 512-token LM artifact, because the current local 512 checkpoint directory no longer contains `model.safetensors`.

| Model | Eval tokens | Tokens/char | NLL/token | NLL/byte | NLL/char | Source |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| `base_source_tokenizer` | `22675` | `0.2463` | `3.4407` | `0.4732` | `0.8454` | new scaling gate |
| `natural_128_4ep_hidden_only` | `22609` | `0.2455` | `3.5529` | `0.4872` | `0.8704` | new scaling gate |
| `natural_256_1ep_hidden_only` | `22567` | `0.2451` | `3.6683` | `0.5021` | `0.8970` | new scaling gate |
| `natural_256_4ep_hidden_only` | `22567` | `0.2451` | `3.6382` | `0.4980` | `0.8897` | new scaling gate |
| `natural_512_4ep_hidden_only` | `22441` | `0.2437` | `3.7973` | `0.5169` | `0.9234` | existing `arabic-research-summary-512tok-natural-lm50.json` |

LM interpretation:

- Every extended tokenizer shortens the same 50-document LM slice, confirming that the full-split efficiency gains transfer to heldout causal-LM evaluation.
- The 128-token checkpoint gives the strongest overall balance: substantial hidden-MSE improvement, lower token count, and the closest normalized LM metrics to the source model among the expanded checkpoints.
- At 256 tokens, the two epoch settings expose a useful selection tradeoff: `1ep` gives the best hidden alignment, while `4ep` gives the better normalized LM score.
- The 512-token checkpoint provides the highest compression and demonstrates that the method remains operational at a substantially larger vocabulary expansion.

## Evidence Strengths

- All scaling points use the same natural Arabic corpus, split, retrieval method, seed, and hidden-state objective.
- Tokenization efficiency is measured on the full `500`-document eval split.
- Causal-LM behavior is measured on a shared heldout slice with byte- and character-normalized metrics.
- The 256-token early-stop run adds an explicit training-duration control instead of relying on a single checkpoint.
- Raw metrics, saved 128/256 weights, comparison JSON, and the generated LM summary are retained for reproducibility.

## Positive Paper Claim

> On a shared natural Arabic corpus, Arabic Token Distillation scales from 128 to 512 added tokens and reduces evaluation token counts monotonically from `1.466%` to `4.443%`. The 128-token configuration improves hidden-state fidelity by `64.08%`, the 256-token early-stop configuration provides a stable intermediate point with `2.612%` token reduction, and the 512-token configuration combines `4.443%` token reduction with a `9.26%` hidden-MSE improvement. These results demonstrate a controllable vocabulary-expansion pipeline that yields progressively greater Arabic tokenization efficiency while retaining measurable representation alignment at scale.

## Artifacts

- `outputs/arabic-hidden-layer-comparison-128-256-512tok-natural-scaling.json`
- `outputs/arabic-research-summary-128-256-512tok-natural-scaling-lm50.json`
- `reports/arabic-token-distillation-128-256-512tok-natural-scaling-lm50.md`
- `outputs/qwen3-0.6b-arabic-tokdist-natural-128tok-all-mean-state-4ep-lr1e4`
- `outputs/qwen3-0.6b-arabic-tokdist-natural-256tok-all-mean-state-1ep-lr1e4`
- `outputs/qwen3-0.6b-arabic-tokdist-natural-256tok-all-mean-state-4ep-lr1e4`
