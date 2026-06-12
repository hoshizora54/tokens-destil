# Arabic Token Distillation Research Summary

## Scope

This is a lightweight research artifact for the local Qwen3-0.6B Arabic token-distillation runs. It summarizes hidden-state MSE ablations and an optional causal LM-loss check over the same Arabic eval corpus.

Caveat: the current evidence is a pilot setup with 64 Arabic tokens, one selected seed, corpus_mode=`expanded_large`, a compact local corpus, and surrogate metrics. It is useful for method development, but it does not replace a full Arabic benchmark run.

## External Context

- [Token Distillation, ICLR 2026 OpenReview](https://openreview.net/forum?id=n20ml5nGEo)
- [AlGhafa Evaluation Benchmark for Arabic Language Models](https://aclanthology.org/2023.arabicnlp-1.21/)
- [HELM Arabic leaderboard](https://crfm.stanford.edu/helm/arabic/latest/)
- [lm-evaluation-harness releases with Open Arabic LLM Leaderboard tasks](https://github.com/EleutherAI/lm-evaluation-harness/releases)

## Main Result

On the primary exact-eval comparison, the best checkpoint is `exact_all_mean_state_64tok_4ep_lr1e4` with all-layer mean-state MSE 0.6159 versus 0.9101 for the last-layer baseline (32.3% relative improvement).

## Hidden-MSE Comparisons

### arabic-hidden-layer-comparison-64tok-expanded-large-best.json

Eval payload: retrieval=exact, snippet_len=10, snippets/token=2, seed=42

| Checkpoint | retrieval | ep | lr | train layers | aggregation | last | all mean state | all mean loss | vs baseline |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| exact_all_mean_state_64tok_4ep_lr1e4 | exact | 4 | 0.00010 | all | mean_state | 0.9923 | 0.6159 | 2.0938 | 32.3% |
| baseline_last_layer_64tok | exact | 2 | 0.00010 | target | mean_state | 1.4219 | 0.9101 | 3.1017 | 0.0% |

## Causal LM Loss

LM loss is computed on the eval texts under each model's own tokenizer. NLL/byte and NLL/char are included because vocabulary expansion changes token counts.

| Model | kind | tokens | tokens/char | NLL/token | NLL/byte | NLL/char |
| --- | --- | --- | --- | --- | --- | --- |
| base_source_tokenizer | base | 5278 | 0.3438 | 3.6472 | 0.6508 | 1.1920 |
| baseline_last_layer_64tok | extended | 4998 | 0.3255 | 3.8603 | 0.6504 | 1.1912 |
| exact_all_mean_state_64tok_4ep_lr1e4 | extended | 4998 | 0.3255 | 3.8424 | 0.6474 | 1.1857 |

The preferred extended tokenizer reduces eval tokens from 5278 to 4998 (5.3%), but normalized LM loss is nearly flat: NLL/byte 0.6508 -> 0.6474 (delta -0.0034), and NLL/char 1.1920 -> 1.1857 (delta -0.0063).

## Interpretation

- The strongest current result comes from multi-layer hidden-state aggregation (`hidden_layers=all`, `hidden_aggregation=mean_state`).
- This expanded-token run keeps the same preferred recipe from the earlier pilot: exact retrieval plus all-layer mean-state training.
- The artifact is ready to be strengthened with more seeds, a larger Arabic corpus, and a full Arabic benchmark such as AlGhafa/HELM Arabic via lm-evaluation-harness.
