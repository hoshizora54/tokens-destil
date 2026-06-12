# Arabic Token Distillation Research Summary

## Scope

This is a lightweight research artifact for the local Qwen3-0.6B Arabic token-distillation runs. It summarizes hidden-state MSE ablations and an optional causal LM-loss check over the same Arabic eval corpus.

Caveat: the current evidence is a pilot setup with 24 Arabic tokens, one selected seed, a compact local corpus, and surrogate metrics. It is useful for method development, but it does not replace a full Arabic benchmark run.

## External Context

- [Token Distillation, ICLR 2026 OpenReview](https://openreview.net/forum?id=n20ml5nGEo)
- [AlGhafa Evaluation Benchmark for Arabic Language Models](https://aclanthology.org/2023.arabicnlp-1.21/)
- [HELM Arabic leaderboard](https://crfm.stanford.edu/helm/arabic/latest/)
- [lm-evaluation-harness releases with Open Arabic LLM Leaderboard tasks](https://github.com/EleutherAI/lm-evaluation-harness/releases)

## Main Result

On the primary exact-eval comparison, the best checkpoint is `exact_all_mean_state_4ep_lr1e4` with all-layer mean-state MSE 0.6248 versus 0.7808 for the last-layer baseline (20.0% relative improvement).

## Hidden-MSE Comparisons

### arabic-hidden-layer-comparison-24tok-best-vs-mixed50-4ep.json

Eval payload: retrieval=exact, snippet_len=10, snippets/token=2, seed=42

| Checkpoint | retrieval | ep | lr | train layers | aggregation | last | all mean state | all mean loss | vs baseline |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| exact_all_mean_state_4ep_lr1e4 | exact | 4 | 0.00010 | all | mean_state | 1.0117 | 0.6248 | 2.1334 | 20.0% |
| mixed50_all_mean_state_4ep_lr1e4 | mixed | 4 | 0.00010 | all | mean_state | 1.0552 | 0.6413 | 2.2106 | 17.9% |
| baseline_last_layer | - | 2 | 0.00010 | target | mean_state | 1.2453 | 0.7808 | 2.6745 | 0.0% |

### arabic-hidden-layer-comparison-24tok-best-vs-mixed50-4ep-mixed-eval.json

Eval payload: retrieval=mixed, snippet_len=10, snippets/token=2, seed=42

| Checkpoint | retrieval | ep | lr | train layers | aggregation | last | all mean state | all mean loss | vs baseline |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| exact_all_mean_state_4ep_lr1e4 | exact | 4 | 0.00010 | all | mean_state | 1.0237 | 0.6326 | 2.1693 | - |
| mixed50_all_mean_state_4ep_lr1e4 | mixed | 4 | 0.00010 | all | mean_state | 1.1180 | 0.6657 | 2.3047 | - |

### arabic-hidden-layer-comparison-24tok-all-mean-state-sweep.json

Eval payload: retrieval=exact, snippet_len=10, snippets/token=2, seed=42

| Checkpoint | retrieval | ep | lr | train layers | aggregation | last | all mean state | all mean loss | vs baseline |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| all_mean_state_3ep_lr1e4 | exact | 3 | 0.00010 | all | mean_state | 1.1619 | 0.6980 | 2.4042 | 10.6% |
| all_mean_state_3ep_lr1e4_anchor0p1 | exact | 3 | 0.00010 | all | mean_state | 1.1619 | 0.6980 | 2.4042 | 10.6% |
| all_mean_state_2ep_lr1e4 | - | 2 | 0.00010 | all | mean_state | 1.2925 | 0.7729 | 2.6790 | 1.0% |
| baseline_last_layer | - | 2 | 0.00010 | target | mean_state | 1.2453 | 0.7808 | 2.6745 | 0.0% |
| all_mean_state_3ep_lr5e5 | - | - | - | all | mean_state | 1.3685 | 0.8124 | 2.8208 | -4.1% |

### arabic-hidden-layer-comparison-24tok-with-mixed-exact67.json

Eval payload: retrieval=exact, snippet_len=10, snippets/token=2, seed=42

| Checkpoint | retrieval | ep | lr | train layers | aggregation | last | all mean state | all mean loss | vs baseline |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| all_mean_state | - | 2 | 0.00010 | all | mean_state | 1.2925 | 0.7729 | 2.6790 | 1.0% |
| baseline_last_layer | - | 2 | 0.00010 | target | mean_state | 1.2453 | 0.7808 | 2.6745 | 0.0% |
| mixed_all_mean_state | mixed | 2 | 0.00010 | all | mean_state | 1.2807 | 0.7826 | 2.6958 | -0.2% |
| mixed_exact67_all_mean_state | mixed | 2 | 0.00010 | all | mean_state | 1.3382 | 0.7890 | 2.7437 | -1.1% |
| all_mean_loss | - | 2 | 0.00010 | all | mean_loss | 1.3331 | 0.7950 | 2.7461 | -1.8% |
| mixed_last_layer | mixed | 2 | 0.00010 | target | mean_state | 1.2793 | 0.8034 | 2.7464 | -2.9% |
| semantic_mmr_last_layer | semantic_mmr | 2 | 0.00010 | target | mean_state | 1.2638 | 0.8047 | 2.7503 | -3.1% |

## Causal LM Loss

LM loss is computed on the eval texts under each model's own tokenizer. NLL/byte and NLL/char are included because vocabulary expansion changes token counts.

| Model | kind | tokens | tokens/char | NLL/token | NLL/byte | NLL/char |
| --- | --- | --- | --- | --- | --- | --- |
| base_source_tokenizer | base | 2066 | 0.3391 | 3.6696 | 0.6453 | 1.1818 |
| exact_all_mean_state_4ep_lr1e4 | extended | 1974 | 0.3240 | 3.8562 | 0.6463 | 1.1837 |
| mixed50_all_mean_state_4ep_lr1e4 | extended | 1974 | 0.3240 | 3.8562 | 0.6463 | 1.1837 |

The preferred extended tokenizer reduces eval tokens from 2066 to 1974 (4.5%), but normalized LM loss is nearly flat: NLL/byte 0.6453 -> 0.6463 (delta 0.0010), and NLL/char 1.1818 -> 1.1837 (delta 0.0019).

## Interpretation

- The strongest current result comes from multi-layer hidden-state aggregation (`hidden_layers=all`, `hidden_aggregation=mean_state`) rather than from mixed/semantic retrieval.
- Mixed retrieval is implemented and ablated, but in the current 24-token setup it does not improve over the exact-retrieval 4-epoch all-mean-state checkpoint.
- The artifact is ready to be strengthened with more tokens, more seeds, a larger Arabic corpus, and a full Arabic benchmark such as AlGhafa/HELM Arabic via lm-evaluation-harness.
