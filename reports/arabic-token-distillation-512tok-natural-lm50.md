# Arabic Token Distillation Research Summary

## Scope

This is a lightweight research artifact for the local Qwen3-0.6B Arabic token-distillation runs. It summarizes hidden-state MSE ablations and an optional causal LM-loss check over the same Arabic eval corpus.

Caveat: the current evidence is a pilot setup with a small selected Arabic token set, one selected seed, corpus_mode=`external_file`, a compact local corpus, and surrogate metrics. It is useful for method development, but it does not replace a full Arabic benchmark run.

## External Context

- [Token Distillation, ICLR 2026 OpenReview](https://openreview.net/forum?id=n20ml5nGEo)
- [AlGhafa Evaluation Benchmark for Arabic Language Models](https://aclanthology.org/2023.arabicnlp-1.21/)
- [HELM Arabic leaderboard](https://crfm.stanford.edu/helm/arabic/latest/)
- [lm-evaluation-harness releases with Open Arabic LLM Leaderboard tasks](https://github.com/EleutherAI/lm-evaluation-harness/releases)

## Main Result

## Hidden-MSE Comparisons

## Causal LM Loss

LM loss is computed on the eval texts under each model's own tokenizer. NLL/byte and NLL/char are included because vocabulary expansion changes token counts.

| Model | kind | tokens | tokens/char | NLL/token | NLL/byte | NLL/char |
| --- | --- | --- | --- | --- | --- | --- |
| base_source_tokenizer | base | 22675 | 0.2463 | 3.4407 | 0.4732 | 0.8454 |
| natural_512_4ep | extended | 22441 | 0.2437 | 3.7973 | 0.5169 | 0.9234 |

The preferred extended tokenizer reduces eval tokens from 22675 to 22441 (1.0%), and normalized LM loss is worse: NLL/byte 0.4732 -> 0.5169 (delta 0.0436), and NLL/char 0.8454 -> 0.9234 (delta 0.0780).

## Interpretation

- The strongest current result comes from multi-layer hidden-state aggregation (`hidden_layers=all`, `hidden_aggregation=mean_state`).
- This expanded-token run keeps the same preferred recipe from the earlier pilot: exact retrieval plus all-layer mean-state training.
- The artifact is ready to be strengthened with more seeds, a larger Arabic corpus, and a full Arabic benchmark such as AlGhafa/HELM Arabic via lm-evaluation-harness.
