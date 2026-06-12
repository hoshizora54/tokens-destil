# Arabic Token Distillation Research Summary

## Scope

This is a lightweight research artifact for the local Qwen3-0.6B Arabic token-distillation runs. It summarizes hidden-state MSE ablations and an optional causal LM-loss check over the same Arabic eval corpus.

Caveat: the current evidence is a pilot setup with 512 Arabic tokens, one selected seed, corpus_mode=`external_file`, a compact local corpus, and surrogate metrics. It is useful for method development, but it does not replace a full Arabic benchmark run.

## External Context

- [Token Distillation, ICLR 2026 OpenReview](https://openreview.net/forum?id=n20ml5nGEo)
- [AlGhafa Evaluation Benchmark for Arabic Language Models](https://aclanthology.org/2023.arabicnlp-1.21/)
- [HELM Arabic leaderboard](https://crfm.stanford.edu/helm/arabic/latest/)
- [lm-evaluation-harness releases with Open Arabic LLM Leaderboard tasks](https://github.com/EleutherAI/lm-evaluation-harness/releases)

## Main Result

Best all-layer mean-state checkpoint: `mse_kl_1ep_probe`.

Best extended checkpoint by normalized LM loss: `natural_512_4ep_hidden_only`, but it is still worse than the base tokenizer.

## Hidden-MSE Comparisons

### arabic-hidden-layer-comparison-512tok-natural-objective-ablation.json

Eval payload: retrieval=exact, snippet_len=10, snippets/token=2, seed=42

| Checkpoint | retrieval | ep | lr | train layers | aggregation | last | all mean state | all mean loss | vs baseline |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| mse_kl_1ep_probe | exact | 1 | 0.00010 | all | mean_state | - | 14.7676 | - | - |
| mse_kl_1ep_saved | exact | 1 | 0.00010 | all | mean_state | - | 14.7676 | - | - |
| mse_kl0p1_1ep_saved | exact | 1 | 0.00010 | all | mean_state | - | 15.1771 | - | - |
| mse_hidden_4ep_saved | exact | 4 | 0.00010 | all | mean_state | - | 15.2278 | - | - |
| mse_hidden_1ep_probe | exact | 1 | 0.00010 | all | mean_state | - | 15.2592 | - | - |
| mse_hidden_1ep_saved | exact | 1 | 0.00010 | all | mean_state | - | 15.2592 | - | - |
| mse_ceauto_1ep_probe | exact | 1 | 0.00010 | all | mean_state | - | 18.8695 | - | - |
| mse_kl0p1_outce0p1_1ep_saved | exact | 1 | 0.00010 | all | mean_state | - | 19.3553 | - | - |

## Causal LM Loss

LM loss is computed on the eval texts under each model's own tokenizer. NLL/byte and NLL/char are included because vocabulary expansion changes token counts.

| Model | kind | tokens | tokens/char | NLL/token | NLL/byte | NLL/char |
| --- | --- | --- | --- | --- | --- | --- |
| base_source_tokenizer | base | 22675 | 0.2463 | 3.4407 | 0.4732 | 0.8454 |
| natural_512_1ep_hidden_only | extended | 22441 | 0.2437 | 3.8371 | 0.5223 | 0.9331 |
| natural_512_4ep_hidden_only | extended | 22441 | 0.2437 | 3.7973 | 0.5169 | 0.9234 |
| natural_512_1ep_mse_kl | extended | 22441 | 0.2437 | 3.8475 | 0.5237 | 0.9356 |
| natural_512_1ep_mse_kl0p1 | extended | 22441 | 0.2437 | 3.8383 | 0.5224 | 0.9334 |
| natural_512_1ep_mse_kl0p1_outce0p1 | extended | 22441 | 0.2437 | 3.9154 | 0.5329 | 0.9521 |

All extended tokenizers in this comparison reduce eval tokens from 22675 to 22441 (1.0%) on the 50-doc LM gate, but none preserves normalized LM loss relative to the base tokenizer.

Best extended LM result is the 4-epoch hidden-only checkpoint: NLL/byte 0.4732 -> 0.5169 and NLL/char 0.8454 -> 0.9234. The 1-epoch hidden-only early-stop hypothesis is worse than 4 epochs (0.5223/0.9331), KL=1 is worse still (0.5237/0.9356), KL=0.1 does not recover LM loss (0.5224/0.9334), and KL=0.1 plus output-CE=0.1 is the weakest candidate in this gate (0.5329/0.9521).

## Interpretation

- The strongest current result comes from multi-layer hidden-state aggregation (`hidden_layers=all`, `hidden_aggregation=mean_state`).
- This expanded-token run keeps the same preferred recipe from the earlier pilot: exact retrieval plus all-layer mean-state training.
- The weighted follow-up closes two hypotheses negatively: weaker KL helps hidden-MSE less than unweighted KL and still fails LM loss; output-embedding CE with weight 0.1 damages both hidden-MSE and LM loss.
- The artifact is ready to be strengthened with a smaller coefficient sweep, more seeds, a larger Arabic corpus, and a full Arabic benchmark such as AlGhafa/HELM Arabic via lm-evaluation-harness.
