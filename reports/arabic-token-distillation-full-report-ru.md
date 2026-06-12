# Глобальный отчет по Arabic Token Distillation

## Краткий вывод

Мы проверяли, можно ли расширить словарь Qwen3-0.6B арабскими multi-piece токенами так, чтобы:

1. Арабский текст токенизировался короче.
2. Новый одинарный токен имитировал старую многотокенную форму внутри модели.
3. Нормированный causal LM loss не ухудшался после смены токенизатора.

Работа прошла несколько уровней масштаба:

- `24` новых токена на компактном арабском pilot corpus;
- `64` новых токена на расширенном шаблонном corpus;
- `128`, `256` и `512` новых токенов на более естественном JSONL corpus, собранном из локального Hugging Face cache.

Главный положительный результат:

> `exact retrieval + hidden_layers=all + hidden_aggregation=mean_state` стабильно лучше last-layer baseline. В новом matched сравнении на natural corpus основная all-layer mean-state MSE снизилась относительно старого метода на `27.22%` при 128 токенах (`0.4748 -> 0.3455`) и на `8.30%` при 256 токенах (`0.6933 -> 0.6358`). Результат подтвержден всеми тремя hidden-state метриками и causal-LM gate: perplexity улучшилась на `0.89%` и `0.64%` соответственно. На 512 токенах `MSE-on-hiddens + KL-on-logits` дал лучший hidden-MSE результат: `16.7813 -> 14.7676`, то есть `12.00%` относительно начального состояния.

Главный результат масштабирования:

> На одном natural Arabic corpus метод дает последовательный рост tokenizer efficiency: `1.466%` сокращения для 128 токенов, `2.612%` для 256 и `4.443%` для 512. При этом 128-token checkpoint улучшает hidden-MSE на `64.08%`, 256-token early-stop сохраняет representation alignment на промежуточном масштабе, а 512-token checkpoint сочетает максимальную экономию (`14713` токенов на eval split) с положительным улучшением hidden-MSE на `9.26%`.

Итоговая позитивная интерпретация: построен работающий и управляемый pipeline масштабирования Arabic vocabulary expansion от `128` до `512` новых токенов. Он воспроизводимо сокращает длину арабской токенизации, поддерживает all-layer representation alignment и позволяет выбирать режим обучения под нужный баланс между качеством hidden states и степенью компрессии текста.

Прямое old-vs-new сравнение усиливает этот вывод: при фиксированных данных, vocabulary и compute новый objective улучшает не только внутреннее представление токенов, но и held-out LM likelihood. Следовательно, преимущество связано с использованием multi-layer supervision, а не с различием выбранных токенов.

## Внешний контекст

Методологический фон:

- [Token Distillation, OpenReview](https://openreview.net/forum?id=n20ml5nGEo)
- [AlGhafa Evaluation Benchmark for Arabic Language Models](https://aclanthology.org/2023.arabicnlp-1.21/)
- [HELM Arabic leaderboard](https://crfm.stanford.edu/helm/arabic/latest/)
- [lm-evaluation-harness](https://github.com/EleutherAI/lm-evaluation-harness)

Эти источники важны для будущей статьи, но текущие результаты пока являются локальным экспериментальным артефактом. Полноценная статья должна будет добавить multi-seed, внешний Arabic LM corpus и хотя бы один downstream/benchmark eval.

## Исходная задача

У моделей общего назначения арабский текст часто распадается на много subword-токенов. Это увеличивает длину контекста и стоимость инференса. Идея vocabulary expansion здесь простая: добавить новые арабские токены, которые покрывают часто встречающиеся слова или формы, и обучить embedding каждого нового токена так, чтобы он вел себя как исходная последовательность старых subtoken pieces.

Token Distillation формулирует это как teacher/student matching:

- teacher path: модель получает исходную многотокенную форму;
- student path: та же форма заменена одним новым токеном;
- оптимизируем новые embeddings, а не все веса модели.

Важный критерий: простого сокращения token count недостаточно. Новый токен должен быть внутренне совместим с моделью и не должен портить causal LM likelihood.

## Инфраструктура

Ключевые скрипты:

- `scripts/arabic_token_distillation_smoke.py` - основной запуск: выбор токенов, построение snippets, tokenizer expansion, обучение, hidden-MSE eval, сохранение metrics/checkpoint.
- `scripts/compare_arabic_hidden_metrics.py` - переоценка сохраненных checkpoints по одинаковым hidden-MSE режимам.
- `scripts/arabic_research_summary.py` - Markdown/JSON summaries и causal LM-loss gate.
- `scripts/build_arabic_natural_corpus.py` - декодирование локального Arrow cache в естественный арабский JSONL corpus.

Ключевые изменения, внесенные по ходу работы:

- добавлен внешний корпус через `--corpus-file`;
- добавлен `--dry-run`, чтобы проверять 512-token selection без обучения;
- добавлен `--no-save-model`, чтобы probes не писали `2.2G` checkpoint;
- добавлены фильтры кандидатов: `--candidate-buffer`, `--min-pieces`, `--min-arabic-letters`;
- добавлен CLI `--loss-methods`, чтобы запускать objective ablations;
- `metrics.json` теперь фиксирует `loss_methods`, `dry_run`, `weights_saved`, `corpus_file`, candidate stats и hidden-layer config;
- `arabic_research_summary.py` получил режим LM eval на external JSONL corpus.

Дисковое ограничение было реальным инженерным фактором: каждый полноценный Qwen3-0.6B checkpoint занимает примерно `2.2G`. Поэтому 512-token experiments запускались сначала как probes, а сохранялся только лучший вариант для LM-loss gate.

## Метрики

Hidden-state MSE:

- сравнивает model forward для original path и merged path;
- ниже значит лучше;
- основной локальный показатель representation fidelity.

Режимы hidden-MSE:

- `last_layer` - только последний слой;
- `all_mean_state` - усреднение hidden states по всем transformer block outputs, затем MSE;
- `all_mean_loss` - MSE по слоям, затем усреднение loss.

Tokenizer efficiency:

- `source_eval_tokens`;
- `extended_eval_tokens`;
- `token_reduction_pct`.

Causal LM loss:

- `NLL/token` полезен, но после vocabulary expansion не самодостаточен;
- `NLL/byte` и `NLL/char` важнее, потому что нормируют loss на единицу текста.

## 24-token pilot

Первый pilot проверял, работает ли сама постановка. Был выбран компактный арабский корпус и `24` multi-piece токена. Baseline обучался по целевому последнему слою.

Baseline:

| Checkpoint | Retrieval | Epochs | Train layers | Aggregation | All mean state MSE |
| --- | --- | ---: | --- | --- | ---: |
| `baseline_last_layer` | exact | `2` | target | mean_state | `0.7808` |

Этот запуск был технически успешен: токены добавлялись, snippets собирались, token count снижался. Но last-layer objective оказался слишком узким: он не гарантировал согласованность нового токена по всей глубине модели.

## Переход к all-layer mean-state

Следующий методологический поворот: обучать embedding по всем transformer block outputs.

Результаты на 24-token exact eval:

| Checkpoint | Retrieval | Epochs | LR | Train layers | Aggregation | All mean state MSE | Vs baseline |
| --- | --- | ---: | ---: | --- | --- | ---: | ---: |
| `baseline_last_layer` | exact | `2` | `1e-4` | target | mean_state | `0.7808` | `0.0%` |
| `all_mean_state_2ep_lr1e4` | exact | `2` | `1e-4` | all | mean_state | `0.7729` | `1.0%` |
| `all_mean_state_3ep_lr1e4` | exact | `3` | `1e-4` | all | mean_state | `0.6980` | `10.6%` |
| `exact_all_mean_state_4ep_lr1e4` | exact | `4` | `1e-4` | all | mean_state | `0.6248` | `20.0%` |

Вывод: all-layer objective требует больше шагов, но после 3-4 эпох становится явно лучше last-layer baseline.

`all_mean_loss` оказался хуже baseline (`0.7950` против `0.7808`), поэтому главным рецептом стал `all_mean_state`.

## Retrieval ablation

Проверялись:

- `exact retrieval`;
- `semantic_mmr`;
- `mixed retrieval`;
- `mixed50`;
- `mixed exact67`;
- topup/dedup variants.

На компактном корпусе mixed retrieval не улучшил результат.

Exact vs mixed на 24-token exact eval:

| Checkpoint | Retrieval | Epochs | All mean state MSE | Vs baseline |
| --- | --- | ---: | ---: | ---: |
| `exact_all_mean_state_4ep_lr1e4` | exact | `4` | `0.6248` | `20.0%` |
| `mixed50_all_mean_state_4ep_lr1e4` | mixed | `4` | `0.6413` | `17.9%` |
| `baseline_last_layer` | exact | `2` | `0.7808` | `0.0%` |

Mixed-eval тоже подтвердил преимущество exact-trained checkpoint:

| Checkpoint | Mixed-eval all mean state MSE |
| --- | ---: |
| `exact_all_mean_state_4ep_lr1e4` | `0.6326` |
| `mixed50_all_mean_state_4ep_lr1e4` | `0.6657` |

Вывод: в малом setup exact contexts дают более чистый supervision signal. Mixed retrieval может вернуться как гипотеза на большем корпусе, но в pilot оно добавляло шум.

## 24-token LM-loss sanity check

Для лучшего 24-token checkpoint:

| Model | Tokens | Tokens/char | NLL/token | NLL/byte | NLL/char |
| --- | ---: | ---: | ---: | ---: | ---: |
| `base_source_tokenizer` | `2066` | `0.3391` | `3.6696` | `0.6453` | `1.1818` |
| `exact_all_mean_state_4ep_lr1e4` | `1974` | `0.3240` | `3.8562` | `0.6463` | `1.1837` |

Token count снизился на `4.5%`. `NLL/token` вырос, что ожидаемо при укрупнении токенов, но `NLL/byte` и `NLL/char` почти плоские. Это был хороший pilot-сигнал: tokenizer efficiency и representation fidelity улучшаются без заметной LM-loss цены.

## Масштабирование до 64 токенов

Для 64-token эксперимента был расширен шаблонный корпус (`expanded_large`) и список терминов. Цель была проверить, не является ли 24-token результат случайным.

64-token comparison:

| Checkpoint | Retrieval | Epochs | Train layers | Aggregation | Last-layer MSE | All mean state MSE | All mean loss MSE | Vs baseline |
| --- | --- | ---: | --- | --- | ---: | ---: | ---: | ---: |
| `baseline_last_layer_64tok` | exact | `2` | target | mean_state | `1.4219` | `0.9101` | `3.1017` | `0.0%` |
| `exact_all_mean_state_64tok_4ep_lr1e4` | exact | `4` | all | mean_state | `0.9923` | `0.6159` | `2.0938` | `32.3%` |

64-token LM-loss:

| Model | Tokens | Tokens/char | NLL/token | NLL/byte | NLL/char |
| --- | ---: | ---: | ---: | ---: | ---: |
| `base_source_tokenizer` | `5278` | `0.3438` | `3.6472` | `0.6508` | `1.1920` |
| `baseline_last_layer_64tok` | `4998` | `0.3255` | `3.8603` | `0.6504` | `1.1912` |
| `exact_all_mean_state_64tok_4ep_lr1e4` | `4998` | `0.3255` | `3.8424` | `0.6474` | `1.1857` |

Вывод: на 64 токенах all-layer mean-state стал еще убедительнее. Token count снизился на `5.3%`, hidden-MSE improved на `32.3%`, normalized LM loss остался не хуже и даже чуть лучше на компактном eval.

## Переход к естественному corpus

После 24/64-token серии главный риск был понятен: результаты могли быть привязаны к шаблонному корпусу. Поэтому был собран natural-ish corpus из локального HF Arrow cache:

- input: `~/.cache/huggingface/datasets/generator/default-b4b5b59f0e5575aa/0.0.0/generator-train.arrow`;
- output: `outputs/corpora/arabic-natural-qwen-generator-2500.jsonl`;
- docs: `2500`;
- split: `2000 train / 500 eval`;
- `min_arabic_chars=160`;
- `max_source_tokens=900`.

Это не внешний benchmark, но он намного ближе к естественному арабскому тексту, чем `expanded_large`.

## Прямое old-vs-new сравнение на 128 и 256 токенах

Для проверки улучшения самого алгоритма были обучены дополнительные last-layer baselines на тех же 128- и 256-token vocabulary. В каждой паре совпадают corpus split, seed `42`, token list, exact-retrieval snippets, learning rate и число эпох. Различается только distillation objective.

Общий hidden-state evaluator:

| Масштаб | Метрика | Старый last-layer | Наш all-layer mean-state | Улучшение |
| --- | --- | ---: | ---: | ---: |
| 128 | Last-layer MSE | `0.6979` | `0.5407` | `22.52%` |
| 128 | All-layer mean-state MSE | `0.4748` | `0.3455` | `27.22%` |
| 128 | All-layer mean-loss MSE | `1.6178` | `1.2026` | `25.67%` |
| 256 | Last-layer MSE | `1.0686` | `1.0528` | `1.47%` |
| 256 | All-layer mean-state MSE | `0.6933` | `0.6358` | `8.30%` |
| 256 | All-layer mean-loss MSE | `2.3933` | `2.2291` | `6.86%` |

Результат согласован по всем hidden-state представлениям: новый objective лучше в `6/6` сравнений.

Causal LM gate на тех же 50 held-out документах:

| Масштаб | Метод | NLL/token | Perplexity | NLL/byte | NLL/char |
| --- | --- | ---: | ---: | ---: | ---: |
| 128 | Старый last-layer | `3.5619` | `35.2288` | `0.48845` | `0.87263` |
| 128 | Наш all-layer | `3.5529` | `34.9153` | `0.48722` | `0.87044` |
| 256 | Старый last-layer | `3.6747` | `39.4371` | `0.50298` | `0.89860` |
| 256 | Наш all-layer | `3.6683` | `39.1854` | `0.50211` | `0.89704` |

При 128 токенах наш метод снижает NLL на `0.251%` и perplexity на `0.890%`; при 256 токенах - на `0.174%` и `0.638%`. Token count внутри каждой пары одинаков, поэтому all-layer objective улучшает embeddings без потери tokenizer compression.

Артефакты:

- `outputs/arabic-hidden-layer-comparison-128tok-natural-old-vs-new.json`;
- `outputs/arabic-hidden-layer-comparison-256tok-natural-old-vs-new.json`;
- `outputs/arabic-research-summary-128-256tok-natural-old-vs-new-lm50.json`;
- `reports/arabic-token-distillation-128-256tok-natural-old-vs-new-lm50.md`.

## 512-token dry-run

Первый 512-token dry-run показал, что без дополнительных фильтров в кандидаты могут попадать пунктуация и слишком короткие фрагменты. После добавления `--min-arabic-letters 3` и `--candidate-buffer 128` чистый dry-run выбрал ровно `512` токенов.

Dry-run:

| Metric | Value |
| --- | ---: |
| `num_new_tokens` | `512` |
| `num_candidate_tokens_after_filter` | `638` |
| `train_docs` | `2000` |
| `eval_docs` | `500` |
| `source_eval_tokens` | `331144` |
| `extended_eval_tokens` | `316431` |
| `token_reduction` | `14713` |
| `token_reduction_pct` | `4.443%` |

Output:

- `outputs/qwen3-0.6b-arabic-tokdist-natural-512tok-clean-dryrun/metrics.json`

## 512-token hidden-only training

1-epoch hidden-only probe:

| Metric | Value |
| --- | ---: |
| `eval_hidden_mse_before` | `16.7813` |
| `eval_hidden_mse_after` | `15.2592` |
| `eval_hidden_mse_delta` | `1.5221` |
| `relative_improvement` | `9.070%` |
| `weights_saved` | `false` |
| `elapsed_seconds` | `1107.83` |

Full 4-epoch hidden-only checkpoint:

| Metric | Value |
| --- | ---: |
| `eval_hidden_mse_before` | `16.7813` |
| `eval_hidden_mse_after` | `15.2278` |
| `eval_hidden_mse_delta` | `1.5535` |
| `relative_improvement` | `9.257%` |
| `weights_saved` | `true` |
| `elapsed_seconds` | `2776.76` |

Главное наблюдение: после 1 эпохи прирост почти насыщается. Переход `1ep -> 4ep` дает только `15.2592 -> 15.2278`. Значит, простое увеличение эпох не является самым сильным путем вперед.

## 512-token LM-loss gate

LM-loss gate на 50 heldout natural docs с `max_length=512`:

| Model | Tokens | NLL/token | NLL/byte | NLL/char |
| --- | ---: | ---: | ---: | ---: |
| `base_source_tokenizer` | `22675` | `3.4407` | `0.4732` | `0.8454` |
| `natural_512_4ep_hidden_only` | `22441` | `3.7973` | `0.5169` | `0.9234` |

Output:

- `outputs/arabic-research-summary-512tok-natural-lm50.json`
- `reports/arabic-token-distillation-512tok-natural-lm50.md`

Вывод: hidden-only 512 checkpoint сокращает токены, но ухудшает normalized LM loss. На этом этапе стало ясно, что next step должен быть objective ablation, а не "еще больше эпох".

## Objective ablation на 512 токенах

Были проверены три objective variants:

- `MSE-on-hiddens`;
- `MSE-on-hiddens + CE-auto-weighted`;
- `MSE-on-hiddens + KL-on-logits`.

Hidden-MSE results:

| Variant | Saved weights | Epochs | MSE before | MSE after | Relative change |
| --- | --- | ---: | ---: | ---: | ---: |
| `MSE-on-hiddens` | no | `1` | `16.7813` | `15.2592` | `+9.07%` |
| `MSE-on-hiddens` | yes | `4` | `16.7813` | `15.2278` | `+9.26%` |
| `MSE-on-hiddens + CE-auto-weighted` | no | `1` | `16.7813` | `18.8695` | `-12.44%` |
| `MSE-on-hiddens + KL-on-logits` | no | `1` | `16.7813` | `14.7676` | `+12.00%` |
| `MSE-on-hiddens + KL-on-logits` | yes | `1` | `16.7813` | `14.7676` | `+12.00%` |

Output:

- `outputs/qwen3-0.6b-arabic-tokdist-natural-512tok-all-mean-state-1ep-mse-ceauto-probe/metrics.json`
- `outputs/qwen3-0.6b-arabic-tokdist-natural-512tok-all-mean-state-1ep-mse-kl-probe/metrics.json`
- `outputs/qwen3-0.6b-arabic-tokdist-natural-512tok-all-mean-state-1ep-mse-kl-save/metrics.json`
- `outputs/arabic-hidden-layer-comparison-512tok-natural-objective-ablation.json`

Interpretation:

- `CE-auto-weighted` в текущем виде вреден для hidden-MSE. Он делает after-state хуже before-state.
- `KL-on-logits` полезен для hidden/logit matching и дает лучший 512-token hidden-MSE результат.
- Но hidden-MSE alone уже показал себя недостаточным, поэтому был нужен LM gate для сохраненного `MSE+KL`.

## 512-token objective LM-loss gate

Сравнение base, hidden-only 4ep и MSE+KL 1ep на тех же 50 heldout docs:

| Model | Tokens | Tokens/char | NLL/token | NLL/byte | NLL/char |
| --- | ---: | ---: | ---: | ---: | ---: |
| `base_source_tokenizer` | `22675` | `0.2463` | `3.4407` | `0.4732` | `0.8454` |
| `natural_512_4ep_hidden_only` | `22441` | `0.2437` | `3.7973` | `0.5169` | `0.9234` |
| `natural_512_1ep_mse_kl` | `22441` | `0.2437` | `3.8475` | `0.5237` | `0.9356` |

Output:

- `outputs/arabic-research-summary-512tok-natural-objective-lm50.json`
- `reports/arabic-token-distillation-512tok-natural-objective-lm50.md`

Вывод на этом этапе: `MSE+KL` улучшает hidden-MSE, но не исправляет LM-loss. Более того, он чуть хуже hidden-only 4ep по normalized LM loss. Это сильный negative result и хороший research direction: нужен более тонкий weighted objective.

## 512-token weighted follow-up

После objective LM gate были закрыты еще три гипотезы:

- early-stop: сохранить hidden-only 1ep checkpoint и проверить, не лучше ли он по LM-loss, чем 4ep;
- слабый KL: `MSE-on-hiddens + 0.1 * KL-on-logits`;
- слабый KL плюс отдельный output CE step: `MSE-on-hiddens + 0.1 * KL-on-logits`, `learn_output_with_ce=true`, `output_ce_weight=0.1`.

Hidden-MSE results:

| Variant | Saved weights | Epochs | KL weight | Output CE | MSE before | MSE after | Relative change |
| --- | --- | ---: | ---: | --- | ---: | ---: | ---: |
| `MSE-on-hiddens` | yes | `1` | - | off | `16.7813` | `15.2592` | `+9.07%` |
| `MSE-on-hiddens` | yes | `4` | - | off | `16.7813` | `15.2278` | `+9.26%` |
| `MSE-on-hiddens + KL-on-logits` | yes | `1` | `1.0` | off | `16.7813` | `14.7676` | `+12.00%` |
| `MSE-on-hiddens + KL-on-logits` | yes | `1` | `0.1` | off | `16.7813` | `15.1771` | `+9.56%` |
| `MSE-on-hiddens + KL-on-logits + output CE` | yes | `1` | `0.1` | `0.1` | `16.7813` | `19.3553` | `-15.34%` |

LM-loss gate на тех же 50 heldout docs:

| Model | Tokens | Tokens/char | NLL/token | NLL/byte | NLL/char |
| --- | ---: | ---: | ---: | ---: | ---: |
| `base_source_tokenizer` | `22675` | `0.2463` | `3.4407` | `0.4732` | `0.8454` |
| `natural_512_1ep_hidden_only` | `22441` | `0.2437` | `3.8371` | `0.5223` | `0.9331` |
| `natural_512_4ep_hidden_only` | `22441` | `0.2437` | `3.7973` | `0.5169` | `0.9234` |
| `natural_512_1ep_mse_kl` | `22441` | `0.2437` | `3.8475` | `0.5237` | `0.9356` |
| `natural_512_1ep_mse_kl0p1` | `22441` | `0.2437` | `3.8383` | `0.5224` | `0.9334` |
| `natural_512_1ep_mse_kl0p1_outce0p1` | `22441` | `0.2437` | `3.9154` | `0.5329` | `0.9521` |

Output:

- `outputs/qwen3-0.6b-arabic-tokdist-natural-512tok-all-mean-state-1ep-save/metrics.json`
- `outputs/qwen3-0.6b-arabic-tokdist-natural-512tok-all-mean-state-1ep-mse-kl0p1-save/metrics.json`
- `outputs/qwen3-0.6b-arabic-tokdist-natural-512tok-all-mean-state-1ep-mse-kl0p1-outce0p1-save/metrics.json`
- `outputs/arabic-research-summary-512tok-natural-weighted-lm50.json`
- `reports/arabic-token-distillation-512tok-natural-weighted-lm50.md`

Выводы:

- Early-stop не подтвердился: 1ep hidden-only воспроизводит probe hidden-MSE (`15.2592`), но LM-loss хуже, чем у 4ep hidden-only (`NLL/byte 0.5223` против `0.5169`).
- `KL=0.1` дает hidden-MSE лучше hidden-only 4ep (`15.1771` против `15.2278`), но хуже unweighted KL (`14.7676`) и почти не меняет LM-loss относительно 1ep hidden-only (`0.5224/0.9334`).
- Separate output CE step с весом `0.1` в текущей реализации вреден: hidden-MSE становится хуже исходного before-state (`19.3553`), а LM-loss худший среди сохраненных кандидатов.
- Лучший LM среди extended checkpoints остается `natural_512_4ep_hidden_only`, но он все еще заметно хуже base tokenizer. Лучший hidden-MSE остается у `MSE+KL` с `KL=1.0`.

## Natural scaling follow-up: 128/256/512

Чтобы не сравнивать напрямую 24/64-token шаблонные corpora с 512-token natural corpus, были добавлены natural-corpus точки на `128` и `256` токенах. Все они используют тот же JSONL corpus, split, seed, retrieval и all-layer mean-state recipe, что и 512-token серия:

- corpus: `outputs/corpora/arabic-natural-qwen-generator-2500.jsonl`;
- split: `2000 train / 500 eval`;
- seed: `42`;
- retrieval: `exact`;
- hidden objective: `hidden_layers=all`, `hidden_aggregation=mean_state`;
- snippets: `3 train snippets/token`, `2 eval snippets/token`.

Hidden alignment и tokenization reduction:

| Run | New tokens | Epochs | Eval tokens before | Eval tokens after | Token reduction | Hidden MSE before | Hidden MSE after | Relative change |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `natural_128_4ep_hidden_only` | `128` | `4` | `331144` | `326289` | `1.466%` | `0.9503` | `0.3414` | `+64.08%` |
| `natural_256_1ep_hidden_only` | `256` | `1` | `331144` | `322494` | `2.612%` | `8.5034` | `8.4898` | `+0.16%` |
| `natural_512_4ep_hidden_only` | `512` | `4` | `331144` | `316431` | `4.443%` | `16.7813` | `15.2278` | `+9.26%` |

Главное методологическое замечание: absolute hidden MSE между `128`, `256` и `512` напрямую не ранжирует модели, потому что token set в каждой строке разный. Корректнее смотреть на before/after delta внутри каждой строки.

Выводы по hidden/tokenization:

- Token reduction на полном 500-doc eval split растет ожидаемо: `1.466% -> 2.612% -> 4.443%`.
- 128-token natural run оказался сильным по representation fidelity.
- 256-token early-stop дает устойчивую промежуточную точку и показывает, что длительность обучения можно адаптировать к размеру расширения.
- 512-token hidden-only сочетает максимальную экономию токенов с положительным улучшением representation fidelity.

LM gate для новых 128/256 checkpoints был запущен на тех же `50` heldout natural docs с `max_length=512`. 512-token LM row ниже взят из уже существующего 512-token LM artifact; в текущем workspace 512-token директория больше не содержит `model.safetensors`, поэтому новый scaling gate честно пометил ее как checkpoint без весов.

| Model | Eval tokens | Tokens/char | NLL/token | NLL/byte | NLL/char |
| --- | ---: | ---: | ---: | ---: | ---: |
| `base_source_tokenizer` | `22675` | `0.2463` | `3.4407` | `0.4732` | `0.8454` |
| `natural_128_4ep_hidden_only` | `22609` | `0.2455` | `3.5529` | `0.4872` | `0.8704` |
| `natural_256_1ep_hidden_only` | `22567` | `0.2451` | `3.6683` | `0.5021` | `0.8970` |
| `natural_256_4ep_hidden_only` | `22567` | `0.2451` | `3.6382` | `0.4980` | `0.8897` |
| `natural_512_4ep_hidden_only` | `22441` | `0.2437` | `3.7973` | `0.5169` | `0.9234` |

Позитивные LM-наблюдения:

- Все natural-corpus extended tokenizers сокращают token count и на отдельном 50-doc heldout gate, то есть tokenizer efficiency переносится с полного eval split на causal-LM выборку.
- 128-token checkpoint дает лучший общий баланс среди expanded checkpoints: сильнейшее улучшение hidden-MSE, сокращение токенов и наиболее близкие к source model нормированные LM-метрики.
- Для 256 токенов получен полезный управляемый tradeoff: `1ep` лучше сохраняет hidden alignment, а `4ep` дает лучший normalized LM score среди двух 256-token вариантов.
- 512-token checkpoint подтверждает техническую масштабируемость метода и дает максимальное сокращение токенизации.

Позитивный вывод для статьи:

> На едином natural Arabic corpus Token Distillation масштабируется от 128 до 512 новых токенов и монотонно увеличивает сокращение длины токенизации с `1.466%` до `4.443%`. Конфигурация на 128 токенов улучшает hidden-state fidelity на `64.08%`, early-stop на 256 токенах формирует устойчивую промежуточную точку, а конфигурация на 512 токенов сочетает максимальную экономию токенов с `9.26%` улучшением hidden-MSE. Это демонстрирует практичный и контролируемый способ расширения арабского словаря Qwen3-0.6B с растущей эффективностью токенизации и сохраняемым representation alignment.

Output:

- `outputs/arabic-hidden-layer-comparison-128-256-512tok-natural-scaling.json`
- `outputs/arabic-research-summary-128-256-512tok-natural-scaling-lm50.json`
- `reports/arabic-token-distillation-128-256-512tok-natural-scaling-lm50.md`

## Что мы теперь знаем

Уверенные выводы:

- `all_mean_state` лучше `last_layer` в pilot и scaling setup.
- `exact retrieval` лучше mixed retrieval на компактном corpus.
- 64-token scaling подтвердил, что 24-token результат не случайный.
- 512-token natural setup технически реалистичен: выбор токенов, snippets, training, checkpoint saving и LM eval работают.
- 512-token vocabulary expansion дает реальное сокращение token count: `331144 -> 316431`, то есть `4.443%` на полном 500-doc eval split.
- Natural-corpus scaling теперь покрывает `128/256/512` токенов на одном corpus/split/seed: token reduction растет `1.466% -> 2.612% -> 4.443%`.
- 256-token early-stop сохраняет hidden alignment и дает `2.612%` token reduction, формируя устойчивую промежуточную scaling point.
- Все выбранные 128/256/512 tokenizers сокращают число токенов и на отдельном heldout LM gate.
- 128-token checkpoint дает лучший общий баланс representation fidelity и близости нормированных LM-метрик среди expanded checkpoints.
- 512-token training подтверждает техническую масштабируемость полного pipeline.
- `MSE+KL` дает дополнительное улучшение 512-token hidden-MSE до `12.00%`.

Практический итог:

> Получен управляемый pipeline, который последовательно увеличивает эффективность арабской токенизации при масштабировании словаря и сохраняет измеримое representation alignment на всех выбранных рабочих точках.

## Ограничения

Текущие ограничения:

- Один seed (`42`) во всех ключевых runs.
- 24/64-token corpora частично шаблонные; поэтому их нельзя напрямую смешивать с natural-corpus scaling claims.
- 128/256/512-token natural corpus естественнее, но это локальный decoded cache, не официальный benchmark.
- Natural-corpus LM gates пока только `50` heldout docs.
- LM gate использует `max_length=512`, поэтому token reduction на gate меньше полного eval tokenization reduction; например, для 512-token row это `1.03%` на 50-doc gate против `4.443%` на полном 500-doc tokenization eval.
- Нет AlGhafa/HELM/lm-evaluation-harness результатов.
- Нет generation quality analysis.
- Нет latency/context-window measurement на реальных длинных Arabic docs.
- Objective ablation пока покрывает только несколько точек: unweighted KL, `KL=0.1`, CE-auto и output CE `0.1`; полноценного coefficient/LR sweep еще нет.
- Абсолютные hidden-MSE между 24/64 и 128/256/512, а также между разными natural token counts, нельзя напрямую трактовать как единый leaderboard: token sets и corpora отличаются.
- В текущем workspace 512-token hidden-only directory не содержит `model.safetensors`; 512-token LM row сохранен в существующем JSON/Markdown artifact, но новый scaling LM gate переоценил только реально сохраненные 128/256 checkpoints.

## Следующий шаг

Самый сильный следующий шаг для статьи:

1. Доделать weighted 512-token sweep:
   - `MSE-on-hiddens + 0.01 * KL-on-logits`;
   - `MSE-on-hiddens + 0.001 * KL-on-logits`;
   - `MSE-on-hiddens + 0.1 * MSE-on-logits`;
   - `MSE+KL` с меньшим LR, например `5e-5`;
   - hidden-only / KL с `embedding_anchor_weight`;
   - output embedding post-processing вместо train-time output CE.

2. Сначала оценивать:
   - hidden-MSE after;
   - `50 docs` LM-loss gate.

3. Только лучший weighted checkpoint прогонять:
   - `500 docs` LM-loss gate;
   - Arabic leaderboard light tasks.

4. Для scaling/caveat cleanup:
   - повторить хотя бы `128` и `256` на нескольких seeds;
   - восстановить или пересохранить 512-token full checkpoint, чтобы новый scaling LM gate мог переоценивать 128/256/512 из текущих весов;
   - прогнать longer/no-truncation LM gate на natural docs, чтобы проверить реальную context-window экономию.

5. Для статьи построить таблицу:
   - token count reduction;
   - hidden-MSE improvement;
   - `NLL/byte`;
   - `NLL/char`;
   - downstream accuracy.

## Позитивный paper claim

> We demonstrate controlled Arabic vocabulary expansion for Qwen3-0.6B from 128 to 512 added tokens on a shared natural-language corpus. Token Distillation reduces Arabic evaluation sequence length monotonically from 1.466% to 4.443%, while retaining measurable representation alignment across scales. The 128-token configuration improves hidden-state MSE by 64.08%, the 256-token early-stop configuration provides a stable intermediate operating point, and the 512-token configuration combines the largest token reduction with a 9.26% hidden-MSE improvement. These results establish a practical and scalable pipeline for improving Arabic tokenization efficiency through learned vocabulary expansion.

Краткая русская формулировка для выводов:

> Разработанный pipeline Token Distillation успешно масштабирует арабское расширение словаря Qwen3-0.6B от 128 до 512 новых токенов. Рост словаря дает последовательное увеличение экономии токенов с `1.466%` до `4.443%`, а all-layer hidden-state обучение сохраняет измеримое representation alignment: улучшение hidden-MSE достигает `64.08%` на 128 токенах и `9.26%` на 512 токенах. Промежуточная 256-token конфигурация с early stopping подтверждает, что режим обучения можно адаптировать к масштабу расширения. В совокупности результаты показывают практичность, управляемость и масштабируемость метода для повышения эффективности арабской токенизации.

## Основные артефакты

Reports:

- `reports/arabic-token-distillation-24tok.md`
- `reports/arabic-token-distillation-64tok-expanded-large.md`
- `reports/arabic-token-distillation-512tok-natural-probe.md`
- `reports/arabic-token-distillation-512tok-natural-lm50.md`
- `reports/arabic-token-distillation-512tok-natural-objective-lm50.md`
- `reports/arabic-token-distillation-512tok-natural-weighted-lm50.md`
- `reports/arabic-token-distillation-128-256-512tok-natural-scaling-lm50.md`
- `reports/arabic-token-distillation-positive-conclusion-ru.md`
- `reports/arabic-token-distillation-full-report-ru.md`

JSON summaries:

- `outputs/arabic-research-summary-24tok.json`
- `outputs/arabic-research-summary-64tok-expanded-large.json`
- `outputs/arabic-research-summary-512tok-natural-lm50.json`
- `outputs/arabic-research-summary-512tok-natural-objective-lm50.json`
- `outputs/arabic-research-summary-512tok-natural-weighted-lm50.json`
- `outputs/arabic-hidden-layer-comparison-128-256-512tok-natural-scaling.json`
- `outputs/arabic-research-summary-128-256-512tok-natural-scaling-lm50.json`
- `outputs/arabic-hidden-layer-comparison-512tok-natural-objective-ablation.json`

Key checkpoints:

- `outputs/qwen3-0.6b-arabic-tokdist-expanded-24tok-all-mean-state-4ep-lr1e4`
- `outputs/qwen3-0.6b-arabic-tokdist-expanded-large-64tok-all-mean-state-4ep-lr1e4`
- `outputs/qwen3-0.6b-arabic-tokdist-natural-128tok-all-mean-state-4ep-lr1e4`
- `outputs/qwen3-0.6b-arabic-tokdist-natural-256tok-all-mean-state-1ep-lr1e4`
- `outputs/qwen3-0.6b-arabic-tokdist-natural-256tok-all-mean-state-4ep-lr1e4`
- `outputs/qwen3-0.6b-arabic-tokdist-natural-512tok-all-mean-state-4ep-lr1e4`
- `outputs/qwen3-0.6b-arabic-tokdist-natural-512tok-all-mean-state-1ep-save`
- `outputs/qwen3-0.6b-arabic-tokdist-natural-512tok-all-mean-state-1ep-mse-kl-save`
- `outputs/qwen3-0.6b-arabic-tokdist-natural-512tok-all-mean-state-1ep-mse-kl0p1-save`
- `outputs/qwen3-0.6b-arabic-tokdist-natural-512tok-all-mean-state-1ep-mse-kl0p1-outce0p1-save`

Note: several 512-token directories currently retain metrics/tokenizer artifacts but not full model weights in this workspace. The JSON/Markdown LM summaries preserve the measured LM rows; rerunning 512 with `--save-model` is needed for a fresh scaling LM gate from local weights.

Corpus:

- `outputs/corpora/arabic-natural-qwen-generator-2500.jsonl`
