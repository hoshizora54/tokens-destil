# 512-token natural-corpus probe для Arabic Token Distillation

## Краткий вывод

После 24/64-token pilot стало ясно, что лучший локальный рецепт - `exact retrieval` + `hidden_layers=all` + `hidden_aggregation=mean_state` - работает на компактном шаблонном корпусе. Следующий риск был очевиден: результат мог быть слишком привязан к искусственным предложениям и малому числу новых токенов. Поэтому следующий шаг был не просто "добавить еще токенов", а перейти к более естественному арабскому корпусу и проверить масштаб `512` без немедленного сохранения тяжелого чекпойнта.

512-token dry-run на естественном корпусе успешно выбрал ровно `512` новых арабских multi-piece токенов и дал сокращение eval-токенизации `331144 -> 316431`, то есть `4.44%`. Затем 1-epoch all-layer mean-state probe улучшил hidden MSE с `16.7813` до `15.2592`, то есть на `9.07%` относительно состояния до обучения. Full 4-epoch checkpoint с тем же рецептом дошел до `15.2278`, то есть до `9.26%` относительного улучшения, и был сохранен как полноценный `model.safetensors`.

Новый normalized LM-loss gate показал важное ограничение: на 50 heldout docs checkpoint сокращает число токенов, но ухудшает `NLL/byte` и `NLL/char` относительно base tokenizer. После этого был сделан objective ablation: `MSE-on-hiddens + CE-auto-weighted` оказался вредным по hidden-MSE, а `MSE-on-hiddens + KL-on-logits` дал лучший hidden-MSE во всей 512-token серии. Однако LM-loss gate для сохраненного `MSE+KL` checkpoint стал еще хуже, чем у hidden-only 4ep.

Последующий weighted follow-up закрыл еще несколько гипотез отрицательно: сохраненный hidden-only 1ep не оказался лучше 4ep по LM-loss, `KL=0.1` не восстановил likelihood, а `KL=0.1 + output-CE=0.1` ухудшил и hidden-MSE, и normalized LM loss. Значит, главный текущий вывод стал четче: hidden/logit matching можно улучшать, но без более аккуратного LM-aware режима оно пока не сохраняет autoregressive likelihood.

## Что изменили в инфраструктуре

Для этого шага был расширен `scripts/arabic_token_distillation_smoke.py`:

- добавлен режим внешнего JSONL-корпуса через `--corpus-file`;
- добавлен `--dry-run`, чтобы проверять выбор токенов, tokenizer и tokenization savings без обучения;
- добавлен `--no-save-model`, чтобы запускать probes без записи `model.safetensors`;
- добавлены фильтры `--candidate-buffer`, `--min-arabic-letters`, `--min-pieces`;
- исправлен отбор арабских кандидатов: пунктуация, татвиль и слишком короткие фрагменты больше не проходят как новые токены;
- добавлена запись в метрики полей `dry_run`, `weights_saved`, `corpus_file`, `num_candidate_tokens_after_filter`.

Также был добавлен `scripts/build_arabic_natural_corpus.py`. Он декодирует локальный Hugging Face Arrow cache через Qwen tokenizer и сохраняет естественные арабские документы в JSONL. Это позволило не тянуть внешние данные по сети: нужный корпус уже был в локальном cache.

## Корпус

Корпус был собран из локального Arrow-файла:

- source: `~/.cache/huggingface/datasets/generator/default-b4b5b59f0e5575aa/0.0.0/generator-train.arrow`
- output: `outputs/corpora/arabic-natural-qwen-generator-2500.jsonl`
- docs: `2500`
- train/eval split: `2000 / 500`
- minimum Arabic chars per doc: `160`
- max source tokens per decoded doc: `900`

Это не внешний benchmark corpus, но он намного ближе к естественным текстам, чем предыдущий `expanded_large`, где корпус во многом строился вокруг заранее заданных терминов.

## Dry-run: проверка 512 токенов

Первый 512-token dry-run показал проблему отбора: среди кандидатов появлялись standalone punctuation/tatweel вроде арабского вопросительного знака и `ـ`, а после snippet-фильтрации оставалось только `510` новых токенов. Поэтому фильтр был ужесточен: кандидат должен содержать арабские буквы, иметь минимум `3` арабские буквы и проходить через candidate buffer.

Чистый dry-run:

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
| `elapsed_seconds` | `9.84` |

Output:

- `outputs/qwen3-0.6b-arabic-tokdist-natural-512tok-clean-dryrun/metrics.json`

Этот dry-run стал sanity check перед обучением: tokenizer действительно сокращает eval corpus, а список новых токенов стал лексическим, а не смесью слов и пунктуации.

## 1-epoch probe

Затем был запущен 1-epoch all-layer mean-state probe:

- `max_tokens=512`
- `candidate_buffer=128`
- `min_pieces=2`
- `min_arabic_letters=3`
- `snippet_len=10`
- `train_snippets_per_token=3`
- `eval_snippets_per_token=2`
- `hidden_layers=all`
- `hidden_aggregation=mean_state`
- `epochs=1`
- `learning_rate=1e-4`
- `device=cpu`
- `--no-save-model`

Результат:

| Metric | Value |
| --- | ---: |
| `num_new_tokens` | `512` |
| `num_hidden_layers_used` | `28` |
| `eval_hidden_mse_before` | `16.7813` |
| `eval_hidden_mse_after` | `15.2592` |
| `eval_hidden_mse_delta` | `1.5221` |
| `eval_hidden_mse_relative_improvement` | `9.070%` |
| `source_eval_tokens` | `331144` |
| `extended_eval_tokens` | `316431` |
| `token_reduction_pct` | `4.443%` |
| `elapsed_seconds` | `1107.83` |
| `weights_saved` | `false` |

Output:

- `outputs/qwen3-0.6b-arabic-tokdist-natural-512tok-all-mean-state-1ep-probe/metrics.json`

Папка результата содержит только tokenizer и metrics:

- `tokenizer.json` около `11M`
- `tokenizer_config.json`
- `chat_template.jinja`
- `metrics.json`

`model.safetensors` не сохранялся. Это важно, потому что предыдущие сохраненные Qwen3-0.6B checkpoints занимают около `2.2G` каждый.

## Full 4-epoch checkpoint

После probe был запущен полноценный 512-token checkpoint:

- `max_tokens=512`
- `candidate_buffer=128`
- `min_pieces=2`
- `min_arabic_letters=3`
- `snippet_len=10`
- `train_snippets_per_token=3`
- `eval_snippets_per_token=2`
- `hidden_layers=all`
- `hidden_aggregation=mean_state`
- `epochs=4`
- `learning_rate=1e-4`
- `device=cpu`
- `--save-model`

Результат:

| Metric | Value |
| --- | ---: |
| `num_new_tokens` | `512` |
| `num_candidate_tokens_after_filter` | `638` |
| `num_hidden_layers_used` | `28` |
| `eval_hidden_mse_before` | `16.7813` |
| `eval_hidden_mse_after` | `15.2278` |
| `eval_hidden_mse_delta` | `1.5535` |
| `eval_hidden_mse_relative_improvement` | `9.257%` |
| `source_eval_tokens` | `331144` |
| `extended_eval_tokens` | `316431` |
| `token_reduction_pct` | `4.443%` |
| `elapsed_seconds` | `2776.76` |
| `weights_saved` | `true` |

Output:

- `outputs/qwen3-0.6b-arabic-tokdist-natural-512tok-all-mean-state-4ep-lr1e4/metrics.json`
- `outputs/qwen3-0.6b-arabic-tokdist-natural-512tok-all-mean-state-4ep-lr1e4/model.safetensors`

Главная деталь: 4 эпохи действительно улучшают hidden MSE, но прирост после первой эпохи маленький. Переход `1ep -> 4ep` дает `15.2592 -> 15.2278`, то есть примерно `0.0314` абсолютной MSE и около `0.19` percentage points к относительному before/after improvement. Это похоже на раннее насыщение hidden-state objective.

## Normalized LM-loss gate

Так как vocabulary expansion меняет число токенов, обычный `NLL/token` нельзя читать изолированно. Поэтому был добавлен режим LM-eval на внешнем JSONL corpus в `scripts/arabic_research_summary.py` и проведен короткий gate:

- eval corpus: тот же `outputs/corpora/arabic-natural-qwen-generator-2500.jsonl`
- split: `2500` docs, `eval_ratio=0.2`, `seed=42`
- eval sample: первые `50` heldout docs
- truncation: `max_length=512`
- models: base Qwen3-0.6B vs saved `natural_512_4ep`

Результат:

| Model | Tokens | NLL/token | NLL/byte | NLL/char |
| --- | ---: | ---: | ---: | ---: |
| `base_source_tokenizer` | `22675` | `3.4407` | `0.4732` | `0.8454` |
| `natural_512_4ep` | `22441` | `3.7973` | `0.5169` | `0.9234` |

Output:

- `outputs/arabic-research-summary-512tok-natural-lm50.json`
- `reports/arabic-token-distillation-512tok-natural-lm50.md`

Интерпретация LM-loss gate: на коротком срезе checkpoint сокращает токены только на `1.03%` из-за `max_length=512` и выбранной подвыборки, но normalized loss ухудшается примерно на `9.2%` по `NLL/byte` и `NLL/char`. Это не отменяет hidden-MSE результата, но показывает, что hidden-state matching сам по себе не гарантирует сохранение causal LM качества.

## Objective ablation: CE-auto и KL-on-logits

После LM-loss красного флага был добавлен CLI-слой `--loss-methods` в `scripts/arabic_token_distillation_smoke.py`. Скрипт теперь явно принимает список training losses и пишет его в `metrics.json`. Это позволило запускать сопоставимые 512-token probes без переписывания `train_loop`.

Проверенные варианты:

- `MSE-on-hiddens` - исходный hidden-only objective;
- `MSE-on-hiddens,CE-auto-weighted` - попытка добавить autoregressive CE с auto scaling;
- `MSE-on-hiddens,KL-on-logits` - попытка стабилизировать распределение logits относительно teacher path.

Hidden-MSE ablation:

| Variant | Weights saved | Epochs | Hidden MSE before | Hidden MSE after | Relative change |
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

Вывод по hidden-MSE: `CE-auto-weighted` в текущей реализации слишком агрессивно ломает representation matching. `KL-on-logits`, наоборот, помогает hidden-MSE: он улучшает 1-epoch hidden-only результат `15.2592 -> 14.7676` и даже лучше 4-epoch hidden-only `15.2278 -> 14.7676`.

Но LM-loss gate для сохраненного `MSE+KL` checkpoint не подтвердил улучшение downstream likelihood:

| Model | Tokens | NLL/token | NLL/byte | NLL/char |
| --- | ---: | ---: | ---: | ---: |
| `base_source_tokenizer` | `22675` | `3.4407` | `0.4732` | `0.8454` |
| `natural_512_4ep_hidden_only` | `22441` | `3.7973` | `0.5169` | `0.9234` |
| `natural_512_1ep_mse_kl` | `22441` | `3.8475` | `0.5237` | `0.9356` |

Output:

- `outputs/arabic-research-summary-512tok-natural-objective-lm50.json`
- `reports/arabic-token-distillation-512tok-natural-objective-lm50.md`

Интерпретация: `KL-on-logits` полезен как representation/logit matching signal, но в текущем невзвешенном виде он не решает LM-loss проблему. Более того, `MSE+KL` чуть хуже hidden-only 4ep по normalized LM loss: `NLL/byte 0.5169 -> 0.5237`, `NLL/char 0.9234 -> 0.9356`.

## Weighted follow-up: early-stop, KL=0.1 и output CE=0.1

После этого были проверены три уточняющие гипотезы:

- сохранить hidden-only 1ep checkpoint и проверить early-stop по LM-loss;
- ослабить KL до `0.1`;
- добавить separate output CE step с весом `0.1` поверх `KL=0.1`.

Hidden-MSE:

| Variant | Weights saved | Epochs | KL weight | Output CE | Hidden MSE after | Relative change |
| --- | --- | ---: | ---: | --- | ---: | ---: |
| `MSE-on-hiddens` | yes | `1` | - | off | `15.2592` | `+9.07%` |
| `MSE-on-hiddens` | yes | `4` | - | off | `15.2278` | `+9.26%` |
| `MSE-on-hiddens + KL-on-logits` | yes | `1` | `1.0` | off | `14.7676` | `+12.00%` |
| `MSE-on-hiddens + KL-on-logits` | yes | `1` | `0.1` | off | `15.1771` | `+9.56%` |
| `MSE-on-hiddens + KL-on-logits + output CE` | yes | `1` | `0.1` | `0.1` | `19.3553` | `-15.34%` |

LM-loss gate:

| Model | Tokens | NLL/token | NLL/byte | NLL/char |
| --- | ---: | ---: | ---: | ---: |
| `base_source_tokenizer` | `22675` | `3.4407` | `0.4732` | `0.8454` |
| `natural_512_1ep_hidden_only` | `22441` | `3.8371` | `0.5223` | `0.9331` |
| `natural_512_4ep_hidden_only` | `22441` | `3.7973` | `0.5169` | `0.9234` |
| `natural_512_1ep_mse_kl` | `22441` | `3.8475` | `0.5237` | `0.9356` |
| `natural_512_1ep_mse_kl0p1` | `22441` | `3.8383` | `0.5224` | `0.9334` |
| `natural_512_1ep_mse_kl0p1_outce0p1` | `22441` | `3.9154` | `0.5329` | `0.9521` |

Output:

- `outputs/qwen3-0.6b-arabic-tokdist-natural-512tok-all-mean-state-1ep-save/metrics.json`
- `outputs/qwen3-0.6b-arabic-tokdist-natural-512tok-all-mean-state-1ep-mse-kl0p1-save/metrics.json`
- `outputs/qwen3-0.6b-arabic-tokdist-natural-512tok-all-mean-state-1ep-mse-kl0p1-outce0p1-save/metrics.json`
- `outputs/arabic-research-summary-512tok-natural-weighted-lm50.json`
- `reports/arabic-token-distillation-512tok-natural-weighted-lm50.md`

Вывод: лучший normalized LM-loss среди extended checkpoints остается у hidden-only 4ep (`NLL/byte 0.5169`, `NLL/char 0.9234`), но он все еще хуже base tokenizer. Лучший hidden-MSE остается у unweighted `MSE+KL` (`14.7676`). Ослабление KL до `0.1` улучшает hidden-MSE относительно hidden-only, но не чинит LM-loss; output CE side-step в текущем виде является отрицательной веткой.

## Интерпретация

По сравнению с 64-token setup абсолютные MSE здесь намного выше, потому что корпус, число токенов и набор контекстов другие. Поэтому напрямую сравнивать `0.6159` из 64-token run и `15.2592` из 512-token natural probe нельзя. Сравнивать нужно внутри одного запуска: before vs after. Внутри этого режима одна эпоха уже дает `9.07%` относительного улучшения, что показывает обучаемость новых embedding-представлений на масштабе 512.

Главный смысл hidden-MSE результата:

- 512 новых арабских токенов можно выбрать автоматически на естественном корпусе;
- расширенный tokenizer дает реальное сокращение длины текста, а не только красивый список слов;
- all-layer mean-state objective остается рабочим на большем масштабе;
- можно безопасно проводить probes без записи больших весов;
- full checkpoint технически реалистичен: 4 эпохи заняли около `46.3` минут и сохранили `model.safetensors` около `2.2G`.

Главный смысл LM-loss результата:

- hidden-MSE improvement и token-count reduction пока не равны article-grade улучшению модели;
- основной риск теперь не в выборе токенов, а в objective: новые embeddings могут стать ближе по hidden states, но ухудшить autoregressive likelihood;
- `KL-on-logits` улучшает hidden-MSE, но не сохраняет normalized LM loss в текущем невзвешенном режиме;
- `KL=0.1` тоже не сохраняет LM loss, хотя дает умеренный hidden-MSE gain;
- `CE-auto-weighted` в текущем режиме не подходит: hidden-MSE уходит хуже исходного before-state;
- separate output CE с весом `0.1` ухудшает hidden-MSE и LM-loss;
- следующая гипотеза должна проверять меньшие веса, learning-rate schedule, anchoring и post-processing output embeddings вместо train-time output CE.

## Следующий шаг к статье

Чтобы довести работу до статьи, следующий этап должен закрыть разрыв между "исследовательский вывод" и "доказательство на более честной постановке".

Рекомендуемый следующий запуск:

1. Сделать weighted objective ablation:
   - `MSE-on-hiddens + 0.01 * KL-on-logits`;
   - `MSE-on-hiddens + 0.001 * KL-on-logits`;
   - `MSE-on-hiddens + 0.1 * MSE-on-logits`;
   - `MSE-on-hiddens + KL-on-logits` с меньшим learning rate, например `5e-5`;
   - `MSE-on-hiddens + embedding_anchor_weight`;
   - output embedding post-processing вместо train-time output CE.

2. Расширить LM-loss gate для лучшего weighted варианта:
   - `50 docs` оставить как быстрый smoke;
   - затем прогнать все `500` heldout docs;
   - считать `NLL/token`, `NLL/byte`, `NLL/char`;
   - отдельно отметить token reduction без truncation и при `max_length=512`.

3. Добавить один промежуточный масштаб `128` или `256` на том же natural corpus:
   - это даст scaling curve `64 -> 128/256 -> 512`;
   - для статьи важнее кривая, чем один большой 512-point.

4. Подключить локально найденные Arabic lm-eval configs:
   - `paper/evals/arabic_leaderboard_light_abcd`;
   - начать с легких задач AlGhafa/Arabic MMLU/ACVA, где можно быстро проверить, нет ли очевидной деградации.

5. Только после этого делать multi-seed:
   - для дорогого 512-run можно начать с `seed=42`;
   - для более дешевого `128` лучше сделать `3` seeds, чтобы получить variance estimate.

## Обновленный исследовательский тезис

После full 512-token natural-corpus checkpoint, objective ablation и LM-loss gate тезис становится честнее и сильнее:

> В локальном Qwen3-0.6B Arabic Token Distillation setup all-layer mean-state objective остается обучаемым не только на 24/64-token шаблонных pilot-корпусах, но и при расширении до 512 арабских multi-piece токенов на более естественном корпусе. Full 4-epoch hidden-only checkpoint дает `9.26%` относительного улучшения hidden MSE при `4.44%` сокращении eval token count. `MSE-on-hiddens + KL-on-logits` улучшает hidden MSE сильнее (`12.00%` за 1 эпоху), но короткий normalized LM-loss gate остается хуже base tokenizer и даже хуже hidden-only 4ep. Early-stop, `KL=0.1` и `KL=0.1 + output-CE=0.1` эту проблему не решили. Поэтому следующий article-grade шаг должен искать более тонкий LM-aware objective, который одновременно удерживает representation fidelity и causal LM quality.
