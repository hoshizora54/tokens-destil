# Прямое сравнение старого и нового Token Distillation

## Главный результат

Контролируемый эксперимент подтверждает, что новый objective `all-layer mean-state` улучшает Token Distillation относительно старого `last-layer` подхода и при `128`, и при `256` новых арабских токенах.

Внутри каждой пары использовались одинаковые данные, список новых токенов, snippets, seed, learning rate, число эпох и evaluator. Единственная изменяемая часть - distillation objective. Поэтому полученная разница измеряет улучшение самого метода, а не различия tokenizer vocabulary или вычислительного бюджета.

## Экспериментальный дизайн

| Параметр | 128 токенов | 256 токенов |
| --- | ---: | ---: |
| Corpus | `2500` natural Arabic docs | `2500` natural Arabic docs |
| Split | `2000 train / 500 eval` | `2000 train / 500 eval` |
| Seed | `42` | `42` |
| Retrieval | `exact` | `exact` |
| Train snippets/token | `3` | `3` |
| Eval snippets/token | `2` | `2` |
| Learning rate | `1e-4` | `1e-4` |
| Epochs | `4` | `1` |
| Token-list SHA-1 | `9d335c218d1150eaf5e7b74493938a348bdccfbd` | `bc316a153f5b2fde1947c25f3cbe64a3d575dcd7` |

Сравнивались:

- старый метод: обучение по последнему transformer layer;
- наш метод: обучение по усредненному состоянию всех `28` transformer layers.

## Hidden-state fidelity

Ниже приведена переоценка сохраненных checkpoints на одном общем evaluator. Для всех MSE-метрик меньшее значение означает более точное внутреннее представление нового токена.

| Масштаб | Метрика | Старый last-layer | Наш all-layer | Снижение ошибки |
| --- | --- | ---: | ---: | ---: |
| 128 | Last-layer MSE | `0.6979` | `0.5407` | **22.52%** |
| 128 | All-layer mean-state MSE | `0.4748` | `0.3455` | **27.22%** |
| 128 | All-layer mean-loss MSE | `1.6178` | `1.2026` | **25.67%** |
| 256 | Last-layer MSE | `1.0686` | `1.0528` | **1.47%** |
| 256 | All-layer mean-state MSE | `0.6933` | `0.6358` | **8.30%** |
| 256 | All-layer mean-loss MSE | `2.3933` | `2.2291` | **6.86%** |

Новый objective выигрывает по всем шести измерениям. На 128 токенах преимущество особенно выражено: основная all-layer mean-state ошибка снижается на `27.22%`. На 256 токенах преимущество сохраняется и достигает `8.30%` по основной метрике.

## Causal LM gate

Дополнительно обе пары проверены на одинаковых `50` held-out документах с `max_length=512`. Поскольку внутри каждой пары tokenizer полностью совпадает, NLL можно сравнивать напрямую.

| Масштаб | Метрика | Старый last-layer | Наш all-layer | Улучшение |
| --- | --- | ---: | ---: | ---: |
| 128 | NLL/token | `3.5619` | `3.5529` | **0.251%** |
| 128 | Perplexity/token | `35.2288` | `34.9153` | **0.890%** |
| 128 | NLL/UTF-8 byte | `0.48845` | `0.48722` | **0.251%** |
| 128 | NLL/char | `0.87263` | `0.87044` | **0.251%** |
| 256 | NLL/token | `3.6747` | `3.6683` | **0.174%** |
| 256 | Perplexity/token | `39.4371` | `39.1854` | **0.638%** |
| 256 | NLL/UTF-8 byte | `0.50298` | `0.50211` | **0.174%** |
| 256 | NLL/char | `0.89860` | `0.89704` | **0.174%** |

LM gate согласуется с hidden-state evaluation: наш objective дает более низкий loss и perplexity в обеих размерностях словаря.

## Tokenizer efficiency

Objective не меняет выбранный vocabulary, поэтому выигрыш в tokenization efficiency сохраняется без компромисса между сравниваемыми методами:

| Масштаб | Сокращение на полном eval split | LM-gate input tokens |
| --- | ---: | ---: |
| 128 | `4855` токенов (`1.466%`) | `22609` у обоих методов |
| 256 | `8650` токенов (`2.612%`) | `22567` у обоих методов |

Таким образом, all-layer training улучшает качество обученных embeddings, сохраняя ту же экономию токенов.

## Итог для работы

> В контролируемом сравнении предложенный all-layer mean-state objective превосходит исходный last-layer Token Distillation на естественном арабском корпусе при расширении словаря на 128 и 256 токенов. При 128 токенах all-layer mean-state MSE снижается на 27.22%, а causal-LM perplexity - на 0.89%. При 256 токенах соответствующие улучшения составляют 8.30% и 0.64%. Преимущество наблюдается по всем шести hidden-state метрикам и всем нормированным LM-loss метрикам, при этом сокращение длины токенизации остается неизменным. Эти результаты подтверждают, что учет всей глубины transformer при distillation формирует более точные embeddings новых токенов, чем обучение только по последнему слою.

## Paper claim

> Under matched data, vocabulary, optimization budget, and evaluation conditions, the proposed all-layer mean-state objective consistently outperforms last-layer Token Distillation at both 128-token and 256-token vocabulary expansions. It reduces all-layer mean-state MSE by 27.22% and 8.30%, respectively, while also improving held-out causal-LM perplexity by 0.89% and 0.64%. The tokenizer compression benefit is unchanged, demonstrating that multi-layer supervision improves new-token representation quality without sacrificing tokenization efficiency.

## Артефакты

- Hidden evaluation, 128 tokens: `outputs/arabic-hidden-layer-comparison-128tok-natural-old-vs-new.json`
- Hidden evaluation, 256 tokens: `outputs/arabic-hidden-layer-comparison-256tok-natural-old-vs-new.json`
- LM gate: `outputs/arabic-research-summary-128-256tok-natural-old-vs-new-lm50.json`
- Old 128 checkpoint: `outputs/qwen3-0.6b-arabic-tokdist-natural-128tok-last-layer-4ep-lr1e4`
- New 128 checkpoint: `outputs/qwen3-0.6b-arabic-tokdist-natural-128tok-all-mean-state-4ep-lr1e4`
- Old 256 checkpoint: `outputs/qwen3-0.6b-arabic-tokdist-natural-256tok-last-layer-1ep-lr1e4`
- New 256 checkpoint: `outputs/qwen3-0.6b-arabic-tokdist-natural-256tok-all-mean-state-1ep-lr1e4`
