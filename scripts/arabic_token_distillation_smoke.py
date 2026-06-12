from __future__ import annotations

import argparse
import copy
import json
import random
import re
import sys
import time
from collections import Counter
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "token_distillation"))

from token_distillation.ahocorasick import collect_snippets_with_patterns_from_dataset, map_int_seq_to_str
from token_distillation.tokdist import (
    TextDataSource,
    TokenDistillation,
    build_snippets_for_tokens_from_texts,
    extend_pretrained_with_tokens_and_embeddings,
    save_model_and_tokenizer,
    select_torch_device,
)
from token_distillation.train_loop import (
    collate_fn,
    hidden_state_distillation_loss,
    resolve_hidden_layer_indices,
    train_embeddings,
    transform_input_token_format,
)
from token_distillation.utils import get_new_phrase_tokenized_ids


VALID_LOSS_METHODS = {"MSE-on-hiddens", "MSE-on-logits", "KL-on-logits", "CE", "CE-auto-weighted"}


TRAIN_TEXTS = [
    "تعمل المدينة على تحسين التعليم والصحة والنقل العام من أجل التنمية المستدامة.",
    "يركز المعلمون في المدرسة على القراءة والكتابة واللغة العربية كل صباح.",
    "تحتاج المستشفى إلى أطباء وممرضين ومعدات حديثة لخدمة المرضى في المدينة.",
    "يساعد الاقتصاد المحلي على خلق فرص عمل جديدة للشباب في المنطقة.",
    "تدعم الجامعة البحث العلمي وتطوير التقنية والابتكار في المجتمع.",
    "تؤكد الحكومة أهمية الثقافة والمعرفة والحوار بين المواطنين.",
    "تستثمر المدينة في الطاقة النظيفة والمياه والحدائق العامة.",
    "يعتمد الطلاب على التعليم الجيد لفهم العلوم والرياضيات والتاريخ.",
    "تعمل المستشفى مع الجامعة لتحسين الرعاية الصحية والتدريب الطبي.",
    "يرتبط الاقتصاد بالتجارة والصناعة والزراعة والخدمات الرقمية.",
    "تساعد الثقافة العربية على حفظ الذاكرة والهوية والفنون الشعبية.",
    "تحتاج التنمية إلى تعاون بين المدرسة والجامعة والمستشفى والبلدية.",
    "تستخدم المدينة البيانات لتحسين النقل وتقليل الازدحام في الشوارع.",
    "يشجع التعليم المستمر المواطنين على اكتساب مهارات جديدة.",
    "تدعم المستشفى حملات الوقاية والصحة العامة في الأحياء.",
    "يساهم الاقتصاد الأخضر في حماية البيئة وتوفير الطاقة.",
    "تنظم الجامعة ورشات عن اللغة العربية والبحث والكتابة الأكاديمية.",
    "تجمع الثقافة بين الموسيقى والشعر والمسرح والكتب القديمة.",
    "ترتبط التنمية المستدامة بالمياه والطاقة والتعليم والصحة.",
    "تعمل المدينة على بناء مكتبات وحدائق ومراكز ثقافية جديدة.",
]

EVAL_TEXTS = [
    "تحتاج المدينة إلى تعليم قوي ومستشفى قريبة واقتصاد متنوع.",
    "ترتبط التنمية المستدامة بالثقافة والصحة والطاقة النظيفة.",
    "تساعد الجامعة المدرسة على تطوير مناهج اللغة العربية.",
    "يدعم الاقتصاد المحلي فرص العمل ويزيد جودة الخدمات.",
    "تحافظ الثقافة على تاريخ المدينة وتفتح باب الحوار.",
    "تستخدم المستشفى التقنية الحديثة لتحسين العلاج والرعاية.",
]

EXPANSION_TERMS = [
    "المستشفى",
    "الصحة",
    "الثقافة",
    "التعليم",
    "الجامعة",
    "المدينة",
    "الاقتصاد",
    "التنمية",
    "الطاقة",
    "التقنية",
    "المعرفة",
    "العربية",
    "الحكومة",
    "المجتمع",
    "المواطنين",
    "البيانات",
    "البحث",
    "العلمي",
    "الابتكار",
    "البيئة",
    "المياه",
    "النقل",
    "المدرسة",
    "الطلاب",
    "الرعاية",
    "العلاج",
    "التجارة",
    "الصناعة",
    "الزراعة",
    "الخدمات",
    "الرقمية",
    "المكتبات",
    "الحدائق",
    "الوقاية",
    "المستدامة",
    "الأكاديمية",
    "الرياضيات",
    "التاريخ",
    "الموسيقى",
    "المسرح",
    "الشعر",
    "الكتب",
    "الأحياء",
    "الشوارع",
    "الأطباء",
    "الممرضين",
    "المرضى",
    "التدريب",
    "الطبي",
]

EXTRA_EXPANSION_TERMS = [
    "التكنولوجيا",
    "المعلومات",
    "الاتصالات",
    "الصحافة",
    "الإعلام",
    "القانون",
    "العدالة",
    "السياسة",
    "الديمقراطية",
    "الانتخابات",
    "البرلمان",
    "البلدية",
    "السياحة",
    "التراث",
    "المتاحف",
    "المخطوطات",
    "الترجمة",
    "القواميس",
    "النحو",
    "البلاغة",
    "الفلسفة",
    "الهندسة",
    "الفيزياء",
    "الكيمياء",
    "الجغرافيا",
    "الفلك",
    "الفضاء",
    "الذكاء",
    "الاصطناعي",
    "الحوسبة",
    "البرمجيات",
    "الشبكات",
    "الأمن",
    "السيبراني",
    "المستشفيات",
    "الأدوية",
    "الصيدلة",
    "التشخيص",
    "الجراحة",
    "التطعيم",
    "التغذية",
    "التمريض",
    "الطفولة",
    "الشباب",
    "النساء",
    "الفقراء",
    "الهجرة",
    "اللاجئين",
    "السلام",
    "الأزمات",
    "الكوارث",
    "المناخ",
    "الصحاري",
    "البحار",
    "الأنهار",
    "الغابات",
    "النفايات",
    "التدوير",
    "التمويل",
    "المصارف",
    "الأسواق",
    "الاستثمار",
    "الصادرات",
    "الواردات",
    "اللوجستية",
    "السكك",
    "المطارات",
    "الموانئ",
    "القطارات",
    "الحافلات",
    "المنازل",
    "الإسكان",
    "الكهرباء",
    "الإنترنت",
    "الهاتف",
    "الأجهزة",
    "الروبوتات",
    "الزلازل",
]

ARABIC_WORD_RE = re.compile(r"[\u0621-\u064A\u0671-\u06D3\u06FA-\u06FF][\u0621-\u064A\u0671-\u06D3\u06FA-\u06FF\u064B-\u065F\u0670]*")
ARABIC_LETTER_RE = re.compile(r"[\u0621-\u064A\u0671-\u06D3\u06FA-\u06FF]")
SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!؟?])\s+")
WHITESPACE_RE = re.compile(r"\s+")


def default_model_path() -> str:
    snapshots_dir = Path.home() / ".cache/huggingface/hub/models--Qwen--Qwen3-0.6B/snapshots"
    if snapshots_dir.exists():
        snapshots = sorted(path for path in snapshots_dir.iterdir() if path.is_dir())
        if snapshots:
            return str(snapshots[-1])
    return "Qwen/Qwen3-0.6B"


def parse_tokens(value: str | None) -> list[str] | None:
    if not value:
        return None
    return [token.strip() if token.startswith(" ") else f" {token.strip()}" for token in value.split(",") if token.strip()]


def candidate_counts(texts: list[str]) -> Counter[str]:
    counts: Counter[str] = Counter()
    for text in texts:
        for word in ARABIC_WORD_RE.findall(text):
            counts[f" {word}"] += 1
    return counts


def normalize_text(text: str) -> str:
    return WHITESPACE_RE.sub(" ", text).strip()


def arabic_char_count(text: str) -> int:
    return sum(len(match.group(0)) for match in ARABIC_WORD_RE.finditer(text))


def arabic_letter_count(text: str) -> int:
    return len(ARABIC_LETTER_RE.findall(text))


def load_corpus_file(path: Path, text_field: str, max_docs: int | None, min_arabic_chars: int) -> list[str]:
    texts: list[str] = []
    if path.suffix == ".jsonl":
        with path.open(encoding="utf-8") as handle:
            for line in handle:
                line = line.strip()
                if not line:
                    continue
                payload = json.loads(line)
                if text_field not in payload:
                    raise KeyError(f"Missing text field {text_field!r} in {path}")
                text = normalize_text(str(payload[text_field]))
                if arabic_char_count(text) >= min_arabic_chars:
                    texts.append(text)
                if max_docs is not None and len(texts) >= max_docs:
                    break
    else:
        raw_text = path.read_text(encoding="utf-8")
        parts = raw_text.split("\n\n") if "\n\n" in raw_text else raw_text.splitlines()
        for part in parts:
            text = normalize_text(part)
            if arabic_char_count(text) >= min_arabic_chars:
                texts.append(text)
            if max_docs is not None and len(texts) >= max_docs:
                break
    if not texts:
        raise RuntimeError(f"No usable Arabic texts loaded from {path}")
    return texts


def split_external_corpus(
    texts: list[str],
    eval_ratio: float,
    seed: int,
    max_train_docs: int | None,
    max_eval_docs: int | None,
) -> tuple[list[str], list[str]]:
    if not 0.0 < eval_ratio < 1.0:
        raise ValueError("--corpus-file-eval-ratio must be between 0 and 1")
    shuffled = list(texts)
    random.Random(seed).shuffle(shuffled)
    eval_count = max(1, int(round(len(shuffled) * eval_ratio)))
    eval_texts = shuffled[:eval_count]
    train_texts = shuffled[eval_count:]
    if max_train_docs is not None:
        train_texts = train_texts[:max_train_docs]
    if max_eval_docs is not None:
        eval_texts = eval_texts[:max_eval_docs]
    if not train_texts or not eval_texts:
        raise RuntimeError("External corpus split produced empty train or eval texts")
    return train_texts, eval_texts


def resolve_corpus_texts(
    corpus_mode: str,
    corpus_file: str | None,
    corpus_text_field: str,
    corpus_file_max_docs: int | None,
    corpus_file_eval_ratio: float,
    corpus_file_max_train_docs: int | None,
    corpus_file_max_eval_docs: int | None,
    corpus_file_min_arabic_chars: int,
    seed: int,
) -> tuple[list[str], list[str], list[str] | None]:
    if corpus_file:
        texts = load_corpus_file(
            Path(corpus_file),
            text_field=corpus_text_field,
            max_docs=corpus_file_max_docs,
            min_arabic_chars=corpus_file_min_arabic_chars,
        )
        train_texts, eval_texts = split_external_corpus(
            texts,
            eval_ratio=corpus_file_eval_ratio,
            seed=seed,
            max_train_docs=corpus_file_max_train_docs,
            max_eval_docs=corpus_file_max_eval_docs,
        )
        return train_texts, eval_texts, None

    train_texts, eval_texts = corpus_texts_for_mode(corpus_mode)
    return train_texts, eval_texts, expansion_terms_for_mode(corpus_mode)


def _expanded_corpus_texts_for_terms(terms: list[str]) -> tuple[list[str], list[str]]:
    train_texts = list(TRAIN_TEXTS)
    eval_texts = list(EVAL_TEXTS)
    for term in terms:
        train_texts.extend(
            [
                f"تشرح المبادرة كيف يدعم {term} التخطيط المحلي وتحسين جودة الحياة.",
                f"يناقش الفريق أثر {term} في المجتمع مع أمثلة من المدينة والجامعة.",
                f"تجمع التقارير بيانات عن {term} لمتابعة التقدم واتخاذ قرارات دقيقة.",
                f"تساعد برامج التدريب على تطوير {term} وربطه بالخدمات العامة.",
            ]
        )
        eval_texts.extend(
            [
                f"يركز التقرير الجديد على {term} ودوره في تحسين الخدمات.",
                f"تحتاج المدينة إلى خطة واضحة من أجل {term} ونتائج قابلة للقياس.",
            ]
        )
    return train_texts, eval_texts


def expansion_terms_for_mode(corpus_mode: str) -> list[str] | None:
    if corpus_mode == "expanded":
        return list(EXPANSION_TERMS)
    if corpus_mode == "expanded_large":
        return list(EXPANSION_TERMS) + list(EXTRA_EXPANSION_TERMS)
    if corpus_mode == "base":
        return None
    raise ValueError(f"Unknown corpus mode: {corpus_mode}")


def corpus_texts_for_mode(corpus_mode: str) -> tuple[list[str], list[str]]:
    terms = expansion_terms_for_mode(corpus_mode)
    if terms is None:
        return list(TRAIN_TEXTS), list(EVAL_TEXTS)
    return _expanded_corpus_texts_for_terms(terms)


def expanded_corpus_texts() -> tuple[list[str], list[str]]:
    return _expanded_corpus_texts_for_terms(EXPANSION_TERMS)


def expanded_large_corpus_texts() -> tuple[list[str], list[str]]:
    return _expanded_corpus_texts_for_terms(EXPANSION_TERMS + EXTRA_EXPANSION_TERMS)


def choose_arabic_tokens(
    tokenizer,
    model_path: str,
    train_texts: list[str],
    eval_texts: list[str],
    max_tokens: int,
    train_snippets: int,
    eval_snippets: int,
    min_pieces: int,
    min_arabic_letters: int,
    candidate_pool: list[str] | None,
) -> list[str]:
    train_counts = candidate_counts(train_texts)
    eval_counts = candidate_counts(eval_texts)
    candidates: list[tuple[int, int, str]] = []
    tokens = candidate_pool or list(train_counts.keys())
    for token in tokens:
        if arabic_letter_count(token) < min_arabic_letters:
            continue
        count = train_counts[token]
        if count < train_snippets or eval_counts[token] < eval_snippets:
            continue
        pieces = get_new_phrase_tokenized_ids(token, tokenizer, model_path)
        if len(pieces) >= min_pieces:
            candidates.append((count, len(pieces), token))
    candidates.sort(reverse=True)
    return [token for _, _, token in candidates[:max_tokens]]


def filter_todo(todo_tokens: list[tuple[str, int]], skipped: list[tuple[str, int, int]]) -> list[tuple[str, int]]:
    skipped_ids = {token_id for _, token_id, _ in skipped}
    return [item for item in todo_tokens if item[1] not in skipped_ids]


def semantic_text_chunks(texts: list[str], tokenizer, max_tokens: int) -> list[str]:
    chunks: list[str] = []
    for text in texts:
        sentences = [part.strip() for part in SENTENCE_SPLIT_RE.split(text) if part.strip()]
        if not sentences:
            continue
        current: list[str] = []
        for sentence in sentences:
            candidate = " ".join(current + [sentence])
            candidate_len = len(tokenizer(candidate, add_special_tokens=False)["input_ids"])
            if current and candidate_len > max_tokens:
                chunks.append(" ".join(current))
                current = [sentence]
            else:
                current.append(sentence)
        if current:
            chunks.append(" ".join(current))
    return chunks


def crop_tokens_around_pattern(tokens: list[int], pattern_start_idx: int, pattern_len: int, max_len: int) -> list[int]:
    if len(tokens) <= max_len:
        return list(tokens)
    if pattern_len > max_len:
        return []
    free = max_len - pattern_len
    before = min(pattern_start_idx, free // 2)
    after = min(len(tokens) - pattern_start_idx - pattern_len, free - before)
    start = pattern_start_idx - before
    end = pattern_start_idx + pattern_len + after
    return tokens[start:end]


def normalized_mean_embedding(token_ids: list[int], embedding_weight: torch.Tensor) -> torch.Tensor:
    valid_ids = [token_id for token_id in token_ids if 0 <= token_id < embedding_weight.size(0)]
    if not valid_ids:
        return torch.zeros(embedding_weight.size(1), dtype=torch.float32)
    ids = torch.tensor(valid_ids, dtype=torch.long, device=embedding_weight.device)
    vec = embedding_weight.index_select(0, ids).float().mean(dim=0)
    return torch.nn.functional.normalize(vec, dim=0)


def mmr_select_token_sequences(
    candidates: list[list[int]],
    phrase_ids: list[int],
    embedding_weight: torch.Tensor,
    k: int,
    alpha: float,
) -> list[list[int]]:
    if len(candidates) <= k:
        return candidates[:k]

    candidate_vecs = torch.stack([normalized_mean_embedding(candidate, embedding_weight) for candidate in candidates])
    phrase_vec = normalized_mean_embedding(phrase_ids, embedding_weight)
    relevance = torch.mv(candidate_vecs, phrase_vec)

    selected: list[int] = []
    available = list(range(len(candidates)))
    for _ in range(k):
        available_vecs = candidate_vecs[available]
        scores = alpha * relevance[available]
        if selected:
            selected_vecs = candidate_vecs[selected]
            diversity = torch.mm(available_vecs, selected_vecs.T).max(dim=1).values
            scores = scores - (1.0 - alpha) * diversity
        best_local_idx = int(torch.argmax(scores).item())
        selected.append(available.pop(best_local_idx))

    return [candidates[index] for index in selected]


def split_mixed_snippet_counts(snippets_per_token: int, exact_ratio: float) -> tuple[int, int]:
    if snippets_per_token <= 0:
        raise ValueError("snippets_per_token must be positive")
    if not 0.0 <= exact_ratio <= 1.0:
        raise ValueError("mixed exact ratio must be between 0 and 1")
    if snippets_per_token == 1:
        return 1, 0

    exact_count = int(snippets_per_token * exact_ratio)
    if exact_ratio > 0.0:
        exact_count = max(1, exact_count)
    if exact_ratio < 1.0:
        exact_count = min(snippets_per_token - 1, exact_count)
    semantic_count = snippets_per_token - exact_count
    return exact_count, semantic_count


def snippets_by_phrase(
    phrase_ids_list: list[torch.Tensor],
    snippets_list: list[list[torch.Tensor]],
) -> dict[tuple[int, ...], tuple[torch.Tensor, list[torch.Tensor]]]:
    return {tuple(ids.tolist()): (ids, snippets) for ids, snippets in zip(phrase_ids_list, snippets_list)}


def dedupe_snippets(snippets: list[torch.Tensor]) -> list[torch.Tensor]:
    deduped: list[torch.Tensor] = []
    seen: set[tuple[int, ...]] = set()
    for snippet in snippets:
        key = tuple(snippet.tolist())
        if key in seen:
            continue
        seen.add(key)
        deduped.append(snippet)
    return deduped


def build_mixed_snippets_for_tokens_from_texts(
    model_path: str,
    source_tokenizer,
    todo_tokens: list[tuple[str, int]],
    semantic_snippet_len: int,
    exact_snippet_len: int,
    snippets_per_token: int,
    dataset_cfg: TextDataSource,
    embedding_weight: torch.Tensor,
    candidates_per_token: int,
    mmr_alpha: float,
    min_snippet_tokens: int,
    exact_ratio: float,
    duplicate_strategy: str,
):
    exact_count, semantic_count = split_mixed_snippet_counts(snippets_per_token, exact_ratio)
    if duplicate_strategy not in {"keep", "drop", "semantic_topup"}:
        raise ValueError("duplicate_strategy must be one of: keep, drop, semantic_topup")
    exact_request_count = exact_count
    semantic_request_count = semantic_count
    if duplicate_strategy == "semantic_topup":
        semantic_request_count = max(semantic_count, snippets_per_token)
    print(
        "[arabic-smoke] mixed retrieval: "
        f"exact={exact_count} x len {exact_snippet_len}, "
        f"semantic_mmr={semantic_count} x len {semantic_snippet_len}, "
        f"duplicate_strategy={duplicate_strategy}"
    )

    exact_by_phrase: dict[tuple[int, ...], tuple[torch.Tensor, list[torch.Tensor]]] = {}
    exact_skipped: list[tuple[str, int, int]] = []
    if exact_count:
        exact_phrase_ids, exact_snippets, exact_skipped = build_snippets_for_tokens_from_texts(
            model_path,
            source_tokenizer,
            todo_tokens,
            snippet_len=exact_snippet_len,
            snippets_per_token=exact_request_count,
            dataset_cfg=dataset_cfg,
        )
        exact_by_phrase = snippets_by_phrase(exact_phrase_ids, exact_snippets)

    semantic_by_phrase: dict[tuple[int, ...], tuple[torch.Tensor, list[torch.Tensor]]] = {}
    semantic_skipped: list[tuple[str, int, int]] = []
    if semantic_count:
        semantic_phrase_ids, semantic_snippets, semantic_skipped = build_semantic_mmr_snippets_for_tokens_from_texts(
            model_path,
            source_tokenizer,
            todo_tokens,
            snippet_len=semantic_snippet_len,
            snippets_per_token=semantic_request_count,
            dataset_cfg=dataset_cfg,
            embedding_weight=embedding_weight,
            candidates_per_token=candidates_per_token,
            mmr_alpha=mmr_alpha,
            min_snippet_tokens=min_snippet_tokens,
        )
        semantic_by_phrase = snippets_by_phrase(semantic_phrase_ids, semantic_snippets)

    exact_skipped_ids = {token_id for _, token_id, _ in exact_skipped}
    semantic_skipped_ids = {token_id for _, token_id, _ in semantic_skipped}
    new_phrases_ids_list: list[torch.Tensor] = []
    new_phrases_snippets_ids_list: list[list[torch.Tensor]] = []
    skipped: list[tuple[str, int, int]] = []

    for token, token_id in todo_tokens:
        phrase_ids = torch.as_tensor(get_new_phrase_tokenized_ids(token, source_tokenizer, model_path), dtype=torch.long)
        key = tuple(phrase_ids.tolist())
        snippets: list[torch.Tensor] = []

        if exact_count:
            exact_payload = exact_by_phrase.get(key)
            if token_id in exact_skipped_ids or exact_payload is None:
                skipped.append((token, token_id, 0))
                continue
            snippets.extend(exact_payload[1][:exact_count])

        if semantic_count:
            semantic_payload = semantic_by_phrase.get(key)
            if token_id in semantic_skipped_ids or semantic_payload is None:
                skipped.append((token, token_id, len(snippets)))
                continue
            snippets.extend(semantic_payload[1][:semantic_count])

        if duplicate_strategy == "semantic_topup":
            usable_snippets = dedupe_snippets(snippets)
            exact_payload = exact_by_phrase.get(key)
            semantic_payload = semantic_by_phrase.get(key)
            topup_candidates: list[torch.Tensor] = []
            if exact_payload is not None:
                topup_candidates.extend(exact_payload[1][exact_count:])
            if semantic_payload is not None:
                topup_candidates.extend(semantic_payload[1][semantic_count:])
            usable_snippets = dedupe_snippets(usable_snippets + topup_candidates)
        elif duplicate_strategy == "drop":
            usable_snippets = dedupe_snippets(snippets)
        else:
            deduped_snippets = dedupe_snippets(snippets)
            usable_snippets = deduped_snippets if len(deduped_snippets) >= snippets_per_token else snippets
        if len(usable_snippets) < snippets_per_token:
            skipped.append((token, token_id, len(usable_snippets)))
            continue

        new_phrases_ids_list.append(phrase_ids)
        new_phrases_snippets_ids_list.append(usable_snippets[:snippets_per_token])

    token_id_to_token = {tid: token for token, tid in todo_tokens}
    for token, token_id in todo_tokens[:5]:
        phrase_ids = torch.as_tensor(get_new_phrase_tokenized_ids(token, source_tokenizer, model_path), dtype=torch.long)
        try:
            idx = next(i for i, ids in enumerate(new_phrases_ids_list) if tuple(ids.tolist()) == tuple(phrase_ids.tolist()))
        except StopIteration:
            continue
        print(f"[tokdist] Mixed snippets for token {token_id_to_token[token_id]!r}:")
        for snippet_ids in new_phrases_snippets_ids_list[idx][:10]:
            decoded = source_tokenizer.decode(snippet_ids, skip_special_tokens=False, clean_up_tokenization_spaces=False)
            print(f"           - {decoded!r}")

    return new_phrases_ids_list, new_phrases_snippets_ids_list, skipped


def build_semantic_mmr_snippets_for_tokens_from_texts(
    model_path: str,
    source_tokenizer,
    todo_tokens: list[tuple[str, int]],
    snippet_len: int,
    snippets_per_token: int,
    dataset_cfg: TextDataSource,
    embedding_weight: torch.Tensor,
    candidates_per_token: int,
    mmr_alpha: float,
    min_snippet_tokens: int,
):
    source_tokenizer_fast = AutoTokenizer.from_pretrained(model_path, use_fast=True)
    patterns_ids = [get_new_phrase_tokenized_ids(t[0], source_tokenizer, model_path) for t in todo_tokens]
    max_docs = dataset_cfg.max_docs or len(dataset_cfg.texts)
    raw_texts = list(dataset_cfg.texts)[:max_docs]
    chunks = semantic_text_chunks(raw_texts, source_tokenizer_fast, max_tokens=snippet_len)
    tokenized_chunks = [
        source_tokenizer_fast(chunk, truncation=False, padding=False, add_special_tokens=False)["input_ids"]
        for chunk in chunks
    ]
    tokenized_chunks = [tokens for tokens in tokenized_chunks if tokens]
    print(
        "[arabic-smoke] semantic_mmr retrieval: "
        f"docs={len(raw_texts)}, chunks={len(tokenized_chunks)}, "
        f"snippet_len={snippet_len}, candidates_per_token={candidates_per_token}, alpha={mmr_alpha}"
    )

    collected = collect_snippets_with_patterns_from_dataset(
        patterns_ids,
        source_tokenizer_fast,
        tokenized_chunks,
        max_docs=len(tokenized_chunks),
        offset_before=snippet_len,
        offset_after=snippet_len,
        max_necessary_samples=max(candidates_per_token, snippets_per_token * 2),
    )

    bos = source_tokenizer.bos_token_id or source_tokenizer.cls_token_id
    bos_prefix = [bos] if bos is not None else []
    new_phrases_ids: dict[int, torch.Tensor] = {}
    new_phrases_snippets_ids: dict[int, list[torch.Tensor]] = {}
    skipped: list[tuple[str, int, int]] = []

    for token, token_id in todo_tokens:
        phrase_ids = list(get_new_phrase_tokenized_ids(token, source_tokenizer, model_path))
        snippets = collected.get(map_int_seq_to_str(phrase_ids), [])
        candidates: list[list[int]] = []
        seen: set[tuple[int, ...]] = set()
        for snippet_tokens, pattern_start_idx in snippets:
            cropped = crop_tokens_around_pattern(
                list(snippet_tokens),
                pattern_start_idx=pattern_start_idx,
                pattern_len=len(phrase_ids),
                max_len=snippet_len,
            )
            if len(cropped) < max(len(phrase_ids), min_snippet_tokens):
                continue
            key = tuple(cropped)
            if key in seen:
                continue
            seen.add(key)
            candidates.append(cropped)

        selected = mmr_select_token_sequences(
            candidates,
            phrase_ids,
            embedding_weight=embedding_weight,
            k=snippets_per_token,
            alpha=mmr_alpha,
        )
        if len(selected) < snippets_per_token:
            skipped.append((token, token_id, len(selected)))
            continue
        new_phrases_ids[token_id] = torch.tensor(phrase_ids)
        new_phrases_snippets_ids[token_id] = [torch.tensor(bos_prefix + snippet) for snippet in selected]

    token_id_to_token = {tid: token for token, tid in todo_tokens}
    for token_id in list(new_phrases_snippets_ids.keys())[:5]:
        token = token_id_to_token[token_id]
        print(f"[tokdist] Semantic MMR snippets for token {token!r}:")
        for snippet_ids in new_phrases_snippets_ids[token_id][:10]:
            decoded = source_tokenizer.decode(snippet_ids, skip_special_tokens=False, clean_up_tokenization_spaces=False)
            print(f"           - {decoded!r}")

    new_phrases_ids_list: list[torch.Tensor] = []
    new_phrases_snippets_ids_list: list[list[torch.Tensor]] = []
    for token_id in new_phrases_ids.keys():
        new_phrases_ids_list.append(new_phrases_ids[token_id])
        new_phrases_snippets_ids_list.append(new_phrases_snippets_ids[token_id])

    return new_phrases_ids_list, new_phrases_snippets_ids_list, skipped


def build_text_snippets(
    retrieval_mode: str,
    model_path: str,
    source_tokenizer,
    todo_tokens: list[tuple[str, int]],
    snippet_len: int,
    snippets_per_token: int,
    texts: list[str],
    embedding_weight: torch.Tensor | None,
    semantic_candidates: int,
    semantic_alpha: float,
    semantic_min_tokens: int,
    mixed_exact_ratio: float,
    mixed_exact_snippet_len: int | None,
    mixed_duplicate_strategy: str,
):
    dataset_cfg = TextDataSource(texts)
    if retrieval_mode == "exact":
        return build_snippets_for_tokens_from_texts(
            model_path,
            source_tokenizer,
            todo_tokens,
            snippet_len=snippet_len,
            snippets_per_token=snippets_per_token,
            dataset_cfg=dataset_cfg,
        )
    if retrieval_mode == "semantic_mmr":
        if embedding_weight is None:
            raise ValueError("semantic_mmr retrieval requires embedding_weight")
        return build_semantic_mmr_snippets_for_tokens_from_texts(
            model_path,
            source_tokenizer,
            todo_tokens,
            snippet_len=snippet_len,
            snippets_per_token=snippets_per_token,
            dataset_cfg=dataset_cfg,
            embedding_weight=embedding_weight,
            candidates_per_token=semantic_candidates,
            mmr_alpha=semantic_alpha,
            min_snippet_tokens=semantic_min_tokens,
        )
    if retrieval_mode == "mixed":
        if embedding_weight is None:
            raise ValueError("mixed retrieval requires embedding_weight")
        exact_snippet_len = mixed_exact_snippet_len or min(snippet_len, 10)
        return build_mixed_snippets_for_tokens_from_texts(
            model_path,
            source_tokenizer,
            todo_tokens,
            semantic_snippet_len=snippet_len,
            exact_snippet_len=exact_snippet_len,
            snippets_per_token=snippets_per_token,
            dataset_cfg=dataset_cfg,
            embedding_weight=embedding_weight,
            candidates_per_token=semantic_candidates,
            mmr_alpha=semantic_alpha,
            min_snippet_tokens=semantic_min_tokens,
            exact_ratio=mixed_exact_ratio,
            duplicate_strategy=mixed_duplicate_strategy,
        )
    raise ValueError(f"Unknown retrieval mode: {retrieval_mode}")


def load_extended_model(out_path: Path, device: str, attn_impl: str | None):
    kwargs = {"device_map": device if device.startswith("cuda") else "cpu", "dtype": torch.float32}
    if attn_impl:
        kwargs["attn_implementation"] = attn_impl
    model = AutoModelForCausalLM.from_pretrained(out_path, **kwargs)
    if not device.startswith("cuda") and device != "cpu":
        model.to(device)
    tokenizer = AutoTokenizer.from_pretrained(out_path)
    return model, tokenizer


@torch.no_grad()
def evaluate_hidden_mse(
    model,
    tokenizer,
    tokenized_texts,
    phrase_to_new_id: dict[tuple[int, ...], int],
    assigned_new_phrases: list[tuple[int, ...]],
    target_layer: int,
    hidden_layers,
    hidden_aggregation: str,
    batch_size: int,
) -> tuple[float, list[int]]:
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id
    rows = transform_input_token_format(
        tokenized_texts=tokenized_texts,
        new_phrase_to_new_id=phrase_to_new_id,
        pad_token_id=tokenizer.pad_token_id,
        assigned_new_phrases=assigned_new_phrases,
    )
    device = model.device
    model.eval()
    losses: list[float] = []
    selected_layer_indices: list[int] | None = None
    for start in range(0, len(rows), batch_size):
        batch = collate_fn(rows[start : start + batch_size], pad_id=tokenizer.pad_token_id)
        merged_seq = batch["merged_seq"].to(device)
        original_seq = batch["original_seq"].to(device)
        mask = batch["unmerged_to_merged_mask"].to(device)

        merged_out = model(merged_seq, output_hidden_states=True)
        original_out = model(original_seq, output_hidden_states=True)
        if selected_layer_indices is None:
            selected_layer_indices = resolve_hidden_layer_indices(
                merged_out.hidden_states,
                target_layer=target_layer,
                hidden_layers=hidden_layers,
            )
        loss = hidden_state_distillation_loss(
            merged_out.hidden_states,
            original_out.hidden_states,
            merged_seq,
            mask,
            tokenizer.pad_token_id,
            target_layer=target_layer,
            hidden_layers=hidden_layers,
            hidden_aggregation=hidden_aggregation,
        )
        losses.append(loss.item())
    return sum(losses) / len(losses), selected_layer_indices or []


def tokenization_stats(source_tokenizer, extended_tokenizer, eval_texts: list[str]) -> dict[str, float]:
    source_counts = [len(source_tokenizer(text, add_special_tokens=False)["input_ids"]) for text in eval_texts]
    extended_counts = [len(extended_tokenizer(text, add_special_tokens=False)["input_ids"]) for text in eval_texts]
    source_total = sum(source_counts)
    extended_total = sum(extended_counts)
    return {
        "source_eval_tokens": source_total,
        "extended_eval_tokens": extended_total,
        "token_reduction": source_total - extended_total,
        "token_reduction_pct": (source_total - extended_total) / source_total if source_total else 0.0,
    }


def parse_loss_methods(raw_value: str) -> list[str]:
    methods = [part.strip() for part in raw_value.split(",") if part.strip()]
    if not methods:
        raise ValueError("--loss-methods must include at least one loss method")
    invalid = sorted(set(methods) - VALID_LOSS_METHODS)
    if invalid:
        raise ValueError(f"Invalid --loss-methods values: {invalid}. Valid values: {sorted(VALID_LOSS_METHODS)}")
    if "CE-auto-weighted" in methods and not (
        "MSE-on-hiddens" in methods or "MSE-on-logits" in methods or "KL-on-logits" in methods
    ):
        raise ValueError("CE-auto-weighted requires MSE-on-hiddens, MSE-on-logits, or KL-on-logits")
    return methods


def validate_loss_weights(args: argparse.Namespace) -> None:
    weights = {
        "hidden_mse_weight": args.hidden_mse_weight,
        "logit_mse_weight": args.logit_mse_weight,
        "kl_weight": args.kl_weight,
        "ce_weight": args.ce_weight,
        "ce_auto_weight": args.ce_auto_weight,
        "embedding_anchor_weight": args.embedding_anchor_weight,
        "output_ce_weight": args.output_ce_weight,
    }
    negative = {name: value for name, value in weights.items() if value < 0}
    if negative:
        raise ValueError(f"Loss weights must be non-negative: {negative}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Tiny Arabic Token Distillation smoke run.")
    parser.add_argument("--model-path", default=default_model_path())
    parser.add_argument("--out-path", default="outputs/qwen3-0.6b-arabic-tokdist-smoke")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--attn-impl", default="sdpa")
    parser.add_argument("--tokens", default=None, help="Comma-separated Arabic tokens/words. Leading spaces are added if absent.")
    parser.add_argument("--corpus-mode", choices=["base", "expanded", "expanded_large"], default="expanded")
    parser.add_argument("--corpus-file", default=None, help="Optional TXT/JSONL corpus. Overrides --corpus-mode texts.")
    parser.add_argument("--corpus-text-field", default="text", help="JSONL field to read when --corpus-file is JSONL.")
    parser.add_argument("--corpus-file-max-docs", type=int, default=None)
    parser.add_argument("--corpus-file-eval-ratio", type=float, default=0.2)
    parser.add_argument("--corpus-file-max-train-docs", type=int, default=None)
    parser.add_argument("--corpus-file-max-eval-docs", type=int, default=None)
    parser.add_argument("--corpus-file-min-arabic-chars", type=int, default=80)
    parser.add_argument("--max-tokens", type=int, default=20)
    parser.add_argument("--candidate-buffer", type=int, default=0, help="Over-select candidates before snippet filtering.")
    parser.add_argument("--min-pieces", type=int, default=2)
    parser.add_argument("--min-arabic-letters", type=int, default=3)
    parser.add_argument("--snippet-len", type=int, default=10)
    parser.add_argument("--train-snippets", type=int, default=3)
    parser.add_argument("--eval-snippets", type=int, default=2)
    parser.add_argument("--retrieval-mode", choices=["exact", "semantic_mmr", "mixed"], default="exact")
    parser.add_argument("--semantic-candidates", type=int, default=24)
    parser.add_argument("--semantic-alpha", type=float, default=0.65)
    parser.add_argument("--semantic-min-tokens", type=int, default=4)
    parser.add_argument("--mixed-exact-ratio", type=float, default=0.5)
    parser.add_argument(
        "--mixed-duplicate-strategy",
        choices=["keep", "drop", "semantic_topup"],
        default="keep",
        help=(
            "How mixed retrieval handles duplicate snippets. 'keep' preserves the previous behavior; "
            "'drop' requires unique snippets; 'semantic_topup' dedupes and fills missing slots from extra candidates."
        ),
    )
    parser.add_argument(
        "--mixed-exact-snippet-len",
        type=int,
        default=None,
        help="Exact-window length inside mixed retrieval. Defaults to min(--snippet-len, 10).",
    )
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument(
        "--loss-methods",
        default="MSE-on-hiddens",
        help=(
            "Comma-separated training losses. Valid values: MSE-on-hiddens, MSE-on-logits, "
            "KL-on-logits, CE, CE-auto-weighted."
        ),
    )
    parser.add_argument(
        "--embedding-anchor-weight",
        type=float,
        default=0.0,
        help="Optional MSE penalty keeping new input embeddings near their subtoken-mean initialization.",
    )
    parser.add_argument("--hidden-mse-weight", type=float, default=1.0, help="Weight for MSE-on-hiddens.")
    parser.add_argument("--logit-mse-weight", type=float, default=1.0, help="Weight for MSE-on-logits.")
    parser.add_argument("--kl-weight", type=float, default=1.0, help="Weight for KL-on-logits.")
    parser.add_argument("--ce-weight", type=float, default=1.0, help="Weight for CE.")
    parser.add_argument("--ce-auto-weight", type=float, default=1.0, help="Weight after CE-auto scaling.")
    parser.add_argument(
        "--learn-output-with-ce",
        action=argparse.BooleanOptionalAction,
        default=None,
        help=(
            "Whether to update output embeddings with the separate CE step. Defaults to enabled for untied "
            "input/output embeddings and disabled for tied embeddings."
        ),
    )
    parser.add_argument("--output-ce-weight", type=float, default=1.0, help="Weight for the separate output CE update.")
    parser.add_argument("--target-layer", type=int, default=-1)
    parser.add_argument(
        "--hidden-layers",
        default="target",
        help=(
            "Hidden layer spec for MSE distillation: 'target' keeps the old target-layer behavior; "
            "'all' uses transformer block outputs; 'all_with_embeddings' includes embedding state; "
            "comma lists and start:end[:step] ranges are also supported."
        ),
    )
    parser.add_argument(
        "--hidden-aggregation",
        choices=["mean_state", "mean_loss"],
        default="mean_state",
        help="How to aggregate multiple hidden layers before/inside the hidden MSE metric.",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--dry-run", action="store_true", help="Only select tokens, build snippets, and write metrics.")
    parser.add_argument(
        "--save-model",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Save model weights after training. Use --no-save-model for metrics-only probes.",
    )
    args = parser.parse_args()
    loss_methods = parse_loss_methods(args.loss_methods)
    validate_loss_weights(args)

    t0 = time.perf_counter()
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    out_path = Path(args.out_path)
    out_path.mkdir(parents=True, exist_ok=True)
    device = select_torch_device(args.device)
    attn_impl = args.attn_impl if args.attn_impl and args.attn_impl != "none" else None
    train_texts, eval_texts, candidate_terms = resolve_corpus_texts(
        args.corpus_mode,
        corpus_file=args.corpus_file,
        corpus_text_field=args.corpus_text_field,
        corpus_file_max_docs=args.corpus_file_max_docs,
        corpus_file_eval_ratio=args.corpus_file_eval_ratio,
        corpus_file_max_train_docs=args.corpus_file_max_train_docs,
        corpus_file_max_eval_docs=args.corpus_file_max_eval_docs,
        corpus_file_min_arabic_chars=args.corpus_file_min_arabic_chars,
        seed=args.seed,
    )
    candidate_pool = [f" {term}" for term in candidate_terms] if candidate_terms is not None else None

    tokdist = TokenDistillation(model_path=args.model_path, device=device, attn_impl=attn_impl)
    learn_output_with_ce = (
        not tokdist.model.config.tie_word_embeddings
        if args.learn_output_with_ce is None
        else args.learn_output_with_ce
    )
    requested_tokens = parse_tokens(args.tokens)
    if requested_tokens is None:
        requested_tokens = choose_arabic_tokens(
            tokdist.source_tokenizer,
            args.model_path,
            train_texts=train_texts,
            eval_texts=eval_texts,
            max_tokens=args.max_tokens + args.candidate_buffer,
            train_snippets=args.train_snippets,
            eval_snippets=args.eval_snippets,
            min_pieces=args.min_pieces,
            min_arabic_letters=args.min_arabic_letters,
            candidate_pool=candidate_pool,
        )
    if not requested_tokens:
        raise RuntimeError("No Arabic multi-piece tokens were selected. Try lowering --min-pieces or pass --tokens.")
    print("[arabic-smoke] selected tokens:", requested_tokens)

    todo_tokens = tokdist._build_target_tokenizer(requested_tokens)
    embedding_weight = (
        tokdist.model.get_input_embeddings().weight.detach()
        if args.retrieval_mode in {"semantic_mmr", "mixed"}
        else None
    )
    train_phrase_ids, train_snippets, train_skipped = build_text_snippets(
        args.retrieval_mode,
        args.model_path,
        tokdist.source_tokenizer,
        todo_tokens,
        snippet_len=args.snippet_len,
        snippets_per_token=args.train_snippets,
        texts=train_texts,
        embedding_weight=embedding_weight,
        semantic_candidates=args.semantic_candidates,
        semantic_alpha=args.semantic_alpha,
        semantic_min_tokens=args.semantic_min_tokens,
        mixed_exact_ratio=args.mixed_exact_ratio,
        mixed_exact_snippet_len=args.mixed_exact_snippet_len,
        mixed_duplicate_strategy=args.mixed_duplicate_strategy,
    )
    skipped_train_tokens = [token for token, _, _ in train_skipped]
    todo_tokens = filter_todo(todo_tokens, train_skipped)
    train_skipped = []

    eval_phrase_ids, eval_snippets, eval_skipped = build_text_snippets(
        args.retrieval_mode,
        args.model_path,
        tokdist.source_tokenizer,
        todo_tokens,
        snippet_len=args.snippet_len,
        snippets_per_token=args.eval_snippets,
        texts=eval_texts,
        embedding_weight=embedding_weight,
        semantic_candidates=args.semantic_candidates,
        semantic_alpha=args.semantic_alpha,
        semantic_min_tokens=args.semantic_min_tokens,
        mixed_exact_ratio=args.mixed_exact_ratio,
        mixed_exact_snippet_len=args.mixed_exact_snippet_len,
        mixed_duplicate_strategy=args.mixed_duplicate_strategy,
    )
    todo_tokens = filter_todo(todo_tokens, eval_skipped)
    skipped_eval_tokens = [token for token, _, _ in eval_skipped]
    if eval_skipped:
        train_phrase_ids, train_snippets, train_skipped = build_text_snippets(
            args.retrieval_mode,
            args.model_path,
            tokdist.source_tokenizer,
            todo_tokens,
            snippet_len=args.snippet_len,
            snippets_per_token=args.train_snippets,
            texts=train_texts,
            embedding_weight=embedding_weight,
            semantic_candidates=args.semantic_candidates,
            semantic_alpha=args.semantic_alpha,
            semantic_min_tokens=args.semantic_min_tokens,
            mixed_exact_ratio=args.mixed_exact_ratio,
            mixed_exact_snippet_len=args.mixed_exact_snippet_len,
            mixed_duplicate_strategy=args.mixed_duplicate_strategy,
        )
        skipped_train_tokens.extend(token for token, _, _ in train_skipped)
        skipped_eval_tokens = [token for token, _, _ in eval_skipped]
        eval_phrase_ids, eval_snippets, eval_skipped = build_text_snippets(
            args.retrieval_mode,
            args.model_path,
            tokdist.source_tokenizer,
            todo_tokens,
            snippet_len=args.snippet_len,
            snippets_per_token=args.eval_snippets,
            texts=eval_texts,
            embedding_weight=embedding_weight,
            semantic_candidates=args.semantic_candidates,
            semantic_alpha=args.semantic_alpha,
            semantic_min_tokens=args.semantic_min_tokens,
            mixed_exact_ratio=args.mixed_exact_ratio,
            mixed_exact_snippet_len=args.mixed_exact_snippet_len,
            mixed_duplicate_strategy=args.mixed_duplicate_strategy,
        )
    if train_skipped or eval_skipped or not todo_tokens:
        raise RuntimeError(f"Insufficient snippets after filtering: train={train_skipped}, eval={eval_skipped}")

    num_candidate_tokens_after_filter = len(todo_tokens)
    if len(todo_tokens) > args.max_tokens:
        todo_tokens = todo_tokens[: args.max_tokens]
        train_phrase_ids = train_phrase_ids[: args.max_tokens]
        train_snippets = train_snippets[: args.max_tokens]
        eval_phrase_ids = eval_phrase_ids[: args.max_tokens]
        eval_snippets = eval_snippets[: args.max_tokens]

    if args.dry_run:
        dry_tokenizer = copy.deepcopy(tokdist.source_tokenizer)
        dry_tokenizer.add_tokens([token for token, _ in todo_tokens])
        compression = tokenization_stats(tokdist.source_tokenizer, dry_tokenizer, eval_texts)
        metrics = {
            "model_path": args.model_path,
            "out_path": str(out_path),
            "dry_run": True,
            "device": device,
            "corpus_mode": args.corpus_mode,
            "corpus_file": args.corpus_file,
            "train_docs": len(train_texts),
            "eval_docs": len(eval_texts),
            "tokens": [token for token, _ in todo_tokens],
            "skipped_train_tokens": skipped_train_tokens,
            "skipped_eval_tokens": skipped_eval_tokens,
            "num_new_tokens": len(todo_tokens),
            "num_candidate_tokens_after_filter": num_candidate_tokens_after_filter,
            "retrieval_mode": args.retrieval_mode,
            "snippet_len": args.snippet_len,
            "train_snippets_per_token": args.train_snippets,
            "eval_snippets_per_token": args.eval_snippets,
            "min_pieces": args.min_pieces,
            "min_arabic_letters": args.min_arabic_letters,
            "candidate_buffer": args.candidate_buffer,
            "loss_methods": loss_methods,
            "hidden_mse_weight": args.hidden_mse_weight,
            "logit_mse_weight": args.logit_mse_weight,
            "kl_weight": args.kl_weight,
            "ce_weight": args.ce_weight,
            "ce_auto_weight": args.ce_auto_weight,
            "learn_output_with_ce": learn_output_with_ce,
            "output_ce_weight": args.output_ce_weight,
            "seed": args.seed,
            "elapsed_seconds": time.perf_counter() - t0,
            **compression,
        }
        metrics_path = out_path / "metrics.json"
        metrics_path.write_text(json.dumps(metrics, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        dry_tokenizer.save_pretrained(out_path)
        print(json.dumps(metrics, ensure_ascii=False, indent=2))
        print(f"[arabic-smoke] dry-run metrics saved to {metrics_path}")
        return

    input_preinit = tokdist._compute_subtoken_means(todo_tokens, input_or_output="input", method="fvt")
    model, tokenizer = extend_pretrained_with_tokens_and_embeddings(
        str(out_path),
        tokdist.model,
        input_preinit,
        tokdist.source_tokenizer,
        save=False,
    )
    if device != "cpu":
        model.to(device)
    assigned_train = [tuple(ids.tolist()) for ids in train_phrase_ids]
    assigned_eval = [tuple(ids.tolist()) for ids in eval_phrase_ids]
    phrase_to_new_id = {phrase: idx + len(tokdist.source_tokenizer) for idx, phrase in enumerate(assigned_train)}

    eval_before, selected_layer_indices = evaluate_hidden_mse(
        model,
        tokenizer,
        eval_snippets,
        phrase_to_new_id,
        assigned_eval,
        target_layer=args.target_layer,
        hidden_layers=args.hidden_layers,
        hidden_aggregation=args.hidden_aggregation,
        batch_size=args.batch_size,
    )

    train_embeddings(
        model,
        train_snippets,
        phrase_to_new_id,
        assigned_new_phrases=assigned_train,
        tokenizer=tokenizer,
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        loss_methods=loss_methods,
        hidden_mse_weight=args.hidden_mse_weight,
        logit_mse_weight=args.logit_mse_weight,
        kl_weight=args.kl_weight,
        ce_weight=args.ce_weight,
        ce_auto_weight=args.ce_auto_weight,
        seed=args.seed,
        target_layer=args.target_layer,
        hidden_layers=args.hidden_layers,
        hidden_aggregation=args.hidden_aggregation,
        embedding_anchor_weight=args.embedding_anchor_weight,
        mixed_precision=device != "cpu",
        learn_output_with_ce=learn_output_with_ce,
        output_ce_weight=args.output_ce_weight,
    )

    eval_after, selected_layer_indices_after = evaluate_hidden_mse(
        model,
        tokenizer,
        eval_snippets,
        phrase_to_new_id,
        assigned_eval,
        target_layer=args.target_layer,
        hidden_layers=args.hidden_layers,
        hidden_aggregation=args.hidden_aggregation,
        batch_size=args.batch_size,
    )
    if selected_layer_indices_after != selected_layer_indices:
        raise RuntimeError(
            "Hidden layer selection changed between before/after eval: "
            f"{selected_layer_indices} vs {selected_layer_indices_after}"
        )

    if args.save_model:
        save_model_and_tokenizer(str(out_path), model, tokenizer)
    else:
        tokenizer.save_pretrained(out_path)

    compression = tokenization_stats(tokdist.source_tokenizer, tokenizer, eval_texts)
    metrics = {
        "model_path": args.model_path,
        "out_path": str(out_path),
        "dry_run": False,
        "weights_saved": args.save_model,
        "device": device,
        "corpus_mode": args.corpus_mode,
        "corpus_file": args.corpus_file,
        "train_docs": len(train_texts),
        "eval_docs": len(eval_texts),
        "tokens": [token for token, _ in todo_tokens],
        "skipped_train_tokens": skipped_train_tokens,
        "skipped_eval_tokens": skipped_eval_tokens,
        "num_new_tokens": len(todo_tokens),
        "num_candidate_tokens_after_filter": num_candidate_tokens_after_filter,
        "retrieval_mode": args.retrieval_mode,
        "semantic_candidates": args.semantic_candidates,
        "semantic_alpha": args.semantic_alpha,
        "semantic_min_tokens": args.semantic_min_tokens,
        "mixed_exact_ratio": args.mixed_exact_ratio,
        "mixed_exact_snippet_len": args.mixed_exact_snippet_len or min(args.snippet_len, 10),
        "mixed_duplicate_strategy": args.mixed_duplicate_strategy,
        "snippet_len": args.snippet_len,
        "train_snippets_per_token": args.train_snippets,
        "eval_snippets_per_token": args.eval_snippets,
        "min_pieces": args.min_pieces,
        "min_arabic_letters": args.min_arabic_letters,
        "candidate_buffer": args.candidate_buffer,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "learning_rate": args.learning_rate,
        "loss_methods": loss_methods,
        "hidden_mse_weight": args.hidden_mse_weight,
        "logit_mse_weight": args.logit_mse_weight,
        "kl_weight": args.kl_weight,
        "ce_weight": args.ce_weight,
        "ce_auto_weight": args.ce_auto_weight,
        "embedding_anchor_weight": args.embedding_anchor_weight,
        "learn_output_with_ce": learn_output_with_ce,
        "output_ce_weight": args.output_ce_weight,
        "target_layer": args.target_layer,
        "hidden_layers": args.hidden_layers,
        "hidden_aggregation": args.hidden_aggregation,
        "seed": args.seed,
        "resolved_hidden_layer_indices": selected_layer_indices,
        "num_hidden_layers_used": len(selected_layer_indices),
        "eval_hidden_mse_before": eval_before,
        "eval_hidden_mse_after": eval_after,
        "eval_hidden_mse_delta": eval_before - eval_after,
        "eval_hidden_mse_relative_improvement": (eval_before - eval_after) / eval_before if eval_before else 0.0,
        "elapsed_seconds": time.perf_counter() - t0,
        **compression,
    }
    metrics_path = out_path / "metrics.json"
    metrics_path.write_text(json.dumps(metrics, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(metrics, ensure_ascii=False, indent=2))
    print(f"[arabic-smoke] metrics saved to {metrics_path}")


if __name__ == "__main__":
    main()
