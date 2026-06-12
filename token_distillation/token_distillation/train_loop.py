import time
from typing import Literal, Sequence

import torch
from torch.optim import AdamW
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm
from transformers import get_scheduler

from .utils import seed_everything

TokenLike = Sequence[int] | torch.Tensor
PhraseKey = tuple[int, ...]
GroupedTokenizedTexts = Sequence[Sequence[TokenLike]]
HiddenLayerSpec = int | str | Sequence[int] | None
HiddenAggregation = Literal["mean_state", "mean_loss"]


class TextDataset(Dataset):
    """Dataset wrapper for token distillation training data."""

    def __init__(self, tokenized_texts):
        self.tokenized_texts = tokenized_texts

    def __len__(self):
        return len(self.tokenized_texts)

    def __getitem__(self, idx):
        return {k: v for k, v in self.tokenized_texts[idx].items()}


def _to_int_list(values: TokenLike) -> list[int]:
    """Normalize token containers (tensor/list/tuple) to a Python list of ints."""
    if isinstance(values, torch.Tensor):
        return values.tolist()
    return list(values)


def transform_input_token_format(
    tokenized_texts: GroupedTokenizedTexts,
    new_phrase_to_new_id: dict[PhraseKey, int],
    pad_token_id: int,
    assigned_new_phrases: Sequence[TokenLike],
):
    """
    Transform tokenized texts by merging only each group's assigned phrase into a single token.

    Args:
        tokenized_texts: List of tokenized text batches.
        new_phrase_to_new_id: Mapping from phrase token sequences to new merged token IDs.
            Keys must be tuples to ensure deterministic lookup.
        pad_token_id: Token ID to use for padding.
        assigned_new_phrases: List aligned with the outer dimension of tokenized_texts.
            Only the assigned phrase for each group will be merged (all other phrases are ignored).

    Returns:
        list: Transformed texts with merged sequences and alignment masks.
    """
    merged_texts = []
    if len(assigned_new_phrases) != len(tokenized_texts):
        raise ValueError("assigned_new_phrases must match the outer length of tokenized_texts")

    for texts, assigned_phrase in tqdm(zip(tokenized_texts, assigned_new_phrases), total=len(tokenized_texts)):
        assigned_phrase_key = tuple(_to_int_list(assigned_phrase))
        if assigned_phrase_key not in new_phrase_to_new_id:
            raise KeyError(f"Assigned phrase not found in new_phrase_to_new_id: {assigned_phrase_key}")
        assigned_new_id = new_phrase_to_new_id[assigned_phrase_key]
        assigned_len = len(assigned_phrase_key)

        for text in tqdm(texts, leave=False):
            text = _to_int_list(text)
            i = 0
            current_text = []
            unmerged_to_merged_mask = [None] * len(text)
            old_len = len(text)
            while i < len(text):
                if i + assigned_len <= len(text) and tuple(text[i : i + assigned_len]) == assigned_phrase_key:
                    # merged assigned phrase starting at position i
                    current_text.append(assigned_new_id)
                    unmerged_to_merged_mask[i : i + assigned_len] = [0] * assigned_len
                    unmerged_to_merged_mask[i + assigned_len - 1] = 1
                    i += assigned_len
                else:
                    current_text.append(text[i])
                    unmerged_to_merged_mask[i] = 1
                    i += 1

            if any(mask_value is None for mask_value in unmerged_to_merged_mask):
                raise RuntimeError("Some tokens were not assigned a mask.")
            if sum(unmerged_to_merged_mask) != len(current_text):
                raise RuntimeError("The mask is not the same length as the text.")
            current_text += [pad_token_id] * (old_len - len(current_text))
            merged_texts.append(
                {"merged_seq": current_text, "original_seq": text, "unmerged_to_merged_mask": unmerged_to_merged_mask}
            )

    return merged_texts


def _next_token_ce_loss(logits: torch.Tensor, targets: torch.Tensor, pad_token_id: int) -> torch.Tensor:
    """Compute next-token CE for autoregressive logits/targets with padding ignored."""
    return torch.nn.functional.cross_entropy(
        logits.reshape(-1, logits.size(-1)),
        targets.reshape(-1),
        ignore_index=pad_token_id,
    )


def _normalize_hidden_layer_index(index: int, num_hidden_states: int) -> int:
    raw_index = index
    if index < 0:
        index += num_hidden_states
    if index < 0 or index >= num_hidden_states:
        raise ValueError(
            f"Hidden layer index {raw_index} is out of range for {num_hidden_states} hidden states."
        )
    return index


def _parse_hidden_layer_range(spec: str, num_hidden_states: int) -> list[int]:
    parts = spec.split(":")
    if len(parts) not in {2, 3}:
        raise ValueError(f"Invalid hidden layer range {spec!r}; use start:end[:step].")

    def parse_part(part: str) -> int | None:
        part = part.strip()
        return int(part) if part else None

    start_raw = parse_part(parts[0])
    stop_raw = parse_part(parts[1])
    step = parse_part(parts[2]) if len(parts) == 3 else None
    if step == 0:
        raise ValueError("Hidden layer range step cannot be 0.")
    if step is None:
        step = 1

    start = 0 if start_raw is None else _normalize_hidden_layer_index(start_raw, num_hidden_states)
    if stop_raw is None:
        stop = num_hidden_states
    elif stop_raw < 0:
        stop = _normalize_hidden_layer_index(stop_raw, num_hidden_states)
    elif stop_raw <= num_hidden_states:
        stop = stop_raw
    else:
        raise ValueError(
            f"Hidden layer range stop {stop_raw} is out of range for {num_hidden_states} hidden states."
        )
    return list(range(start, stop, step))


def resolve_hidden_layer_indices(
    hidden_states: Sequence[torch.Tensor],
    target_layer: int = -1,
    hidden_layers: HiddenLayerSpec = "target",
) -> list[int]:
    """Resolve a layer spec against a model's returned hidden states.

    HF causal LMs usually return one embedding hidden state at index 0 followed by
    one hidden state after each transformer block. The "all" alias intentionally
    uses only transformer block outputs: indices 1..N.
    """
    num_hidden_states = len(hidden_states)
    if num_hidden_states == 0:
        raise ValueError("Model did not return hidden states.")

    raw_indices: list[int]
    if hidden_layers is None:
        raw_indices = [target_layer]
    elif isinstance(hidden_layers, int):
        raw_indices = [hidden_layers]
    elif isinstance(hidden_layers, str):
        spec = hidden_layers.strip().lower()
        if spec in {"", "target", "single"}:
            raw_indices = [target_layer]
        elif spec in {"last"}:
            raw_indices = [-1]
        elif spec in {"embedding", "embeddings"}:
            raw_indices = [0]
        elif spec in {"all", "transformer", "transformer_layers"}:
            raw_indices = list(range(1, num_hidden_states)) or [0]
        elif spec in {"all_with_embeddings", "all-with-embeddings", "all+embeddings"}:
            raw_indices = list(range(num_hidden_states))
        elif ":" in spec:
            raw_indices = _parse_hidden_layer_range(spec, num_hidden_states)
        else:
            try:
                raw_indices = [int(part.strip()) for part in spec.split(",") if part.strip()]
            except ValueError as exc:
                raise ValueError(
                    f"Invalid hidden layer spec {hidden_layers!r}. Use 'target', 'all', "
                    "'all_with_embeddings', an integer, a comma list, or start:end[:step]."
                ) from exc
    else:
        raw_indices = [int(index) for index in hidden_layers]

    indices: list[int] = []
    seen: set[int] = set()
    for raw_index in raw_indices:
        index = _normalize_hidden_layer_index(raw_index, num_hidden_states)
        if index not in seen:
            indices.append(index)
            seen.add(index)
    if not indices:
        raise ValueError(f"Hidden layer spec {hidden_layers!r} resolved to no layers.")
    return indices


def _aligned_hidden_mse(
    merged_hidden: torch.Tensor,
    original_hidden: torch.Tensor,
    merged_seq: torch.Tensor,
    unmerged_to_merged_mask: torch.Tensor,
    pad_token_id: int,
) -> torch.Tensor:
    # Keep the old alignment: merged token hidden state is matched to the last
    # subtoken position of the original phrase, plus every unmerged token.
    original_hidden = original_hidden[unmerged_to_merged_mask == 1]
    merged_hidden = merged_hidden[merged_seq != pad_token_id]
    merged_hidden = merged_hidden.reshape(-1, merged_hidden.size(-1))
    original_hidden = original_hidden.reshape(-1, original_hidden.size(-1))
    if merged_hidden.shape != original_hidden.shape:
        raise RuntimeError(
            "Aligned hidden states have different shapes: "
            f"merged={tuple(merged_hidden.shape)} original={tuple(original_hidden.shape)}"
        )
    return torch.nn.functional.mse_loss(merged_hidden, original_hidden)


def hidden_state_distillation_loss(
    merged_hidden_states: Sequence[torch.Tensor],
    original_hidden_states: Sequence[torch.Tensor],
    merged_seq: torch.Tensor,
    unmerged_to_merged_mask: torch.Tensor,
    pad_token_id: int,
    target_layer: int = -1,
    hidden_layers: HiddenLayerSpec = "target",
    hidden_aggregation: HiddenAggregation = "mean_state",
) -> torch.Tensor:
    """Compute hidden-state distillation loss for one or more hidden layers."""
    if len(merged_hidden_states) != len(original_hidden_states):
        raise ValueError(
            "Merged and original forwards returned different numbers of hidden states: "
            f"{len(merged_hidden_states)} vs {len(original_hidden_states)}"
        )
    layer_indices = resolve_hidden_layer_indices(merged_hidden_states, target_layer, hidden_layers)

    if hidden_aggregation == "mean_state":
        if len(layer_indices) == 1:
            merged_hidden = merged_hidden_states[layer_indices[0]].float()
            original_hidden = original_hidden_states[layer_indices[0]].float()
        else:
            merged_hidden = torch.stack(
                [merged_hidden_states[layer_index].float() for layer_index in layer_indices],
                dim=0,
            ).mean(dim=0)
            original_hidden = torch.stack(
                [original_hidden_states[layer_index].float() for layer_index in layer_indices],
                dim=0,
            ).mean(dim=0)
        return _aligned_hidden_mse(
            merged_hidden,
            original_hidden,
            merged_seq,
            unmerged_to_merged_mask,
            pad_token_id,
        )

    if hidden_aggregation == "mean_loss":
        layer_losses = [
            _aligned_hidden_mse(
                merged_hidden_states[layer_index].float(),
                original_hidden_states[layer_index].float(),
                merged_seq,
                unmerged_to_merged_mask,
                pad_token_id,
            )
            for layer_index in layer_indices
        ]
        return torch.stack(layer_losses).mean()

    raise ValueError(
        f"Invalid hidden_aggregation {hidden_aggregation!r}. "
        "Valid options are 'mean_state' and 'mean_loss'."
    )


def collate_fn(batch, pad_id=None):
    """Collate function that pads variable-length examples in a batch.

    Args:
        batch: list of samples, each sample is a dict with keys: merged_seq, original_seq, unmerged_to_merged_mask
        pad_id: pad token id (int). If None, caller must replace pad tokens later.

    Returns:
        dict of tensors: merged_seq, original_seq, unmerged_to_merged_mask
    """
    if pad_id is None:
        raise ValueError("pad_id must be provided to collate_fn")

    max_len = max(len(sample["merged_seq"]) for sample in batch)
    merged_seqs = []
    original_seqs = []
    masks = []
    for sample in batch:
        m = list(sample["merged_seq"])  # already padded to original length in transform_input_token_format
        o = list(sample["original_seq"])
        mask = list(sample["unmerged_to_merged_mask"])
        pad_len = max_len - len(m)
        if pad_len > 0:
            m = m + [pad_id] * pad_len
            o = o + [pad_id] * pad_len
            mask = mask + [0] * pad_len
        merged_seqs.append(m)
        original_seqs.append(o)
        masks.append(mask)

    return {
        "merged_seq": torch.tensor(merged_seqs, dtype=torch.long),
        "original_seq": torch.tensor(original_seqs, dtype=torch.long),
        "unmerged_to_merged_mask": torch.tensor(masks, dtype=torch.long),
    }


def train_embeddings(
    model,
    tokenized_texts: GroupedTokenizedTexts,
    new_phrase_to_new_id: dict[PhraseKey, int],
    assigned_new_phrases: Sequence[TokenLike],
    tokenizer,
    epochs=1,
    batch_size=1,
    learning_rate=1e-4,
    loss_methods=None,
    hidden_mse_weight: float = 1.0,
    logit_mse_weight: float = 1.0,
    kl_weight: float = 1.0,
    ce_weight: float = 1.0,
    ce_auto_weight: float = 1.0,
    preserve_original_embeddings=True,
    seed=42,
    original_token_ids=None,
    target_layer=-1,
    hidden_layers: HiddenLayerSpec = "target",
    hidden_aggregation: HiddenAggregation = "mean_state",
    embedding_anchor_weight: float = 0.0,
    mixed_precision=True,
    learn_output_with_ce=True,
    output_ce_weight: float = 1.0,
):
    """
    Train embeddings for new tokens using token distillation.

    Implements token distillation to learn embeddings for new (merged) tokens by
    distilling information from the model's hidden states and/or logits computed
    on the original (unmerged) multi-token sequences.

    Args:
        model: The model to train (PreTrainedModel).
        tokenized_texts: List of batches of tokenized text sequences, grouped by new phrase
            (one group per new phrase). Each group is assigned to that phrase and only that
            phrase will be merged in its samples.
        new_phrase_to_new_id: Mapping from phrase token sequences to new merged token IDs.
        assigned_new_phrases: List of phrase token sequences aligned with tokenized_texts outer dimension.
        tokenizer: Tokenizer used for pad/eos ids and vocab size information.
        epochs (int): Number of training epochs. Default: 1.
        batch_size (int): Training batch size. Default: 1.
        learning_rate (float): Learning rate. Default: 1e-4.
        loss_methods (list[str] | None): Loss functions to use. If None defaults to ["MSE-on-hiddens"].
            Valid options: "MSE-on-hiddens", "MSE-on-logits", "KL-on-logits", "CE", "CE-auto-weighted".
        hidden_mse_weight (float): Coefficient for "MSE-on-hiddens". Default: 1.0.
        logit_mse_weight (float): Coefficient for "MSE-on-logits". Default: 1.0.
        kl_weight (float): Coefficient for "KL-on-logits". Default: 1.0.
        ce_weight (float): Coefficient for "CE". Default: 1.0.
        ce_auto_weight (float): Coefficient applied after CE-auto scaling. Default: 1.0.
        preserve_original_embeddings (bool): If True, prevent updates to original token embeddings. Default: True.
        seed (int): Random seed. Default: 42.
        original_token_ids (list[int] | None): IDs of original tokens to preserve/monitor. If None,
            defaults to range(len(tokenizer) - len(new_phrase_to_new_id)).
        target_layer (int): Layer index to use for hidden-state distillation. Default: -1 (last layer).
        hidden_layers (int | str | Sequence[int] | None): Hidden-state layer spec. "target" preserves
            the old single-layer behavior via target_layer. "all" uses transformer block outputs
            and excludes the embedding state at index 0. "all_with_embeddings" includes index 0.
        hidden_aggregation (str): How to combine multiple hidden layers. "mean_state" averages hidden
            states before MSE; "mean_loss" averages per-layer MSE values.
        embedding_anchor_weight (float): Optional MSE penalty that keeps new input embeddings near their
            initial values. Defaults to 0.0 to preserve the original algorithm.
        mixed_precision (bool): Whether to use mixed precision. Default: True.
        learn_output_with_ce (bool): Whether to update output embeddings via a CE loss (separate step). Default: True.
        output_ce_weight (float): Coefficient for the separate output-embedding CE update. Default: 1.0.

    Returns:
        The model with trained embeddings.
    """
    t0 = time.perf_counter()

    seed_everything(seed)
    if loss_methods is None:
        loss_methods = ["MSE-on-hiddens"]
    valid_loss_methods = ["MSE-on-hiddens", "MSE-on-logits", "KL-on-logits", "CE", "CE-auto-weighted"]
    if "CE-auto-weighted" in loss_methods:
        if not (
            "MSE-on-hiddens" in loss_methods or "MSE-on-logits" in loss_methods or "KL-on-logits" in loss_methods
        ):
            raise ValueError("CE-auto-weighted requires one of MSE-on-hiddens, MSE-on-logits, or KL-on-logits")
    if not all(method in valid_loss_methods for method in loss_methods):
        raise ValueError(f"Invalid loss methods: {loss_methods}")
    loss_weights = {
        "hidden_mse_weight": hidden_mse_weight,
        "logit_mse_weight": logit_mse_weight,
        "kl_weight": kl_weight,
        "ce_weight": ce_weight,
        "ce_auto_weight": ce_auto_weight,
        "output_ce_weight": output_ce_weight,
        "embedding_anchor_weight": embedding_anchor_weight,
    }
    negative_loss_weights = {name: value for name, value in loss_weights.items() if value < 0}
    if negative_loss_weights:
        raise ValueError(f"Loss weights must be non-negative: {negative_loss_weights}")
    if tokenizer.pad_token_id is None:
        if tokenizer.get_vocab().get("<|finetune_right_pad_id|>") is not None:
            tokenizer.pad_token_id = tokenizer.get_vocab().get("<|finetune_right_pad_id|>")
        elif tokenizer.get_vocab().get("<|padding|>") is not None:
            tokenizer.pad_token_id = tokenizer.get_vocab().get("<|padding|>")
        else:
            tokenizer.pad_token_id = tokenizer.eos_token_id
            print(f"Setting pad token id to eos token id: {tokenizer.eos_token_id} | {tokenizer.eos_token}")

        if tokenizer.pad_token_id is None:
            raise RuntimeError("Tokenizer must have a pad token")
    if not tokenized_texts or not isinstance(tokenized_texts[0], (list, tuple)):
        raise ValueError("tokenized_texts must be grouped by new phrase (list of lists).")
    if len(tokenized_texts) != len(new_phrase_to_new_id):
        raise ValueError("tokenized_texts outer length must match new_phrase_to_new_id.")
    if len(assigned_new_phrases) != len(tokenized_texts):
        raise ValueError("assigned_new_phrases outer length must match tokenized_texts.")
    dataset = TextDataset(
        transform_input_token_format(
            tokenized_texts,
            new_phrase_to_new_id,
            tokenizer.pad_token_id,
            assigned_new_phrases=assigned_new_phrases,
        )
    )

    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        pin_memory=getattr(model.device, "type", str(model.device)) == "cuda",
        num_workers=0,
        drop_last=True,
        collate_fn=lambda b: collate_fn(b, pad_id=tokenizer.pad_token_id),
    )

    # don't train the model
    for p in model.parameters():
        p.requires_grad = False
    # only train the embeddings
    model.get_output_embeddings().weight.requires_grad = True
    model.get_input_embeddings().weight.requires_grad = True

    original_input_embs = model.get_input_embeddings().weight.clone().detach()
    original_output_embs = model.get_output_embeddings().weight.clone().detach()
    new_token_ids = list(new_phrase_to_new_id.values())
    new_token_ids_tensor = torch.tensor(new_token_ids, dtype=torch.long, device=model.device)
    optimizer = AdamW(model.parameters(), lr=learning_rate, weight_decay=0.0)
    optimizer.zero_grad()

    # paper used linear warmup + decay but constant works fine and might even converge faster
    scheduler = get_scheduler(
        "constant",
        optimizer=optimizer,
        # num_warmup_steps=int(0.5 * len(dataloader)),  # warmup for half the steps of the first epoch, heuristic used in the paper.
        # num_training_steps=epochs * len(dataloader),
    )
    model.train()

    if original_token_ids is None:
        original_token_ids = list(range(len(tokenizer) - len(new_phrase_to_new_id)))

    print(model)
    device = model.device
    device_type = getattr(device, "type", str(device))
    autocast_device_type = device_type if device_type in {"cuda", "mps", "cpu"} else "cpu"
    autocast_dtype = torch.bfloat16 if autocast_device_type == "cuda" else torch.float16
    autocast_enabled = mixed_precision and autocast_device_type in {"cuda", "mps"}
    print(f"Training startup time: {time.perf_counter() - t0}")
    if "MSE-on-hiddens" in loss_methods:
        print(
            "[tokdist] Hidden distillation: "
            f"hidden_layers={hidden_layers!r}, target_layer={target_layer}, "
            f"aggregation={hidden_aggregation!r}, weight={hidden_mse_weight}"
        )
    if "MSE-on-logits" in loss_methods:
        print(f"[tokdist] Logit MSE: weight={logit_mse_weight}")
    if "KL-on-logits" in loss_methods:
        print(f"[tokdist] Logit KL: weight={kl_weight}")
    if "CE" in loss_methods:
        print(f"[tokdist] CE: weight={ce_weight}")
    if "CE-auto-weighted" in loss_methods:
        print(f"[tokdist] CE-auto-weighted: weight={ce_auto_weight}")
    if embedding_anchor_weight:
        print(f"[tokdist] Embedding anchor: weight={embedding_anchor_weight}")
    if learn_output_with_ce:
        print(f"[tokdist] Output embedding CE update: weight={output_ce_weight}")
    for epoch in range(epochs):
        epoch_bar = tqdm(enumerate(dataloader), total=len(dataloader), desc=f"Epoch: {epoch}")
        running_window_losses = []
        for step_idx, batch in epoch_bar:
            merged_seq = batch["merged_seq"].to(device, non_blocking=True)
            unmerged_to_merged_mask = batch["unmerged_to_merged_mask"].to(device, non_blocking=True)
            unmerged_seq = batch["original_seq"].to(device, non_blocking=True)

            with torch.autocast(autocast_device_type, dtype=autocast_dtype, enabled=autocast_enabled):
                # student fwd
                merged_out = model(merged_seq, output_hidden_states=True)

                if all(method in ["CE", "CE-auto-weighted"] for method in loss_methods):
                    pass  # Skip teacher forward pass if only using CE-based loss
                else:
                    # teacher fwd - only needed for non-CE losses
                    with torch.no_grad():
                        unmerged_out = model(unmerged_seq, output_hidden_states=True)

            loss = torch.tensor(0.0, device=device, dtype=torch.float32)
            if "MSE-on-hiddens" in loss_methods:
                hidden_loss = hidden_state_distillation_loss(
                    merged_out["hidden_states"],
                    unmerged_out["hidden_states"],
                    merged_seq,
                    unmerged_to_merged_mask,
                    tokenizer.pad_token_id,
                    target_layer=target_layer,
                    hidden_layers=hidden_layers,
                    hidden_aggregation=hidden_aggregation,
                )
                loss = loss + hidden_mse_weight * hidden_loss
            if "MSE-on-logits" in loss_methods or "KL-on-logits" in loss_methods:
                token_distillation_logits = merged_out["logits"].float()
                og_logits = unmerged_out["logits"].float()

                # take only the tokens that were not merged + the last token of the merged phrase; remove padding
                token_distillation_logits = token_distillation_logits[merged_seq != tokenizer.pad_token_id]
                og_logits = og_logits[unmerged_to_merged_mask == 1]

                if len(token_distillation_logits.shape) != 2:
                    raise RuntimeError("token_distillation_logits should be 2D")
                if len(og_logits.shape) != 2:
                    raise RuntimeError("og_logits should be 2D")

                # only calculate loss on logits for original vocabulary
                token_distillation_logits = token_distillation_logits[:, original_token_ids]
                og_logits = og_logits[:, original_token_ids]

                if "MSE-on-logits" in loss_methods:
                    logit_mse_loss = torch.nn.functional.mse_loss(token_distillation_logits, og_logits)
                    loss = loss + logit_mse_weight * logit_mse_loss
                if "KL-on-logits" in loss_methods:
                    kl_loss = torch.nn.functional.kl_div(
                        torch.nn.functional.log_softmax(token_distillation_logits, dim=-1),
                        torch.nn.functional.log_softmax(og_logits, dim=-1),
                        reduction="batchmean",
                        log_target=True,
                    )
                    loss = loss + kl_weight * kl_loss
            if "CE" in loss_methods or "CE-auto-weighted" in loss_methods:
                token_distillation_logits = merged_out["logits"].float()
                targets = merged_seq[:, 1:]
                logits = token_distillation_logits[:, :-1]
                ce_loss = _next_token_ce_loss(logits, targets, tokenizer.pad_token_id)
                if "CE" in loss_methods:
                    loss = loss + ce_weight * ce_loss
                if "CE-auto-weighted" in loss_methods:
                    # this is \alpha from the paper, `.item()` is like `stop_gradient`
                    scaling_factor = loss.item() / ce_loss.item()
                    loss = loss + ce_auto_weight * ce_loss * scaling_factor

            if embedding_anchor_weight:
                current_new_input_embs = model.get_input_embeddings().weight.index_select(0, new_token_ids_tensor)
                initial_new_input_embs = original_input_embs.index_select(0, new_token_ids_tensor)
                anchor_loss = torch.nn.functional.mse_loss(
                    current_new_input_embs.float(),
                    initial_new_input_embs.float(),
                )
                loss = loss + embedding_anchor_weight * anchor_loss

            if learn_output_with_ce and output_ce_weight:
                token_distillation_logits = merged_out["logits"].float()
                targets = merged_seq[:, 1:]
                logits = token_distillation_logits[:, :-1]
                ce_loss = _next_token_ce_loss(logits, targets, tokenizer.pad_token_id)
                torch.autograd.backward(
                    [output_ce_weight * ce_loss],
                    inputs=[model.get_output_embeddings().weight],
                    retain_graph=True,
                )

            # only accumulate gradients for input embeddings
            # prevents issues if coupling CE loss with `learn_output_with_ce`
            loss.backward(inputs=[model.get_input_embeddings().weight])

            if preserve_original_embeddings:
                # gradient surgery, zero out the gradients of the original tokens
                # this is very beneficial and prevents degradation of og embs
                model.get_input_embeddings().weight.grad[original_token_ids] = 0
                if model.get_output_embeddings().weight.grad is not None:
                    model.get_output_embeddings().weight.grad[original_token_ids] = 0

            optimizer.step()
            scheduler.step()
            optimizer.zero_grad()
            running_window_losses.append(loss.item())
            avg_loss = sum(running_window_losses) / len(running_window_losses)
            epoch_bar.set_description(f"Epoch: {epoch}, Loss: {loss.item()}, Running Loss: {avg_loss}")

            if len(running_window_losses) == int(len(dataloader) * 0.1):
                running_window_losses = []
                print(f"Epoch: {epoch}, Step: {step_idx}, Loss: {loss.item()}, Running Loss: {avg_loss}")

    if preserve_original_embeddings:
        if not torch.equal(
            model.get_input_embeddings().weight.data[original_token_ids], original_input_embs[original_token_ids]
        ):
            raise RuntimeError("The original input embeddings have changed.")
        if not torch.equal(
            model.get_output_embeddings().weight.data[original_token_ids], original_output_embs[original_token_ids]
        ):
            raise RuntimeError("The original output embeddings have changed.")
    else:
        if torch.equal(model.get_input_embeddings().weight.data[original_token_ids], original_input_embs[original_token_ids]):
            raise RuntimeError(
                "The original input embeddings have not changed. This is unexpected if `preserve_original_embeddings` is False."
            )

    t_end = time.perf_counter()
    print(f"Total end-to-end time: {t_end - t0}")

    return model
