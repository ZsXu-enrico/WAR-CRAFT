

from __future__ import annotations

import argparse
import hashlib
import inspect
import json
import os
from collections import Counter
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from torch.utils.data import Dataset
from transformers import AutoModelForCausalLM, AutoTokenizer, Trainer, TrainingArguments, set_seed

if __package__:
    from . import common
else:
    import common

ActionSpec = common.ActionSpec
NO_ADD_TOKEN = common.NO_ADD_TOKEN


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


class ResolverDataset(Dataset):
    def __init__(
        self,
        rows: list[dict[str, Any]],
        specs: list[ActionSpec],
        tokenizer: Any,
        max_length: int,
    ) -> None:
        common.validate_training_rows(rows, specs)
        self.rows = rows
        self.specs = specs
        self.tokenizer = tokenizer
        self.api_name_to_token = {
            spec.api_name: spec.token for spec in specs if spec.api_name is not None
        }
        self.lengths: list[int] = []
        self.encoded_inputs: list[list[int]] = []
        for row in rows:
            prompt = common.render_prompt(
                tokenizer, row["input"], api_name_to_token=self.api_name_to_token
            )
            ids = tokenizer(prompt, add_special_tokens=False).input_ids
            if not ids or len(ids) > max_length:
                raise ValueError(
                    "resolver prompt must fit max_length without truncation: "
                    f"example_id={row.get('example_id')}, tokens={len(ids)}, "
                    f"max_length={max_length}"
                )
            self.lengths.append(len(ids))
            self.encoded_inputs.append(ids)

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        input_ids = self.encoded_inputs[index]
        active, positive = common.row_loss_masks(self.rows[index], self.specs)
        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "attention_mask": torch.ones(len(input_ids), dtype=torch.long),
            "active_action_mask": active,
            "positive_action_mask": positive,
        }


class RightPadCollator:
    def __init__(self, pad_token_id: int) -> None:
        self.pad_token_id = int(pad_token_id)

    def __call__(self, features: list[dict[str, torch.Tensor]]) -> dict[str, torch.Tensor]:
        max_length = max(len(row["input_ids"]) for row in features)
        output: dict[str, list[torch.Tensor]] = {
            "input_ids": [],
            "attention_mask": [],
            "active_action_mask": [],
            "positive_action_mask": [],
        }
        for row in features:
            padding = max_length - len(row["input_ids"])
            output["input_ids"].append(
                F.pad(row["input_ids"], (0, padding), value=self.pad_token_id)
            )
            output["attention_mask"].append(F.pad(row["attention_mask"], (0, padding), value=0))
            for name in ("active_action_mask", "positive_action_mask"):
                output[name].append(row[name])
        return {name: torch.stack(values) for name, values in output.items()}


def multi_positive_loss(
    action_logits: torch.Tensor, active: torch.Tensor, positive: torch.Tensor
) -> torch.Tensor:
    """Eq. (10), averaged over states rather than target tokens."""
    if action_logits.ndim != 2 or action_logits.shape != active.shape or active.shape != positive.shape:
        raise ValueError("action logits and masks must have the same [batch, actions] shape")
    if active.dtype != torch.bool or positive.dtype != torch.bool:
        raise ValueError("action masks must be boolean")
    if not positive.any(dim=-1).all() or (positive & ~active).any():
        raise ValueError("positive actions must be a nonempty subset of active actions")
    logits = action_logits.float()
    numerator = torch.logsumexp(logits.masked_fill(~positive, float("-inf")), dim=-1)
    denominator = torch.logsumexp(logits.masked_fill(~active, float("-inf")), dim=-1)
    return (denominator - numerator).mean()


def compute_hit_at_one(prediction: Any) -> dict[str, float]:
    selected = torch.as_tensor(prediction.predictions).long().reshape(-1)
    positives = torch.as_tensor(prediction.label_ids).bool()
    if positives.ndim != 2 or positives.shape[0] != selected.numel() or not selected.numel():
        raise ValueError("Hit@1 requires one selected action and a positive mask per state")
    if (selected < 0).any() or (selected >= positives.shape[1]).any():
        raise ValueError("predicted action index is outside the catalog action space")
    hits = positives[torch.arange(selected.numel()), selected]
    return {"hit_at_1": hits.float().mean().item()}


class MultiPositiveResolverTrainer(Trainer):
    def __init__(self, *args: Any, action_ids: list[int], **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.action_ids = action_ids
        # This custom objective averages states, not a Trainer token-count denominator.
        self.model_accepts_loss_kwargs = False

    def _save(
        self, output_dir: str | None = None, state_dict: dict[str, Any] | None = None
    ) -> None:
        if not hasattr(self.model, "peft_config"):
            super()._save(output_dir, state_dict)
            return
        path = Path(output_dir or self.args.output_dir)
        path.mkdir(parents=True, exist_ok=True)
        self.model.save_pretrained(
            str(path), state_dict=state_dict, save_embedding_layers=False
        )
        processing = getattr(self, "processing_class", None)
        if processing is None:
            processing = getattr(self, "tokenizer", None)
        if processing is not None:
            processing.save_pretrained(str(path))
        torch.save(self.args, path / "training_args.bin")

    def compute_loss(
        self,
        model: Any,
        inputs: dict[str, torch.Tensor],
        return_outputs: bool = False,
        num_items_in_batch: Any = None,
    ) -> Any:
        del num_items_in_batch
        outputs = model(
            input_ids=inputs["input_ids"],
            attention_mask=inputs["attention_mask"],
        )
        positions = (inputs["attention_mask"].sum(dim=1) - 1).to(outputs.logits.device)
        batch_indices = torch.arange(outputs.logits.shape[0], device=outputs.logits.device)
        next_logits = outputs.logits[batch_indices, positions]
        action_ids = torch.tensor(self.action_ids, device=next_logits.device, dtype=torch.long)
        action_logits = next_logits.index_select(dim=-1, index=action_ids).float()
        loss = multi_positive_loss(
            action_logits, inputs["active_action_mask"], inputs["positive_action_mask"]
        )
        return (loss, {"logits": action_logits}) if return_outputs else loss

    def prediction_step(
        self,
        model: Any,
        inputs: dict[str, torch.Tensor],
        prediction_loss_only: bool,
        ignore_keys: Any = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
        del ignore_keys
        inputs = self._prepare_inputs(inputs)
        with torch.no_grad(), self.compute_loss_context_manager():
            loss, outputs = self.compute_loss(model, inputs, return_outputs=True)
        if prediction_loss_only:
            return loss.detach(), None, None
        # Eq. (8): ordinary vocabulary and every initial API are ineligible.
        logits = outputs["logits"].masked_fill(~inputs["active_action_mask"], float("-inf"))
        selected = logits.argmax(dim=-1, keepdim=True)
        return loss.detach(), selected.detach(), inputs["positive_action_mask"].detach()


def initialize_action_embeddings(
    model: Any,
    tokenizer: Any,
    specs: list[ActionSpec],
    action_ids: list[int],
    old_vocab_size: int,
) -> None:
    """Initialize new rows from catalog text before PEFT snapshots them."""
    input_weight = model.get_input_embeddings().weight
    output_embedding = model.get_output_embeddings()
    if output_embedding is None:
        raise ValueError("causal LM has no output embedding for action logits")
    weights = [input_weight]
    if output_embedding.weight.data_ptr() != input_weight.data_ptr():
        weights.append(output_embedding.weight)

    source_ids_by_action: list[list[list[int]]] = []
    for spec in specs:
        if spec.token == NO_ADD_TOKEN:
            source_texts = [" no add", " keep the current set", " stop"]
        else:
            readable_name = spec.api_name.replace("-", " ").replace("_", " ")
            source_texts = [f" {readable_name}", spec.description]
        source_ids_by_action.append(
            [
                source_ids
                for text in source_texts
                if (source_ids := [
                    value for value in tokenizer.encode(text, add_special_tokens=False)
                    if value < old_vocab_size
                ])
            ]
        )

    with torch.no_grad():
        for weight in weights:
            base_weight = weight[:old_vocab_size]
            target_norm = base_weight.float().norm(dim=1).mean()
            for source_groups, token_id in zip(source_ids_by_action, action_ids):
                vectors = [base_weight[source_ids].float().mean(dim=0) for source_ids in source_groups]
                vector = (
                    torch.stack(vectors).mean(dim=0)
                    if vectors else base_weight.float().mean(dim=0)
                )
                norm = vector.norm().clamp_min(1e-6)
                weight[token_id].copy_((vector * (target_norm / norm)).to(weight.dtype))


def trainable_action_token_indices(
    model: Any, action_ids: list[int]
) -> list[int] | dict[str, list[int]]:
    """Train output rows separately when the LM head is not tied to the input."""
    input_embedding = model.get_input_embeddings()
    output_embedding = model.get_output_embeddings()
    if output_embedding is None:
        raise ValueError("causal LM has no output embedding for action logits")
    if input_embedding.weight.data_ptr() == output_embedding.weight.data_ptr():
        return action_ids
    names = {id(module): name for name, module in model.named_modules()}
    input_name = names.get(id(input_embedding))
    output_name = names.get(id(output_embedding))
    if not input_name or not output_name or input_name == output_name:
        raise ValueError("cannot locate distinct input and output embedding modules")
    return {input_name: action_ids, output_name: action_ids}


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-name-or-path", default="meta-llama/Llama-3.2-3B-Instruct")
    parser.add_argument("--data-path", type=Path, required=True)
    parser.add_argument("--api-tokens-path", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/resolver"))
    parser.add_argument(
        "--catalog-anchor-source-group", default="catalog_anchor",
        help="Exact source_group value for catalog anchors, which remain in training.",
    )
    parser.add_argument("--max-length", type=int, default=2048)
    parser.add_argument("--num-train-epochs", type=float, default=4.0)
    parser.add_argument("--per-device-train-batch-size", type=int, default=8)
    parser.add_argument("--per-device-eval-batch-size", type=int, default=8)
    parser.add_argument("--gradient-accumulation-steps", type=int, default=4)
    parser.add_argument("--learning-rate", type=float, default=5e-5)
    parser.add_argument("--warmup-ratio", type=float, default=0.05)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--lora-rank", type=int, default=32)
    parser.add_argument("--lora-alpha", type=int, default=64)
    parser.add_argument("--lora-dropout", type=float, default=0.05)
    parser.add_argument("--logging-steps", type=int, default=5)
    parser.add_argument("--save-total-limit", type=int, default=6)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--overwrite-output-dir", action="store_true")
    return parser.parse_args(argv)


def build_training_arguments(args: argparse.Namespace, *, world_size: int = 1) -> TrainingArguments:
    kwargs: dict[str, Any] = {
        "output_dir": str(args.output_dir),
        "overwrite_output_dir": args.overwrite_output_dir,
        "num_train_epochs": args.num_train_epochs,
        "per_device_train_batch_size": args.per_device_train_batch_size,
        "per_device_eval_batch_size": args.per_device_eval_batch_size,
        "gradient_accumulation_steps": args.gradient_accumulation_steps,
        "learning_rate": args.learning_rate,
        "warmup_ratio": args.warmup_ratio,
        "weight_decay": args.weight_decay,
        "bf16": torch.cuda.is_available(),
        "logging_steps": args.logging_steps,
        "save_strategy": "epoch",
        "save_total_limit": args.save_total_limit,
        "load_best_model_at_end": True,
        "metric_for_best_model": "hit_at_1",
        "greater_is_better": True,
        "label_names": ["positive_action_mask"],
        "lr_scheduler_type": "cosine",
        "gradient_checkpointing": True,
        "report_to": "none",
        "remove_unused_columns": False,
        "dataloader_num_workers": 2,
        "optim": "adamw_torch",
        "seed": args.seed,
        "data_seed": args.seed,
    }
    evaluation_key = "eval_strategy"
    if evaluation_key not in inspect.signature(TrainingArguments.__init__).parameters:
        evaluation_key = "evaluation_strategy"
    kwargs[evaluation_key] = "epoch"
    if world_size > 1:
        kwargs["ddp_find_unused_parameters"] = False
    return TrainingArguments(**kwargs)


def main() -> None:
    args = parse_args()
    for path in (args.data_path, args.api_tokens_path):
        if not path.is_file():
            raise FileNotFoundError(path)
    if args.output_dir.exists() and any(args.output_dir.iterdir()) and not args.overwrite_output_dir:
        raise FileExistsError(f"output directory is not empty: {args.output_dir}; choose a new path")

    # PEFT is needed for training, but not to inspect data or verify the objective on CPU.
    from peft import LoraConfig, get_peft_model

    if "trainable_token_indices" not in inspect.signature(LoraConfig).parameters:
        raise RuntimeError("PEFT must support trainable_token_indices for API action embeddings")
    set_seed(args.seed)
    raw_rows = common.read_jsonl(args.data_path)
    specs = common.read_action_specs(args.api_tokens_path)
    rows = common.prepare_training_rows(
        raw_rows, specs, anchor_source_group=args.catalog_anchor_source_group
    )
    train_rows, validation_rows = common.split_training_rows(rows, seed=args.seed)
    local_rank = int(os.environ.get("LOCAL_RANK", "-1"))
    rank = int(os.environ.get("RANK", "0"))
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    is_main = rank == 0
    args.output_dir.mkdir(parents=True, exist_ok=True)

    tokenizer = AutoTokenizer.from_pretrained(args.model_name_or_path, trust_remote_code=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    old_vocab_size = len(tokenizer)
    existing_special_tokens = list(
        (getattr(tokenizer, "special_tokens_map", {}) or {}).get("additional_special_tokens", [])
    )
    action_tokens = [spec.token for spec in specs]
    added = tokenizer.add_special_tokens({
        "additional_special_tokens": existing_special_tokens
        + [token for token in action_tokens if token not in existing_special_tokens]
    })
    if added != len(specs):
        raise ValueError(f"expected to add {len(specs)} action tokens, tokenizer added {added}")
    ids = common.action_token_ids(tokenizer, specs)
    train_dataset = ResolverDataset(train_rows, specs, tokenizer, args.max_length)
    validation_dataset = ResolverDataset(validation_rows, specs, tokenizer, args.max_length)

    device_map: Any = None
    if local_rank >= 0:
        torch.cuda.set_device(local_rank)
        device_map = {"": local_rank}
    model = AutoModelForCausalLM.from_pretrained(
        args.model_name_or_path,
        torch_dtype=torch.bfloat16 if torch.cuda.is_available() else torch.float32,
        device_map=device_map,
        trust_remote_code=True,
    )
    model.resize_token_embeddings(len(tokenizer), mean_resizing=False)
    initialize_action_embeddings(model, tokenizer, specs, ids, old_vocab_size)
    token_training_modules = trainable_action_token_indices(model, ids)
    model.config.use_cache = False
    model.gradient_checkpointing_enable()
    if hasattr(model, "enable_input_require_grads"):
        model.enable_input_require_grads()
    model = get_peft_model(
        model,
        LoraConfig(
            r=args.lora_rank,
            lora_alpha=args.lora_alpha,
            lora_dropout=args.lora_dropout,
            bias="none",
            task_type="CAUSAL_LM",
            target_modules=[
                "q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj",
            ],
            trainable_token_indices=token_training_modules,
        ),
    )
    model.print_trainable_parameters()

    processing_key = (
        "processing_class"
        if "processing_class" in inspect.signature(Trainer.__init__).parameters
        else "tokenizer"
    )
    trainer = MultiPositiveResolverTrainer(
        model=model,
        args=build_training_arguments(args, world_size=world_size),
        train_dataset=train_dataset,
        eval_dataset=validation_dataset,
        data_collator=RightPadCollator(tokenizer.pad_token_id),
        compute_metrics=compute_hit_at_one,
        action_ids=ids,
        **{processing_key: tokenizer},
    )
    if is_main:
        tokenizer.save_pretrained(str(args.output_dir / "tokenizer"))
        manifest = {
            "component": "resolver",
            "objective": "first-token multi-positive action loss (Eq. 10)",
            "model_name_or_path": args.model_name_or_path,
            "data_path": str(args.data_path.resolve()),
            "data_sha256": file_sha256(args.data_path),
            "api_tokens_path": str(args.api_tokens_path.resolve()),
            "api_tokens_sha256": file_sha256(args.api_tokens_path),
            "raw_rows": len(raw_rows),
            "data_stats": common.validate_training_rows(rows, specs),
            "source_group_counts": dict(sorted(Counter(
                str(row.get("source_group")) for row in raw_rows
            ).items())),
            "all_rows_used_for_training": False,
            "internal_eval_split": True,
            "validation_fraction_of_reviewed_states": 0.1,
            "split_seed": args.seed,
            "train_rows": len(train_rows),
            "validation_rows": len(validation_rows),
            "catalog_anchor_rows": sum(row["is_catalog_anchor"] for row in rows),
            "train_example_ids": [row["example_id"] for row in train_rows],
            "validation_example_ids": [row["example_id"] for row in validation_rows],
            "merged_examples": {
                row["example_id"]: row["source_example_ids"]
                for row in rows if len(row["source_example_ids"]) > 1
            },
            "action_token_count": len(specs),
            "api_action_count": len(specs) - 1,
            "no_add_action_count": 1,
            "old_vocab_size": old_vocab_size,
            "new_vocab_size": len(tokenizer),
            "trainable_action_token_modules": (
                list(token_training_modules)
                if isinstance(token_training_modules, dict)
                else ["tied_input_output_embeddings"]
            ),
            "save_embedding_layers": False,
            "max_prompt_tokens": max(train_dataset.lengths + validation_dataset.lengths),
            "world_size": world_size,
            "checkpoint_selection": "highest held-out state Hit@1, including <NO_ADD>",
            "arguments": {
                key: str(value) if isinstance(value, Path) else value
                for key, value in vars(args).items()
            },
        }
        manifest_path = args.output_dir / "run_manifest.json"
        manifest_path.write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )

    trainer.train()
    # Trainer restores the best held-out Hit@1 checkpoint before returning.
    best_adapter = args.output_dir / "best_adapter"
    trainer.save_model(str(best_adapter))
    if is_main:
        manifest["best_checkpoint"] = trainer.state.best_model_checkpoint
        manifest["best_validation_hit_at_1"] = trainer.state.best_metric
        manifest["best_adapter_path"] = str(best_adapter.resolve())
        manifest_path.write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        print(f"saved best Resolver adapter: {best_adapter}")


if __name__ == "__main__":
    main()
