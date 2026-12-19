from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import torch
from torch.nn.utils.rnn import pad_sequence

if __package__:
    from . import common
else:
    import common


class Resolver:
    def __init__(
        self, model: Any, tokenizer: Any, specs: list[common.ActionSpec], *, max_length: int = 2048
    ) -> None:
        self.model = model.eval()
        self.tokenizer = tokenizer
        self.specs = specs
        self.api_name_to_token = common.catalog(specs)
        self.action_ids = common.action_token_ids(tokenizer, specs)
        self.max_length = max_length

    @classmethod
    def from_pretrained(
        cls,
        adapter_path: Path,
        api_tokens_path: Path,
        *,
        model_name_or_path: str | None = None,
        device: str | None = None,
        max_length: int | None = None,
    ) -> Resolver:
        """Load a train.py run directory, best_adapter or individual checkpoint."""
        from peft import PeftConfig, PeftModel
        from transformers import AutoModelForCausalLM, AutoTokenizer

        adapter = Path(adapter_path)
        if (adapter / "best_adapter").is_dir():
            adapter = adapter / "best_adapter"
        if not (adapter / "adapter_config.json").is_file():
            raise FileNotFoundError(adapter / "adapter_config.json")
        manifest_path = adapter.parent / "run_manifest.json"
        manifest = {}
        if manifest_path.is_file():
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            digest = hashlib.sha256(Path(api_tokens_path).read_bytes()).hexdigest()
            if manifest.get("api_tokens_sha256", digest) != digest:
                raise ValueError("API catalog differs from the training run_manifest.json")

        specs = common.read_action_specs(Path(api_tokens_path))
        config = PeftConfig.from_pretrained(str(adapter))
        base = (
            model_name_or_path or manifest.get("model_name_or_path")
            or config.base_model_name_or_path
        )
        if not base:
            raise ValueError("specify --model-name-or-path for the Resolver base model")
        if max_length is None:
            max_length = manifest.get("arguments", {}).get("max_length", 2048)

        # The adapter stores trained action rows by token ID. Never re-add tokens here.
        tokenizer_dir = adapter
        if not (tokenizer_dir / "tokenizer_config.json").is_file():
            tokenizer_dir = adapter.parent / "tokenizer"
        tokenizer = AutoTokenizer.from_pretrained(str(tokenizer_dir))
        action_ids = common.action_token_ids(tokenizer, specs)
        indices = getattr(config, "trainable_token_indices", None)
        groups = list(indices.values()) if isinstance(indices, dict) else [indices]
        if not groups or any(group != action_ids for group in groups):
            raise ValueError("adapter trainable_token_indices disagree with the catalog/tokenizer")
        if len(tokenizer) != manifest.get("new_vocab_size", len(tokenizer)):
            raise ValueError("tokenizer size differs from the training run_manifest.json")

        target = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        model = AutoModelForCausalLM.from_pretrained(
            base, torch_dtype=torch.bfloat16 if target.type == "cuda" else torch.float32,
        )
    
        model.resize_token_embeddings(len(tokenizer), mean_resizing=False)
        model = PeftModel.from_pretrained(model, str(adapter), is_trainable=False)
        model.config.use_cache = False
        return cls(model.to(target), tokenizer, specs, max_length=max_length)

    @torch.inference_mode()
    def predict(self, inputs: list[dict[str, Any]]) -> list[common.ActionSpec]:
        """Score one Eq. (6) input per row. No free-text generation or score threshold."""
        if not inputs:
            return []
        encoded, masks = [], []
        for index, value in enumerate(inputs):
            normalized = common.normalize_input(value, api_name_to_token=self.api_name_to_token)
            ids = common.encode_prompt(
                self.tokenizer, normalized, api_name_to_token=self.api_name_to_token,
                max_length=self.max_length, example_id=str(index),
            )
            encoded.append(torch.tensor(ids, dtype=torch.long))
            masks.append(common.active_action_mask(normalized, self.specs))

        device = next(self.model.parameters()).device
        input_ids = pad_sequence(
            encoded, batch_first=True, padding_value=self.tokenizer.pad_token_id
        ).to(device)
        # Llama can use EOS as padding, so derive the mask from lengths
        lengths = torch.tensor([len(row) for row in encoded], device=device)
        positions = torch.arange(input_ids.shape[1], device=device)
        attention_mask = (positions[None, :] < lengths[:, None]).long()
        outputs = self.model(input_ids=input_ids, attention_mask=attention_mask)
        logits = common.next_action_logits(outputs.logits, attention_mask, self.action_ids)
        active = torch.stack(masks).to(logits.device)
        if not torch.isfinite(logits[active]).all():
            raise ValueError("non-finite logit for an eligible Resolver action")
        selected = logits.masked_fill(~active, float("-inf")).argmax(dim=-1)
        return [self.specs[index] for index in selected.tolist()]

    def resolve_batch(self, request: dict[str, Any]) -> dict[str, Any]:
        """Resolve one validated Auditor checklist against a single frozen initial set."""
        requirements = request.get("requirements")
        if not isinstance(requirements, list):
            raise ValueError("requirements must be an Auditor checklist")
        missing = []
        for index, item in enumerate(requirements, 1):
            if not isinstance(item, dict) or item.get("requirement_id") != f"R{index}":
                raise ValueError("expected the full checklist with sequential requirement IDs")
            if item.get("status") == "MISSING":
                missing.append(item)
            elif item.get("status") != "COVERED":
                raise ValueError("requirement status must be MISSING or COVERED")
        if request.get("decision") != ("RESOLVE_BATCH" if missing else "COMPLETE"):
            raise ValueError("Auditor decision disagrees with the checklist")

        inputs = [
            {
                **request,
                "missing_functional_requirement": item.get("retrieval_query"),
                "evidence_from_mashup": item.get("evidence_from_mashup"),
            }
            for item in missing
        ]
        decisions = []
        candidates: dict[str, dict[str, Any]] = {}
        for item, action in zip(missing, self.predict(inputs)):
            origin = {
                "requirement_id": item["requirement_id"],
                "retrieval_query": item["retrieval_query"],
            }
            decisions.append({**origin, "action_token": action.token, "api_name": action.api_name})
            if action.api_name is None:
                continue
            if action.api_name not in candidates:
                candidates[action.api_name] = {
                    "api_name": action.api_name,
                    "api_token": action.token,
                    "verifier_input": {
                        "mashup_description": request["mashup_description"],
                        "api_description": action.description,
                        "originating_queries": [],
                    },
                }
            candidates[action.api_name]["verifier_input"]["originating_queries"].append(origin)
        return {
            "example_id": request.get("example_id"),
            "decisions": decisions,
            "candidates": list(candidates.values()),
        }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--adapter-path", type=Path, required=True)
    parser.add_argument("--api-tokens-path", type=Path, required=True)
    parser.add_argument("--model-name-or-path")
    parser.add_argument("--device")
    parser.add_argument("--max-length", type=int)
    parser.add_argument("--input-path", type=Path, required=True)
    parser.add_argument("--output-path", type=Path, required=True)
    args = parser.parse_args()
    requests = common.read_jsonl(args.input_path)
    resolver = Resolver.from_pretrained(
        args.adapter_path, args.api_tokens_path, model_name_or_path=args.model_name_or_path,
        device=args.device, max_length=args.max_length,
    )
    args.output_path.parent.mkdir(parents=True, exist_ok=True)
    with args.output_path.open("w", encoding="utf-8") as handle:
        for request in requests:
            result = resolver.resolve_batch(request)
            handle.write(json.dumps(result, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
