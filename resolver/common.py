

from __future__ import annotations

import json
import random
import re
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch


NO_ADD_TOKEN = "<NO_ADD>"

SYSTEM_PROMPT = """You are a catalog-constrained Web API Resolver.

Given the mashup request, one atomic missing-capability query, its verbatim
request evidence, and all initial API action tokens labeled KEEP or DELETE,
return exactly one eligible API action token or <NO_ADD>.
KEEP identifies the retained set; DELETE identifies removed initial candidates.
Neither KEEP nor DELETE tokens may be selected for addition.
Return <NO_ADD> when the retained set already covers the query, a separate API
is unnecessary, or no eligible catalog API independently supports the query.
Do not explain the answer or output anything except the single action token."""


@dataclass(frozen=True)
class ActionSpec:
    api_name: str | None
    token: str
    description: str


def _text(value: Any, label: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{label} must be a nonempty string")
    return value.strip()


def _strings(value: Any, label: str) -> list[str]:
    if not isinstance(value, list):
        raise ValueError(f"{label} must be an array")
    values = [_text(item, label) for item in value]
    if len(values) != len(set(values)):
        raise ValueError(f"{label} must not contain duplicates")
    return values


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open(encoding="utf-8-sig") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"invalid JSON at {path}:{line_number}") from exc
            if not isinstance(row, dict):
                raise ValueError(f"expected a JSON object at {path}:{line_number}")
            rows.append(row)
    if not rows:
        raise ValueError(f"no rows in {path}")
    return rows


def catalog(specs: list[ActionSpec]) -> dict[str, str]:
    """Require exactly the action space T plus the single abstention action."""
    names: dict[str, str] = {}
    tokens: set[str] = set()
    for spec in specs:
        if spec.token in tokens:
            raise ValueError(f"duplicate action token: {spec.token}")
        tokens.add(spec.token)
        if spec.api_name is None:
            if spec.token != NO_ADD_TOKEN:
                raise ValueError("the only non-API action is <NO_ADD>")
        else:
            name = _text(spec.api_name, "api_name")
            if name in names or not re.fullmatch(r"<API_[^<>\s]+>", spec.token):
                raise ValueError(f"invalid or duplicate API action: {name!r}")
            _text(spec.description, "API description")
            names[name] = spec.token
    if not names or NO_ADD_TOKEN not in tokens:
        raise ValueError("action specs require documented APIs and exactly one <NO_ADD>")
    return names


def read_action_specs(api_tokens_path: Path) -> list[ActionSpec]:
    specs = [
        ActionSpec(
            _text(row.get("api_name"), "api_name"),
            _text(row.get("api_token"), "api_token"),
            _text(row.get("description"), "description"),
        )
        for row in read_jsonl(api_tokens_path)
    ]
    specs.append(ActionSpec(None, NO_ADD_TOKEN, "Do not add an API in this state."))
    catalog(specs)
    return specs


def normalize_input(
    prompt_input: dict[str, Any], *, api_name_to_token: Mapping[str, str]
) -> dict[str, Any]:

    if not isinstance(prompt_input, dict):
        raise ValueError("resolver input must be an object")
    description = _text(prompt_input.get("mashup_description"), "mashup_description")
    query = _text(
        prompt_input.get("missing_functional_requirement"), "missing_functional_requirement"
    )
    if not 5 <= len(re.findall(r"\b[\w'-]+\b", query)) <= 30:
        raise ValueError("missing_functional_requirement must contain 5-30 words")
    evidence = _text(prompt_input.get("evidence_from_mashup"), "evidence_from_mashup")
    if evidence not in description:
        raise ValueError("evidence_from_mashup must be a verbatim request span")
    catalog_tokens = set(api_name_to_token.values())

    kept_tokens: set[str] | None = None
    if "current_api_slots" in prompt_input:
        slots = prompt_input["current_api_slots"]
        if not isinstance(slots, list):
            raise ValueError("current_api_slots must be an array")
        kept_tokens = set()
        for slot in slots:
            if not isinstance(slot, dict):
                raise ValueError("current_api_slots entries must be objects")
            name = _text(slot.get("api_name"), "current API name")
            if name not in api_name_to_token:
                raise ValueError(f"current API is absent from the catalog: {name}")
            token = api_name_to_token[name]
            if token in kept_tokens:
                raise ValueError(f"duplicate current API: {name}")
            kept_tokens.add(token)

    unavailable: list[str] | None = None
    if "unavailable_api_tokens" in prompt_input:
        unavailable = _strings(prompt_input["unavailable_api_tokens"], "unavailable_api_tokens")
        if set(unavailable) - catalog_tokens:
            raise ValueError("unavailable_api_tokens contains a non-catalog action")

    if "initial_api_states" in prompt_input:
        raw_states = prompt_input["initial_api_states"]
        if not isinstance(raw_states, list):
            raise ValueError("initial_api_states must be an array")
        states: list[dict[str, str]] = []
        seen: set[str] = set()
        for state in raw_states:
            if not isinstance(state, dict) or set(state) != {"api_token", "action"}:
                raise ValueError("initial states require exactly api_token and action")
            token = _text(state["api_token"], "initial API token")
            action = _text(state["action"], "initial API action").upper()
            if token not in catalog_tokens or token in seen:
                raise ValueError("initial API tokens must be distinct catalog tokens")
            if action not in {"KEEP", "DELETE"}:
                raise ValueError("initial API actions must be KEEP or DELETE")
            seen.add(token)
            states.append({"api_token": token, "action": action})
        if unavailable is not None and set(unavailable) != seen:
            raise ValueError("unavailable_api_tokens disagrees with initial_api_states")
        actual_kept = {state["api_token"] for state in states if state["action"] == "KEEP"}
        if kept_tokens is not None and kept_tokens != actual_kept:
            raise ValueError("current_api_slots disagrees with initial KEEP decisions")
    else:
        if unavailable is None or kept_tokens is None:
            raise ValueError(
                "provide initial_api_states, or both unavailable_api_tokens and "
                "current_api_slots; do not infer an empty recommendation state"
            )
        if not kept_tokens.issubset(unavailable):
            raise ValueError("every retained API must belong to the initial set")
        states = [
            {"api_token": token, "action": "KEEP" if token in kept_tokens else "DELETE"}
            for token in unavailable
        ]

    return {
        "mashup_description": description,
        "missing_functional_requirement": query,
        "evidence_from_mashup": evidence,
        "initial_api_states": states,
    }


def render_user(
    prompt_input: dict[str, Any], *, api_name_to_token: Mapping[str, str]
) -> str:
    value = normalize_input(prompt_input, api_name_to_token=api_name_to_token)
    states = json.dumps(value["initial_api_states"], ensure_ascii=False, separators=(",", ":"))
    return (
        f"Mashup description:\n{value['mashup_description']}\n\n"
        f"Retrieval query:\n{value['missing_functional_requirement']}\n\n"
        f"Evidence from mashup:\n{value['evidence_from_mashup']}\n\n"
        f"Initial APIs with Role Writer decisions:\n{states}\n\n"
        "Return exactly one eligible API action token or <NO_ADD>."
    )


def render_prompt(
    tokenizer: Any,
    prompt_input: dict[str, Any],
    *,
    api_name_to_token: Mapping[str, str],
) -> str:
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": render_user(
            prompt_input, api_name_to_token=api_name_to_token
        )},
    ]
    return tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )


def encode_prompt(
    tokenizer: Any,
    prompt_input: dict[str, Any],
    *,
    api_name_to_token: Mapping[str, str],
    max_length: int,
    example_id: str,
) -> list[int]:
    prompt = render_prompt(tokenizer, prompt_input, api_name_to_token=api_name_to_token)
    ids = tokenizer(prompt, add_special_tokens=False).input_ids
    if not ids or len(ids) > max_length:
        raise ValueError(
            "resolver prompt must fit max_length without truncation: "
            f"example_id={example_id}, tokens={len(ids)}, max_length={max_length}"
        )
    return ids


def action_token_ids(tokenizer: Any, specs: list[ActionSpec]) -> list[int]:
    catalog(specs)
    output: list[int] = []
    for spec in specs:
        values = tokenizer.encode(spec.token, add_special_tokens=False)
        if len(values) != 1 or values[0] == getattr(tokenizer, "unk_token_id", None):
            raise ValueError(f"action {spec.token!r} is not a dedicated token: {values}")
        output.append(int(values[0]))
    if len(set(output)) != len(output):
        raise ValueError("action tokens do not map to unique token IDs")
    return output


def _normalize_row(
    row: dict[str, Any], name_to_token: Mapping[str, str]
) -> dict[str, Any]:
    value = normalize_input(row.get("input"), api_name_to_token=name_to_token)
    initial = {state["api_token"] for state in value["initial_api_states"]}
    initial_names = {name for name, token in name_to_token.items() if token in initial}
    if "masked_api_names" in row:
        masked = set(_strings(row["masked_api_names"], "masked_api_names"))
        if masked != initial_names:
            raise ValueError("masked_api_names must match all initial KEEP and DELETE APIs")
    ignored = set(_strings(row.get("ignored_api_names", []), "ignored_api_names"))
    if not ignored.issubset(initial_names):
        raise ValueError("ignored_api_names cannot exclude eligible catalog actions")

    names = _strings(row.get("positive_api_names", []), "positive_api_names")
    tokens = _strings(row.get("positive_api_tokens"), "positive_api_tokens")
    if tokens == [NO_ADD_TOKEN]:
        if names:
            raise ValueError("<NO_ADD> must not have positive API names")
    else:
        if not names or set(names) - name_to_token.keys():
            raise ValueError("positive API names must be nonempty catalog members")
        if set(tokens) != {name_to_token[name] for name in names}:
            raise ValueError("positive API names and tokens disagree")
    if initial.intersection(tokens):
        raise ValueError("a positive action cannot be an initial KEEP or DELETE API")
    if type(row.get("sample_weight", 1)) not in (int, float) or row.get("sample_weight", 1) != 1:
        raise ValueError("the paper objective uses equally weighted states")
    return {
        **row,
        "example_id": _text(row.get("example_id"), "example_id"),
        "input": value,
        "positive_api_names": names,
        "positive_api_tokens": tokens,
    }


def active_action_mask(
    normalized_input: dict[str, Any], specs: list[ActionSpec]
) -> torch.Tensor:
    """Eq. (7) excludes every initial API, including those marked DELETE."""
    initial = {state["api_token"] for state in normalized_input["initial_api_states"]}
    return torch.tensor([spec.token not in initial for spec in specs], dtype=torch.bool)


def next_action_logits(
    logits: torch.Tensor, attention_mask: torch.Tensor, action_ids: list[int]
) -> torch.Tensor:
    """Read the first decoding step after each right-padded prompt."""
    positions = attention_mask.sum(dim=1).to(logits.device) - 1
    batch = torch.arange(logits.shape[0], device=logits.device)
    ids = torch.tensor(action_ids, device=logits.device, dtype=torch.long)
    return logits[batch, positions].index_select(-1, ids).float()


def row_loss_masks(
    row: dict[str, Any], specs: list[ActionSpec]
) -> tuple[torch.Tensor, torch.Tensor]:
    """Eq. (7): mask exactly the initial APIs; <NO_ADD> is always active."""
    row = _normalize_row(row, catalog(specs))
    targets = set(row["positive_api_tokens"])
    active = active_action_mask(row["input"], specs)
    positive = torch.tensor([spec.token in targets for spec in specs], dtype=torch.bool)
    if not positive.any() or not torch.all(active[positive]):
        raise ValueError("positive actions must form a nonempty subset of active actions")
    return active, positive


def validate_training_rows(
    rows: list[dict[str, Any]], specs: list[ActionSpec]
) -> dict[str, int]:
    if not rows:
        raise ValueError("training rows cannot be empty")
    name_to_token = catalog(specs)
    seen_ids: set[str] = set()
    stats = {"rows": 0, "no_add_rows": 0, "multi_positive_rows": 0, "rows_with_masked_apis": 0}
    for row in rows:
        row = _normalize_row(row, name_to_token)
        if row["example_id"] in seen_ids:
            raise ValueError(f"duplicate example_id: {row['example_id']}")
        seen_ids.add(row["example_id"])
        stats["rows"] += 1
        stats["no_add_rows"] += int(row["positive_api_tokens"] == [NO_ADD_TOKEN])
        stats["multi_positive_rows"] += int(len(row["positive_api_tokens"]) > 1)
        stats["rows_with_masked_apis"] += int(bool(row["input"]["initial_api_states"]))
    return stats


def prepare_training_rows(
    rows: list[dict[str, Any]],
    specs: list[ActionSpec],
    *,
    anchor_source_group: str = "catalog_anchor",
) -> list[dict[str, Any]]:
    validate_training_rows(rows, specs)
    name_to_token = catalog(specs)
    merged: dict[str, dict[str, Any]] = {}
    for raw in rows:
        row = _normalize_row(raw, name_to_token)
        # train.py may receive rows already merged by build_training_data.py.
        source_ids = _strings(row.get("source_example_ids", [row["example_id"]]), "source_example_ids")
        if not source_ids or source_ids[0] != row["example_id"]:
            raise ValueError("source_example_ids must start with the example_id")
        is_anchor = row.get("source_group") == anchor_source_group
        if is_anchor and (
            row["input"]["initial_api_states"]
            or len(row["positive_api_tokens"]) != 1
            or row["positive_api_tokens"] == [NO_ADD_TOKEN]
        ):
            raise ValueError("a catalog anchor must be standalone with one API target")
        key = json.dumps(row["input"], ensure_ascii=False, sort_keys=True, separators=(",", ":"))
        if key not in merged:
            merged[key] = {
                **row,
                "is_catalog_anchor": is_anchor,
                "source_example_ids": source_ids,
            }
            continue
        existing = merged[key]
        targets = set(existing["positive_api_tokens"]) | set(row["positive_api_tokens"])
        if NO_ADD_TOKEN in targets and len(targets) != 1:
            raise ValueError("duplicate input has conflicting API and <NO_ADD> labels")
        existing["positive_api_tokens"] = [spec.token for spec in specs if spec.token in targets]
        existing["positive_api_names"] = [
            spec.api_name for spec in specs if spec.token in targets and spec.api_name is not None
        ]
        existing["is_catalog_anchor"] |= is_anchor
        existing["source_example_ids"].extend(source_ids)
    return list(merged.values())


def split_training_rows(
    rows: list[dict[str, Any]], *, seed: int = 42
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    if any(type(row.get("is_catalog_anchor")) is not bool for row in rows):
        raise ValueError("prepare and merge training rows before splitting")
    reviewed = [index for index, row in enumerate(rows) if not row["is_catalog_anchor"]]
    if len(reviewed) == len(rows):
        raise ValueError(
            "no catalog anchors found; check source_group or --catalog-anchor-source-group"
        )
    if len(reviewed) < 2:
        raise ValueError("at least two distinct reviewed states are required for a holdout")
    keys = [json.dumps(row["input"], sort_keys=True) for row in rows]
    if len(set(keys)) != len(keys):
        raise ValueError("merge duplicate inputs before creating the validation split")
    random.Random(seed).shuffle(reviewed)
    validation_ids = set(reviewed[:max(1, round(len(reviewed) * 0.1))])
    train = [row for index, row in enumerate(rows) if index not in validation_ids]
    validation = [row for index, row in enumerate(rows) if index in validation_ids]
    return train, validation
