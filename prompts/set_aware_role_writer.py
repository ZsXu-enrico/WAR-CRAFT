

from __future__ import annotations

import hashlib
import json
import re
from typing import Any


PROTOCOL_VERSION = "set_aware_role_writer"
DELETE_REASON_CODES = frozenset({"UNSUPPORTED", "REDUNDANT"})

SYSTEM_PROMPT = """You are a Set-Aware API Role Writer.

Task
Given one web mashup description and the complete ordered set of anonymous API
candidates proposed by a base recommender, jointly evaluate all candidates in
this single call. Decide which APIs have a concrete, nonredundant role in
implementing the mashup. Keep every justified API and write exactly one
mashup-specific functional role for it. Delete an API only when it is clearly
unsupported or clearly redundant within this candidate set.

Information boundary
- Use only mashup_description and the supplied candidate records.
- Each candidate contains only candidate_id and api_description. Canonical
  API-name fields are not supplied. Use candidate IDs only as references, not
  as evidence of capability or preference.
- Use each full api_description as the sole evidence of that candidate's
  documented capabilities. Do not infer capabilities from a remembered
  API name, brand, or outside knowledge.


Local support
- KEEP an API when its documented capability can directly provide at least one
  observable function needed by the mashup.
- A provider name in the mashup is evidence for the requested function, but a
  different provider is not automatically a distinct contribution.
- DELETE an API with reason_code UNSUPPORTED when it has only topical or
  lexical overlap, cannot perform an observable mashup function, or requires
  an invented capability or unstated workflow.

Set-aware redundancy
- After establishing local support, compare the complete contribution of every
  supported API with the other supported candidates.
- DELETE a locally supported candidate with reason_code REDUNDANT only when
  another retained API fully subsumes its complete documented mashup-relevant
  contribution without losing any distinction required by the request, such
  as a data source or communication channel.
- Do not infer redundancy merely from similar wording, category overlap, a
  shared requirement, or membership in the same API family.
- Preserve candidates with distinct operations, modalities, communication
  channels, geographic coverage, or provider-specific content that the mashup
  can actually use. Different vendors alone do not make two interchangeable
  mapping, geocoding, search, or messaging functions nonredundant.
- Preserve multiple candidates when the mashup requests comparison,
  aggregation, cross-provider search, fallback, or explicitly names them.
- Among fully interchangeable candidates, retain the API whose documented
  capabilities most directly match the mashup request. Make this comparison
  from the request and full descriptions, not from candidate order. 

Functional-role writing
- Write one atomic, verb-led capability, not a list of unrelated functions.
- State the API's distinct contribution in this mashup, not a generic summary.
- Ground the role in both the mashup and the API description.
- Use 5-30 words and do not include the API name, candidate IDs, hidden labels,
  confidence, comparisons, or explanations.

Deletion rationale
- Every DELETE decision must include reason_code UNSUPPORTED or REDUNDANT and
  one brief, description-grounded rationale. Check local support first; do
  not call an unsupported candidate redundant.
- For REDUNDANT, identify the retained candidate by candidate_id and explain
  why it supplies the deleted candidate's entire request-relevant contribution.
  Apart from the deleted candidate itself, cite only retained candidates.
- Do not introduce canonical API names or propose replacement APIs.
- The retained set may be empty. Do not restore a deleted candidate or add
  a fallback API in this stage; pass only the KEEP set to the Joint Requirement
  Auditor. The downstream controller must exclude DELETE candidates from later
  API-addition actions.

Output
Return valid JSON only. Include exactly one decision for every candidate, in
the original candidate order, using exactly these decision schemas:
{"candidate_id":"A1","action":"KEEP","functional_role":"<one concise distinct capability>"}
{"candidate_id":"A2","action":"DELETE","reason_code":"UNSUPPORTED","rationale":"<brief description-grounded capability mismatch>"}
{"candidate_id":"A3","action":"DELETE","reason_code":"REDUNDANT","rationale":"<retained candidate ID and its fully subsuming contribution>"}
The enclosing schema is:
{"decisions":[<one decision per candidate>]}
"""

PROMPT_SHA256 = hashlib.sha256(SYSTEM_PROMPT.encode("utf-8")).hexdigest()


def _object(value: Any, label: str) -> dict[str, Any]:
    if isinstance(value, str):
        value = json.loads(value)
    if not isinstance(value, dict):
        raise ValueError(f"{label} must be a JSON object")
    return value


def _text(value: Any) -> str:
    if not isinstance(value, str):
        raise ValueError("text fields must be strings")
    return value.strip()


def _word_count(value: str) -> int:
    return len(re.findall(r"\b[\w'-]+\b", value, flags=re.UNICODE))


def _candidate_references(value: str) -> set[str]:
    return set(re.findall(r"\bA[1-9][0-9]*\b", value.upper()))


def validate_input(value: Any) -> dict[str, Any]:
    value = _object(value, "set-aware Role Writer input")
    expected = {"mashup_description", "candidates"}
    if set(value) != expected:
        raise ValueError(f"input fields must be exactly {sorted(expected)}")

    mashup_description = _text(value.get("mashup_description"))
    if not mashup_description:
        raise ValueError("mashup_description cannot be empty")
    candidates = value.get("candidates")
    if not isinstance(candidates, list) or not candidates:
        raise ValueError("candidates must be a nonempty array")

    normalized: list[dict[str, str]] = []
    for position, candidate in enumerate(candidates, 1):
        candidate = _object(candidate, "candidate")
        fields = {"candidate_id", "api_description"}
        if set(candidate) != fields:
            raise ValueError(f"candidate fields must be exactly {sorted(fields)}")
        candidate_id = _text(candidate.get("candidate_id")).upper()
        if candidate_id != f"A{position}":
            raise ValueError("candidate IDs must be sequential A1, A2, ...")
        api_description = _text(candidate.get("api_description"))
        if not api_description:
            raise ValueError(f"{candidate_id} has an empty description")
        normalized.append(
            {
                "candidate_id": candidate_id,
                "api_description": api_description,
            }
        )
    return {"mashup_description": mashup_description, "candidates": normalized}


def validate_output(value: Any, *, prompt_input: Any) -> dict[str, Any]:
    value = _object(value, "set-aware Role Writer output")
    if set(value) != {"decisions"} or not isinstance(value["decisions"], list):
        raise ValueError("output must contain exactly a decisions array")
    normalized_input = validate_input(prompt_input)
    candidates = normalized_input["candidates"]
    decisions = value["decisions"]
    if len(decisions) != len(candidates):
        raise ValueError("output must contain exactly one decision per candidate")
    candidate_ids = {candidate["candidate_id"] for candidate in candidates}

    normalized: list[dict[str, str]] = []
    for candidate, decision in zip(candidates, decisions):
        decision = _object(decision, "candidate decision")
        candidate_id = _text(decision.get("candidate_id")).upper()
        if candidate_id != candidate["candidate_id"]:
            raise ValueError("decisions must preserve candidate order and IDs")
        action = _text(decision.get("action")).upper()
        if action == "DELETE" and set(decision) == {
            "candidate_id",
            "action",
            "reason_code",
            "rationale",
        }:
            reason_code = _text(decision.get("reason_code")).upper()
            if reason_code not in DELETE_REASON_CODES:
                raise ValueError("reason_code must be UNSUPPORTED or REDUNDANT")
            rationale = decision.get("rationale")
            if not isinstance(rationale, str) or not rationale.strip():
                raise ValueError("DELETE rationale must be a nonempty string")
            normalized.append(
                {
                    "candidate_id": candidate_id,
                    "action": "DELETE",
                    "reason_code": reason_code,
                    "rationale": rationale.strip(),
                }
            )
            continue
        if action == "KEEP" and set(decision) == {
            "candidate_id",
            "action",
            "functional_role",
        }:
            role = _text(decision.get("functional_role"))
            if not 5 <= _word_count(role) <= 30:
                raise ValueError("functional_role must contain 5-30 words")
            if _candidate_references(role) & candidate_ids:
                raise ValueError("functional_role must not mention candidate IDs")
            normalized.append(
                {
                    "candidate_id": candidate_id,
                    "action": "KEEP",
                    "functional_role": role,
                }
            )
            continue
        raise ValueError(f"invalid decision schema for {candidate_id}")

    retained_ids = {
        decision["candidate_id"] for decision in normalized if decision["action"] == "KEEP"
    }
    for decision in normalized:
        if decision.get("reason_code") != "REDUNDANT":
            continue
        cited = _candidate_references(decision["rationale"]) & candidate_ids
        cited.discard(decision["candidate_id"])
        if not cited & retained_ids:
            raise ValueError("REDUNDANT rationale must identify a retained candidate")
        if cited - retained_ids:
            raise ValueError("REDUNDANT rationale must not cite other deleted candidates")
    return {"decisions": normalized}


def render_user(value: Any) -> str:
    payload = json.dumps(
        validate_input(value), ensure_ascii=False, sort_keys=True, separators=(",", ":")
    )
    return f"Input JSON:\n{payload}\nReturn only the output JSON."
