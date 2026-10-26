
from __future__ import annotations

import hashlib
import json
import re
from typing import Any


COMMIT_VERIFIER_PROTOCOL_VERSION = "commit_verifier"

COMMIT_VERIFIER_SYSTEM_PROMPT = """You are a Web API Commit Verifier.

Task
A catalog-constrained Resolver has proposed one API for one or more missing
requirements. In this single call, check every originating query separately
against this API's description in the mashup context. The API is accepted
exactly when at least one originating query is supported. Write one
functional role for each accepted API.

Information boundary
- Use only mashup_description, api_description, and originating_queries.
- Each query has a requirement_id and a retrieval_query. Preserve these
  associations; requirement IDs need not be consecutive for this API.
- Queries specify the capabilities to check. Only api_description is evidence
  of API capability; neither a query nor the mashup establishes API support.
- Canonical API names, historical API usage, benchmark answers, retrieval
  scores, alternative APIs, and the current API set are withheld.
- Do not infer capabilities from outside knowledge or a remembered provider.

Query-level verification
- Return one judgment per originating query, in input order.
- Mark SUPPORTED only when api_description directly supports the entire
  atomic capability of that query in the mashup context. Cite a verbatim,
  case-sensitive span of at least two whole words from api_description and
  leave rationale empty.
- Otherwise mark UNSUPPORTED, leave evidence_from_api_description empty, and
  give a brief description-grounded rationale. Partial support, topical overlap,
  and an undocumented implementation possibility are insufficient.
- If documented support cannot be established, mark the query UNSUPPORTED.
- The API need not support every query or implement the whole mashup. However,
  supporting a different mashup function does not establish support for any
  originating query.

API-level decision
- Do not return ACCEPT or REJECT. The decision is assigned from your query
  judgments: ACCEPT if at least one query is SUPPORTED, otherwise REJECT.
- Preserve all query-level judgments, including unsupported ones for an
  accepted API. Acceptance does not imply support for every query.
- Do not recommend another API or judge whether the whole API set is complete.

Functional role
- For an accepted API, select one representative SUPPORTED query and record its
  requirement_id as role_requirement_id. Write exactly one functional_role
  describing that supported contribution, grounded in the mashup and API
  description. Do not combine unrelated queries or claim unsupported functions.
- Write one atomic, verb-led capability in 5-30 words, without an API name,
  requirement IDs, hidden labels, confidence, comparisons, caveats, or a
  decision explanation.
- For a rejected API, omit functional_role and role_requirement_id.

Output
Return valid JSON only, with no extra fields. Each query_judgments entry has
exactly requirement_id, status, evidence_from_api_description, and rationale.
Use the first enclosing schema for an accepted API and the second otherwise:
{"query_judgments":[{"requirement_id":"R2","status":"SUPPORTED","evidence_from_api_description":"<verbatim API span>","rationale":""},{"requirement_id":"R3","status":"UNSUPPORTED","evidence_from_api_description":"","rationale":"<description-grounded mismatch>"}],"role_requirement_id":"R2","functional_role":"<one supported mashup-specific contribution>"}
{"query_judgments":[{"requirement_id":"R3","status":"UNSUPPORTED","evidence_from_api_description":"","rationale":"<description-grounded mismatch>"}]}
"""

COMMIT_VERIFIER_PROMPT_SHA256 = hashlib.sha256(
    COMMIT_VERIFIER_SYSTEM_PROMPT.encode("utf-8")
).hexdigest()


def _text(value: Any) -> str:
    if not isinstance(value, str):
        raise ValueError("text fields must be strings")
    return value.strip()


def _word_count(value: str) -> int:
    return len(re.findall(r"\b[\w'-]+\b", value, flags=re.UNICODE))


def _capability(value: Any, label: str) -> str:
    text = _text(value)
    if not 5 <= _word_count(text) <= 30:
        raise ValueError(f"{label} must contain 5-30 words")
    return text


def _verbatim_span(evidence: str, description: str, min_words: int = 2) -> bool:
    if _word_count(evidence) < min_words:
        return False
    
    pattern = r"(?<!\w)(?<!\w['-])" + re.escape(evidence) + r"(?!\w)(?!['-]\w)"
    return re.search(pattern, description) is not None


def _json_object(value: Any, label: str) -> dict[str, Any]:
    if isinstance(value, str):
        value = json.loads(value)
    if not isinstance(value, dict):
        raise ValueError(f"{label} must be a JSON object")
    return value


def _exact_fields(value: dict[str, Any], fields: set[str], label: str) -> None:
    if set(value) != fields:
        raise ValueError(f"{label} fields must be exactly {sorted(fields)}")


def validate_input(value: Any) -> dict[str, Any]:
    value = _json_object(value, "Commit Verifier input")
    description_fields = {"mashup_description", "api_description"}
    _exact_fields(value, description_fields | {"originating_queries"}, "Commit Verifier input")
    normalized: dict[str, Any] = {
        key: _text(value[key]) for key in sorted(description_fields)
    }
    if any(not normalized[key] for key in description_fields):
        raise ValueError("Commit Verifier descriptions cannot be empty")

    queries = value["originating_queries"]
    if not isinstance(queries, list) or not queries:
        raise ValueError("originating_queries must be a nonempty array")
    normalized_queries: list[dict[str, str]] = []
    seen_ids: set[str] = set()
    for query in queries:
        query = _json_object(query, "originating query")
        _exact_fields(query, {"requirement_id", "retrieval_query"}, "originating query")
        requirement_id = _text(query["requirement_id"]).upper()
        if not re.fullmatch(r"R[1-9][0-9]*", requirement_id) or requirement_id in seen_ids:
            raise ValueError("originating query IDs must be distinct requirement IDs")
        seen_ids.add(requirement_id)
        normalized_queries.append({
            "requirement_id": requirement_id,
            "retrieval_query": _capability(query["retrieval_query"], "retrieval_query"),
        })
    normalized["originating_queries"] = normalized_queries
    return normalized


def validate_output(value: Any, *, prompt_input: Any) -> dict[str, Any]:
    """Validate every query association and evidence span, then assign the decision."""
    source = validate_input(prompt_input)
    value = _json_object(value, "Commit Verifier output")
    judgments = value.get("query_judgments")
    queries = source["originating_queries"]
    if not isinstance(judgments, list) or len(judgments) != len(queries):
        raise ValueError("exactly one judgment is required per originating query")

    normalized_judgments: list[dict[str, str]] = []
    supported_ids: set[str] = set()
    for query, judgment in zip(queries, judgments):
        judgment = _json_object(judgment, "query judgment")
        _exact_fields(
            judgment,
            {"requirement_id", "status", "evidence_from_api_description", "rationale"},
            "query judgment",
        )
        requirement_id = _text(judgment["requirement_id"]).upper()
        if requirement_id != query["requirement_id"]:
            raise ValueError("query judgments must preserve originating query IDs and order")
        status = _text(judgment["status"]).upper()
        evidence = _text(judgment["evidence_from_api_description"])
        rationale = _text(judgment["rationale"])
        if status == "SUPPORTED":
            if not _verbatim_span(evidence, source["api_description"]) or rationale:
                raise ValueError(
                    "SUPPORTED requires a verbatim API span of at least two whole words "
                    "and an empty rationale"
                )
            supported_ids.add(requirement_id)
        elif status == "UNSUPPORTED":
            if evidence or not rationale:
                raise ValueError("UNSUPPORTED requires no support evidence and a nonempty rationale")
        else:
            raise ValueError("query status must be SUPPORTED or UNSUPPORTED")
        normalized_judgments.append({
            "requirement_id": requirement_id,
            "status": status,
            "evidence_from_api_description": evidence,
            "rationale": rationale,
        })

    decision = "ACCEPT" if supported_ids else "REJECT"
    fields = {"query_judgments"}
    if decision == "ACCEPT":
        fields |= {"functional_role", "role_requirement_id"}
    _exact_fields(value, fields, f"{decision} output")
    normalized: dict[str, Any] = {
        "decision": decision,
        "query_judgments": normalized_judgments,
    }
    if decision == "ACCEPT":
        role_id = _text(value["role_requirement_id"]).upper()
        if role_id not in supported_ids:
            raise ValueError("role_requirement_id must identify a SUPPORTED originating query")
        normalized["role_requirement_id"] = role_id
        role = _capability(value["functional_role"], "functional_role")
        query_ids = {query["requirement_id"] for query in queries}
        if set(re.findall(r"\bR[1-9][0-9]*\b", role.upper())) & query_ids:
            raise ValueError("functional_role must not mention requirement IDs")
        normalized["functional_role"] = role
    return normalized


def render_user(value: Any) -> str:
    payload = json.dumps(
        validate_input(value),
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    )
    return f"Input JSON:\n{payload}\nReturn only the output JSON."
