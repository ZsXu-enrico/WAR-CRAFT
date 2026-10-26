

from __future__ import annotations

import hashlib
import json
import random
import re
from typing import Any


PROTOCOL_VERSION = "joint_requirement_audit"

SYSTEM_PROMPT = """You are a Joint Requirement and Coverage Auditor for Web mashups.

Task
Read the mashup description together with the de-identified APIs that
remain in the current recommendation. In one auditable pass:
1. extract the complete minimal checklist of external Web API capabilities
   necessary to implement the stated mashup;
2. decide whether each requirement is covered by the current API set; and
3. write one retrieval query for every missing requirement.

Information boundary
- Use only mashup_description and the supplied current_api_roles.
- The current APIs are randomly ordered and assigned candidate IDs A1, A2, ... .
  Their canonical API names, ranks and benchmark labels are hidden.
- Treat api_description as authoritative. functional_role is only a proposed
  mashup-specific role and cannot expand the documented API capability.
- The current API set may help determine coverage and clarify the decomposition
  of a requirement already grounded in the mashup. It must not create a new
  requirement merely because an API happens to be present.
- Do not name, guess, or recommend a particular future API.

Requirement checklist
- Include every explicit external-service capability and every capability
  unambiguously required by the stated workflow.
- Exclude optional enrichments and generic implementation details such as UI,
  hosting, storage, analytics, advertising, authentication, mapping, payment,
  or social sharing unless the mashup explicitly requires them.
- Merge semantically equivalent requirements and keep distinct capabilities
  separate. Each requirement must be atomic, verb-led, provider-neutral, and
  5-30 words long.
- evidence_from_mashup must be a short verbatim span from the mashup
  description, preserving its exact wording and case. API documentation cannot
  substitute for evidence in the request description.
- Assign sequential IDs R1, R2, ... in workflow order. Return an empty list
  only when the mashup states no external Web API capability.

Coverage audit
- Mark a requirement COVERED only when at least one current API description
  directly supports the entire atomic capability in the mashup context.
- For every supporting API, cite its candidate_id and a short verbatim span
  from that API's own description. List every direct supporter in candidate
  order. Do not use functional_role text as authoritative evidence.
- Mark a requirement MISSING when no current API directly supports it. A
  MISSING item must have no coverage support and must include one atomic,
  provider-neutral retrieval_query of 5-30 words without candidate IDs.
- A COVERED item has an empty retrieval_query. One API may cover several
  requirements, and several APIs may cover one requirement.

Decision
- Return COMPLETE exactly when every requirement is COVERED, including the
  empty-checklist case.
- Otherwise return RESOLVE_BATCH. Include every missing requirement; do not
  cap the number of retrieval queries.

Output
Return only valid JSON in exactly this schema:
{"requirements":[{"requirement_id":"R1","canonical_requirement":"<capability>","evidence_from_mashup":"<verbatim mashup span>","status":"COVERED","coverage_support":[{"candidate_id":"A1","evidence_from_api_description":"<verbatim API-description span>"}],"retrieval_query":""},{"requirement_id":"R2","canonical_requirement":"<capability>","evidence_from_mashup":"<verbatim mashup span>","status":"MISSING","coverage_support":[],"retrieval_query":"<search capability>"}],"decision":"COMPLETE|RESOLVE_BATCH"}
"""

PROMPT_SHA256 = hashlib.sha256(SYSTEM_PROMPT.encode("utf-8")).hexdigest()


def _object(value: Any, label: str) -> dict[str, Any]:
    if isinstance(value, str):
        value = json.loads(value)
    if not isinstance(value, dict):
        raise ValueError(f"{label} must be a JSON object")
    return value


def _exact_fields(value: dict[str, Any], expected: set[str], label: str) -> None:
    if set(value) != expected:
        raise ValueError(f"{label} fields must be exactly {sorted(expected)}")


def _text(value: Any) -> str:
    if not isinstance(value, str):
        raise ValueError("text fields must be strings")
    return value.strip()


def _word_count(value: str) -> int:
    return len(re.findall(r"\b[\w'-]+\b", value, flags=re.UNICODE))


def _candidate_references(value: str) -> set[str]:
    return set(re.findall(r"\bA[1-9][0-9]*\b", value.upper()))


def _capability(value: Any, label: str) -> str:
    result = _text(value)
    if not 5 <= _word_count(result) <= 30:
        raise ValueError(f"{label} must contain 5-30 words")
    return result


def _verbatim(value: Any, source: str, label: str) -> str:
    result = _text(value)
    if not result or result not in source:
        raise ValueError(f"{label} must be a nonempty verbatim source span")
    return result


def _key(value: str) -> str:
    return re.sub(r"\W+", " ", value.casefold()).strip()


def validate_input(value: Any) -> dict[str, Any]:
    value = _object(value, "joint audit input")
    _exact_fields(
        value,
        {"mashup_description", "current_api_roles"},
        "joint audit input",
    )
    description = _text(value.get("mashup_description"))
    if not description:
        raise ValueError("mashup_description cannot be empty")
    roles = value.get("current_api_roles")
    if not isinstance(roles, list):
        raise ValueError("current_api_roles must be an array")
    normalized_roles: list[dict[str, str]] = []
    for position, role in enumerate(roles, 1):
        role = _object(role, "current API role")
        _exact_fields(
            role,
            {"candidate_id", "api_description", "functional_role"},
            "current API role",
        )
        candidate_id = _text(role.get("candidate_id")).upper()
        if candidate_id != f"A{position}":
            raise ValueError("candidate IDs must be sequential A1, A2, ...")
        api_description = _text(role.get("api_description"))
        functional_role = _text(role.get("functional_role"))
        if not api_description or not functional_role:
            raise ValueError("each current role requires description and functional role")
        normalized_roles.append(
            {
                "candidate_id": candidate_id,
                "api_description": api_description,
                "functional_role": functional_role,
            }
        )
    return {
        "mashup_description": description,
        "current_api_roles": normalized_roles,
    }


def prepare_input(
    value: Any, *, rng: random.Random | None = None
) -> tuple[dict[str, Any], dict[str, str]]:
    """Shuffle candidates once and return the prompt input and new-to-original ID map.

    Reuse one seeded RNG across tasks for reproducibility. Keep the returned
    mapping outside the LLM prompt, and use the same prepared input for rendering,
    response validation, and retries. The caller's candidate order is unchanged.
    """
    prepared = validate_input(value)
    roles = prepared["current_api_roles"]
    (rng if rng is not None else random).shuffle(roles)
    candidate_ids: dict[str, str] = {}
    for position, role in enumerate(roles, 1):
        candidate_id = f"A{position}"
        candidate_ids[candidate_id] = role["candidate_id"]
        role["candidate_id"] = candidate_id
    return prepared, candidate_ids


def validate_output(value: Any, *, prompt_input: Any) -> dict[str, Any]:
    source = validate_input(prompt_input)
    value = _object(value, "joint audit output")
    _exact_fields(value, {"requirements", "decision"}, "joint audit output")
    requirements = value.get("requirements")
    if not isinstance(requirements, list):
        raise ValueError("requirements must be an array")

    mashup_text = source["mashup_description"]
    roles_by_id = {role["candidate_id"]: role for role in source["current_api_roles"]}
    role_order = list(roles_by_id)
    normalized: list[dict[str, Any]] = []
    requirement_keys: set[str] = set()
    query_keys: set[str] = set()
    missing_count = 0

    for position, item in enumerate(requirements, 1):
        item = _object(item, "requirement")
        _exact_fields(
            item,
            {
                "requirement_id",
                "canonical_requirement",
                "evidence_from_mashup",
                "status",
                "coverage_support",
                "retrieval_query",
            },
            "requirement",
        )
        requirement_id = _text(item.get("requirement_id")).upper()
        if requirement_id != f"R{position}":
            raise ValueError("requirement IDs must be sequential R1, R2, ...")
        canonical = _capability(item.get("canonical_requirement"), "canonical_requirement")
        canonical_key = _key(canonical)
        if canonical_key in requirement_keys:
            raise ValueError("duplicate canonical requirement")
        requirement_keys.add(canonical_key)
        mashup_evidence = _verbatim(
            item.get("evidence_from_mashup"), mashup_text, "evidence_from_mashup"
        )
        status = _text(item.get("status")).upper()
        if status not in {"COVERED", "MISSING"}:
            raise ValueError("status must be COVERED or MISSING")
        supports = item.get("coverage_support")
        if not isinstance(supports, list):
            raise ValueError("coverage_support must be an array")
        normalized_supports: list[dict[str, str]] = []
        seen_supports: set[str] = set()
        for support in supports:
            support = _object(support, "coverage support")
            _exact_fields(
                support,
                {"candidate_id", "evidence_from_api_description"},
                "coverage support",
            )
            candidate_id = _text(support.get("candidate_id")).upper()
            if candidate_id not in roles_by_id or candidate_id in seen_supports:
                raise ValueError("coverage support has an unknown or duplicate candidate ID")
            seen_supports.add(candidate_id)
            evidence = _verbatim(
                support.get("evidence_from_api_description"),
                roles_by_id[candidate_id]["api_description"],
                "evidence_from_api_description",
            )
            normalized_supports.append(
                {
                    "candidate_id": candidate_id,
                    "evidence_from_api_description": evidence,
                }
            )
        selected = set(seen_supports)
        if [row["candidate_id"] for row in normalized_supports] != [
            candidate_id for candidate_id in role_order if candidate_id in selected
        ]:
            raise ValueError("coverage support must preserve candidate order")

        query = _text(item.get("retrieval_query"))
        if status == "COVERED":
            if not normalized_supports or query:
                raise ValueError("COVERED requires support and an empty retrieval_query")
        else:
            missing_count += 1
            if normalized_supports:
                raise ValueError("MISSING requires empty coverage_support")
            query = _capability(query, "retrieval_query")
            if _candidate_references(query) & roles_by_id.keys():
                raise ValueError("retrieval_query must not mention candidate IDs")
            query_key = _key(query)
            if query_key in query_keys:
                raise ValueError("duplicate retrieval query")
            query_keys.add(query_key)

        normalized.append(
            {
                "requirement_id": requirement_id,
                "canonical_requirement": canonical,
                "evidence_from_mashup": mashup_evidence,
                "status": status,
                "coverage_support": normalized_supports,
                "retrieval_query": query,
            }
        )

    decision = _text(value.get("decision")).upper()
    expected_decision = "RESOLVE_BATCH" if missing_count else "COMPLETE"
    if decision != expected_decision:
        raise ValueError(f"decision must be {expected_decision}")
    return {"requirements": normalized, "decision": decision}


def render_user(value: Any) -> str:
    """Serialize prepare_input's payload without reshuffling its candidate IDs."""
    payload = json.dumps(
        validate_input(value), ensure_ascii=False, sort_keys=True, separators=(",", ":")
    )
    return f"Input JSON:\n{payload}\nReturn only the output JSON."
