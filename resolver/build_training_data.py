from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any

if __package__:
    from . import common
else:
    import common


NO_ADD_REASONS = {"ALREADY_COVERED", "NO_SEPARATE_API", "NO_ELIGIBLE_SUPPORT"}


def _atomic_reviews(row: dict[str, Any]):
    """Use reviewer-provided splits. Complementary APIs are not interchangeable positives."""
    if row.get("review") != "SPLIT":
        yield row
        return
    parts = row.get("parts")
    if not isinstance(parts, list) or len(parts) < 2:
        raise ValueError("SPLIT requires at least two reviewed atomic parts")
    for index, part in enumerate(parts, 1):
        if not isinstance(part, dict):
            raise ValueError("each reviewed part must be an object")
        yield {
            "example_id": f"{row['example_id']}.{index}",
            "input": {
                **row["input"],
                "missing_functional_requirement": part.get("retrieval_query"),
                "evidence_from_mashup": part.get("evidence_from_mashup"),
            },
            "recorded_api_names": row["recorded_api_names"],
            "review": part.get("review"),
            "supporting_api_names": part.get("supporting_api_names", []),
        }


def _reviewed_row(
    row: dict[str, Any], catalog: dict[str, str], stats: Counter
) -> dict[str, Any] | None:
    """Implement Appendix A.1 from explicit judgments of independent full support."""
    review = row.get("review")
    if review == "AMBIGUOUS":
        stats["excluded_ambiguous"] += 1
        return None
    value = common.normalize_input(row.get("input"), api_name_to_token=catalog)
    initial = {item["api_token"] for item in value["initial_api_states"]}
    recorded = set(common._strings(row.get("recorded_api_names"), "recorded_api_names"))
    supporters = set(common._strings(row.get("supporting_api_names", []), "supporting_api_names"))
    unknown = (recorded | supporters) - catalog.keys()
    if unknown:
        raise ValueError(f"unknown API names: {sorted(unknown)}")
    eligible = {name for name in supporters if catalog[name] not in initial}
    retained = {
        item["api_token"] for item in value["initial_api_states"] if item["action"] == "KEEP"
    }
    if review == "SUPPORTED" and any(catalog[name] in retained for name in supporters):
        stats["relabeled_already_covered"] += 1
        review = "ALREADY_COVERED"
    if review == "SUPPORTED":
        if not eligible:
            raise ValueError("SUPPORTED requires at least one eligible independent supporter")
        targets = recorded & eligible
        if not targets:
  
            stats["excluded_only_unrecorded"] += 1
            return None
        names = [name for name in catalog if name in targets]
        tokens = [catalog[name] for name in names]
    elif review in NO_ADD_REASONS:
        if review == "NO_ELIGIBLE_SUPPORT" and eligible:
            raise ValueError("NO_ELIGIBLE_SUPPORT conflicts with eligible supporters")
        if review == "ALREADY_COVERED" and not retained:
            raise ValueError("ALREADY_COVERED requires a retained API")
        names, tokens = [], [common.NO_ADD_TOKEN]
    else:
        raise ValueError(f"unknown or missing review: {review!r}")
    return {
        "example_id": row["example_id"],
        "source_group": "reviewed",
        "input": value,
        "positive_api_names": names,
        "positive_api_tokens": tokens,
    }


def build_training_data(
    reviews: list[dict[str, Any]],
    anchors: list[dict[str, Any]],
    specs: list[common.ActionSpec],
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Return merged train.py rows, before the seeded reviewed-only holdout."""
    catalog = common.catalog(specs)
    stats = Counter(excluded_ambiguous=0, excluded_only_unrecorded=0, relabeled_already_covered=0)
    reviewed = []
    for source in reviews:
        try:
            common._text(source.get("example_id"), "example_id")
            for part in _atomic_reviews(source):
                row = _reviewed_row(part, catalog, stats)
                if row is not None:
                    reviewed.append(row)
        except (KeyError, ValueError) as exc:
            raise ValueError(f"review {source.get('example_id')!r}: {exc}") from exc

    seen_targets = {name for row in reviewed for name in row["positive_api_names"]}
    anchor_rows = []
    anchored = set()
    for anchor in anchors:
        name = common._text(anchor.get("api_name"), "anchor api_name")
        if name not in catalog:
            raise ValueError(f"unknown anchor API: {name}")
        if name in seen_targets:
            continue
        if name in anchored:
            raise ValueError(f"duplicate catalog anchor for {name}")
        anchored.add(name)

        query = common._text(anchor.get("retrieval_query"), "anchor retrieval_query")
        anchor_rows.append({
            "example_id": f"catalog_anchor:{catalog[name]}",
            "source_group": "catalog_anchor",
            "input": {
                "mashup_description": query,
                "missing_functional_requirement": query,
                "evidence_from_mashup": query,
                "initial_api_states": [],
            },
            "positive_api_names": [name],
            "positive_api_tokens": [catalog[name]],
        })

    rows = common.prepare_training_rows(reviewed + anchor_rows, specs)
    if any(row["is_catalog_anchor"] and len(row["source_example_ids"]) != 1 for row in rows):
        raise ValueError("a standalone anchor duplicates another input; supply a distinct rewrite")
    stats.update(common.validate_training_rows(rows, specs))
    stats["catalog_anchor_rows"] = len(anchor_rows)
    stats["reviewed_api_rows"] = len(rows) - len(anchor_rows) - stats["no_add_rows"]
    stats["merged_duplicates"] = len(reviewed) + len(anchor_rows) - len(rows)
    stats["apis_without_target_or_anchor"] = len(catalog) - len(seen_targets) - len(anchored)
    return rows, dict(stats)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--api-tokens-path", type=Path, required=True)
    parser.add_argument("--reviews-path", type=Path, required=True)
    parser.add_argument("--anchors-path", type=Path, required=True)
    parser.add_argument("--output-path", type=Path, required=True)
    args = parser.parse_args()
    rows, stats = build_training_data(
        common.read_jsonl(args.reviews_path),
        common.read_jsonl(args.anchors_path),
        common.read_action_specs(args.api_tokens_path),
    )
    args.output_path.parent.mkdir(parents=True, exist_ok=True)
    with args.output_path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
