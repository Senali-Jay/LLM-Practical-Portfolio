"""
Evaluation for Group 3 (Corrective and Evidence-Verified RAG).

Usage
  python evaluate.py --calibrate
  python evaluate.py
  python evaluate.py --systems baseline full --limit 10

Systems are cumulative, so each one adds a single idea to the previous one:
  baseline     basic RAG: vector top-k, no reranking
  rerank       + cross-encoder reranking
  expansion    + HyDE and alternative queries
  compression  + contextual compression
  corrective   + retrieval-quality checker, retry and early abstention
  multihop     + multi-hop retrieval
  full         + evidence verification of the final answer
"""

import argparse
import csv
import json
import re
import statistics
from pathlib import Path

from corrective_rag import Config, rank, retrieve_candidates, run_baseline, run_corrective_rag


def make_cfg(**enabled):
    flags = dict(
        use_rerank=False, use_hyde=False, use_variants=False, use_compression=False,
        use_checker=False, use_multihop=False, use_verifier=False,
    )
    flags.update(enabled)
    return Config(**flags)


STEPS = [
    ("rerank", {"use_rerank": True}),
    ("expansion", {"use_hyde": True, "use_variants": True}),
    ("compression", {"use_compression": True}),
    ("corrective", {"use_checker": True}),
    ("multihop", {"use_multihop": True}),
    ("full", {"use_verifier": True}),
]

SYSTEMS = {"baseline": None}
_acc = {}
for _name, _change in STEPS:
    _acc = {**_acc, **_change}
    SYSTEMS[_name] = make_cfg(**_acc)


def norm(text):
    text = re.sub(r"\bfour\b", "4", text.lower())
    return re.sub(r"[^a-z0-9]+", " ", text).strip()


def fact_recall(answer, key_facts):
    if not key_facts:
        return None
    answer_n = norm(answer)
    found = sum(1 for fact in key_facts if norm(fact) in answer_n)
    return found / len(key_facts)


def retrieval_hit(sources, doc_name, pages):
    """Did any retrieved chunk come from the supporting document (and page)?"""
    if not doc_name:
        return None
    for s in sources:
        if doc_name.lower() in s["document"].lower() and (not pages or s["page"] in pages):
            return True
    return False


def run_system(name, question):
    if name == "baseline":
        return run_baseline(question)
    return run_corrective_rag(question, SYSTEMS[name])


def evaluate(data, system_names, out_dir):
    out_dir.mkdir(exist_ok=True)
    summary_rows = []

    for name in system_names:
        print(f"\n=== {name} ===")
        records = []

        for item in data:
            result = run_system(name, item["question"])
            answerable = item["answerable"]
            abstained = result["abstained"]
            recall = fact_recall(result["answer"], item.get("key_facts", [])) if answerable else None

            records.append({
                "system": name,
                "id": item["id"],
                "type": item["type"],
                "answerable": answerable,
                "question": item["question"],
                "answer": result["answer"].replace("\n", " "),
                "abstained": abstained,
                "abstention_correct": abstained == (not answerable),
                "fact_recall": recall,
                "retrieval_hit": retrieval_hit(
                    result["sources"], item.get("supporting_doc"), item.get("supporting_pages")
                ) if answerable else None,
                # An unsupported answer is one given when it should not have been,
                # or one that contains none of the expected facts.
                "unsupported": (not abstained) and ((not answerable) or recall == 0),
                "verdict": result["verdict"],
                "grade": result["grade"],
                "retries": result["retries"],
                "llm_calls": result["llm_calls"],
                "latency": result["latency"],
            })
            print(f"  {item['id']}: abstained={abstained} recall={recall} latency={result['latency']}s")

        # Per-question results
        with open(out_dir / f"{name}_results.csv", "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(records[0].keys()))
            writer.writeheader()
            writer.writerows(records)

        summary_rows.append(summarise(name, records))

    with open(out_dir / "summary.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
        writer.writeheader()
        writer.writerows(summary_rows)

    print_table(summary_rows)
    print(f"\nSaved to {out_dir}/")


def mean(values):
    values = [v for v in values if v is not None]
    return round(statistics.mean(values), 3) if values else None


def summarise(name, records):
    answerable = [r for r in records if r["answerable"]]
    unanswerable = [r for r in records if not r["answerable"]]
    return {
        "system": name,
        "retrieval_hit_rate": mean([1 if r["retrieval_hit"] else 0 for r in answerable if r["retrieval_hit"] is not None]),
        "fact_recall": mean([r["fact_recall"] for r in answerable if not r["abstained"] and r["fact_recall"] is not None]),
        "answer_correct_rate": mean([1 if (r["fact_recall"] or 0) >= 0.5 and not r["abstained"] else 0 for r in answerable if r["fact_recall"] is not None]),
        "unsupported_answer_rate": mean([1 if r["unsupported"] else 0 for r in records]),
        "abstention_accuracy": mean([1 if r["abstention_correct"] else 0 for r in records]),
        "correct_abstention_rate": mean([1 if r["abstained"] else 0 for r in unanswerable]),
        "false_abstention_rate": mean([1 if r["abstained"] else 0 for r in answerable]),
        "avg_latency_s": mean([r["latency"] for r in records]),
        "avg_llm_calls": mean([r["llm_calls"] for r in records]),
    }


def print_table(rows):
    keys = list(rows[0].keys())
    widths = {k: max(len(k), *(len(str(r[k])) for r in rows)) for k in keys}
    print("\n" + "  ".join(k.ljust(widths[k]) for k in keys))
    for r in rows:
        print("  ".join(str(r[k]).ljust(widths[k]) for k in keys))


def calibrate(data):
    """Show the best reranker score for answerable and unanswerable questions."""
    cfg = make_cfg(use_rerank=True, use_checker=True)
    groups = {"answerable": [], "unanswerable": []}

    for item in data:
        docs = retrieve_candidates([item["question"]], 8)
        ranked = rank(item["question"], docs, cfg)
        if not ranked:
            continue
        best = max(score for _, score in ranked)
        groups["answerable" if item["answerable"] else "unanswerable"].append(best)
        print(f"{item['id']:>6}  best score {best:7.2f}  ({'answerable' if item['answerable'] else 'unanswerable'})")

    for label, scores in groups.items():
        if scores:
            print(f"\n{label}: min {min(scores):.2f}, mean {statistics.mean(scores):.2f}, max {max(scores):.2f}")

    if groups["answerable"] and groups["unanswerable"]:
        mid = (statistics.mean(groups["answerable"]) + statistics.mean(groups["unanswerable"])) / 2
        print(f"\nSuggested starting point: high_threshold near {mid:.1f}, low_threshold a few points below it.")
        print("Edit the values in Config (corrective_rag.py) or use the sliders in the app.")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default="eval_dataset.json")
    parser.add_argument("--systems", nargs="+", default=list(SYSTEMS.keys()), choices=list(SYSTEMS.keys()))
    parser.add_argument("--limit", type=int, default=None, help="only use the first N questions")
    parser.add_argument("--calibrate", action="store_true")
    args = parser.parse_args()

    data = json.loads(Path(args.dataset).read_text(encoding="utf-8"))
    data = [item for item in data if not item.get("skip")]
    if not data:
        parser.error("No usable evaluation questions.")
    if args.limit:
        data = data[: args.limit]

    if args.calibrate:
        calibrate(data)
    else:
        evaluate(data, args.systems, Path("results"))


if __name__ == "__main__":
    main()
