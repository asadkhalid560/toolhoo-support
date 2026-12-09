"""Pipeline-level eval (level 2): the whole RAG flow, scored with the RAG triad.

    python evals/eval_pipeline.py                  # all golden questions
    python evals/eval_pipeline.py --only return    # rows whose name contains "return"
    python evals/eval_pipeline.py --delay 2        # seconds between model calls (rate limits)
    python evals/eval_pipeline.py --relevancy-threshold 0.4

Flow for every question (retriever and generator are now WIRED, nothing is hand-fed):

    question -> rag.retrieve() (router + retrieval) -> rag.answer_stream() -> answer

Scored with the three pairs of the RAG triad. All three are reference-free, so this uses
only the questions of goldens/knowledge_goldens.json (no ideal answer / ideal context):

    ContextualRelevancy   question <-> context   is what the retriever brought relevant?
    Faithfulness          context  <-> answer    is the answer built from that context?
    AnswerRelevancy       question <-> answer    does the answer address the question?

Faithfulness and AnswerRelevancy are the same metrics as in eval_component.py; what changes
is the context they run on (retrieved instead of golden). A drop against the component
scores means the retriever's real output is making the generator's job harder.

A question that the router does NOT send to the knowledge branch counts as a failure here
(all golden questions are policy / know-how questions), and is reported as "Routing".

Reuses the judge (ChatGPT by default) and helpers of eval_component.py.
"""

import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # project root: config, rag, products

from config import (  # noqa: E402
    CHAT_MODEL, CHUNK_OVERLAP, CHUNK_SIZE, KNOWLEDGE_MAX_CHUNKS, KNOWLEDGE_MIN_SIMILARITY,
)
from eval_component import (  # noqa: E402
    JUDGE_MODEL,
    JUDGE_PROVIDER,
    REPORT as COMPONENT_REPORT,
    THRESHOLD,
    build_judge,
    load_goldens,
    score_cases,
    summarize,
)

REPORT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "eval_pipeline_report.json")
# Contextual relevancy looks INSIDE every chunk, so a chunk with one useful line and a lot of
# surrounding text scores low even when retrieval is fine (notes, ch. 14: 0.42 at 0.99 recall).
# That is why its default bar is lower than the other two.
RELEVANCY_THRESHOLD = 0.5


def run_pipeline(goldens, judge, delay, relevancy_threshold):
    import rag
    from deepeval.metrics import AnswerRelevancyMetric, ContextualRelevancyMetric, FaithfulnessMetric
    from deepeval.test_case import LLMTestCase

    rag.sync_knowledge()
    cases, names, misrouted = [], [], []
    for g in goldens:
        sources = rag.retrieve(g["query"])
        if delay:
            time.sleep(delay)
        went_to_knowledge = bool(sources) and not rag.is_direct(sources) \
            and all(s.source.endswith((".md", ".txt")) for s in sources)
        if not went_to_knowledge:
            got = "direct reply" if rag.is_direct(sources) else \
                  ("nothing retrieved" if not sources else sources[0].source)
            misrouted.append({"name": g["name"], "question": g["query"], "metrics": {
                "Routing": {"score": 0.0, "passed": False,
                            "reason": f"expected the knowledge branch, got: {got}"}}})
            continue
        answer = "".join(rag.answer_stream(g["query"], sources, []))
        if delay:
            time.sleep(delay)
        cases.append(LLMTestCase(
            input=g["query"],
            actual_output=answer,
            retrieval_context=[s.text for s in sources],
        ))
        names.append(g["name"])

    metrics = [
        ContextualRelevancyMetric(threshold=relevancy_threshold, model=judge,
                                  include_reason=True, async_mode=False),
        FaithfulnessMetric(threshold=THRESHOLD, model=judge, include_reason=True, async_mode=False),
        AnswerRelevancyMetric(threshold=THRESHOLD, model=judge, include_reason=True, async_mode=False),
    ]
    results = score_cases("PIPELINE (retriever -> generator, RAG triad)", cases, metrics, delay, names)
    for r, case in zip(results, cases):
        r["answer"] = case.actual_output
        r["retrieved_chunks"] = len(case.retrieval_context)
    if misrouted:
        print("\nMisrouted (counted as failures):")
        for m in misrouted:
            print(f"[FAIL] {m['name']:<26} {m['metrics']['Routing']['reason']}")
    results += misrouted
    return results, summarize("Pipeline", results)


def compare_with_component(pipeline_summary: dict) -> None:
    """Faithfulness / answer relevancy: golden context (component) vs retrieved context (pipeline)."""
    if not os.path.exists(COMPONENT_REPORT):
        return
    with open(COMPONENT_REPORT, encoding="utf-8") as fh:
        component = json.load(fh).get("generator_summary")
    if not component:
        return
    print("\nComponent vs pipeline (same metric, different context):")
    print(f"  {'metric':<20} {'component':>10} {'pipeline':>10}")
    for key in ("Faithfulness", "AnswerRelevancy"):
        if key in component and key in pipeline_summary:
            print(f"  {key:<20} {component[key]['average']:>10.2f} {pipeline_summary[key]['average']:>10.2f}")
    print("  A small drop is normal. A big one means the retrieved context is hurting the answers.")


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--only", default="", help="only golden rows whose name contains this")
    p.add_argument("--delay", type=float, default=1.0, help="seconds between model calls")
    p.add_argument("--relevancy-threshold", type=float, default=RELEVANCY_THRESHOLD,
                   help=f"pass mark for contextual relevancy (default {RELEVANCY_THRESHOLD})")
    args = p.parse_args()

    goldens = load_goldens(args.only)
    judge = build_judge()

    report = {"hyperparameters": {
        "chat_model": CHAT_MODEL, "judge_model": f"{JUDGE_PROVIDER}:{JUDGE_MODEL}", "chunk_size": CHUNK_SIZE,
        "chunk_overlap": CHUNK_OVERLAP, "knowledge_max_chunks": KNOWLEDGE_MAX_CHUNKS,
        "knowledge_min_similarity": KNOWLEDGE_MIN_SIMILARITY, "threshold": THRESHOLD,
        "relevancy_threshold": args.relevancy_threshold, "golden_rows": len(goldens),
    }}
    print("Config:", json.dumps(report["hyperparameters"]))

    report["pipeline"], report["pipeline_summary"] = run_pipeline(
        goldens, judge, args.delay, args.relevancy_threshold)
    compare_with_component(report["pipeline_summary"])

    with open(REPORT, "w", encoding="utf-8") as fh:
        json.dump(report, fh, ensure_ascii=False, indent=2)
    print(f"\nDetails (with the judge's reasons) saved to {REPORT}")
    print("Small golden set = noisy scores: treat a 1-2 point change as noise (notes, ch. 13).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
