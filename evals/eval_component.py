"""Component-level evals for the knowledge (Chroma RAG) branch, using DeepEval metrics.

    python evals/eval_component.py                  # retriever + generator
    python evals/eval_component.py --retriever      # only contextual recall / precision
    python evals/eval_component.py --generator      # only faithfulness / answer relevancy
    python evals/eval_component.py --only return    # rows whose name contains "return"
    python evals/eval_component.py --delay 2        # seconds between judge calls (rate limits)

Two isolated tests (see the notes, chapter 12-14):

  Retriever  - question -> rag.retrieve_knowledge() -> retrieved chunks.
               Judged against the IDEAL ANSWER (reference-based):
               ContextualRecall    did the chunks cover every claim of the ideal answer?
               ContextualPrecision are the useful chunks ranked first, junk last?

  Generator  - question + IDEAL CONTEXT (hand-fed, retriever NOT used) -> rag.answer_stream().
               Judged reference-free:
               Faithfulness        is every claim of the answer inside the context?
               AnswerRelevancy     does the answer address the question?

Golden data: goldens/knowledge_goldens.json  (query, ideal_answer, ideal_context[]).
The ideal answer is written from OUR knowledge/*.md files, not from the internet, and it does
not depend on chunk size, so it stays valid when you tune CHUNK_SIZE / CHUNK_OVERLAP.

The judge is ChatGPT (OpenAI) by default: needs OPENAI_API_KEY in .env. Pick another with
JUDGE_PROVIDER=gemini (reuses the chatbot's Gemini key) and JUDGE_MODEL=<model name>.
Using OpenAI also lets DeepEval read log-probabilities, which G-Eval's weighted score needs.
The chatbot itself still answers with Gemini; only the JUDGE changes.
Read the printed reasons: they tell you what to fix.
"""

import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # project root: config, rag, products

import config  # noqa: E402,F401  (loads .env)
from config import (  # noqa: E402
    CHAT_MODEL, CHUNK_OVERLAP, CHUNK_SIZE, KNOWLEDGE_MAX_CHUNKS, KNOWLEDGE_MIN_SIMILARITY,
)

GOLDENS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "goldens", "knowledge_goldens.json")
REPORT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "eval_component_report.json")
THRESHOLD = 0.7
NOT_EVALUATED = "(generator not evaluated in this run)"

JUDGE_PROVIDER = os.getenv("JUDGE_PROVIDER", "openai").lower()          # "openai" | "gemini"
JUDGE_MODEL = os.getenv("JUDGE_MODEL") or (
    "gpt-4o-mini" if JUDGE_PROVIDER == "openai" else CHAT_MODEL)


def build_judge():
    """The judge model every metric uses.

    openai (default): DeepEval talks to OpenAI natively, so we just hand it the model name.
    gemini:           DeepEval needs its own model object, so Gemini is wrapped below.
    """
    if JUDGE_PROVIDER == "openai":
        if not os.getenv("OPENAI_API_KEY"):
            sys.exit("OPENAI_API_KEY is missing. Add it to .env "
                     "(or set JUDGE_PROVIDER=gemini to judge with Gemini instead).")
        return JUDGE_MODEL
    if JUDGE_PROVIDER != "gemini":
        sys.exit(f"Unknown JUDGE_PROVIDER {JUDGE_PROVIDER!r}: use 'openai' or 'gemini'.")
    return _build_gemini_judge()


def _build_gemini_judge():
    from deepeval.models import DeepEvalBaseLLM
    from langchain_google_genai import ChatGoogleGenerativeAI

    from gemini import MAX_RETRIES, require_key
    from rag import _response_text

    chat = ChatGoogleGenerativeAI(
        model=JUDGE_MODEL, google_api_key=require_key(), temperature=0, max_retries=MAX_RETRIES)

    def parse(schema, text: str):
        start, end = text.find("{"), text.rfind("}")
        return schema.model_validate_json(text[start:end + 1])

    class GeminiJudge(DeepEvalBaseLLM):
        def __init__(self):
            super().__init__(model=JUDGE_MODEL)

        def load_model(self):
            return chat

        def generate(self, prompt: str, schema=None):
            if schema is None:
                return _response_text(chat.invoke(prompt).content)
            try:
                return chat.with_structured_output(schema).invoke(prompt)
            except Exception:  # fall back to plain JSON in the reply
                return parse(schema, _response_text(chat.invoke(prompt).content))

        async def a_generate(self, prompt: str, schema=None):
            return self.generate(prompt, schema)

        def get_model_name(self):
            return f"judge:{JUDGE_MODEL}"

    return GeminiJudge()


def load_goldens(only: str) -> list[dict]:
    with open(GOLDENS, encoding="utf-8") as fh:
        rows = json.load(fh)
    rows = [r for r in rows if only.lower() in r["name"].lower()]
    if not rows:
        raise SystemExit(f"No golden rows match --only {only!r}")
    return rows


def score_cases(label: str, cases: list, metrics: list, delay: float, names: list[str]) -> list[dict]:
    """Run every metric on every case. Returns one dict per case."""
    results = []
    print(f"\n=== {label} ===")
    for case, name in zip(cases, names):
        row = {"name": name, "question": case.input, "metrics": {}}
        line = []
        for metric in metrics:
            if delay:
                time.sleep(delay)
            key = type(metric).__name__.replace("Metric", "")
            try:
                metric.measure(case)
                row["metrics"][key] = {"score": round(float(metric.score), 3),
                                       "passed": bool(metric.is_successful()),
                                       "reason": metric.reason}
                line.append(f"{key} {metric.score:.2f}")
            except Exception as exc:
                row["metrics"][key] = {"score": None, "passed": False,
                                       "reason": f"{type(exc).__name__}: {exc}"}
                line.append(f"{key} ERROR")
        ok = all(m["passed"] for m in row["metrics"].values())
        print(f"[{'PASS' if ok else 'FAIL'}] {name:<26} " + " | ".join(line))
        for key, m in row["metrics"].items():
            if not m["passed"]:
                print(f"        x {key}: {m['reason']}")
        results.append(row)
    return results


def summarize(label: str, results: list[dict]) -> dict:
    keys = sorted({k for r in results for k in r["metrics"]})
    summary = {}
    print(f"\n{label} summary ({len(results)} questions, threshold {THRESHOLD})")
    for key in keys:
        scores = [r["metrics"][key]["score"] for r in results
                  if r["metrics"].get(key, {}).get("score") is not None]
        passed = sum(1 for r in results if r["metrics"].get(key, {}).get("passed"))
        avg = sum(scores) / len(scores) if scores else 0.0
        summary[key] = {"average": round(avg, 3), "passed": passed, "total": len(results)}
        print(f"  {key:<22} average {avg:.2f}   passed {passed}/{len(results)}")
    return summary


def run_retriever(goldens, judge, delay):
    import rag
    from deepeval.metrics import ContextualPrecisionMetric, ContextualRecallMetric
    from deepeval.test_case import LLMTestCase

    rag.sync_knowledge()
    cases = []
    for g in goldens:
        chunks = rag.retrieve_knowledge(g["query"])
        cases.append(LLMTestCase(
            input=g["query"],
            expected_output=g["ideal_answer"],
            retrieval_context=[c.text for c in chunks],
            actual_output=NOT_EVALUATED,
        ))
    metrics = [
        ContextualRecallMetric(threshold=THRESHOLD, model=judge, include_reason=True, async_mode=False),
        ContextualPrecisionMetric(threshold=THRESHOLD, model=judge, include_reason=True, async_mode=False),
    ]
    results = score_cases("RETRIEVER (golden answer vs retrieved chunks)", cases, metrics, delay,
                          [g["name"] for g in goldens])
    return results, summarize("Retriever", results)


def run_generator(goldens, judge, delay):
    import rag
    from deepeval.metrics import AnswerRelevancyMetric, FaithfulnessMetric
    from deepeval.test_case import LLMTestCase

    cases = []
    for g in goldens:
        # Hand-fed context: the retriever is NOT involved, so a bad score is the generator's fault.
        sources = [rag.Source(n=i, source=g["source"], chunk=0, similarity=1.0, text=text)
                   for i, text in enumerate(g["ideal_context"], start=1)]
        answer = "".join(rag.answer_stream(g["query"], sources, []))
        if delay:
            time.sleep(delay)
        cases.append(LLMTestCase(
            input=g["query"],
            actual_output=answer,
            retrieval_context=g["ideal_context"],
        ))
    metrics = [
        FaithfulnessMetric(threshold=THRESHOLD, model=judge, include_reason=True, async_mode=False),
        AnswerRelevancyMetric(threshold=THRESHOLD, model=judge, include_reason=True, async_mode=False),
    ]
    results = score_cases("GENERATOR (answer from golden context)", cases, metrics, delay,
                          [g["name"] for g in goldens])
    for r, case in zip(results, cases):
        r["answer"] = case.actual_output
    return results, summarize("Generator", results)


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--retriever", action="store_true", help="only the retriever eval")
    p.add_argument("--generator", action="store_true", help="only the generator eval")
    p.add_argument("--only", default="", help="only golden rows whose name contains this")
    p.add_argument("--delay", type=float, default=1.0, help="seconds between model calls")
    args = p.parse_args()

    goldens = load_goldens(args.only)
    do_retriever = args.retriever or not args.generator
    do_generator = args.generator or not args.retriever
    judge = build_judge()

    # Logged with every run, so a score is never separated from the settings that produced it.
    report = {
        "hyperparameters": {
            "chat_model": CHAT_MODEL, "judge_model": f"{JUDGE_PROVIDER}:{JUDGE_MODEL}", "chunk_size": CHUNK_SIZE,
            "chunk_overlap": CHUNK_OVERLAP, "knowledge_max_chunks": KNOWLEDGE_MAX_CHUNKS,
            "knowledge_min_similarity": KNOWLEDGE_MIN_SIMILARITY, "threshold": THRESHOLD,
            "golden_rows": len(goldens),
        },
    }
    print("Config:", json.dumps(report["hyperparameters"]))

    if do_retriever:
        report["retriever"], report["retriever_summary"] = run_retriever(goldens, judge, args.delay)
    if do_generator:
        report["generator"], report["generator_summary"] = run_generator(goldens, judge, args.delay)

    with open(REPORT, "w", encoding="utf-8") as fh:
        json.dump(report, fh, ensure_ascii=False, indent=2)
    print(f"\nDetails (with the judge's reasons) saved to {REPORT}")
    print("Small golden set = noisy scores: treat a 1-2 point change as noise (notes, ch. 13).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
