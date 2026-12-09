"""Upload the knowledge test questions to LangSmith and run one Experiment.

    python evals/eval_langsmith.py --name before-fix        # one experiment
    python evals/eval_langsmith.py --name after-fix         # run again after a change, then Compare
    python evals/eval_langsmith.py --upload-only            # only create/refresh the dataset

Needs LANGSMITH_API_KEY in .env. Questions and expected values come from TESTS in
eval_knowledge.py, so edit them there. In LangSmith: Datasets & Experiments ->
"toolhoo-knowledge" -> Experiments tab -> tick two experiments -> Compare.
"""

import argparse
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # project root: config, rag, products

import config  # noqa: F401  (loads .env so LangSmith and Gemini keys are set)
from langsmith import Client, evaluate

from eval_knowledge import NO_INFO_WORDS, TESTS

DATASET = "toolhoo-knowledge"
DELAY = 2.0  # seconds between questions, helps with Gemini rate limits


def upload(client: Client) -> None:
    """Create the dataset, or replace its examples with the current TESTS."""
    if client.has_dataset(dataset_name=DATASET):
        dataset = client.read_dataset(dataset_name=DATASET)
        old = [e.id for e in client.list_examples(dataset_id=dataset.id)]
        if old:
            client.delete_examples(example_ids=old)
    else:
        dataset = client.create_dataset(
            DATASET, description="ToolHoo support chatbot: knowledge routing, retrieval and answers")
    client.create_examples(
        dataset_id=dataset.id,
        inputs=[{"question": t["q"]} for t in TESTS],
        outputs=[{
            "name": t["name"],
            "kind": t.get("kind"),
            "file": t.get("file"),
            "contains": t.get("contains", []),
            "answer_has": t.get("answer_has", []),
            "no_info": bool(t.get("no_info")),
        } for t in TESTS],
    )
    print(f"Dataset {DATASET!r}: {len(TESTS)} examples uploaded")


def target(inputs: dict) -> dict:
    """The real chatbot pipeline for one question."""
    import rag

    time.sleep(DELAY)
    question = inputs["question"]
    src = rag.retrieve(question)
    if rag.is_direct(src):
        kind, files = "direct", []
    else:
        files = [s.source for s in src]
        kind = "knowledge" if any(f.endswith((".md", ".txt")) for f in files) else "products"
    answer = ""
    if kind in ("knowledge", "direct"):  # product answers cost another API call, skipped
        answer = "".join(rag.answer_stream(question, src, []))
    return {"kind": kind, "files": files, "answer": answer,
            "chunks": " ".join(s.text for s in src if kind == "knowledge")}


def _result(key: str, score: bool, comment: str = "") -> dict:
    return {"key": key, "score": int(bool(score)), "comment": comment}


def _na(key: str) -> dict:
    """Check does not apply to this question: no score, so it is left out of the average."""
    return {"key": key, "score": None, "comment": "not applicable"}


def routing(outputs: dict, reference_outputs: dict) -> dict:
    return _result("routing", outputs["kind"] == reference_outputs["kind"],
                   f"got {outputs['kind']!r}, want {reference_outputs['kind']!r}")


def right_file(outputs: dict, reference_outputs: dict):
    want = reference_outputs.get("file")
    if not want:
        return _na("right_file")
    return _result("right_file", want in outputs["files"], f"got {outputs['files']}")


def chunk_has_text(outputs: dict, reference_outputs: dict):
    words = reference_outputs.get("contains") or []
    if not words:
        return _na("chunk_has_text")
    text = outputs["chunks"].lower()
    missing = [w for w in words if w.lower() not in text]
    return _result("chunk_has_text", not missing, f"missing: {missing}")


def answer_has_fact(outputs: dict, reference_outputs: dict):
    words = reference_outputs.get("answer_has") or []
    if not words or reference_outputs.get("kind") != "knowledge":
        return _na("answer_has_fact")
    low = outputs["answer"].lower()
    missing = [w for w in words if not any(alt in low for alt in w.lower().split("|"))]
    return _result("answer_has_fact", not missing, f"missing: {missing} | {outputs['answer'][:120]}")


def admits_no_info(outputs: dict, reference_outputs: dict):
    if not reference_outputs.get("no_info"):
        return _na("admits_no_info")
    low = outputs["answer"].lower()
    return _result("admits_no_info", any(w in low for w in NO_INFO_WORDS), outputs["answer"][:160])


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--name", default="run", help="experiment name prefix, e.g. before-fix")
    parser.add_argument("--upload-only", action="store_true")
    args = parser.parse_args()

    client = Client()
    upload(client)
    if args.upload_only:
        return 0

    results = evaluate(
        target,
        data=DATASET,
        evaluators=[routing, right_file, chunk_has_text, answer_has_fact, admits_no_info],
        experiment_prefix=args.name,
        max_concurrency=1,
        client=client,
    )
    print("\nExperiment:", results.experiment_name)
    df = results.to_pandas()
    cols = [c for c in df.columns if c.startswith("feedback.") and not c.endswith("comment")]
    for c in cols:
        print(f"  {c.replace('feedback.', ''):<18} {df[c].dropna().mean():.0%} "
              f"({int(df[c].dropna().sum())}/{df[c].dropna().count()})")
    print("Open LangSmith -> Datasets & Experiments ->", DATASET, "-> Experiments")
    return 0


if __name__ == "__main__":
    sys.exit(main())
