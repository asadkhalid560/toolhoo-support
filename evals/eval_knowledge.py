"""Evaluate the knowledge (Chroma RAG) branch.

Three levels, cheapest first:
    python evals/eval_knowledge.py                # 1) retrieval only (+1 chat call each if RERANK_ENABLED)
    python evals/eval_knowledge.py --routing      # + 2) router sends the question to the right branch
    python evals/eval_knowledge.py --answers      # + 3) full answer is checked for facts
    python evals/eval_knowledge.py --delay 2      # wait between tests (rate limits)
    python evals/eval_knowledge.py --only return  # only tests whose name contains "return"

Edit TESTS so they match your knowledge/ files.
  file     : the file that must appear in the retrieved chunks
  contains : words that must appear in the retrieved chunk text (retrieval check)
  kind     : "knowledge" | "products" | "direct"  (routing check)
  answer_has / answer_not : words that must / must not appear in the final answer
  no_info  : True -> the docs do NOT cover this, the answer must admit it
"""

import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # project root: config, rag, products

TESTS = [
    # --- return policy ---
    {"name": "return days en", "q": "How many days do I have to return an item?",
     "file": "return-policy.md", "contains": ["7 days"], "kind": "knowledge",
     "answer_has": ["7"]},
    {"name": "return days roman", "q": "return kitne din mein ho sakta hai?",
     "file": "return-policy.md", "contains": ["7 days"], "kind": "knowledge",
     "answer_has": ["7"]},
    {"name": "return steps", "q": "How do I start a return?",
     "file": "return-policy.md", "contains": ["return authorization"], "kind": "knowledge",
     "answer_has": ["request"]},
    {"name": "return shipping fee", "q": "Who pays for return shipping?",
     "file": "return-policy.md", "contains": ["deducted"], "kind": "knowledge",
     "answer_has": ["deduct"]},
    {"name": "return rejected", "q": "What happens if my return is rejected?",
     "file": "return-policy.md", "contains": ["scrap"], "kind": "knowledge",
     "answer_has": ["scrap"]},

    # --- privacy policy ---
    {"name": "privacy sell data", "q": "Do you sell my personal data to third parties?",
     "file": "privacy-policy.md", "contains": ["not trade or sell"], "kind": "knowledge",
     "answer_has": ["not|nahi"]},
    {"name": "privacy email roman", "q": "kya aap mera email kisi ko dete hain?",
     "file": "privacy-policy.md", "contains": ["email"], "kind": "knowledge",
     "answer_has": ["nahi"]},
    {"name": "privacy cookies", "q": "Do you use cookies?",
     "file": "privacy-policy.md", "contains": ["cookies"], "kind": "knowledge",
     "answer_has": ["cookie"]},
    {"name": "privacy delete data", "q": "How can I delete my personal information?",
     "file": "privacy-policy.md", "contains": ["45 days"], "kind": "knowledge",
     "answer_has": ["45"]},

    # --- know-how ---
    {"name": "drill choose", "q": "How do I choose the right drill bit?",
     "file": "choosing-a-drill.md", "contains": [], "kind": "knowledge"},

    # --- not in the docs: the bot must NOT invent an answer ---
    {"name": "warranty missing", "q": "What is your warranty period?",
     "no_info": True, "kind": "knowledge"},
    {"name": "payment missing", "q": "Do you accept Easypaisa?",
     "no_info": True, "kind": "knowledge"},

    # --- must NOT go to the knowledge branch ---
    {"name": "product question", "q": "3 mm drill bit price?", "kind": "products"},
    {"name": "off topic", "q": "cricket ka score kya hai?", "kind": "direct"},
]

NO_INFO_WORDS = ["don't have", "do not have", "not have", "no information", "nahi",
                 "not available", "not mention", "contact", "can't find", "cannot find"]


def check_retrieval(test, hits):
    out = []
    if "file" in test:
        files = [h.source for h in hits]
        out.append(("right file", test["file"] in files, f"got {files}"))
        joined = " ".join(h.text for h in hits if h.source == test["file"]).lower()
        for word in test.get("contains", []):
            out.append((f"chunk has {word!r}", word.lower() in joined, "text not retrieved"))
    return out


def check_answer(test, answer):
    low = answer.lower()
    out = []
    for word in test.get("answer_has", []):
        found = any(alt in low for alt in word.lower().split("|"))  # "not|nahi" = either word
        out.append((f"answer has {word!r}", found, f"answer: {answer[:120]!r}"))
    for word in test.get("answer_not", []):
        out.append((f"answer lacks {word!r}", word.lower() not in low, f"answer: {answer[:120]!r}"))
    if test.get("no_info"):
        out.append(("admits no info", any(w in low for w in NO_INFO_WORDS),
                    f"answer: {answer[:160]!r}"))
    return out


def run(args):
    import rag

    tests = [t for t in TESTS if args.only.lower() in t["name"].lower()]
    if not tests:
        print(f"No tests match --only {args.only!r}")
        return 1
    rag.sync_knowledge()

    do_routing = args.routing or args.answers
    if do_routing:
        from products import route_question

    passed_tests, totals, report = 0, {}, []
    for i, test in enumerate(tests, 1):
        if i > 1 and args.delay:
            time.sleep(args.delay)
        checks, error = [], None
        try:
            if "file" in test:
                checks += check_retrieval(test, rag.retrieve_knowledge(test["q"]))
            if do_routing and "kind" in test:
                kind = route_question(test["q"], [])["kind"]
                checks.append(("routing", kind == test["kind"],
                               f"got {kind!r}, want {test['kind']!r}"))
            if args.answers and test.get("kind") == "knowledge":
                src = rag.retrieve(test["q"])
                answer = "".join(rag.answer_stream(test["q"], src, []))
                checks += check_answer(test, answer)
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"

        ok = error is None and all(p for _, p, _ in checks)
        passed_tests += ok
        print(f"[{'PASS' if ok else 'FAIL'}] {test['name']}  <-  {test['q']!r}")
        if error:
            print(f"        ERROR: {error}")
        for name, passed, detail in checks:
            key = name.split(" ")[0]
            totals.setdefault(key, [0, 0])
            totals[key][1] += 1
            totals[key][0] += passed
            if not passed:
                print(f"        x {name}: {detail}")
        report.append({"name": test["name"], "question": test["q"], "passed": ok,
                       "error": error,
                       "failed_checks": [(n, d) for n, p, d in checks if not p]})

    print("\n" + "=" * 50)
    print(f"Tests passed: {passed_tests}/{len(tests)}  ({passed_tests / len(tests):.0%})")
    for name, (good, total) in sorted(totals.items()):
        print(f"  {name:<12} {good}/{total}")
    with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "eval_knowledge_report.json"), "w", encoding="utf-8") as fh:
        json.dump(report, fh, ensure_ascii=False, indent=2)
    print("Details saved to eval_knowledge_report.json")
    return 0 if passed_tests == len(tests) else 1


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--routing", action="store_true", help="also check router decisions")
    p.add_argument("--answers", action="store_true", help="also check final answers (implies --routing)")
    p.add_argument("--delay", type=float, default=0, help="seconds between tests")
    p.add_argument("--only", default="", help="run only tests whose name contains this")
    return run(p.parse_args())


if __name__ == "__main__":
    sys.exit(main())
