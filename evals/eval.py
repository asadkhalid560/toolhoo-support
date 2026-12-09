"""Evaluate the LangGraph "understand" step in products.py.

Each test question is sent through the same Gemini call the chatbot uses and the
structured result (intent + filters) is compared with what you expect.

Usage (from the Chatbot folder, with your .env in place and the API running):
    python evals/eval.py              # fast: only the understand step (1 Gemini call per test)
    python evals/eval.py --full       # also runs the whole graph and checks the API result
    python evals/eval.py --delay 2    # wait 2 s between tests (helps with rate limits)
    python evals/eval.py --only drill # run only tests whose name contains "drill"

Edit TESTS below so they match YOUR real catalog (sizes, brands, prices).
"""

import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # project root: config, rag, products

# --------------------------------------------------------------------------
# Test cases. Only the keys you write under "expect" are checked.
#   intent         : "product_search" | "chitchat" | "off_topic"
#   in_stock       : True / False / None (None = must NOT be set)
#   max_price      : number          min_price : number
#   filter_values  : list of strings that must appear in the extracted filters
#   reply_nonempty : True  -> chitchat/off_topic must carry a reply
#   reply_null     : True  -> product_search must leave reply empty
#   expect_results : True  -> (--full only) API must return at least 1 item
#   absent         : True  -> the requested value is NOT in the catalog, so skip
#                             the "value exists in catalog" check
# "history" is optional, same shape the chatbot uses: [{"role","content"}, ...]
# --------------------------------------------------------------------------
TESTS = [
    # --- chit-chat and off-topic must never reach the product API ---
    {"name": "greeting", "q": "hello",
     "expect": {"intent": "chitchat", "reply_nonempty": True}},
    {"name": "thanks", "q": "thank you bhai",
     "expect": {"intent": "chitchat", "reply_nonempty": True}},
    {"name": "who are you", "q": "tum kaun ho?",
     "expect": {"intent": "chitchat", "reply_nonempty": True}},
    {"name": "off topic sports", "q": "cricket ka score kya hai?",
     "expect": {"intent": "off_topic", "reply_nonempty": True}},
    {"name": "off topic food", "q": "mujhe pizza order karna hai",
     "expect": {"intent": "off_topic", "reply_nonempty": True}},

    # --- plain product questions ---
    {"name": "drill bits plain", "q": "show me drill bits",
     "expect": {"intent": "product_search", "in_stock": None, "reply_null": True,
                "expect_results": True}},
    {"name": "drill bits stock 3mm", "q": "3 mm drill bit stock mein hai?",
     "expect": {"intent": "product_search", "in_stock": True,
                "filter_values": ["3.00 mm"], "expect_results": True}},
    {"name": "brand question", "q": "Bosch ke products dikhao",
     "expect": {"intent": "product_search"}},

    # --- prices ---
    {"name": "max price", "q": "5000 se sasti tools dikhao",
     "expect": {"intent": "product_search", "max_price": 5000}},
    {"name": "min price", "q": "1000 se mehngi drill machines",
     "expect": {"intent": "product_search", "min_price": 1000}},

    # --- follow-ups that depend on history ---
    {"name": "follow-up stock", "q": "inme se jo stock mein hain wo dikhao",
     "history": [
         {"role": "user", "content": "show me drill bits"},
         {"role": "assistant", "content": "Here are some drill bits from our catalog."},
     ],
     "expect": {"intent": "product_search", "in_stock": True}},
    {"name": "thanks after answer", "q": "ok thanks",
     "history": [
         {"role": "user", "content": "show me drill bits"},
         {"role": "assistant", "content": "Here are some drill bits from our catalog."},
     ],
     "expect": {"intent": "chitchat", "reply_nonempty": True}},

    # --- value that is not in the catalog must be kept, not swapped ---
    {"name": "missing size", "q": "97 mm drill bit hai?",
     "expect": {"intent": "product_search"}, "absent": True},
]


# --------------------------------------------------------------------------
# Checking logic (pure functions, no network)
# --------------------------------------------------------------------------

def _filter_values(search) -> list[str]:
    return [str(f.value).lower() for f in (search.filters or [])]


def check_search(test: dict, search, catalog_text: str) -> list[tuple[str, bool, str]]:
    """Return a list of (check_name, passed, detail)."""
    expect = test["expect"]
    results: list[tuple[str, bool, str]] = []

    def add(name: str, ok: bool, detail: str = "") -> None:
        results.append((name, bool(ok), detail))

    if "intent" in expect:
        add("intent", search.intent == expect["intent"],
            f"got {search.intent!r}, want {expect['intent']!r}")

    if "in_stock" in expect:
        add("in_stock", search.in_stock == expect["in_stock"],
            f"got {search.in_stock!r}, want {expect['in_stock']!r}")

    for key in ("max_price", "min_price"):
        if key in expect:
            got = getattr(search, key)
            add(key, got is not None and abs(float(got) - float(expect[key])) < 1e-6,
                f"got {got!r}, want {expect[key]!r}")

    if "filter_values" in expect:
        have = _filter_values(search)
        for wanted in expect["filter_values"]:
            add(f"filter value {wanted!r}", any(wanted.lower() == h for h in have),
                f"extracted values: {have}")

    if expect.get("reply_nonempty"):
        reply = (search.reply or "").strip()
        add("reply present", bool(reply), "reply is empty")

    if expect.get("reply_null"):
        reply = (search.reply or "").strip()
        add("reply empty for product_search", not reply, f"got reply {reply!r}")

    # Hallucination guard: every filter value must exist somewhere in the catalog.
    if search.intent == "product_search" and not test.get("absent"):
        for value in _filter_values(search):
            add(f"value {value!r} exists in catalog", value in catalog_text,
                "value not found in catalog (possible invented value)")

    return results


def _first_list_len(result) -> int | None:
    if isinstance(result, list):
        return len(result)
    if isinstance(result, dict):
        for value in result.values():
            if isinstance(value, list):
                return len(value)
    return None


def check_full(test: dict, routed: dict) -> list[tuple[str, bool, str]]:
    expect = test["expect"]
    results: list[tuple[str, bool, str]] = []
    if "intent" in expect:
        want_kind = "products" if expect["intent"] == "product_search" else "direct"
        results.append(("graph outcome", routed.get("kind") == want_kind,
                        f"got {routed.get('kind')!r}, want {want_kind!r}"))
    if expect.get("expect_results") and routed.get("kind") == "products":
        count = _first_list_len(routed.get("result"))
        results.append(("API returned items", bool(count),
                        f"item count: {count}"))
    return results


# --------------------------------------------------------------------------
# Runner
# --------------------------------------------------------------------------

def run(args: argparse.Namespace) -> int:
    # Imported here so the checking functions above can be tested without
    # langgraph / config / network.
    from products import _understand, api_get, route_question

    catalog_text = json.dumps(api_get("catalog"), ensure_ascii=False).lower()
    tests = [t for t in TESTS if args.only.lower() in t["name"].lower()]
    if not tests:
        print(f"No tests match --only {args.only!r}")
        return 1

    passed_tests = 0
    check_totals = {}
    report = []

    for i, test in enumerate(tests, 1):
        if i > 1 and args.delay:
            time.sleep(args.delay)
        history = test.get("history", [])
        try:
            state = {"question": test["q"], "history": history}
            search = _understand(state)["search"]
            checks = check_search(test, search, catalog_text)
            if args.full:
                routed = route_question(test["q"], history)
                checks += check_full(test, routed)
            error = None
        except Exception as exc:  # network, quota, API down, bad JSON...
            checks, error = [], f"{type(exc).__name__}: {exc}"

        ok = error is None and all(passed for _, passed, _ in checks)
        passed_tests += ok
        print(f"[{'PASS' if ok else 'FAIL'}] {test['name']}  <-  {test['q']!r}")
        if error:
            print(f"        ERROR: {error}")
        for name, passed, detail in checks:
            check_totals.setdefault(name.split(" ")[0], [0, 0])
            check_totals[name.split(" ")[0]][1] += 1
            check_totals[name.split(" ")[0]][0] += passed
            if not passed:
                print(f"        x {name}: {detail}")
        report.append({"name": test["name"], "question": test["q"], "passed": ok,
                       "error": error,
                       "failed_checks": [(n, d) for n, p, d in checks if not p]})

    print("\n" + "=" * 50)
    print(f"Tests passed: {passed_tests}/{len(tests)}  ({passed_tests / len(tests):.0%})")
    for name, (good, total) in sorted(check_totals.items()):
        print(f"  {name:<12} {good}/{total}")

    with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "eval_report.json"), "w", encoding="utf-8") as fh:
        json.dump(report, fh, ensure_ascii=False, indent=2)
    print("Details saved to eval_report.json")
    return 0 if passed_tests == len(tests) else 1


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--full", action="store_true",
                        help="also run the whole graph and check the API result")
    parser.add_argument("--delay", type=float, default=0,
                        help="seconds to wait between tests")
    parser.add_argument("--only", default="", help="run only tests whose name contains this")
    return run(parser.parse_args())


if __name__ == "__main__":
    sys.exit(main())
