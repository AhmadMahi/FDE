"""quality_gate.py: compare a candidate run with the baseline. CI runs this after the evaluation.

Usage: python quality_gate.py baseline.json candidate.json gate.json
Exit code 0 = PASSED (merge allowed). Exit code 1 = FAILED (the pipeline turns red).
"""
import json
import sys


def load(path):
    file = open(path, encoding="utf-8")
    data = json.load(file)
    file.close()
    return data


def check(base, cand, gate):
    # Return a list of rows: (metric, passed, detail)
    rows = []

    # Quality: at or above the minimum AND not more than max_drop below the baseline
    for metric in gate["min"]:
        floor = gate["min"][metric]
        drop = base[metric] - cand[metric]
        passed = cand[metric] >= floor and drop <= gate["max_drop"]
        detail = str(round(base[metric], 3)) + " -> " + str(round(cand[metric], 3)) + " (min " + str(floor) + ")"
        rows.append((metric, passed, detail))

    # Tokens, cost and speed: at or under the budget
    for metric in gate["budget"]:
        limit = gate["budget"][metric]
        passed = cand[metric] <= limit
        detail = str(round(base[metric], 3)) + " -> " + str(round(cand[metric], 3)) + " (budget " + str(limit) + ")"
        rows.append((metric, passed, detail))

    # Cost change in percent compared with the baseline
    increase = (cand["cost_per_1k_usd"] / base["cost_per_1k_usd"] - 1) * 100
    passed = increase <= gate["max_cost_increase_pct"]
    rows.append(("cost_increase_pct", passed, str(round(increase, 1)) + "% (max " + str(gate["max_cost_increase_pct"]) + "%)"))
    return rows


if __name__ == "__main__":
    base = load(sys.argv[1])
    cand = load(sys.argv[2])
    gate = load(sys.argv[3])

    failed = []
    for metric, passed, detail in check(base, cand, gate):
        if passed:
            print("PASS", metric, detail)
        else:
            print("FAIL", metric, detail)
            failed.append(metric)

    if failed:
        print("GATE: FAILED " + ", ".join(failed))
        sys.exit(1)
    print("GATE: PASSED")
    sys.exit(0)
