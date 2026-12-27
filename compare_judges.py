"""Replay the original and claim-based judges offline and compare to the same saved labels."""

import argparse

from agreement import agreement
from baseline import write_json
from claim_judge import OUT, REFUSAL, run, specification
from judge import LOCK, RUN, fingerprint, load, prepare, run_phase
from verify_claims import grounded_claims, verify


def groups(keys):
    """Preserve the original split. All cases in this retest have been seen before."""
    validation = [k for k in keys if k["phase"] == "validation"]
    return {"calibration": [k["id"] for k in keys if k["phase"] == "calibration"],
            "validation": [k["id"] for k in validation],
            "answered": [k["id"] for k in validation if not k["abstained"]],
            "refusals": [k["id"] for k in validation if k["abstained"]],
            "all": [k["id"] for k in keys]}


def compare(keys, labels, original, revised, choices):
    """Compare paired IDs. Count model calls separately from the Python-only decisions."""
    if not set(original) == set(revised) == set(labels) == {key["id"] for key in keys}:
        raise ValueError("Mismatched review case IDs.")
    output = {}
    for name, ids in groups(keys).items():
        section = {}
        for version, rows in (("original", original), ("revised", revised)):
            stats = agreement([(labels[cid], rows[cid]["label"]) for cid in ids], choices)
            calls = []
            for cid in ids:
                times = rows[cid].get("timings", [])
                calls.extend(times if isinstance(times, list) else [times])
            stats["calls"] = len(calls)
            stats["wall_seconds"] = sum(t["wall_seconds"] for t in calls)
            stats["cold_calls"] = sum(not t["resident_before_request"] for t in calls)
            section[version] = stats
        output[name] = section
    return output


def replay():
    """Reconstruct every decision from saved replies before aligning with the human labels."""
    cases, keys, labels, _ = prepare()
    lock = load(LOCK)
    spec = lock["spec"]
    original = run_phase("calibration", spec, cases, keys, cached_only=True)
    if fingerprint(original) != lock["calibration_sha256"] or fingerprint(spec) != lock["spec_sha256"]:
        raise ValueError("Original calibration or frozen spec changed.")
    validation = run_phase("validation", spec, cases, keys, cached_only=True)
    if validation != load(RUN / "validation.json"):
        raise ValueError("Original validation data changed.")
    original.update(validation)
    drafts = run(cases, offline=True)
    revised = verify(cases, drafts, offline=True)
    comparisons = compare(keys, labels, original, revised, spec["rubric"]["labels"])
    # A no-evidence baseline exposes a one-class sample among non-refusals.
    simple = {c["id"]: "Abstained" if c["answer"].strip() == REFUSAL else "Supported"
              for c in cases}
    for name, ids in groups(keys).items():
        comparisons[name]["simple"] = agreement(
            [(labels[cid], simple[cid]) for cid in ids], spec["rubric"]["labels"])
    rows = {}
    for case in cases:
        cid = case["id"]
        draft = drafts[cid]
        fallback = bool(draft["claims"]) and grounded_claims(case["answer"], draft) != draft["claims"]
        rows[cid] = {"human": labels[cid], "original": original[cid]["label"],
                     "revised": revised[cid]["label"], "used_clause_split": fallback}
    result = {"evaluation": "same-case retest with isolated claims", "groups": comparisons, "cases": rows}
    folder = OUT / fingerprint(specification()) / "review" / "individual"
    write_json(folder / "comparison.json", result)
    return cases, revised, result


def main():
    """Show scores and optionally inspect the exact quote and context for one answer."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", type=str.upper)
    args = parser.parse_args()
    cases, revised, result = replay()
    for name, scores in result["groups"].items():
        for version, stats in scores.items():
            if version == "simple":
                print(name, "refusal rule + always Supported", f"{stats['matches']}/{stats['n']}")
                continue
            k = stats["kappa"]
            print(name, version, f"{stats['matches']}/{stats['n']}", "kappa",
                  "undefined" if k is None else round(k, 3), stats["calls"], "calls",
                  round(stats["wall_seconds"], 2), "seconds")
    for cid, row in result["cases"].items():
        if row["original"] != row["revised"] or row["human"] != row["revised"]:
            print(cid, row)
    if args.case:
        if args.case not in revised:
            parser.error("Choose a case from R01 through R24.")
        case = next(c for c in cases if c["id"] == args.case)
        print(case["question"], case["answer"], result["cases"][args.case], sep="\n")
        for row in revised[args.case]["claims"]:
            print("\n", row["claim"], row["verdict"], row["source"])
            print("Quote:", row["quote"])
            print("Context:", row["context"])


if __name__ == "__main__":
    main()
