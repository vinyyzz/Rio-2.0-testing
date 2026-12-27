"""Compare independently labeled cases to frozen judge outputs, without any model calls."""

from statistics import mean, median


def agreement(pairs, labels):
    """Count human rows and judge columns and compute unweighted categorical agreement."""
    matrix = {human: dict.fromkeys(labels, 0) for human in labels}
    for human, judge in pairs:
        if human not in matrix or judge not in matrix[human]:
            raise ValueError("Unknown label.")
        matrix[human][judge] += 1
    humans = {name: sum(matrix[name].values()) for name in labels}
    judges = {name: sum(row[name] for row in matrix.values()) for name in labels}
    n = sum(humans.values())
    matches = sum(matrix[name][name] for name in labels)

    # The expected chance agreement is the sum of the two raters' marginal
    # probability products. Scale by n² to keep the zero-denominator check exact.
    expected_scaled = sum(humans[name] * judges[name] for name in labels)
    denominator = n * n - expected_scaled
    return {"n": n, "matches": matches, "agreement": matches / n if n else None,
            "chance": expected_scaled / (n * n) if n else None,
            "kappa": (matches * n - expected_scaled) / denominator if denominator else None,
            "human": humans, "judge": judges, "matrix": matrix}


def timing(results):
    """Summarize judge-only wall times, separating model loading from warm runs."""
    rows = [r["timings"] for r in results.values()]
    def describe(group):
        seconds = [r["wall_seconds"] for r in group]
        return {"calls": len(seconds), "total_seconds": sum(seconds),
                "mean_seconds": mean(seconds) if seconds else None,
                "median_seconds": median(seconds) if seconds else None}

    return {"all": describe(rows), "warm": describe([r for r in rows if r["resident_before_request"]]),
            "cold": describe([r for r in rows if not r["resident_before_request"]])}


def summarize(keys, labels, validation, calibration, choices):
    """Keep calibration out of all validation metrics, including answer coverage."""
    selected = {k["id"]: k for k in keys if k["phase"] == "validation"}
    if set(validation) != set(selected) or set(calibration) & set(selected):
        raise ValueError("Validation cases must exactly match their reserved IDs.")
    pairs = {cid: (labels[cid], row["label"]) for cid, row in validation.items()}

    # Decide which answers are substantive using the generator's original flag.
    # Filtering on the judge's own prediction would hide missed refusals.
    answered = [pair for cid, pair in pairs.items() if not selected[cid]["abstained"]]
    refusals = [pair for cid, pair in pairs.items() if selected[cid]["abstained"]]
    return {"validation": agreement(pairs.values(), choices),
            "answered": agreement(answered, choices), "refusals": agreement(refusals, choices),
            "coverage": len(answered) / len(pairs) if pairs else None,
            "disagreements": [{"id": cid, "human": human, "judge": judge}
                              for cid, (human, judge) in pairs.items() if human != judge],
            "timing": {"calibration": timing(calibration), "validation": timing(validation),
                       "combined": timing({**calibration, **validation})}}
