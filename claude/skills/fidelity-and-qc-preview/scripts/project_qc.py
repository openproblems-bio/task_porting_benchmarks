"""Preview two-control scaling of aggregated scores. Python 3, standard library."""
import argparse
import csv
import math
import sys
from collections import defaultdict


def project(rows, negative, positive, ranges, threshold=0.05):
    if negative == positive:
        raise ValueError("choose two different control IDs")
    groups = defaultdict(dict)
    for row in rows:
        dataset, seed, metric, method, raw = (
            row[k].strip() for k in ("dataset", "seed", "metric", "method", "score")
        )
        if not all((dataset, seed, metric, method)):
            raise ValueError("empty group or method ID")
        group = groups[dataset, seed, metric]
        if method in group:
            raise ValueError(f"duplicate score: {dataset}, {seed}, {metric}, {method}")
        group[method] = float(raw) if raw.lower() not in ("", "na", "null") else math.nan
    if not groups:
        raise ValueError("no score rows")
    for key, scores in sorted(groups.items()):
        neg, pos = (scores.get(k, math.nan) for k in (negative, positive))
        width = pos - neg
        span = ranges.get(key[2])
        if span is not None and (not math.isfinite(span) or span <= 0):
            raise ValueError("metric range must be positive and finite")
        narrow = (span is not None and math.isfinite(width)
                  and 0 < abs(width) < threshold * span)
        methods = sorted(set(scores) - {negative, positive})
        if not methods:
            raise ValueError(f"no candidate methods in {key}")
        for method in methods:
            value = scores[method]
            scaled = ""
            if not math.isfinite(width):
                status = "undefined_control"
            elif width == 0:
                status = "equal_controls"
            elif not math.isfinite(value):
                status = "undefined_score"
            else:
                scaled = (value - neg) / width
                status = "inside" if 0 <= scaled <= 1 else "outside"
            yield (*key, method, scaled, status, narrow)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv_path")
    parser.add_argument("--negative", required=True)
    parser.add_argument("--positive", required=True)
    parser.add_argument("--span", action="append", default=[], metavar="METRIC=WIDTH")
    args = parser.parse_args()
    try:
        spans = {}
        for item in args.span:
            name, width = item.rsplit("=", 1)
            spans[name] = float(width)
        with open(args.csv_path, newline="", encoding="utf-8-sig") as src:
            results = list(project(csv.DictReader(src), args.negative, args.positive, spans))
    except (ValueError, KeyError, AttributeError, OSError) as exc:
        parser.error(str(exc))
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(["dataset", "seed", "metric", "method", "scaled", "status", "narrow"])
    writer.writerows(results)
    scored = sum(r[5] in ("inside", "outside") for r in results)
    outside = sum(r[5] == "outside" for r in results)
    print(f"outside={outside} scored={scored} unscalable={len(results)-scored}", file=sys.stderr)


if __name__ == "__main__":
    main()
