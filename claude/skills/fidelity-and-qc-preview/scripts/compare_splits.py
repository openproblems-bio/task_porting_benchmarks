"""Compare two CSV split manifests without using scores or labels."""
import argparse
import csv
import sys


def read(path):
    manifest = {}
    with open(path, newline="", encoding="utf-8-sig") as source:
        for line, row in enumerate(csv.DictReader(source), 2):
            fields = [row[k].strip() for k in ("dataset", "seed", "item", "split")]
            key = tuple(fields[:3])
            if not all(fields) or key in manifest:
                raise ValueError(f"{path}:{line}: empty field or duplicate key {key}")
            manifest[key] = fields[3]
    if not manifest:
        raise ValueError(f"{path}: no assignments")
    return manifest


def compare(left, right):
    for key in sorted(left.keys() | right.keys()):
        if left.get(key) != right.get(key):
            yield (*key, left.get(key, ""), right.get(key, ""))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference")
    parser.add_argument("candidate")
    args = parser.parse_args()
    try:
        differences = list(compare(read(args.reference), read(args.candidate)))
    except (KeyError, ValueError, OSError, AttributeError) as exc:
        parser.error(str(exc))
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(["dataset", "seed", "item", "reference", "candidate"])
    writer.writerows(differences)
    return int(bool(differences))


if __name__ == "__main__":
    sys.exit(main())
