"""Select one reproducible proof sample and partition it into disjoint shards.

Each matrix job receives the same input paths and test-merge SHA. Sampling
once logically (with that seed) avoids duplicates and preserves the original
at-most-200 degree-below-50 coverage without sharing workflow artifacts.
"""
import argparse
from pathlib import PurePosixPath
import random
import re
import sys


RULE_RE = re.compile(r"CA-([A-Z][1-4])-(\d+)-(\d+)-.+\.json")


def eligible(paths):
    """Deduplicate tracked rule paths, excluding degrees 50 and above."""
    result = []
    for path in sorted(set(paths)):
        match = RULE_RE.fullmatch(PurePosixPath(path).name)
        if match and int(match[2]) < 50:
            result.append(path)
    return result


def proof_cost(path):
    """Estimate relative proof work; this only decides placement, not coverage.

    Moment count and node count predict much of the work. Four-dimensional
    interval factor tables have additional cost: recent sample CI measured
    1668s at tesseract degree 21 with 2322 nodes vs 389s at pyramid degree
    49 with 8188 nodes. Give these 4D jobs extra weight for load balancing.
    """
    match = RULE_RE.fullmatch(PurePosixPath(path).name)
    dim = int(match[1][1])
    degree, nodes = int(match[2]), int(match[3])
    return nodes * (degree+1)**dim * max(1, dim-2)**3


def sample_shards(paths, seed, *, count=200, shards=4):
    candidates = eligible(paths)
    sample = random.Random(seed).sample(candidates, min(count, len(candidates)))
    # Longest estimated jobs first, putting each into the currently least
    # loaded shard. The tie breakers are deterministic on every matrix runner.
    groups = [[] for _ in range(shards)]
    loads = [0] * shards
    for path in sorted(sample, key=lambda p: (-proof_cost(p), p)):
        index = min(range(shards), key=lambda k: (loads[k], k))
        groups[index].append(path)
        loads[index] += proof_cost(path)
    return groups


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", required=True, help="test-merge commit SHA")
    parser.add_argument("--shard", required=True, help="zero-based shard index/total")
    args = parser.parse_args()
    try:
        index, shards = map(int, args.shard.split("/"))
        if not 0 <= index < shards:
            raise ValueError
    except ValueError:
        parser.error("--shard must be index/total with 0 <= index < total")
    paths = [line.strip() for line in sys.stdin if line.strip()]
    for path in sample_shards(paths, args.seed, shards=shards)[index]:
        print(path)


if __name__ == "__main__":
    main()
