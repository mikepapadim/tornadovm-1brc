#!/usr/bin/env bash
# ./evaluate.sh <measurements.txt> <1brc clone>
# Times whole processes as the challenge's own evaluate.sh does: hyperfine, 5 runs without a warm-up, and the mean of
# the 3 runs left without the fastest and the slowest. CORES=0-7 pins every run to those CPUs (numactl), as it does.
set -e
here="$(cd "$(dirname "$0")" && pwd)"
file="$(realpath "$1")" upstream="$(realpath "$2")"
work="$(mktemp -d)"
trap 'rm -rf "$work"' EXIT
ln -s "$file" "$work/measurements.txt"
cd "$work"
pin=${CORES:+numactl --physcpubind=$CORES}
evaluate() {
    $2 >"$1.out" 2>/dev/null # not timed: writes our AOT cache, and the answer to compare
    $pin "${HYPERFINE:-hyperfine}" --warmup 0 --runs 5 --export-json "$1.json" --output "$1.log" "$2 2>&1" >/dev/null 2>&1
    python3 - "$1" <<'P'
import json, sys
times = json.load(open(sys.argv[1] + ".json"))["results"][0]["times"]
print(f"{sys.argv[1]:<12} trimmed mean {sum(sorted(times)[1:-1]) / 3:.3f} s   raw times " + " ".join(f"{t:.3f}" for t in times))
P
}
evaluate tornadovm "$here/run.sh $file"
evaluate thomaswue "$upstream/target/CalculateAverage_thomaswue_image"
cmp tornadovm.out thomaswue.out && echo "answers identical"
