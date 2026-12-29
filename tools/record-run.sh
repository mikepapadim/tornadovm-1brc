#!/usr/bin/env bash
# What docs/run.gif shows, on the released TornadoVM: record-run.sh <measurements.txt> <1brc clone>
cd "$(dirname "$0")/.."
file=$1 upstream=$2
bold=$'\e[1m' green=$'\e[32m' dim=$'\e[2m' off=$'\e[0m'
say() { printf '\n%s# %s%s\n%s$ %s%s\n' "$dim" "$1" "$off" "$bold" "$2" "$off"; sleep 0.8; }
green() { sed -E "s/$1/$green$bold&$off/"; }
say "One billion rows" "du -Lh measurements.txt; head -2 measurements.txt"
du -Lh --apparent-size "$file" | sed 's/\t.*/\tmeasurements.txt/' | expand; head -2 "$file"; sleep 1
say "The challenge: a new JVM, the file streamed through the GPU, the answer printed" "time ./run.sh measurements.txt | cut -c1-96"
TIMEFORMAT=real%Rs; { time ./run.sh "$file" 2>/dev/null | cut -c1-96; } 2>&1 | sed -E 's/^real(.*)/real  \1/' | green 'real .*'; sleep 1.5
say "The kernel alone, on text that is already in GPU memory" "./run.sh measurements.txt 9 32x1024x32 >/dev/null"
./run.sh "$file" 9 32x1024x32 2>&1 >/dev/null | grep '^java' | green 'median [0-9.]+ ms'; sleep 1.5
say "Timed as the challenge does, next to its fastest entry on 32 CPU threads" "./evaluate.sh measurements.txt 1brc"
./evaluate.sh "$file" "$upstream" | green 'trimmed mean [0-9.]+ s'; sleep 3
