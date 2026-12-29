#!/usr/bin/env bash
# What docs/patch.gif shows. Needs target/classpath-base (develop) and target/classpath-dev (develop and the patch).
cd "$(dirname "$0")/.."
file=${1:?file} answer=${2:?answer of the CPU entry}
bold=$'\e[1m' green=$'\e[32m' dim=$'\e[2m' off=$'\e[0m'
say() { printf '%s$ %s%s\n' "$bold" "$1" "$off"; sleep 0.6; }
count() { TORNADO=$1 ./run.sh "$file" 15 32x1024x32 2>&1 >"/tmp/$1.$$" | grep '^java' | sed -E "s/median [0-9.]+ ms/$2&$off/"; }
printf '%s# One Billion Row Challenge: counted in GPU memory by a TornadoVM kernel in Java, RTX 4090%s\n\n' "$dim" "$off"; sleep 1
say "head -2 measurements.txt; du -h --apparent-size measurements.txt"
head -2 "$file"; du -Lh --apparent-size "$file" | sed 's/\t.*/  measurements.txt/'; sleep 1; echo
echo "${dim}# TornadoVM develop: Long.numberOfTrailingZeros is compiled from its Java code$off"
say "TORNADO=base ./run.sh measurements.txt 15 32x1024x32"
count base "$bold"; sleep 1; echo
echo "${dim}# This branch: it becomes __clzll(__brevll(x))$off"
say "TORNADO=dev ./run.sh measurements.txt 15 32x1024x32"
count dev "$green$bold"; sleep 1; echo
say "cmp answer.txt cpu-entry.txt && echo identical"
cmp "/tmp/dev.$$" "$answer" && cmp "/tmp/base.$$" "$answer" && echo "${green}identical$off"
rm -f "/tmp/dev.$$" "/tmp/base.$$"; sleep 3
