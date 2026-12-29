#!/usr/bin/env bash
# The challenge's own samples: ./check.sh <1brc clone> [shape]   (a shape tests the kernel alone)
here="$(cd "$(dirname "$0")" && pwd)"
samples="$1/src/test/resources/samples"
export here shape="$2"
one() {
    if diff <(DEVICE_MEMORY=2GB "$here/run.sh" "$1" ${shape:+2 $shape} 2>/tmp/$$.err) "${1%.txt}.out" >/dev/null; then echo "ok   $(basename "$1")"; else echo "FAIL $(basename "$1") $(tail -1 /tmp/$$.err | cut -c1-200)"; fi
    rm -f /tmp/$$.err
}
export -f one
ls "$samples"/*.txt | xargs -P 4 -I{} bash -c 'one {}' | sort
