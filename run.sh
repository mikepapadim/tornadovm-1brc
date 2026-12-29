#!/usr/bin/env bash
# ./run.sh <file>                                              the challenge
# ./run.sh <file> <rounds> <stripe>x<group>x<tiles> ...        the kernel alone, on text in GPU memory
# The first run writes an AOT cache (JDK 25), which later runs start from.
unset TORNADOVM_HOME JAVA_TOOL_OPTIONS
here="$(cd "$(dirname "$0")" && pwd)"
java="${JAVA25_HOME:-$HOME/.sdkman/candidates/java/25.0.2-open}/bin/java"
jar="$here/target/tornadovm-1brc-1.0-SNAPSHOT.jar"
cache="$here/target/start${TORNADO:+-$TORNADO}.aot"
options=(-Xmx8g --enable-native-access=ALL-UNNAMED -Dtornado.device.memory=${DEVICE_MEMORY:-22GB} $JAVA_OPTS -cp "$jar:$(cat "$here/target/classpath${TORNADO:+-$TORNADO}")")
if [ -z "$NO_CACHE" ] && [ $# -eq 1 ]; then
    if [ ! "$cache" -nt "$jar" ]; then # aside first: another run may be starting
        "$java" -XX:AOTCacheOutput="$cache.$$" "${options[@]}" onebrc.Main "$1" >"$here/target/aot.log" 2>&1 && mv "$cache.$$" "$cache"
    fi
    [ -e "$cache" ] && options=(-XX:AOTCache="$cache" "${options[@]}")
fi
# memcpy writes past the caches from this size on (see Memcpy)
export GLIBC_TUNABLES=${GLIBC_TUNABLES-glibc.cpu.x86_non_temporal_threshold=0x20000:glibc.cpu.x86_rep_movsb_threshold=0x7fffffff}
exec "$java" "${options[@]}" onebrc.Main "$@"
