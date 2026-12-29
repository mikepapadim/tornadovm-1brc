#!/usr/bin/env bash
# ./run.sh <file> <rounds> <stripe>x<group>x<tiles> ...
unset TORNADOVM_HOME
here="$(cd "$(dirname "$0")" && pwd)"
java="${JAVA25_HOME:-$HOME/.sdkman/candidates/java/25.0.2-open}/bin/java"
exec "$java" -Xmx8g --enable-native-access=ALL-UNNAMED -Dtornado.device.memory=${DEVICE_MEMORY:-22GB} $JAVA_OPTS -cp "$here/target/classes:$(cat "$here/target/classpath${TORNADO:+-$TORNADO}")" onebrc.Main "$@"
