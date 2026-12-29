package onebrc;

import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;

/** Plain Java row reading, for the name sample and for the stripes the GPU could not finish. */
final class HostRows {

    interface Row {
        void row(byte[] name, int temperature);
    }

    private HostRows() {
    }

    /** The first row start at or after {@code at}; {@code begin} itself starts a row. */
    static long rowStart(MemorySegment text, long begin, long at, long end) {
        if (at <= begin) {
            return begin;
        }
        long i = at - 1;
        while (i < end && text.get(ValueLayout.JAVA_BYTE, i) != '\n') {
            i++;
        }
        return i + 1;
    }

    /** Every row that starts in [from, to). */
    static void read(MemorySegment text, long begin, long from, long to, long end, Row consumer) {
        long at = rowStart(text, begin, from, end);
        while (at < Math.min(to, end)) {
            long name = at;
            while (text.get(ValueLayout.JAVA_BYTE, at) != ';') {
                at++;
            }
            byte[] bytes = text.asSlice(name, at - name).toArray(ValueLayout.JAVA_BYTE);
            at++;
            int value = 0;
            boolean negative = false;
            for (byte b; (b = text.get(ValueLayout.JAVA_BYTE, at)) != '\n'; at++) {
                if (b == '-') {
                    negative = true;
                } else if (b != '.') {
                    value = 10 * value + b - '0';
                }
            }
            at++;
            consumer.row(bytes, negative ? -value : value);
        }
    }
}
