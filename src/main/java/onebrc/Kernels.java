package onebrc;

import uk.ac.manchester.tornado.api.KernelContext;
import uk.ac.manchester.tornado.api.types.arrays.ByteArray;
import uk.ac.manchester.tornado.api.types.arrays.FloatArray;
import uk.ac.manchester.tornado.api.types.arrays.IntArray;
import uk.ac.manchester.tornado.api.types.arrays.LongArray;

/** The GPU side: one kernel reads the text, one turns the histogram into a line per station. */
final class Kernels {

    static final long MIX = 0x9E3779B97F4A7C15L;
    private static final long ONES = 0x0101010101010101L;
    private static final long HIGHS = 0x8080808080808080L;
    private static final long SEMICOLONS = 0x3B3B3B3B3B3B3B3BL;
    private static final long NEWLINES = 0x0A0A0A0A0A0A0A0AL;

    /** Longest name (100 bytes) and its semicolon, in 8-byte words. */
    static final int NAME_WORDS = 13;
    /** Temperatures are -999 to 999 tenths; a power of two keeps the index a shift. */
    static final int TEMPERATURES_LOG = 11;
    static final int TEMPERATURES = 1 << TEMPERATURES_LOG;
    static final int ZERO = 1024;
    /** Slots of the name table. */
    static final int SLOT_BITS = 16;
    static final int SLOTS = 1 << SLOT_BITS;
    /** Stations a work-group totals in its shared memory, 16 bytes each. */
    static final int SHARED_STATIONS = 512;

    private Kernels() {
    }

    /** The 8 bytes at any position, from the two aligned words around it. */
    private static long word(ByteArray text, long at) {
        long aligned = at & -8L;
        int shift = ((int) at & 7) << 3;
        return (text.getLong(aligned) >>> shift) | ((text.getLong(aligned + 8) << 1) << (63 - shift));
    }

    /** The high bit of each byte equal to the pattern's; only the lowest one set is reliable. */
    private static long find(long word, long pattern) {
        long x = word ^ pattern;
        return (x - ONES) & ~x & HIGHS;
    }

    /** Weights of the slot predictor: 16 x 4, 4, 4 and 1. */
    static final int HIDDEN = 4;

    /** The predictor on the first 16 bytes of a name: the same floats on the host and on the GPU. */
    static int predict(FloatArray weights, long first, long second) {
        float out = weights.get(17 * HIDDEN + HIDDEN);
        for (int h = 0; h < HIDDEN; h++) {
            float sum = weights.get(16 * HIDDEN + h);
            for (int i = 0; i < 8; i++) {
                sum += (byte) (first >>> (8 * i)) * (1f / 64) * weights.get(16 * h + i);
                sum += (byte) (second >>> (8 * i)) * (1f / 64) * weights.get(16 * h + i + 8);
            }
            out += Math.max(sum, 0f) * weights.get(17 * HIDDEN + h);
        }
        return (int) (out * SLOTS) & (SLOTS - 1);
    }

    /**
     * Reads every row. A work-group walks through its tiles of the text; in a tile, each thread takes the
     * rows that start in its stripe, so that neighbouring threads load neighbouring bytes. Groups
     * have no barrier between tiles. The first {@link #SHARED_STATIONS} stations are totalled in the group's shared memory
     * and added to the global totals once, at the end; the others are counted in a global
     * {@code [station][temperature]} histogram.
     *
     * @param range     the byte where the first tile starts, the end of the text (it follows a newline), and
     *                  the byte that starts a row without a newline before it, or -1
     * @param heads     two words per slot: the first 16 bytes of the name and its semicolon
     * @param ids       station number + 1 per slot, 0 for a free slot
     * @param names     NAME_WORDS words per station
     * @param totals    rows and sum of temperatures per shared station
     * @param seen      [shared station][temperature]: 1 for the lowest and highest of some group
     * @param histogram [station][temperature]: rows, for the stations that are not shared
     * @param misses    rows whose name is not in the table; the host reads that text again for them
     */
    static void count(KernelContext context, ByteArray text, LongArray range, LongArray heads, IntArray ids, LongArray names, LongArray totals, IntArray seen, IntArray histogram, IntArray misses, FloatArray weights, int stripe,
            int tiles) {
        int[] shared = context.allocateIntLocalArray(4 * SHARED_STATIONS);
        int lane = context.localIdx;
        int lanes = context.localGroupSizeX;
        for (int i = lane; i < SHARED_STATIONS; i += lanes) {
            shared[4 * i] = 0;
            shared[4 * i + 1] = 0;
            shared[4 * i + 2] = 9999;
            shared[4 * i + 3] = -9999;
        }
        context.localBarrier();

        long end = range.get(1);
        long rowStart = range.get(2);
        long tile = range.get(0) + ((long) context.groupIdx * tiles * lanes + lane) * stripe;
        int unknown = 0;
        // The vote also keeps the 32 lanes of a warp together from tile to tile. Left alone they drift apart
        // after the branches below, no longer load neighbouring bytes at the same time, and take twice as long.
        for (int t = 0; t < tiles && context.simdAny(tile < end); t++) {
            long at = tile;
            long stop = Math.min(at + stripe, end);
            if (at != rowStart && at < end) { // the first row that starts here follows the first newline from the byte before
                at--;
                long hit = find(word(text, at), NEWLINES);
                while (hit == 0) {
                    at += 8;
                    hit = find(word(text, at), NEWLINES);
                }
                at += (Long.numberOfTrailingZeros(hit) >>> 3) + 1;
            }
            while (at < stop) {
                long name = at;
                long first = word(text, at);
                long second = 0;
                long hash = 0;
                int words = 1;
                long hit = find(first, SEMICOLONS);
                if (hit != 0) {
                    first &= hit ^ (hit - 1);
                } else {
                    at += 8;
                    second = word(text, at);
                    hit = find(second, SEMICOLONS);
                    words = 2;
                    if (hit != 0) {
                        second &= hit ^ (hit - 1);
                    } else {
                        while (hit == 0) {
                            at += 8;
                            long next = word(text, at);
                            hit = find(next, SEMICOLONS);
                            if (hit != 0) {
                                next &= hit ^ (hit - 1);
                            }
                            hash = (hash ^ next) * MIX;
                            hash ^= hash >>> 32;
                            words++;
                        }
                    }
                }
                at += (Long.numberOfTrailingZeros(hit) >>> 3) + 1;

                // -9.9 to 99.9 without a branch: Quan Anh Mai's method, from the 1BRC entry merykitty
                long number = word(text, at);
                int point = Long.numberOfTrailingZeros(~number & 0x10101000L);
                long sign = (~number << 59) >> 63;
                long digits = ((number & ~(sign & 0xFF)) << (28 - point)) & 0x0F000F0F00L;
                long size = ((digits * 0x640A0001L) >>> 32) & 0x3FF;
                int temperature = (int) ((size ^ sign) - sign);
                at += (point >>> 3) + 3;

                int slot = predict(weights, first, second);
                int station = -1;
                int id = ids.get(slot);
                while (id != 0 && station < 0) {
                    if (heads.get(2 * slot) == first && heads.get(2 * slot + 1) == second) {
                        boolean same = true;
                        for (int i = 2; i < words && same; i++) {
                            long next = word(text, name + 8L * i);
                            if (i == words - 1) {
                                long last = find(next, SEMICOLONS);
                                next &= last ^ (last - 1);
                            }
                            same = names.get((id - 1) * NAME_WORDS + i) == next;
                        }
                        if (same) {
                            station = id - 1;
                        }
                    }
                    slot = (slot + 1) & (SLOTS - 1);
                    id = station < 0 ? ids.get(slot) : 0;
                }
                if (station < 0) {
                    unknown++;
                } else if (station < SHARED_STATIONS) {
                    int line = 4 * station;
                    context.atomicAdd(shared, line, 1);
                    context.atomicAdd(shared, line + 1, temperature);
                    if (temperature < shared[line + 2]) {
                        context.atomicMin(shared, line + 2, temperature);
                    }
                    if (temperature > shared[line + 3]) {
                        context.atomicMax(shared, line + 3, temperature);
                    }
                } else {
                    context.atomicAdd(histogram, (station << TEMPERATURES_LOG) + ZERO + temperature, 1);
                }
            }
            tile += (long) lanes * stripe;
        }
        if (unknown > 0) {
            context.atomicAdd(misses, 0, unknown);
        }

        context.localBarrier();
        for (int i = lane; i < SHARED_STATIONS; i += lanes) {
            int rows = shared[4 * i];
            if (rows > 0) {
                context.atomicAdd(totals, 2 * i, rows);
                context.atomicAdd(totals, 2 * i + 1, shared[4 * i + 1]);
                seen.set((i << TEMPERATURES_LOG) + ZERO + shared[4 * i + 2], 1);
                seen.set((i << TEMPERATURES_LOG) + ZERO + shared[4 * i + 3], 1);
            }
        }
    }

    /** Uses the text, so that the graph that uploads it also owns it. */
    static void touch(KernelContext context, ByteArray text, IntArray histogram) {
        histogram.set(context.globalIdx, text.get(context.globalIdx));
    }

    /** Uses the name table, so that the graph that uploads it also owns it. */
    static void touchTable(KernelContext context, LongArray heads, IntArray ids, LongArray names) {
        int i = context.globalIdx;
        ids.set(i, ids.get(i) + (int) (heads.get(i) - heads.get(i)) + (int) (names.get(i) - names.get(i)));
    }

    static void clearTotals(KernelContext context, LongArray totals) {
        totals.set(context.globalIdx, 0);
    }

    static void clear(KernelContext context, IntArray histogram) {
        histogram.set(context.globalIdx, 0);
    }

    /** One thread per station: rows, sum, lowest and highest. */
    static void summarise(KernelContext context, LongArray totals, IntArray seen, IntArray histogram, LongArray lines) {
        int station = context.globalIdx;
        if (station >= lines.getSize() / 4) {
            return;
        }
        int row = station << TEMPERATURES_LOG;
        long count = 0;
        long sum = 0;
        int low = 9999;
        int high = -9999;
        boolean shared = station < SHARED_STATIONS;
        for (int i = 0; i < TEMPERATURES; i++) {
            int n = shared ? seen.get(row + i) : histogram.get(row + i);
            if (n > 0) {
                int temperature = i - ZERO;
                count += n;
                sum += (long) n * temperature;
                low = Math.min(low, temperature);
                high = temperature;
            }
        }
        lines.set(4 * station, shared ? totals.get(2 * station) : count);
        lines.set(4 * station + 1, shared ? totals.get(2 * station + 1) : sum);
        lines.set(4 * station + 2, low);
        lines.set(4 * station + 3, high);
    }
}
