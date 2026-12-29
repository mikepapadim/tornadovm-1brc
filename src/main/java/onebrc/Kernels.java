package onebrc;

import uk.ac.manchester.tornado.api.KernelContext;
import uk.ac.manchester.tornado.api.types.arrays.ByteArray;
import uk.ac.manchester.tornado.api.types.arrays.IntArray;
import uk.ac.manchester.tornado.api.types.arrays.LongArray;

/** The GPU side: one kernel reads the text, one turns the totals into a line per station. */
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
    /**
     * Words per slot: the first 24 bytes of the name and its semicolon, and the station number + 1 (0: free).
     * The upper half of that last word is the GPU's: the station's lowest and highest temperature so far.
     */
    static final int ENTRY = 4;
    /** Stations a work-group totals in its shared memory, 16 bytes each. */
    static final int SHARED_STATIONS = 512;

    private Kernels() {
    }

    /** The 8 bytes at any position, from the two aligned words around it. */
    private static long word(ByteArray text, long at) {
        long aligned = at & -8L;
        return join(text.getLong(aligned), text.getLong(aligned + 8), ((int) at & 7) << 3);
    }

    private static long join(long low, long high, int shift) {
        return (low >>> shift) | ((high << 1) << (63 - shift));
    }

    /** The high bit of each byte equal to the pattern's; only the lowest one set is reliable. */
    private static long find(long word, long pattern) {
        long x = word ^ pattern;
        return (x - ONES) & ~x & HIGHS;
    }

    /**
     * Reads every row. A work-group walks through its tiles of the text; in a tile, each thread takes the
     * rows that start in its stripe, so that neighbouring threads load neighbouring bytes. Groups
     * have no barrier between tiles. The first {@link #SHARED_STATIONS} stations are totalled in the group's shared memory
     * and added to the global totals once, at the end; the rows of the others go straight to global memory, in the layout
     * that suits the GPU. {@code cells} is a constant when the kernel is compiled, so only one of them is in it:
     * <ul>
     * <li>1: {@code seen} is a histogram, one atomic per row. Best on NVIDIA.</li>
     * <li>0: rows and sum per station, two atomics per row but 160 KB instead of 80 MB. Three times as fast on AMD.</li>
     * </ul>
     *
     * <p>
     * Lowest and highest are marks in {@code seen}, so that they need no atomic. In the second layout, a row is only marked if it is outside the bounds in the station's slot, which the lookup has
     * just loaded anyway. The bounds are written without an atomic too: a thread may see older ones, or
     * replace wider ones, but each was marked before, so the lowest and highest of all rows always are.
     *
     * @param range     the byte where the first tile starts, the end of the text (it follows a newline), and
     *                  the byte that starts a row without a newline before it, or -1
     * @param table     ENTRY words per slot; a lookup finds them all in one 32-byte sector of the cache
     * @param names     NAME_WORDS words per station, for the names longer than that
     * @param totals    rows and sum of temperatures per station
     * @param seen      [station][temperature]: not 0 for a few temperatures, the lowest and highest among them;
     *                  or rows, for the stations that are not shared, if cells is 1
     * @param misses    rows whose name is not in the table; the host reads that text again for them
     */
    static void count(KernelContext context, ByteArray text, LongArray range, LongArray table, LongArray names, LongArray totals, IntArray seen, IntArray misses, int stripe, int tiles, int cells) {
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
                // the name, 8 bytes at a time: each step loads one more aligned word
                long text0 = at & -8L;
                int shift = ((int) at & 7) << 3;
                long low = text.getLong(text0);
                long high = text.getLong(text0 + 8);
                long first = join(low, high, shift);
                long second = 0;
                long third = 0;
                long last = 0;
                long hash = 0;
                int words = 1;
                long hit = find(first, SEMICOLONS);
                if (hit != 0) {
                    first &= hit ^ (hit - 1);
                } else {
                    at += 8;
                    low = high;
                    high = text.getLong(text0 + 16);
                    second = join(low, high, shift);
                    hit = find(second, SEMICOLONS);
                    words = 2;
                    if (hit != 0) {
                        second &= hit ^ (hit - 1);
                    } else {
                        while (hit == 0) {
                            at += 8;
                            low = high;
                            high = text.getLong(text0 + 8L * words + 8);
                            last = join(low, high, shift);
                            hit = find(last, SEMICOLONS);
                            if (hit != 0) {
                                last &= hit ^ (hit - 1);
                            }
                            if (words == 2) {
                                third = last;
                            }
                            hash = (hash ^ last) * MIX;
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

                hash = ((hash ^ second) * MIX) ^ first;
                hash = (hash ^ (hash >>> 32)) * MIX;
                int slot = (int) (hash >>> (64 - SLOT_BITS));
                int station = -1;
                int info = ENTRY * slot + 3;
                long entry = table.get(info);
                int id = (int) entry;
                while (id != 0 && station < 0) {
                    if (table.get(ENTRY * slot) == first && table.get(ENTRY * slot + 1) == second && table.get(ENTRY * slot + 2) == third) {
                        boolean same = true;
                        if (words > 3) { // the rest of a long name, its last word first
                            int name = (id - 1) * NAME_WORDS;
                            same = names.get(name + words - 1) == last;
                            long below = text.getLong(text0 + 24);
                            for (int i = 3; i < words - 1 && same; i++) {
                                long above = text.getLong(text0 + 8L * i + 8);
                                same = names.get(name + i) == join(below, above, shift);
                                below = above;
                            }
                        }
                        if (same) {
                            station = id - 1;
                        }
                    }
                    if (station < 0) {
                        slot = (slot + 1) & (SLOTS - 1);
                        info = ENTRY * slot + 3;
                        entry = table.get(info);
                        id = (int) entry;
                    }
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
                } else if (cells != 0) {
                    context.atomicAdd(seen, (station << TEMPERATURES_LOG) + ZERO + temperature, 1);
                } else {
                    context.atomicAdd(totals, 2 * station, 1);
                    context.atomicAdd(totals, 2 * station + 1, temperature);
                    long below = (entry >>> 32) & 0xFFFF; // ZERO - lowest, and 0 before the first row
                    long above = entry >>> 48; // ZERO + highest
                    if (ZERO - temperature > below || ZERO + temperature > above) {
                        seen.set((station << TEMPERATURES_LOG) + ZERO + temperature, 1);
                        table.set(info, (entry & 0xFFFFFFFFL) | (Math.max(below, ZERO - temperature) << 32) | (Math.max(above, ZERO + temperature) << 48));
                    }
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
    static void touch(KernelContext context, ByteArray text, IntArray seen) {
        seen.set(context.globalIdx, text.get(context.globalIdx));
    }

    /** Changes nothing: a graph owns the arrays that its tasks use, and this one uploads what the others share. */
    static void own(KernelContext context, LongArray totals, IntArray seen, IntArray misses, LongArray table, LongArray names) {
        int i = context.globalIdx;
        totals.set(i, totals.get(i));
        seen.set(i, seen.get(i));
        misses.set(i, misses.get(i));
        table.set(i, table.get(i));
        names.set(i, names.get(i));
    }

    static void clearTotals(KernelContext context, LongArray totals) {
        if (context.globalIdx < totals.getSize()) { // whole groups can be more threads than elements
            totals.set(context.globalIdx, 0);
        }
    }

    static void clear(KernelContext context, IntArray array) {
        if (context.globalIdx < array.getSize()) { // whole groups can be more threads than elements
            array.set(context.globalIdx, 0);
        }
    }

    /** Forgets the bounds in the name table. */
    static void clearBounds(KernelContext context, LongArray table) {
        int info = ENTRY * context.globalIdx + 3;
        table.set(info, table.get(info) & 0xFFFFFFFFL);
    }

    /** One thread per station: rows, sum, lowest and highest. */
    static void summarise(KernelContext context, LongArray totals, IntArray seen, LongArray lines, int cells) {
        int station = context.globalIdx;
        if (station >= lines.getSize() / 4) {
            return;
        }
        long count = totals.get(2 * station);
        long sum = totals.get(2 * station + 1);
        boolean add = cells != 0 && station >= SHARED_STATIONS;
        int low = 9999;
        int high = -9999;
        for (int i = 0; i < TEMPERATURES; i++) {
            int rows = seen.get((station << TEMPERATURES_LOG) + i);
            if (rows != 0) {
                low = Math.min(low, i - ZERO);
                high = i - ZERO;
                if (add) {
                    count += rows;
                    sum += (long) rows * high;
                }
            }
        }
        lines.set(4 * station, count);
        lines.set(4 * station + 1, sum);
        lines.set(4 * station + 2, low);
        lines.set(4 * station + 3, high);
    }
}
