package onebrc;

import java.nio.charset.StandardCharsets;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.HashMap;
import java.util.List;
import java.util.Map;

import uk.ac.manchester.tornado.api.types.arrays.LongArray;

/** The station names seen so far, and the hash table the GPU looks them up in. */
final class Stations {

    static final int MOST = 10_000;
    private static final int SLOTS = Kernels.SLOTS;
    /** The layout of the global totals, see {@link Kernels#count}: 0 with TornadoVM's backend for AMD GPUs, or -Dcells=0. */
    static final int CELLS = Integer.getInteger("cells", Stations.class.getResource("/uk/ac/manchester/tornado/drivers/hip/HIPDriver.class") == null ? 1 : 0);

    /** A name's bytes as a map key. */
    private record Name(byte[] bytes) {
        @Override
        public boolean equals(Object other) {
            return other instanceof Name name && Arrays.equals(bytes, name.bytes);
        }

        @Override
        public int hashCode() {
            return Arrays.hashCode(bytes);
        }
    }

    final LongArray table = new LongArray(Kernels.ENTRY * SLOTS);
    final LongArray names = new LongArray(MOST * Kernels.NAME_WORDS);
    private final Map<Name, Integer> numbers = new HashMap<>();
    private final List<String> texts = new ArrayList<>();

    int size() {
        return texts.size();
    }

    String name(int station) {
        return texts.get(station);
    }

    /** The station's number, or -1 for a name not seen before. */
    int find(byte[] name) {
        return numbers.getOrDefault(new Name(name), -1);
    }

    /** The station's number; a new name gets the next one and a slot. */
    int add(byte[] name) {
        int known = find(name);
        if (known >= 0) {
            return known;
        }
        int station = texts.size();
        if (station == MOST) {
            throw new IllegalStateException("More than " + MOST + " stations");
        }
        numbers.put(new Name(name), station);
        texts.add(new String(name, StandardCharsets.UTF_8));

        long[] words = new long[Kernels.NAME_WORDS];
        for (int i = 0; i <= name.length; i++) {
            long b = i < name.length ? name[i] & 0xFF : ';';
            words[i >>> 3] |= b << ((i & 7) << 3);
        }
        for (int i = 0; i < words.length; i++) {
            names.set(station * Kernels.NAME_WORDS + i, words[i]);
        }
        int slot = slot(words, (name.length >>> 3) + 1);
        while (table.get(Kernels.ENTRY * slot + 3) != 0) {
            slot = (slot + 1) & (SLOTS - 1);
        }
        for (int i = 0; i < 3; i++) {
            table.set(Kernels.ENTRY * slot + i, words[i]);
        }
        table.set(Kernels.ENTRY * slot + 3, station + 1);
        return station;
    }

    /** The same hash as in {@link Kernels#count}. */
    private static int slot(long[] words, int used) {
        long hash = 0;
        for (int i = 2; i < used; i++) {
            hash = (hash ^ words[i]) * Kernels.MIX;
            hash ^= hash >>> 32;
        }
        hash = ((hash ^ words[1]) * Kernels.MIX) ^ words[0];
        hash = (hash ^ (hash >>> 32)) * Kernels.MIX;
        return (int) (hash >>> (64 - Kernels.SLOT_BITS));
    }
}
