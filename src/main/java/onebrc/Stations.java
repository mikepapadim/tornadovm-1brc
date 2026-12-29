package onebrc;

import java.nio.charset.StandardCharsets;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.HashMap;
import java.util.List;
import java.util.Map;

import uk.ac.manchester.tornado.api.types.arrays.FloatArray;
import uk.ac.manchester.tornado.api.types.arrays.IntArray;
import uk.ac.manchester.tornado.api.types.arrays.LongArray;

/** The station names seen so far, and the hash table the GPU looks them up in. */
final class Stations {

    static final int MOST = 10_000;
    private static final int SLOTS = Kernels.SLOTS;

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

    final LongArray heads = new LongArray(2 * SLOTS);
    final IntArray ids = new IntArray(SLOTS);
    final LongArray names = new LongArray(MOST * Kernels.NAME_WORDS);
    final FloatArray weights = load();
    /** Slots tried in vain, over all names. */
    int probes;
    private final Map<Name, Integer> numbers = new HashMap<>();
    private final List<String> texts = new ArrayList<>();

    private static FloatArray load() {
        try {
            String[] numbers = java.nio.file.Files.readString(java.nio.file.Path.of(System.getProperty("weights"))).trim().split("\\s+");
            FloatArray weights = new FloatArray(numbers.length);
            for (int i = 0; i < numbers.length; i++) {
                weights.set(i, Float.parseFloat(numbers[i]));
            }
            return weights;
        } catch (java.io.IOException e) {
            throw new java.io.UncheckedIOException(e);
        }
    }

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
        int slot = Kernels.predict(weights, words[0], words[1]);
        while (ids.get(slot) != 0) {
            slot = (slot + 1) & (SLOTS - 1);
            probes++;
        }
        heads.set(2 * slot, words[0]);
        heads.set(2 * slot + 1, words[1]);
        ids.set(slot, station + 1);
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
