package onebrc;

import java.util.Map;
import java.util.TreeMap;

/** Count, sum, lowest and highest per station, in tenths of a degree. */
final class Totals {

    private final long[] count = new long[Stations.MOST];
    private final long[] sum = new long[Stations.MOST];
    private final int[] low = new int[Stations.MOST];
    private final int[] high = new int[Stations.MOST];

    Totals() {
        java.util.Arrays.fill(low, 9999);
        java.util.Arrays.fill(high, -9999);
    }

    void add(int station, long rows, long total, int lowest, int highest) {
        count[station] += rows;
        sum[station] += total;
        low[station] = Math.min(low[station], lowest);
        high[station] = Math.max(high[station], highest);
    }

    long rows() {
        return java.util.Arrays.stream(count).sum();
    }

    /** The challenge's output line. */
    String print(Stations stations) {
        Map<String, String> sorted = new TreeMap<>();
        for (int i = 0; i < stations.size(); i++) {
            if (count[i] > 0) {
                // the mean, rounded towards positive to a tenth, exactly
                long mean = Math.floorDiv(2 * sum[i] + count[i], 2 * count[i]);
                sorted.put(stations.name(i), tenths(low[i]) + "/" + tenths(mean) + "/" + tenths(high[i]));
            }
        }
        return sorted.toString();
    }

    private static String tenths(long value) {
        long size = Math.abs(value);
        return (value < 0 ? "-" : "") + size / 10 + "." + size % 10;
    }
}
