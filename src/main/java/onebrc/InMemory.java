package onebrc;

import java.io.IOException;
import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;
import java.nio.channels.FileChannel;
import java.nio.file.Path;
import java.nio.file.StandardOpenOption;
import java.util.Arrays;

import uk.ac.manchester.tornado.api.GridScheduler;
import uk.ac.manchester.tornado.api.ImmutableTaskGraph;
import uk.ac.manchester.tornado.api.KernelContext;
import uk.ac.manchester.tornado.api.TaskGraph;
import uk.ac.manchester.tornado.api.TornadoExecutionPlan;
import uk.ac.manchester.tornado.api.WorkerGrid1D;
import uk.ac.manchester.tornado.api.enums.DataTransferMode;
import uk.ac.manchester.tornado.api.types.arrays.ByteArray;
import uk.ac.manchester.tornado.api.types.arrays.IntArray;
import uk.ac.manchester.tornado.api.types.arrays.LongArray;

/** The whole file in GPU memory once, then the kernels timed over and over: what the GPU itself can do. */
final class InMemory {

    static final long TAIL = 256;

    static void run(Path file, int rounds, String... shapes) throws Exception {
        try (FileChannel channel = FileChannel.open(file, StandardOpenOption.READ, StandardOpenOption.WRITE); Arena arena = Arena.ofShared()) {
            MemorySegment mapped = channel.map(FileChannel.MapMode.PRIVATE, 0, channel.size(), arena); // READ_ONLY cannot persist on the device in 8.3.1
            long size = mapped.byteSize();
            Stations stations = sample(mapped);

            // the kernel loads whole words, so the last rows are the host's: it never reads past the file
            long end = HostRows.rowStart(mapped, 0, Math.max(0, size - TAIL), size);
            ByteArray text = ByteArray.wrap(mapped);
            LongArray range = LongArray.fromElements(0, end, 0);
            LongArray lines = new LongArray(4 * Stations.MOST);
            IntArray histogram = new IntArray(Stations.MOST * Kernels.TEMPERATURES);
            IntArray misses = new IntArray(1);
            LongArray totals = new LongArray(2 * Kernels.SHARED_STATIONS);
            IntArray seen = new IntArray(Kernels.SHARED_STATIONS * Kernels.TEMPERATURES);
            KernelContext context = new KernelContext();
            GridScheduler grids = new GridScheduler();

            // graph 0 uploads the text once; then one graph per shape reads it where it is
            TaskGraph load = new TaskGraph("load") //
                    .transferToDevice(DataTransferMode.FIRST_EXECUTION, text, histogram) //
                    .task("touch", Kernels::touch, context, text, histogram) //
                    .persistOnDevice(text, histogram);
            grids.addWorkerGrid("load.touch", grid(1, 1));
            ImmutableTaskGraph[] graphs = new ImmutableTaskGraph[1 + shapes.length];
            graphs[0] = load.snapshot();
            for (int i = 0; i < shapes.length; i++) {
                String[] shape = shapes[i].split("x");
                int stripe = Integer.parseInt(shape[0]);
                int group = Integer.parseInt(shape[1]);
                int tiles = Integer.parseInt(shape[2]);
                long bytes = (long) stripe * group * tiles;
                int groups = Math.toIntExact(Math.max(1, (end + bytes - 1) / bytes));
                String name = "brc" + i;
                graphs[i + 1] = new TaskGraph(name) //
                        .consumeFromDevice("load", text, histogram) //
                        .transferToDevice(DataTransferMode.FIRST_EXECUTION, range, stations.heads, stations.ids, stations.names, stations.weights) //
                        .transferToDevice(DataTransferMode.EVERY_EXECUTION, misses) //
                        .transferToDevice(DataTransferMode.FIRST_EXECUTION, totals, seen) //
                        .task("totals", Kernels::clearTotals, context, totals) //
                        .task("seen", Kernels::clear, context, seen) //
                        .task("histogram", Kernels::clear, context, histogram) //
                        .task("count", Kernels::count, context, text, range, stations.heads, stations.ids, stations.names, totals, seen, histogram, misses, stations.weights, stripe, tiles) //
                        .task("summarise", Kernels::summarise, context, totals, seen, histogram, lines) //
                        .transferToHost(DataTransferMode.EVERY_EXECUTION, lines, misses).snapshot();
                grids.addWorkerGrid(name + ".totals", grid(totals.getSize(), 256));
                grids.addWorkerGrid(name + ".seen", grid(seen.getSize(), 256));
                grids.addWorkerGrid(name + ".histogram", grid(histogram.getSize(), 256));
                grids.addWorkerGrid(name + ".count", grid(groups * group, group));
                grids.addWorkerGrid(name + ".summarise", grid(Stations.MOST, 16));
            }

            try (TornadoExecutionPlan plan = new TornadoExecutionPlan(graphs)) {
                long began = System.nanoTime();
                plan.withStrictFloatingPoint().withGraph(0).withGridScheduler(grids).execute();
                System.err.printf("start and upload %.0f ms%n", (System.nanoTime() - began) / 1e6);
                String before = null;
                for (int s = 0; s < shapes.length; s++) {
                    double[] times = new double[rounds];
                    for (int i = 0; i < rounds; i++) {
                        misses.set(0, 0);
                        long start = System.nanoTime();
                        plan.withGraph(s + 1).withGridScheduler(grids).execute();
                        times[i] = (System.nanoTime() - start) / 1e6;
                    }
                    double[] warm = Arrays.copyOfRange(times, Math.min(2, rounds - 1), rounds);
                    Arrays.sort(warm);
                    if (misses.get(0) > 0) {
                        throw new IllegalStateException(misses.get(0) + " rows with names not in the sample");
                    }
                    Totals answer = new Totals();
                    for (int i = 0; i < stations.size(); i++) {
                        answer.add(i, lines.get(4 * i), lines.get(4 * i + 1), (int) lines.get(4 * i + 2), (int) lines.get(4 * i + 3));
                    }
                    HostRows.read(mapped, 0, end, size, size, (name, value) -> answer.add(stations.add(name), 1, value, value, value));
                    System.err.printf("java %s: first %.0f ms, median %.1f ms, best %.1f ms, %,d rows, %d stations%n", shapes[s], times[0], warm[warm.length / 2], warm[0], answer.rows(), stations.size());
                    String line = answer.print(stations);
                    if (before != null && !before.equals(line)) {
                        throw new IllegalStateException(shapes[s] + " gives another answer");
                    }
                    before = line;
                }
                System.out.println(before);
                System.err.printf("%d slots tried in vain for %d names%n", stations.probes, stations.size());
            }
        }
    }

    /** Names from 64 places spread over the file. */
    static Stations sample(MemorySegment text) throws IOException {
        Stations stations = new Stations();
        long size = text.byteSize();
        int places = 64;
        long each = 256 << 10;
        for (int i = 0; i < places; i++) {
            long from = size / places * i;
            HostRows.read(text, 0, from, Math.min(from + each, size), size, (name, _) -> stations.add(name));
        }
        return stations;
    }

    static WorkerGrid1D grid(int threads, int group) {
        WorkerGrid1D grid = new WorkerGrid1D((threads + group - 1) / group * group);
        grid.setLocalWork(group, 1, 1);
        return grid;
    }

    private InMemory() {
    }
}
