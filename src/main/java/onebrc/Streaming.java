package onebrc;

import java.io.IOException;
import java.lang.foreign.MemorySegment;
import java.nio.ByteBuffer;
import java.nio.channels.FileChannel;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;
import java.util.concurrent.Callable;
import java.util.concurrent.Future;
import java.util.concurrent.LinkedBlockingQueue;
import java.util.concurrent.ThreadPoolExecutor;
import java.util.concurrent.TimeUnit;
import java.util.stream.IntStream;

import uk.ac.manchester.tornado.api.GridScheduler;
import uk.ac.manchester.tornado.api.ImmutableTaskGraph;
import uk.ac.manchester.tornado.api.KernelContext;
import uk.ac.manchester.tornado.api.TaskGraph;
import uk.ac.manchester.tornado.api.TornadoExecutionPlan;
import uk.ac.manchester.tornado.api.enums.DataTransferMode;
import uk.ac.manchester.tornado.api.types.arrays.ByteArray;
import uk.ac.manchester.tornado.api.types.arrays.IntArray;
import uk.ac.manchester.tornado.api.types.arrays.LongArray;

/**
 * The whole challenge. Threads read the file into a ring of pinned slots, ahead of the GPU; the main
 * thread uploads each slot and counts its rows. The kernel takes a few percent of the time the bus needs
 * for the same bytes, so the run is as fast as the file reaches the GPU.
 */
final class Streaming {

    private static final int STRIPE = 32;
    private static final int GROUP = 1024;
    private static final int TILES = Integer.getInteger("tiles", 4);
    /** Bytes of the file per slot. */
    private static final int CHUNK = Integer.getInteger("chunk", 32) << 20;
    private static final int SLOTS = Integer.getInteger("slots", 3);
    /** Readers to start with. More of them than needed only slow down the GPU's own reads of the same memory. */
    private static final int READERS = Integer.getInteger("readers", 2);
    /** One more for every {@link #WAIT} that the GPU has waited for the file, up to this many. */
    private static final int MOST_READERS = Integer.getInteger("mostReaders", 8);
    private static final long WAIT = 4_000_000; // ns
    /** What one reader reads at a time. */
    private static final int PIECE = Integer.getInteger("piece", 2048) << 10;
    /** What passes through a reader's cache at a time; 0 reads straight into the slot. */
    private static final int BOUNCE = Integer.getInteger("bounce", 256) << 10;
    private static final ThreadLocal<ByteBuffer> BOUNCES = ThreadLocal.withInitial(() -> ByteBuffer.allocateDirect(BOUNCE));
    /** A slot starts with the 8 bytes before its chunk, for the newline that may end there. */
    private static final int LEAD = 8;
    /** And goes on after it: the last row (at most 107 bytes) and the word loads past it. */
    private static final int REST = 248;

    private final FileChannel channel;
    private final long size;
    private final Stations stations;
    private final ThreadPoolExecutor readers = new ThreadPoolExecutor(READERS, Math.max(READERS, MOST_READERS), 0, TimeUnit.SECONDS, new LinkedBlockingQueue<>(), Thread.ofPlatform().daemon().factory());
    private final Totals answer = new Totals();

    private Streaming(FileChannel channel) throws IOException {
        this.channel = channel;
        this.size = channel.size();
        this.stations = new Stations();
    }

    static String run(Path file) throws Exception {
        try (FileChannel channel = FileChannel.open(file)) {
            return new Streaming(channel).count();
        }
    }

    /** One buffer of the ring with its reads in flight. */
    private final class Slot {
        final ByteArray text = new ByteArray(LEAD + CHUNK + REST);
        final LongArray range = new LongArray(3);
        private final List<Future<?>> reads = new ArrayList<>();
        private long bytes;

        /** Starts reading chunk {@code index}. */
        void read(long index) {
            long start = index * CHUNK;
            bytes = Math.min(CHUNK, size - start);
            range.set(0, LEAD);
            range.set(1, LEAD + bytes);
            range.set(2, index == 0 ? LEAD : -1);
            long from = index == 0 ? 0 : start - LEAD;
            long to = Math.min(size, start + CHUNK + REST);
            MemorySegment slot = text.getSegment();
            for (long at = from; at < to; at += PIECE) {
                MemorySegment piece = slot.asSlice(at - start + LEAD, Math.min(PIECE, to - at));
                long position = at;
                reads.add(readers.submit((Callable<Void>) () -> {
                    copy(piece, position);
                    return null;
                }));
            }
        }

        void await() throws Exception {
            for (Future<?> read : reads) {
                read.get();
            }
            reads.clear();
        }

        /** Counts the rows the GPU did not know the name of, and learns those names. */
        void readMissed(long index) {
            record Row(byte[] name, int temperature) {
            }
            MemorySegment segment = text.getSegment();
            long begin = index == 0 ? LEAD : 0;
            long end = LEAD + bytes;
            int parts = 64;
            List<List<Row>> missed = IntStream.range(0, parts).parallel().mapToObj(i -> {
                List<Row> rows = new ArrayList<>();
                HostRows.read(segment, begin, LEAD + bytes * i / parts, LEAD + bytes * (i + 1) / parts, end, (name, temperature) -> {
                    if (stations.find(name) < 0) {
                        rows.add(new Row(name, temperature));
                    }
                });
                return rows;
            }).toList();
            missed.forEach(rows -> rows.forEach(row -> answer.add(stations.add(row.name), 1, row.temperature, row.temperature, row.temperature)));
        }
    }

    /** Reads a part of the file into a slot, by way of a small buffer that stays in the reader's cache. */
    private void copy(MemorySegment to, long position) throws IOException {
        if (BOUNCE == 0) {
            fill(to.asByteBuffer(), position);
            return;
        }
        ByteBuffer bounce = BOUNCES.get();
        for (long at = 0; at < to.byteSize(); at += BOUNCE) {
            int bytes = (int) Math.min(BOUNCE, to.byteSize() - at);
            fill(bounce.clear().limit(bytes), position + at);
            Memcpy.copy(to.asSlice(at, bytes), MemorySegment.ofBuffer(bounce.clear()), bytes);
        }
    }

    private void fill(ByteBuffer buffer, long position) throws IOException {
        long at = position;
        while (buffer.hasRemaining()) {
            int n = channel.read(buffer, at);
            if (n < 0) {
                throw new IOException("The file became shorter");
            }
            at += n;
        }
    }

    private String count() throws Exception {
        Clock clock = new Clock();
        TornadoExecutionPlan.initializeDeviceAsync();
        Future<?> sampled = readers.submit((Callable<Void>) () -> {
            sample();
            return null;
        });
        long chunks = (size + CHUNK - 1) / CHUNK;
        Slot[] slots = new Slot[(int) Math.min(SLOTS, chunks)];
        for (int i = 0; i < slots.length; i++) {
            slots[i] = new Slot();
            slots[i].read(i);
        }
        clock.lap("slots");

        KernelContext context = new KernelContext();
        LongArray totals = new LongArray(2 * Stations.MOST);
        IntArray seen = new IntArray(Stations.MOST * Kernels.TEMPERATURES);
        IntArray misses = new IntArray(1);
        LongArray lines = new LongArray(4 * Stations.MOST);

        GridScheduler grids = new GridScheduler();
        ImmutableTaskGraph[] graphs = new ImmutableTaskGraph[slots.length + 2];
        // the totals go to the GPU once, as zeros; the name table again whenever a chunk had new names
        graphs[0] = new TaskGraph("start") //
                .transferToDevice(DataTransferMode.FIRST_EXECUTION, totals, seen, misses) //
                .transferToDevice(DataTransferMode.EVERY_EXECUTION, stations.table, stations.names) //
                .task("own", Kernels::own, context, totals, seen, misses, stations.table, stations.names) //
                .persistOnDevice(totals, seen, misses, stations.table, stations.names).snapshot();
        grids.addWorkerGrid("start.own", InMemory.grid(1, 1));
        int groups = (CHUNK + STRIPE * GROUP * TILES - 1) / (STRIPE * GROUP * TILES);
        for (int i = 0; i < slots.length; i++) {
            graphs[i + 1] = new TaskGraph("slot" + i) //
                    .consumeFromDevice("start", totals, seen, misses, stations.table, stations.names) //
                    .transferToDevice(DataTransferMode.EVERY_EXECUTION, slots[i].text, slots[i].range) //
                    .task("count", Kernels::count, context, slots[i].text, slots[i].range, stations.table, stations.names, totals, seen, misses, STRIPE, TILES, Stations.CELLS) //
                    .transferToHost(DataTransferMode.EVERY_EXECUTION, misses).snapshot();
            grids.addWorkerGrid("slot" + i + ".count", InMemory.grid(groups * GROUP, GROUP));
        }
        graphs[slots.length + 1] = new TaskGraph("finish") //
                .consumeFromDevice("start", totals, seen) //
                .task("summarise", Kernels::summarise, context, totals, seen, lines, Stations.CELLS) //
                .transferToHost(DataTransferMode.EVERY_EXECUTION, lines).snapshot();
        grids.addWorkerGrid("finish.summarise", InMemory.grid(Stations.MOST, 16));

        clock.lap("graphs");
        try (TornadoExecutionPlan plan = new TornadoExecutionPlan(graphs)) {
            plan.withGridScheduler(grids);
            sampled.get();
            clock.lap("sample");
            plan.withGraph(0).execute();
            clock.lap("start");
            int before = 0;
            long waited = 0;
            for (long chunk = 0; chunk < chunks; chunk++) {
                int i = (int) (chunk % slots.length);
                long began = System.nanoTime();
                slots[i].await();
                waited += System.nanoTime() - began;
                int wanted = (int) Math.min(readers.getMaximumPoolSize(), READERS + waited / WAIT);
                if (wanted > readers.getCorePoolSize()) {
                    readers.setCorePoolSize(wanted);
                }
                plan.withGraph(i + 1).execute();
                if (misses.get(0) != before) {
                    before = misses.get(0);
                    slots[i].readMissed(chunk);
                    plan.withGraph(0).execute();
                }
                if (chunk == 0) {
                    clock.lap("first chunk");
                }
                if (chunk + slots.length < chunks) {
                    slots[i].read(chunk + slots.length);
                }
            }
            clock.lap("chunks");
            plan.withGraph(slots.length + 1).execute();
            for (int i = 0; i < stations.size(); i++) {
                answer.add(i, lines.get(4 * i), lines.get(4 * i + 1), (int) lines.get(4 * i + 2), (int) lines.get(4 * i + 3));
            }
            String line = answer.print(stations);
            clock.lap("finish");
            clock.print("%,d rows, %d stations, %,d rows read again, %.0f ms waiting for the file, %d readers".formatted(answer.rows(), stations.size(), before, waited / 1e6, readers.getCorePoolSize()));
            return line;
        }
    }

    /** Learns names from a few places of the file. A name that is not there is found later. */
    private void sample() throws IOException {
        int places = 32;
        int each = 64 << 10;
        for (int i = 0; i < places; i++) {
            long from = size / places * i;
            int length = (int) Math.min(each, size - from);
            ByteBuffer buffer = ByteBuffer.allocate(length);
            fill(buffer, from);
            int end = length;
            while (end > 0 && buffer.get(end - 1) != '\n') {
                end--;
            }
            MemorySegment part = MemorySegment.ofArray(buffer.array());
            HostRows.read(part, i == 0 ? 0 : -1, i == 0 ? 0 : 1, end, end, (name, _) -> stations.add(name));
        }
    }

    /** Where the time goes, on stderr with -Dtimes=true. */
    private static final class Clock {
        private final StringBuilder laps = new StringBuilder();
        private long last = System.nanoTime();

        void lap(String name) {
            long now = System.nanoTime();
            laps.append("%s %.0f ms, ".formatted(name, (now - last) / 1e6));
            last = now;
        }

        void print(String rest) {
            if (Boolean.getBoolean("times")) {
                System.err.println(laps + rest);
            }
        }
    }
}
