package onebrc;

import java.io.IOException;
import java.nio.ByteBuffer;
import java.nio.channels.FileChannel;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.SplittableRandom;
import java.util.stream.IntStream;

import ai.beestream.jitnn.F;
import ai.beestream.jitnn.Grad;
import ai.beestream.jitnn.Tensor;
import ai.beestream.jitnn.nn.Linear;
import ai.beestream.jitnn.nn.Module;
import ai.beestream.jitnn.nn.ReLU;
import ai.beestream.jitnn.nn.Sequential;
import ai.beestream.jitnn.nn.optim.Adam;

/**
 * Can a network forecast the answer from one row in a thousand? It learns from simulated files with
 * temperatures of several shapes, and never sees the real answer. A Gaussian fit is the one to beat.
 *
 * <pre>Forecast [file answer]...</pre>
 */
public final class Forecast {

    private static final double[] QUANTILES = { 0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99 };
    private static final int FEATURES = 2 * (QUANTILES.length + 2) + 4;
    private static final int STATIONS = 64;

    /** What the sample says about one station, and the truth: min, mean, max. */
    private record Example(float[] features, double mean, double sd, double pooled, double rows, double[] truth) {
    }

    /** A random variable by its quantile function, with mean about 0 and spread about 1. */
    private enum Shape {
        GAUSSIAN, UNIFORM, LAPLACE, TRIANGLE, SKEWED;

        /** Every second file is Gaussian, as measurements usually are. */
        static Shape any(SplittableRandom r) {
            return r.nextBoolean() ? GAUSSIAN : values()[1 + r.nextInt(values().length - 1)];
        }

        double at(double p) {
            return switch (this) {
                case GAUSSIAN -> normal(p);
                case UNIFORM -> (p - 0.5) * Math.sqrt(12);
                case LAPLACE -> (p < 0.5 ? Math.log(2 * p) : -Math.log(2 * (1 - p))) / Math.sqrt(2);
                case TRIANGLE -> (p < 0.5 ? Math.sqrt(2 * p) - 1 : 1 - Math.sqrt(2 * (1 - p))) * Math.sqrt(6);
                case SKEWED -> -Math.log(1 - p) - 1;
            };
        }
    }

    public static void main(String[] args) throws Exception {
        List<Example> train = simulate(12000, 1);
        List<Example> held = simulate(300, 2);
        long start = System.nanoTime();
        Module net = train(train, held);
        System.out.printf("trained on %,d simulated stations in %.1f s%n%n", train.size(), (System.nanoTime() - start) / 1e9);
        System.out.println("mean absolute error in degrees                 min     mean      max");
        report("simulated, held out", net, held);
        for (int i = 0; i + 1 < args.length; i += 2) {
            report(args[i].replaceAll(".*/", ""), net, sample(Path.of(args[i]), Path.of(args[i + 1])));
        }
    }

    // ---- data

    private static List<Example> simulate(int files, long seed) {
        SplittableRandom seeds = new SplittableRandom(seed);
        SplittableRandom[] randoms = IntStream.range(0, files).mapToObj(_ -> seeds.split()).toArray(SplittableRandom[]::new);
        return IntStream.range(0, files).parallel().mapToObj(f -> {
            SplittableRandom r = randoms[f];
            Shape shape = Shape.any(r);
            double spread = 2 + 14 * r.nextDouble();
            double vary = r.nextBoolean() ? 0 : 0.5 * r.nextDouble();
            int n = (int) (50 * Math.pow(60, r.nextDouble()));
            double[][] samples = new double[STATIONS][];
            double[][] truths = new double[STATIONS][];
            double rows = 1000.0 * n;
            for (int s = 0; s < STATIONS; s++) {
                double mean = -10 + 40 * r.nextDouble();
                double sd = spread * (1 + vary * (2 * r.nextDouble() - 1));
                samples[s] = r.doubles(n).map(p -> tenth(mean + sd * shape.at(Math.max(p, 1e-12)))).toArray();
                // the extremes of many draws are one draw each, from the ends of the quantile function
                double low = -Math.expm1(Math.log(r.nextDouble()) / rows);
                double high = Math.exp(Math.log(r.nextDouble()) / rows);
                truths[s] = new double[] { tenth(mean + sd * shape.at(Math.max(low, 1e-15))), mean, tenth(mean + sd * shape.at(Math.min(high, 1 - 1e-15))) };
            }
            return examples(samples, truths);
        }).flatMap(List::stream).toList();
    }

    /** About one row in a thousand, from 256 places of a real file, with the exact answer to compare. */
    private static List<Example> sample(Path file, Path answer) throws IOException {
        Map<String, double[]> truth = new HashMap<>();
        String line = Files.readString(answer).strip();
        for (String station : line.substring(1, line.length() - 1).split("(?<=/-?\\d{1,2}\\.\\d), ")) {
            int cut = station.lastIndexOf('=');
            truth.put(station.substring(0, cut), Arrays.stream(station.substring(cut + 1).split("/")).mapToDouble(Double::parseDouble).toArray());
        }
        Map<String, List<Double>> rows = new HashMap<>();
        try (FileChannel channel = FileChannel.open(file)) {
            int places = 256;
            int each = (int) (channel.size() / 1000 / places);
            for (int i = 0; i < places; i++) {
                ByteBuffer buffer = ByteBuffer.allocate(each);
                channel.read(buffer, channel.size() / places * i);
                String[] lines = new String(buffer.array(), 0, buffer.position(), StandardCharsets.UTF_8).split("\n");
                for (int l = 1; l < lines.length - 1; l++) {
                    int cut = lines[l].indexOf(';');
                    rows.computeIfAbsent(lines[l].substring(0, cut), _ -> new ArrayList<>()).add(Double.parseDouble(lines[l].substring(cut + 1)));
                }
            }
        }
        List<String> names = rows.keySet().stream().filter(truth::containsKey).filter(s -> rows.get(s).size() > 1).toList();
        // in groups as large as the simulated files, so that the network sees what it was trained on
        List<Example> examples = new ArrayList<>();
        for (int i = 0; i < names.size(); i += STATIONS) {
            List<String> group = names.subList(Math.max(0, Math.min(i, names.size() - STATIONS)), Math.min(i + STATIONS, names.size()));
            List<Example> found = examples(group.stream().map(s -> rows.get(s).stream().mapToDouble(d -> d).toArray()).toArray(double[][]::new), group.stream().map(truth::get).toArray(double[][]::new));
            examples.addAll(found.subList(found.size() - Math.min(STATIONS, names.size() - i), found.size())); // the last group overlaps
        }
        return examples;
    }

    /** The features: a station's own shape, the shape of all stations together, and how many rows there were. */
    private static List<Example> examples(double[][] samples, double[][] truths) {
        int n = samples.length;
        double[] means = new double[n];
        double[] sds = new double[n];
        double squares = 0;
        long degrees = 0;
        for (int s = 0; s < n; s++) {
            double mean = Arrays.stream(samples[s]).average().orElseThrow();
            double sum = Arrays.stream(samples[s]).map(x -> (x - mean) * (x - mean)).sum();
            means[s] = mean;
            sds[s] = Math.sqrt(sum / (samples[s].length - 1));
            squares += sum;
            degrees += samples[s].length - 1;
        }
        double pooled = Math.sqrt(squares / degrees);
        double[] together = IntStream.range(0, n).boxed().flatMapToDouble(s -> Arrays.stream(samples[s]).map(x -> (x - means[s]) / pooled)).toArray();
        float[] all = shape(together, 0, 1);
        List<Example> examples = new ArrayList<>();
        for (int s = 0; s < n; s++) {
            float[] own = shape(samples[s], means[s], pooled);
            float[] features = Arrays.copyOf(own, FEATURES);
            System.arraycopy(all, 0, features, own.length, all.length);
            features[FEATURES - 4] = (float) (sds[s] / pooled - 1) * 4;
            features[FEATURES - 3] = (float) (Math.log(samples[s].length) - 6);
            features[FEATURES - 2] = (float) (Math.log(together.length) - 10) / 2;
            features[FEATURES - 1] = 1;
            examples.add(new Example(features, means[s], sds[s], pooled, 1000.0 * samples[s].length, truths[s]));
        }
        return examples;
    }

    private static float[] shape(double[] values, double mean, double scale) {
        double[] sorted = values.clone();
        Arrays.sort(sorted);
        float[] shape = new float[QUANTILES.length + 2];
        shape[0] = (float) ((sorted[0] - mean) / scale / 3);
        for (int q = 0; q < QUANTILES.length; q++) {
            shape[q + 1] = (float) ((sorted[(int) (QUANTILES[q] * (sorted.length - 1))] - mean) / scale);
        }
        shape[QUANTILES.length + 1] = (float) ((sorted[sorted.length - 1] - mean) / scale / 3);
        return shape;
    }

    // ---- the network

    private static Module train(List<Example> train, List<Example> held) {
        Module net = new Sequential(new Linear(FEATURES, 128, 1), new ReLU(), new Linear(128, 128, 2), new ReLU(), new Linear(128, 2, 3));
        int batch = 4096;
        int batches = train.size() / batch;
        List<Example> mixed = new ArrayList<>(train);
        java.util.Collections.shuffle(mixed, new java.util.Random(3));
        Tensor[] xs = new Tensor[batches];
        Tensor[] ys = new Tensor[batches];
        for (int b = 0; b < batches; b++) {
            List<Example> part = mixed.subList(b * batch, (b + 1) * batch);
            xs[b] = features(part);
            ys[b] = targets(part);
        }
        int epochs = 45;
        for (float rate : new float[] { 2e-3f, 5e-4f, 1e-4f }) {
            Adam adam = Adam.adamW(net.parameters(), rate, 1e-4f);
            for (int e = 0; e < epochs / 3; e++) {
                for (int b = 0; b < batches; b++) {
                    Tensor loss = F.l1Loss(net.forward(xs[b]), ys[b], F.Reduction.MEAN);
                    loss.backward();
                    adam.step();
                    loss.item();
                    adam.zeroGrad();
                }
            }
        }
        net.train(false);
        return net;
    }

    private static Tensor features(List<Example> examples) {
        float[] x = new float[examples.size() * FEATURES];
        for (int i = 0; i < examples.size(); i++) {
            System.arraycopy(examples.get(i).features, 0, x, i * FEATURES, FEATURES);
        }
        return Tensor.of(x, examples.size(), FEATURES);
    }

    /** What to add to the Gaussian fit's min and max, in pooled deviations. */
    private static Tensor targets(List<Example> examples) {
        float[] y = new float[examples.size() * 2];
        for (int i = 0; i < examples.size(); i++) {
            Example e = examples.get(i);
            y[2 * i] = (float) ((e.truth[0] - e.mean) / e.pooled + reach(e));
            y[2 * i + 1] = (float) ((e.truth[2] - e.mean) / e.pooled - reach(e));
        }
        return Tensor.of(y, examples.size(), 2);
    }

    // ---- the comparison

    /** The median of the highest of so many Gaussian draws, in deviations. */
    private static double reach(Example e) {
        return -normal(-Math.expm1(Math.log(0.5) / e.rows));
    }

    private static void report(String name, Module net, List<Example> examples) {
        float[] y = Grad.inference(() -> net.forward(features(examples))).toFloatArray();
        double[][] errors = new double[3][3];
        for (int i = 0; i < examples.size(); i++) {
            Example e = examples.get(i);
            double reach = reach(e);
            double[][] forecasts = { { e.mean - reach * e.sd, e.mean, e.mean + reach * e.sd }, //
                    { e.mean - reach * e.pooled, e.mean, e.mean + reach * e.pooled }, //
                    { e.mean + (y[2 * i] - reach) * e.pooled, e.mean, e.mean + (y[2 * i + 1] + reach) * e.pooled } };
            for (int k = 0; k < 3; k++) {
                for (int j = 0; j < 3; j++) {
                    errors[k][j] += Math.abs(forecasts[k][j] - e.truth[j]) / examples.size();
                }
            }
        }
        System.out.printf("%s, %,d stations%n", name, examples.size());
        String[] methods = { "Gaussian fit per station", "Gaussian fit, pooled deviation", "network" };
        for (int k = 0; k < 3; k++) {
            System.out.printf("  %-38s %8.3f %8.3f %8.3f%n", methods[k], errors[k][0], errors[k][1], errors[k][2]);
        }
    }

    private static double tenth(double x) {
        return Math.round(Math.clamp(x, -99.9, 99.9) * 10) / 10.0;
    }

    /** Quantile of the normal distribution (Peter Acklam's approximation). */
    private static double normal(double p) {
        if (p > 0.5) {
            return -normal(1 - p);
        }
        if (p < 0.02425) {
            double q = Math.sqrt(-2 * Math.log(p));
            return (((((-7.784894002430293e-03 * q - 3.223964580411365e-01) * q - 2.400758277161838) * q - 2.549732539343734) * q + 4.374664141464968) * q + 2.938163982698783)
                    / ((((7.784695709041462e-03 * q + 3.224671290700398e-01) * q + 2.445134137142996) * q + 3.754408661907416) * q + 1);
        }
        double q = p - 0.5;
        double r = q * q;
        return (((((-3.969683028665376e+01 * r + 2.209460984245205e+02) * r - 2.759285104469687e+02) * r + 1.383577518672690e+02) * r - 3.066479806614716e+01) * r + 2.506628277459239) * q
                / (((((-5.447609879822406e+01 * r + 1.615858368580409e+02) * r - 1.556989798598866e+02) * r + 6.680131188771972e+01) * r - 1.328068155288572e+01) * r + 1);
    }

    private Forecast() {
    }
}
