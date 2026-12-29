package onebrc;

import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.Arrays;
import java.util.Comparator;
import java.util.List;
import java.util.stream.Collectors;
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
 * Trains a tiny network that sends every station to its own slot, in place of the hash.
 *
 * <pre>SlotPredictor answer weights</pre>
 */
public final class SlotPredictor {

    private static final int HIDDEN = 4;

    public static void main(String[] args) throws Exception {
        String line = Files.readString(Path.of(args[0])).strip();
        List<String> names = Arrays.stream(line.substring(1, line.length() - 1).split("(?<=/-?\\d{1,2}\\.\\d), ")).map(s -> s.substring(0, s.lastIndexOf('='))).toList();
        int n = names.size();
        float[] x = new float[n * 16];
        for (int i = 0; i < n; i++) {
            byte[] bytes = (names.get(i) + ";").getBytes(StandardCharsets.UTF_8);
            for (int j = 0; j < 16 && j < bytes.length; j++) {
                x[16 * i + j] = bytes[j] * (1f / 64);
            }
        }
        Tensor input = Tensor.of(x, n, 16);
        Linear first = new Linear(16, HIDDEN, 1);
        Linear last = new Linear(HIDDEN, 1, 2);
        Module net = new Sequential(first, new ReLU(), last);
        // every name is to land at its rank among the outputs of the untrained network
        float[] before = Grad.inference(() -> net.forward(input)).toFloatArray();
        Integer[] order = IntStream.range(0, n).boxed().sorted(Comparator.comparingDouble(i -> before[i])).toArray(Integer[]::new);
        float[] y = new float[n];
        for (int rank = 0; rank < n; rank++) {
            y[order[rank]] = (rank + 0.5f) / n;
        }
        Tensor target = Tensor.of(y, n, 1);
        Adam adam = new Adam(net.parameters(), 3e-3f);
        for (int step = 1; step <= 4000; step++) {
            Tensor loss = F.mseLoss(net.forward(input), target);
            loss.backward();
            adam.step();
            float value = loss.item();
            adam.zeroGrad();
            if (step % 1000 == 0) {
                System.out.printf("step %d: a name lands %.4f of the table from its place%n", step, Math.sqrt(value));
            }
        }
        StringBuilder weights = new StringBuilder();
        for (Tensor p : net.parameters()) {
            System.out.println(Arrays.toString(p.shape().dims()));
            weights.append(IntStream.range(0, p.toFloatArray().length).mapToObj(i -> Float.toString(p.toFloatArray()[i])).collect(Collectors.joining(" "))).append('\n');
        }
        Files.writeString(Path.of(args[1]), weights);
    }

    private SlotPredictor() {
    }
}
