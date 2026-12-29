package onebrc;

import java.nio.file.Path;
import java.util.Arrays;

final class Main {

    public static void main(String[] args) throws Exception {
        // <file>                                            the challenge: read the file, print the answer
        // <file> <rounds> <stripe>x<group>x<tiles> ...      the kernel alone, on text already in GPU memory
        Path file = Path.of(args[0]);
        if (args.length == 1) {
            System.out.println(Streaming.run(file));
        } else {
            InMemory.run(file, Integer.parseInt(args[1]), Arrays.copyOfRange(args, 2, args.length));
        }
    }

    private Main() {
    }
}
