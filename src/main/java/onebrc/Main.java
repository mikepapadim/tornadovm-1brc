package onebrc;

import java.nio.file.Path;
import java.util.Arrays;

final class Main {

    public static void main(String[] args) throws Exception {
        // <file> <rounds> <stripe>x<group> ...
        InMemory.run(Path.of(args[0]), Integer.parseInt(args[1]), Arrays.copyOfRange(args, 2, args.length));
    }

    private Main() {
    }
}
