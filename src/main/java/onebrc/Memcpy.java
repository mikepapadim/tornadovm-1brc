package onebrc;

import java.lang.foreign.FunctionDescriptor;
import java.lang.foreign.Linker;
import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;
import java.lang.invoke.MethodHandle;

/**
 * The C library's memcpy. Above a size that run.sh sets, it writes past the caches, so the destination
 * is not read from memory first: that leaves more of the memory's bandwidth to the GPU's own reads.
 */
final class Memcpy {

    private static final MethodHandle MEMCPY = Linker.nativeLinker().downcallHandle(Linker.nativeLinker().defaultLookup().findOrThrow("memcpy"),
            FunctionDescriptor.of(ValueLayout.JAVA_LONG, ValueLayout.JAVA_LONG, ValueLayout.JAVA_LONG, ValueLayout.JAVA_LONG));

    static void copy(MemorySegment to, MemorySegment from, long bytes) {
        try {
            long _ = (long) MEMCPY.invokeExact(to.address(), from.address(), bytes);
        } catch (Throwable e) {
            throw new IllegalStateException(e);
        }
    }

    private Memcpy() {
    }
}
