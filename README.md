# One billion rows on a GPU, in Java

The [One Billion Row Challenge](https://github.com/gunnarmorling/1brc) with [TornadoVM](https://github.com/beehive-lab/TornadoVM): the kernel that parses the text, looks up the stations and totals the temperatures is a Java method (`Kernels.count`). The answers are exact and byte-identical to those of the challenge's fastest entry. This is a study of TornadoVM, not a submission.

![A run on one billion rows](docs/run.gif)

*Recorded with TornadoVM 8.3.1; pauses longer than 1.5 s are cut.*

## Results

1,000,000,000 rows, file in RAM, 29 December 2026. Two machines: an NVIDIA RTX 4090 with an i9-13900K, and an AMD Radeon AI PRO R9700 with a Threadripper 7970X. Both run the same Java kernel; for AMD, only the TornadoVM backend in the build changes (`-Dbackend=hip`).

**The kernel, on text in GPU memory** (median, each version at its best shape):

| | 413 stations (13.8 GB) | 10,000 stations (17.1 GB) |
|---|---:|---:|
| RTX 4090: Java, TornadoVM 8.3.1 | **18.8 ms** | **54.8 ms** |
| RTX 4090: Java, TornadoVM develop + bit intrinsics | **16.4 ms** | **51.3 ms** |
| RTX 4090: hand-written CUDA (nvcc 12.6) | 15.3 ms | 51.1 ms |
| R9700: Java, TornadoVM 8.3.1 | **50.8 ms** | **139 ms** |
| R9700: Java, TornadoVM develop + bit intrinsics | 52.9 ms | **132 ms** |

**The whole process, timed as the challenge does** (`evaluate.sh`: hyperfine, 5 runs without a warm-up, mean without the fastest and the slowest):

| | 413 stations | 10,000 stations |
|---|---:|---:|
| **RTX 4090 machine:** TornadoVM | 1.44 s | 1.77 s |
| thomaswue, 32 threads | 0.30 s | 0.87 s |
| thomaswue, 8 cores (one thread each) | 0.58 s | 1.58 s |
| **R9700 machine:** TornadoVM | 1.19 s | 1.38 s |
| the same, host on 8 cores | 1.16 s | 1.34 s |
| thomaswue, 64 threads | 0.24 s | 0.58 s |
| thomaswue, 8 cores (one thread each) | 0.67 s | 1.91 s |

So with the file in host memory the CPU entry is faster, except at 10,000 stations on 8 cores of the AMD machine: bringing 13.8 GB over the bus of the RTX 4090 machine takes 0.70 s on its own (19.8 GB/s measured). Once the text is in GPU memory, counting it takes 16 to 140 ms.

## Design

```mermaid
flowchart LR
    file[(measurements.txt)] -- "6 threads read 16 MB chunks" --> ring["ring of 3 pinned slots"]
    file -- "sample, 32 places" --> table["name table"]
    ring -- "upload" --> kernel["count kernel on the GPU"]
    table -- "upload" --> kernel
    kernel -- "unknown names?" --> host["host reads the chunk again<br/>for those rows, adds the names"]
    host --> table
    kernel --> totals["totals in GPU memory"]
    totals -- "after the last chunk" --> answer["exact min / mean / max"]
    host --> answer
```

### The kernel (`Kernels.count`)

There is no separate pass to find the lines. The text is cut into 32-byte stripes, one per thread. A thread skips to the first row that starts in its stripe, and reads every row that starts there, also past the end of the stripe.

```
 text    | stripe 0 | stripe 1 | ... | stripe 1023 | stripe 0 | stripe 1 | ...
 thread  |    0     |    1     | ... |    1023     |    0     |    1     | ...
         '------- tile 0 of the work-group --------'------- tile 1 ---------
```

For each row:

1. **Name.** Load 8 bytes at a time, find the `;` with bit tricks, hash the words. Text is not aligned, so a word is joined from two aligned ones, and each step loads only one more.
2. **Temperature.** Parsed from one 8-byte word without a branch (Quan Anh Mai's method, from the challenge).
3. **Station.** One table entry holds the first 24 bytes of the name and the station number in 32 bytes, so a lookup is one trip to the cache. Longer names are compared to the end. Every row compares its full name: a hash alone never decides.
4. **Totals.** The first 512 stations are totalled in the work-group's shared memory and added to the global totals once per group. The others go straight to global memory, in one of two layouts (below). Both are exact.

### What made it fast

| step | 413 stations |
|---|---:|
| first version: long stripes, global histogram | 86 ms |
| 16-byte stripes, so that neighbouring threads load neighbouring bytes | 30 ms |
| totals in shared memory, 32 tiles per group, a vote per tile | 20.8 ms |
| one table entry per slot, one load per step | 18.7 ms |
| bit counts as GPU instructions (TornadoVM patch) | 16.3 ms |

- **The vote** is `KernelContext.simdAny` in the loop condition. It keeps the 32 lanes of a warp together. Without it they drift apart, stop sharing cache lines, and the kernel takes twice as long, in hand-written CUDA too.
- **At 10,000 stations** most rows miss the shared memory, and each GPU wants its own layout for the global totals:

  | 10,000 stations, best shape of each | RTX 4090 | R9700 |
  |---|---:|---:|
  | `[station][temperature]` histogram: one atomic per row, 80 MB | **51 ms** | 475 ms |
  | rows and sum per station: two atomics per row, 160 KB | 60 ms | **132 ms** |

  The second layout finds min and max without an atomic. The 32 spare bits of the station's table entry, which the lookup has just loaded, hold the bounds so far, and only a row outside them is marked. A thread may see old bounds; that costs a mark too many, never one too few. Both layouts are in the one kernel. Which one to use is a constant argument that TornadoVM folds when it compiles the kernel, so each GPU gets only its own.

### Streaming (`Streaming`)

On the RTX 4090 the kernel needs 2% of the time the bus needs, so this part decides the total. The times here are for that machine. A new JVM starts from an AOT cache, brings up the GPU on another thread, and samples the names meanwhile (0.2 s). Then the loop runs for 1.07 s. The same loop in C++ without a kernel (`cuda/stream.cu`) takes 0.98 s, and 0.70 s when it does not read the file, so what is left above the bus time is mostly memory traffic. Pinning the mapped file to upload straight from it is slower (1.9 s in C++): the driver does not pin and copy at the same time.

A name that the sample missed costs time, not correctness: the kernel counts such rows, and the host reads that chunk again for them. `src/test/scripts/late-stations.py` makes a file with a few such names and its exact answer.

## What it gave TornadoVM

- Bit intrinsics ([#1551](https://github.com/beehive-lab/TornadoVM/pull/1551)): `numberOfTrailingZeros`, `numberOfLeadingZeros` and `bitCount` become GPU instructions on CUDA, HIP, OpenCL and Metal. The kernel goes from 18.7 to 16.3 ms:

  ![Before and after the patch](docs/patch.gif)

- A bug fix ([#1552](https://github.com/beehive-lab/TornadoVM/pull/1552)): `transferToHost` of an array that a graph consumes from another one and only reads was dropped without an error, and the host kept the old values.

## Two experiments with jitNN

- **Forecast the answer** from one row in a thousand (`forecast/`). The network is trained on simulated files only. Mean absolute error of the minimum, in degrees:

  | | Gaussian fit | network |
  |---|---:|---:|
  | 413 stations | 1.81 | 1.81 |
  | 10,000 stations | 1.58 | 1.72 |
  | simulated files of mixed shapes | 13.41 | 1.95 |

  The challenge's temperatures are Gaussian, so the fit is already as good as it gets. The network only pays off for other shapes. It is a forecast and no part of the answer.
- **Predict the slot** instead of hashing the name (branch `slot-predictor`). Exact, but 32 ms instead of 21 ms. The hash stays.

## Run it

JDK 25, and an NVIDIA GPU, or an AMD GPU with ROCm. The kernel alone needs the whole file in GPU memory; the challenge itself needs far less.

```bash
./mvnw package                                   # for an AMD GPU: ./mvnw package -Dbackend=hip
./run.sh measurements.txt                        # the challenge; -Dtimes=true in JAVA_OPTS shows where the time goes
./run.sh measurements.txt 9 32x1024x32           # the kernel alone: rounds, then stripe x work-group x tiles
./check.sh <clone of 1brc>                       # the challenge's 12 samples
./evaluate.sh measurements.txt <clone of 1brc>   # the challenge's timing; needs hyperfine and thomaswue's native image
```

`run.sh` looks for the JDK in `JAVA25_HOME`. Its first run writes an AOT cache, which later runs start from.
