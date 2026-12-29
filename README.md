# One billion rows on a GPU, in Java

The [One Billion Row Challenge](https://github.com/gunnarmorling/1brc) with [TornadoVM](https://github.com/beehive-lab/TornadoVM): the kernel that parses the text, looks up the stations and totals the temperatures is a Java method (`Kernels.count`). The answers are exact and byte-identical to those of the challenge's fastest entry. This is a study of TornadoVM, not a submission.

![A run on one billion rows](docs/run.gif)

*Recorded with TornadoVM 8.3.1, before the faster streaming below (1.41 s then, 1.35 s now); pauses longer than 1.5 s are cut.*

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

The counting kernel itself takes 15.3 ms from Java too (Nsight Systems, 413 stations). It executes 2% fewer instructions than the hand-written one (Nsight Compute, on 100 million rows). The rest of the 16.4 ms is around it: 0.4 ms to merge the totals on the GPU, which the CUDA program leaves out, and the launches of the small kernels before and after it.

**The whole process, timed as the challenge does** (`evaluate.sh`: hyperfine, 5 runs without a warm-up, mean without the fastest and the slowest):

| | 413 stations | 10,000 stations |
|---|---:|---:|
| **RTX 4090 machine:** TornadoVM | 1.35 s | 1.60 s |
| thomaswue, 32 threads | 0.30 s | 0.88 s |
| thomaswue, 8 cores (one thread each) | 0.58 s | 1.58 s |
| **R9700 machine:** TornadoVM | 1.10 s | 1.32 s |
| the same, host on 8 cores | 1.16 s | 1.36 s |
| thomaswue, 64 threads | 0.24 s | 0.58 s |
| thomaswue, 8 cores (one thread each) | 0.66 s | 1.92 s |

So with the file in host memory the CPU entry is faster, except at 10,000 stations on 8 cores of the AMD machine: bringing 13.8 GB over the bus of the RTX 4090 machine takes 0.70 s on its own (19.8 GB/s measured). Once the text is in GPU memory, counting it takes 16 to 140 ms.

## Design

```mermaid
flowchart LR
    file[(measurements.txt)] -- "2 to 8 threads read 32 MB chunks" --> ring["ring of 3 pinned slots"]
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

On the RTX 4090 the kernel needs 2% of the time the bus needs, so this part decides the total. The times here are for that machine. A new JVM starts from an AOT cache, brings up the GPU on another thread, and samples the names meanwhile (0.2 s). Then the loop runs for 1.0 s, against 0.70 s for the bus alone. The bus is not what is slow: while the readers copy the file, the GPU's own reads of the same memory drop from 19.8 to about 15 GB/s. So the readers are written to leave the memory alone:

- **Copies that write past the caches.** A plain copy reads each destination line from memory before it overwrites it. A reader therefore reads the file into a 256 KB buffer that stays in its cache, and copies that to the slot with the C library's `memcpy`, called from Java. `run.sh` tells the library to use streaming stores for it: 45 GB/s per core instead of 18.
- **As few readers as possible.** Two or three are enough on this machine, and more only slow the GPU down. The other machine needs seven or eight. So a run starts with two, and adds one for every 4 ms that the GPU has waited for the file.
- **Fewer, larger chunks.** Every chunk costs about 0.2 ms in which the bus is idle.

What did not help: a ring small enough for the L3 cache; uploading the next chunk while a kernel runs (the bus is then busier, and slower by as much); and pinning the mapped file to upload straight from it. That one reaches 0.75 s for the loop from a RAM disk, if the pinning happens in a second CUDA context (in the same one, copies wait for it). But unpinning 13.8 GB when the process ends costs more than it saved.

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
