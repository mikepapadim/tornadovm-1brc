# One billion rows on a GPU, in Java

The [One Billion Row Challenge](https://github.com/gunnarmorling/1brc) with [TornadoVM](https://github.com/beehive-lab/TornadoVM): the kernel that parses the text, looks up the stations and totals the temperatures is a Java method (`Kernels.count`). The answers are exact and byte-identical to those of the challenge's fastest entry. This is a study of TornadoVM, not a submission.

![Counting a billion rows](docs/bits.gif)

## Results

RTX 4090, i9-13900K (32 threads), 1,000,000,000 rows, file in RAM (`/dev/shm`), 29 December 2026. Kernel times are medians, each version at its best shape.

| | 413 stations (13.8 GB) | 10,000 stations (17.1 GB) |
|---|---:|---:|
| Kernel, text in GPU memory, TornadoVM 8.3.1 | 20.8 ms | 71.2 ms |
| Kernel, TornadoVM develop + bit intrinsics | **18.0 ms** | **66.9 ms** |
| Same kernel in hand-written CUDA (nvcc 12.6) | 18.8 ms | 66.9 ms |
| Streaming the file through the GPU, JVM and device ready | 1.12 s | 1.43 s |
| Whole process from a cold start, AOT cache | 1.43 s | 1.72 s |

CPU reference: thomaswue's native image, whole process, takes 0.306 s and 0.860 s here. When the file is in host memory the CPU wins, because this machine's bus alone needs 0.70 s to bring 13.8 GB to the GPU (19.8 GB/s measured). The GPU is the faster place once the text is in its memory.

## What it took

- **Small stripes, many tiles.** Neighbouring threads read neighbouring 32-byte stripes, so their loads share cache lines. That took the kernel from 86 ms to 30 ms.
- **Totals in shared memory.** Each work-group totals the first 512 stations in its own memory and adds them to the global ones once. The other stations go into a global `[station][temperature]` histogram. One line of totals per station, with fewer but busier cells, was slower (90 ms instead of 75 ms).
- **A vote per tile.** `KernelContext.simdAny` in the loop condition keeps the 32 lanes of a warp together. Without it they drift apart and the kernel takes twice as long, in hand-written CUDA too.
- **A ring of small pinned slots.** Six threads read the file ahead of the GPU. The same loop in C++ without a kernel (`cuda/stream.cu`) takes 0.98 s, and 0.70 s when it does not read the file: most of the time above the bus time goes to memory traffic. Uploading straight from the mapped file was slower (1.8 s), since every page has to be pinned first.
- **Late stations.** Names come from a small sample. A chunk with a name that is not in the table is read again on the host for those rows, and the name is added.

## What it gave TornadoVM

- Bit intrinsics: `numberOfTrailingZeros`, `numberOfLeadingZeros` and `bitCount` become GPU instructions on CUDA, HIP, OpenCL and Metal. The kernel goes from 20.8 to 18.0 ms.
- A bug fix: `transferToHost` of an array that a graph consumes from another one and only reads was dropped without an error, and the host kept the old values.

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

JDK 25 and an NVIDIA GPU with 24 GB (the streaming run needs far less).

```bash
./mvnw package
./run.sh measurements.txt                        # the challenge; -Dtimes=true in JAVA_OPTS shows where the time goes
./run.sh measurements.txt 9 32x1024x32           # the kernel alone: rounds, then stripe x work-group x tiles
./check.sh <clone of 1brc>                       # the challenge's 12 samples
```

`run.sh` looks for the JDK in `JAVA25_HOME`. Its first run writes an AOT cache, which later runs start from.
