// The same kernel as Kernels.count, written by hand, to compare with the code TornadoVM generates.
//   nvcc -O3 -arch=sm_89 -o count count.cu && ./count <file> <rounds> <stripe>x<group>x<tiles>[s] ...   (s: totals in shared memory)
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <string>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unordered_map>
#include <vector>
#include <chrono>
typedef unsigned long long u64;
static const u64 MIX = 0x9E3779B97F4A7C15ull, ONES = 0x0101010101010101ull, HIGHS = 0x8080808080808080ull;
static const u64 SEMI = 0x3B3B3B3B3B3B3B3Bull, NEWL = 0x0A0A0A0A0A0A0A0Aull;
#define BITS 16
#define WORDS 13
#define MOST 10000
#define LOCAL_STATIONS 512

__device__ __forceinline__ u64 word(const char *t, long long at) {
    const u64 *p = (const u64 *)(t + (at & -8LL));
    int s = ((int)at & 7) << 3;
    return (p[0] >> s) | ((p[1] << 1) << (63 - s));
}
__device__ __forceinline__ u64 find(u64 w, u64 pat) { u64 x = w ^ pat; return (x - ONES) & ~x & HIGHS; }
__device__ __forceinline__ int ctz(u64 x) { return __ffsll(x) - 1; }

template <bool SHARED>
__global__ void count(const char *text, long long begin, long long end, const u64 *heads, const int *ids, const u64 *names, int *hist, int *stats, int *misses, int stripe, int tiles) {
    __shared__ int local[SHARED ? 4 * LOCAL_STATIONS : 1];
    if (SHARED) {
        for (int i = threadIdx.x; i < LOCAL_STATIONS; i += blockDim.x) {
            local[4 * i] = 0; local[4 * i + 1] = 0; local[4 * i + 2] = 9999; local[4 * i + 3] = -9999;
        }
        __syncthreads();
    }
    int unknown = 0;
    // a group reads its tiles one after another; its threads take neighbouring stripes of a tile
    for (int tile = 0; tile < tiles; tile++) {
        long long at = begin + (((long long)blockIdx.x * tiles + tile) * blockDim.x + threadIdx.x) * stripe, stop = min(at + stripe, end);
        if (at > begin && at < end) {
            at--;
            u64 h;
            while (!(h = find(word(text, at), NEWL))) at += 8;
            at += (ctz(h) >> 3) + 1;
        }
        while (at < stop) {
            long long name = at;
            const u64 *p = (const u64 *)(text + (at & -8LL)); int sh = ((int)at & 7) << 3;
            u64 lo = p[0], hi = p[1];
            u64 first = (lo >> sh) | ((hi << 1) << (63 - sh)), second = 0, third = 0, hash = 0, tail = 0;
            int words = 1;
            u64 hit = find(first, SEMI);
            if (hit) first &= hit ^ (hit - 1);
            else {
                at += 8; lo = hi; hi = p[2]; second = (lo >> sh) | ((hi << 1) << (63 - sh)); hit = find(second, SEMI); words = 2;
                if (hit) second &= hit ^ (hit - 1);
                else while (!hit) {
                    at += 8; lo = hi; hi = p[words + 1]; tail = (lo >> sh) | ((hi << 1) << (63 - sh)); hit = find(tail, SEMI);
                    if (hit) tail &= hit ^ (hit - 1);
                    if (words == 2) third = tail;
                    hash = (hash ^ tail) * MIX; hash ^= hash >> 32; words++;
                }
            }
            at += (ctz(hit) >> 3) + 1;
            long long number = word(text, at);
            int point = ctz(~number & 0x10101000LL);
            long long sign = (~number << 59) >> 63;
            long long digits = ((number & ~(sign & 0xFF)) << (28 - point)) & 0x0F000F0F00LL;
            long long size = ((digits * 0x640A0001LL) >> 32) & 0x3FF;
            int t = (int)((size ^ sign) - sign);
            at += (point >> 3) + 3;
            hash = ((hash ^ second) * MIX) ^ first;
            hash = (hash ^ (hash >> 32)) * MIX;
            int slot = (int)(hash >> (64 - BITS)), station = -1, id = (int)heads[4 * slot + 3];
            while (id && station < 0) {
                if (heads[4 * slot] == first && heads[4 * slot + 1] == second && heads[4 * slot + 2] == third) {
                    bool same = true;
                    if (words > 3) {
                        const u64 *known = names + (id - 1) * WORDS;
                        same = known[words - 1] == tail;
                        u64 below = p[3];
                        for (int i = 3; i < words - 1 && same; i++) { u64 above = p[i + 1]; same = known[i] == ((below >> sh) | ((above << 1) << (63 - sh))); below = above; }
                    }
                    if (same) station = id - 1;
                }
                slot = (slot + 1) & ((1 << BITS) - 1);
                id = station < 0 ? (int)heads[4 * slot + 3] : 0;
            }
            if (station < 0) unknown++;
            else if (SHARED && station < LOCAL_STATIONS) {
                int *s = local + 4 * station;
                atomicAdd(s, 1); atomicAdd(s + 1, t);
                if (t < s[2]) atomicMin(s + 2, t);
                if (t > s[3]) atomicMax(s + 3, t);
            } else atomicAdd(hist + (station << 11) + 1024 + t, 1);
        }
        __syncwarp(); // without it the lanes drift apart and the kernel takes twice as long
    }
    if (unknown) atomicAdd(misses, unknown);
    if (SHARED) {
        __syncthreads();
        for (int i = threadIdx.x; i < LOCAL_STATIONS; i += blockDim.x) if (local[4 * i]) {
            int *g = stats + 6 * i;
            atomicAdd((u64 *)g, (u64)local[4 * i]); atomicAdd((u64 *)(g + 2), (u64)(long long)local[4 * i + 1]);
            if (local[4 * i + 2] < g[4]) atomicMin(g + 4, local[4 * i + 2]);
            if (local[4 * i + 3] > g[5]) atomicMax(g + 5, local[4 * i + 3]);
        }
    }
}

int main(int argc, char **argv) {
    int fd = open(argv[1], O_RDONLY); struct stat st; fstat(fd, &st); size_t size = st.st_size;
    const char *m = (const char *)mmap(0, size, PROT_READ, MAP_SHARED, fd, 0);
    int rounds = atoi(argv[2]);
    std::unordered_map<std::string, int> known; std::vector<u64> heads(4 << BITS), names(MOST * WORDS); std::vector<int> ids(1 << BITS);
    for (int p = 0; p < 64; p++) {
        size_t a = size / 64 * p, stop = std::min(size, a + (256 << 10)); if (a) { while (m[a - 1] != '\n') a++; }
        while (a < stop) {
            size_t b = a; while (m[b] != ';') b++;
            std::string n(m + a, b - a); while (m[b] != '\n') b++; a = b + 1;
            if (known.count(n)) continue;
            int id = known.size(); known[n] = id; u64 w[WORDS] = {0}; std::string k = n + ";"; memcpy(w, k.data(), k.size());
            memcpy(&names[id * WORDS], w, sizeof w); u64 h = 0; int used = n.size() / 8 + 1;
            for (int i = 2; i < used; i++) { h = (h ^ w[i]) * MIX; h ^= h >> 32; }
            h = ((h ^ w[1]) * MIX) ^ w[0]; h = (h ^ (h >> 32)) * MIX; int s = h >> (64 - BITS);
            while (ids[s]) s = (s + 1) & ((1 << BITS) - 1);
            heads[4 * s] = w[0]; heads[4 * s + 1] = w[1]; heads[4 * s + 2] = w[2]; heads[4 * s + 3] = id + 1; ids[s] = id + 1;
        }
    }
    size_t end = size - 256; while (m[end - 1] != '\n') end++;
    char *dt; u64 *dh, *dn; int *di, *hist, *stats, *dm;
    cudaMalloc(&dt, size + 64); cudaMemcpy(dt, m, size, cudaMemcpyHostToDevice);
    cudaMalloc(&dh, heads.size() * 8); cudaMemcpy(dh, heads.data(), heads.size() * 8, cudaMemcpyHostToDevice);
    cudaMalloc(&dn, names.size() * 8); cudaMemcpy(dn, names.data(), names.size() * 8, cudaMemcpyHostToDevice);
    cudaMalloc(&di, ids.size() * 4); cudaMemcpy(di, ids.data(), ids.size() * 4, cudaMemcpyHostToDevice);
    cudaMalloc(&hist, MOST * 2048 * 4); cudaMalloc(&stats, MOST * 24); cudaMalloc(&dm, 4);
    for (int c = 3; c < argc; c++) {
    int stripe, group, tiles; sscanf(argv[c], "%dx%dx%d", &stripe, &group, &tiles); bool shared = strchr(argv[c], 's');
    int blocks = ((end + stripe - 1) / stripe + (long long)group * tiles - 1) / ((long long)group * tiles);
    std::vector<double> times;
    for (int r = 0; r < rounds; r++) {
        auto t0 = std::chrono::steady_clock::now();
        cudaMemset(hist, 0, MOST * 2048 * 4); cudaMemset(stats, 0, MOST * 24); cudaMemset(dm, 0, 4);
        if (shared) count<true><<<blocks, group>>>(dt, 0, end, dh, di, dn, hist, stats, dm, stripe, tiles);
        else count<false><<<blocks, group>>>(dt, 0, end, dh, di, dn, hist, stats, dm, stripe, tiles);
        cudaError_t e = cudaDeviceSynchronize(); if (e) { puts(cudaGetErrorString(e)); return 1; }
        times.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
    }
    std::sort(times.begin(), times.end());
    std::vector<int> hh(MOST * 2048), ss(MOST * 6); int mi; cudaMemcpy(hh.data(), hist, hh.size() * 4, cudaMemcpyDeviceToHost); cudaMemcpy(ss.data(), stats, ss.size() * 4, cudaMemcpyDeviceToHost); cudaMemcpy(&mi, dm, 4, cudaMemcpyDeviceToHost);
    long long rows = 0; for (int x : hh) rows += x; for (int i = 0; i < MOST; i++) rows += *(long long *)&ss[6 * i];
    printf("cuda %s stripe %d group %d tiles %d: median %.1f ms best %.1f ms rows %lld misses %d\n", shared ? "shared" : "global", stripe, group, tiles, times[times.size() / 2], times[0], rows, mi);
    fflush(stdout);
    }
}
