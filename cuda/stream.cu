// The transfers of Streaming.java by hand, without a kernel: how fast can this machine bring a file to the GPU?
//   nvcc -O3 -o stream stream.cu -lpthread && ./stream <file> [chunk MB] [slots] [readers] [piece KB] [noread]
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <deque>
#include <fcntl.h>
#include <mutex>
#include <sys/stat.h>
#include <thread>
#include <unistd.h>
#include <vector>
struct Piece { char *to; long long at; size_t bytes; std::atomic<int> *left; };
int main(int argc, char **argv) {
    int fd = open(argv[1], O_RDONLY);
    struct stat info;
    fstat(fd, &info);
    long long size = info.st_size;
    size_t chunk = (size_t)(argc > 2 ? atoi(argv[2]) : 16) << 20, piece = (size_t)(argc > 5 ? atoi(argv[5]) : 2048) << 10;
    int slots = argc > 3 ? atoi(argv[3]) : 3, readers = argc > 4 ? atoi(argv[4]) : 6;
    bool noread = argc > 6;
    char *device;
    cudaMalloc(&device, chunk);
    std::vector<char *> host(slots);
    std::vector<std::atomic<int>> left(slots);
    for (auto &h : host) cudaHostAlloc((void **)&h, chunk, 0);
    std::mutex lock;
    std::condition_variable ready;
    std::deque<Piece> work;
    bool done = false;
    std::vector<std::thread> threads;
    for (int i = 0; i < readers; i++) threads.emplace_back([&] {
        for (;;) {
            Piece p;
            { std::unique_lock<std::mutex> l(lock); ready.wait(l, [&] { return done || !work.empty(); }); if (work.empty()) return; p = work.front(); work.pop_front(); }
            for (size_t n = 0; n < p.bytes;) { ssize_t r = pread(fd, p.to + n, p.bytes - n, p.at + n); if (r <= 0) exit(1); n += r; }
            p.left->fetch_sub(1);
        }
    });
    auto fill = [&](int s, long long c) {
        long long start = c * chunk;
        size_t bytes = std::min<long long>(chunk, size - start);
        if (noread && c >= slots) return;
        left[s] = (int)((bytes + piece - 1) / piece);
        { std::lock_guard<std::mutex> l(lock); for (size_t at = 0; at < bytes; at += piece) work.push_back({host[s] + at, start + (long long)at, std::min(piece, bytes - at), &left[s]}); }
        ready.notify_all();
    };
    long long chunks = (size + chunk - 1) / chunk;
    auto t = std::chrono::steady_clock::now();
    for (int s = 0; s < slots && s < chunks; s++) fill(s, s);
    for (long long c = 0; c < chunks; c++) {
        int s = c % slots;
        while (left[s] > 0) std::this_thread::yield();
        cudaMemcpy(device, host[s], std::min<long long>(chunk, size - c * chunk), cudaMemcpyHostToDevice);
        if (c + slots < chunks) fill(s, c + slots);
    }
    printf("%.0f ms\n", std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t).count());
    { std::lock_guard<std::mutex> l(lock); done = true; }
    ready.notify_all();
    for (auto &x : threads) x.join();
}
