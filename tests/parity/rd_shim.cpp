// Deterministic std::random_device for engine parity tests (macOS only).
//
// libcg takes all of its randomness from std::random_device (the BattleStart
// seed, deck shuffles, coin flips). Interposing operator() with a seeded
// splitmix64 stream makes every build of the engine replay identical games.
//
//   clang++ -std=c++20 -shared rd_shim.cpp -o rd_shim.dylib
//   DYLD_INSERT_LIBRARIES=rd_shim.dylib python ...    # then call rd_shim_seed()
#include <cstdint>
#include <random>

static uint64_t g_state = 0;

extern "C" __attribute__((visibility("default"))) void rd_shim_seed(uint64_t seed) {
    g_state = seed;
}

extern "C" __attribute__((visibility("default"))) uint64_t rd_shim_state() {
    return g_state;
}

static unsigned int shim_call(std::random_device*) {
    uint64_t z = (g_state += 0x9E3779B97F4A7C15ull);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return static_cast<unsigned int>(z ^ (z >> 31));
}

// Member-function pointers can't go in __interpose directly; take the address
// of the real symbol through its mangled name.
extern "C" unsigned int _ZNSt3__113random_deviceclEv(std::random_device*);

struct Interpose { const void* replacement; const void* original; };
__attribute__((used, section("__DATA,__interpose")))
static const Interpose interposers[] = {
    {(const void*)&shim_call, (const void*)&_ZNSt3__113random_deviceclEv},
};
