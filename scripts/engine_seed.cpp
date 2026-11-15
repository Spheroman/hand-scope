// Compiles the cabt engine (Export.cpp from CABT_SRC, unmodified) with a
// seedable std::random_device, and exports BattleStartSeeded.
//
// The engine already supports deterministic battles: with config.deviceRand
// off, every shuffle, coin flip and random pick comes from the battle's own
// mt19937. BattleStart hardcodes deviceRand on and seeds that mt19937 from
// std::random_device. BattleStartSeeded feeds the start-up draws from a
// seeded stream, then switches the battle to its own generator, so a battle
// is reproducible from its seed even when many run interleaved in one process.
//
// Unseeded calls (BattleStart, BattleStartReverse) still draw from the real
// std::random_device, so the build plays identically to the shipped library
// (tests/parity/parity.py).
//
// It also includes engine_native.h: exports that write the network's input arrays
// straight from the engine state (no observation JSON).
//
// This file is ours; the engine source it includes is competition-use-only
// and is never committed.
#include <cstdint>
#include <random>

namespace hs {
inline uint64_t stream = 0;
inline bool seeded = false;

inline unsigned int draw() {
    if (!seeded) {
        return std::random_device()();
    }
    uint64_t z = (stream += 0x9E3779B97F4A7C15ull);  // splitmix64
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return static_cast<unsigned int>(z ^ (z >> 31));
}
}  // namespace hs

namespace std {
// Stands in for std::random_device inside the engine source (see the #define below).
struct hs_random_device {
    using result_type = unsigned int;
    static constexpr result_type min() { return 0; }
    static constexpr result_type max() { return ~0u; }
    result_type operator()() { return hs::draw(); }
    double entropy() const noexcept { return 0.0; }
};
}  // namespace std

// <random> is already included, so this only renames the engine's own uses.
#define random_device hs_random_device
#include "Export.cpp"
#undef random_device

extern "C" GAME_API StartData BattleStartSeeded(int* cards, int reverse, uint64_t seed) {
    hs::stream = seed;
    hs::seeded = true;
    StartData start = ApiBattleStart(cards, reverse != 0);
    hs::seeded = false;
    if (start.battlePtr) {
        start.battlePtr->game.config.deviceRand = false;
    }
    return start;
}

#include "engine_native.h"
