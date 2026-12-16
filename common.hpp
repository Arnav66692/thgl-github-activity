#pragma once
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

using U = uint32_t;
using Key = uint64_t;
constexpr U N = 5856765, K = 20, NONE = UINT32_MAX;

inline void check(bool ok, const char *msg) {
    if (!ok) throw std::runtime_error(msg);
}

struct Edge { U time, src, dst, rel; };
static_assert(sizeof(Edge)==16);
using Neg = std::array<U, K>;

template<typename T>
std::vector<T> load(const std::string &path, size_t n) {
    std::ifstream file(path, std::ios::binary);
    check(file.good(), "cannot open input");
    std::vector<T> buf(n);
    file.read(reinterpret_cast<char*>(buf.data()), n*sizeof(T));
    check(file.good(), "short input");
    return buf;
}

template<typename T>
void emit(const T *data, size_t count) {
    check(fwrite(data, sizeof(T), count, stdout)==count, "failed output");
}

// SplitMix64 finalizer for a flat, insert-only table. IDs never enter the score.
inline Key mix(Key x) {
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

struct Pair {
    Key key = 0;
    U last = 0, count = 0;
};

struct Pairs {
    std::vector<Pair> table;
    size_t used = 0;
    explicit Pairs(int bits=25): table(size_t(1)<<bits) {}
    // 23 bits per endpoint, with a distinct namespace for inferred links.
    const Pair &lookup(U a, U b, U kind=0) const {
        Key key = (Key(kind+1)<<46) | (Key(a)<<23) | b;
        size_t mask = table.size()-1;
        size_t i = mix(key) & mask;
        while (table[i].key && table[i].key!=key) i=(i+1)&mask;
        return table[i];
    }
    void add(U a, U b, U t, U kind=0) {
        Pair &p = const_cast<Pair&>(lookup(a,b,kind));
        if (!p.key) {
            check(++used < table.size()*9/10, "pair capacity");
            p.key = (Key(kind+1)<<46) | (Key(a)<<23) | b;
        }
        p.count++;
        p.last=t;
    }
};

inline U end_group(const std::vector<Edge> &e, U i) {
    U j=i+1;
    while (j<e.size() && e[j].time==e[i].time) ++j;
    return j;
}
