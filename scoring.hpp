#pragma once
#include "history.hpp"
#include "work/forest.inc"

// A bounded staging buffer. Every feature is copied from the query-time state.
// Compiled trees see only immutable rows and are applied in original order.
struct Scorer {
    static constexpr size_t CAP=512;
    Row rows[CAP];
    double out[CAP*RUNS];
    size_t n=0;
    void push(const Row& r) {
        rows[n++]=r;
        if (n==CAP) flush();
    }
    void flush() {
        if (!n) return;
        predict(rows,out,n);
        emit(out,n*RUNS);
        n=0;
    }
};
