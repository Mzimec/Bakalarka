#pragma once
#include <cstdlib>
#include <cstring>
namespace cards::detail::arena_sparse {
inline const void* candidate = nullptr;
inline thread_local int mode = -1;
inline unsigned long long candidate_calls = 0, control_calls = 0;
struct Scope {
    int previous = mode;
    explicit Scope(const void* model) {
        if (candidate) {
            mode = model == candidate ? 1 : 0;
            if (mode) ++candidate_calls; else ++control_calls;
        }
    }
    ~Scope() { mode = previous; }
};
inline const char* flag(const char* name) {
    return mode < 0 ? std::getenv(name) : (mode ? "1" : "0");
}
}
