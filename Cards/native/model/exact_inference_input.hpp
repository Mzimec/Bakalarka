#pragma once

#include <algorithm>
#include <array>
#include <bit>
#include <cstdint>
#include <cstring>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <span>
#include <vector>

namespace cards::detail {

// Search-local, lossless input storage. Readers compare directly with encoder
// buffers; a cache hit never constructs a second serialized snapshot.
class ExactInferenceInput {
public:
    void capture(std::vector<std::uint8_t>& output) {
        output_ = &output; input_ = {}; cursor_ = 0; equal_ = true; field_ = 0;
    }
    void compare(std::span<const std::uint8_t> input) {
        output_ = nullptr; input_ = input; cursor_ = 0; equal_ = true; field_ = 0;
    }
    bool equal() const { return equal_; }
    bool complete() const { return equal_ && (output_ || cursor_ == input_.size()); }
    std::span<const std::uint8_t> captured() const {
        return output_ ? std::span<const std::uint8_t>(*output_).first(cursor_) : std::span<const std::uint8_t>{};
    }
    void add(std::uint64_t value) { scalar(value); }
    void u16(std::uint16_t value) { scalar(value); }
    void i32(std::int32_t value) { scalar(value); }

    void doubles(std::span<const double> values) {
        const DiagnosticScope diagnostic(*this, "doubles", values.size());
        if (equal_ && !output_ && diagnostic.field == 7) diagnose_doubles(values);
        add(values.size());
        // One 64-bit occupancy mask per 64 values, followed by their exact
        // nonzero bit patterns. Negative zero and NaN payloads are preserved.
        for (std::size_t start=0; equal_ && start<values.size(); start+=64) {
            const auto count=std::min<std::size_t>(64,values.size()-start);
            std::uint64_t mask=0;
            if (output_) {
                if (!zero(values.data()+start,count)) {
                    for (std::size_t i=0; i<count; ++i)
                        if (std::bit_cast<std::uint64_t>(values[start+i])) mask |= std::uint64_t{1}<<i;
                }
                write(mask);
                while (mask) {
                    const auto i=std::countr_zero(mask);
                    write(std::bit_cast<std::uint64_t>(values[start+i]));
                    mask &= mask-1;
                }
            } else {
                mask=read<std::uint64_t>();
                if (!equal_ || (count<64 && mask>>count)) { equal_=false; return; }
                std::size_t next=0;
                while (equal_ && mask) {
                    const auto i=static_cast<std::size_t>(std::countr_zero(mask));
                    if (!zero(values.data()+start+next,i-next)) { equal_=false; return; }
                    scalar(std::bit_cast<std::uint64_t>(values[start+i]));
                    next=i+1;
                    mask &= mask-1;
                }
                if (equal_ && !zero(values.data()+start+next,count-next)) equal_=false;
            }
        }
    }

    void column(std::span<const std::int64_t> values) {
        const DiagnosticScope diagnostic(*this, "column", values.size());
        add(values.size());
        if (!equal_ || values.empty()) return;
        std::uint8_t mode=0;
        if (output_) {
            const bool constant=std::ranges::all_of(values,[&](auto v) { return v==values.front(); });
            const bool narrow=!constant && std::ranges::all_of(values,[](auto v) {
                return v>=std::numeric_limits<std::int32_t>::min() && v<=std::numeric_limits<std::int32_t>::max();
            });
            mode=constant ? 1 : narrow ? 2 : 3;
            write(mode);
        } else mode=read<std::uint8_t>();
        if (!equal_) return;
        if (mode==1) {
            if (output_) write(values.front());
            else {
                const auto v=read<std::int64_t>();
                equal_ = equal_ && std::ranges::all_of(values,[v](auto x) { return x==v; });
            }
        } else if (mode==2) {
            for (auto v:values) {
                if (output_) write(static_cast<std::int32_t>(v));
                else {
                    const auto saved=read<std::int32_t>();
                    if (!equal_ || saved!=v) { equal_=false; break; }
                }
            }
        } else if (mode==3) bytes(values.data(),values.size_bytes());
        else equal_=false;
    }

private:
    // Independent read-only decoder: never changes the equality cursor.
    void diagnose_doubles(std::span<const double> values) const {
        static const bool enabled = std::getenv("CARDS_EXACT_INPUT_DIAGNOSTICS") != nullptr;
        if (!enabled) return;
        auto pos = cursor_;
        auto read_word = [&](std::uint64_t& word) {
            if (pos > input_.size() || input_.size()-pos < sizeof(word)) return false;
            std::memcpy(&word, input_.data()+pos, sizeof(word));
            pos += sizeof(word);
            return true;
        };
        std::uint64_t count=0;
        if (!read_word(count) || count != values.size()) return;
        std::size_t differences=0;
        for (std::size_t start=0; start<values.size(); start+=64) {
            std::uint64_t mask=0;
            if (!read_word(mask)) return;
            const auto n=std::min<std::size_t>(64,values.size()-start);
            if (n<64 && mask>>n) return;
            for (std::size_t i=0; i<n; ++i) {
                std::uint64_t saved=0;
                if ((mask & (std::uint64_t{1}<<i)) && !read_word(saved)) return;
                const auto current=std::bit_cast<std::uint64_t>(values[start+i]);
                if (saved==current) continue;
                if (++differences<=32)
                    std::fprintf(stderr,"exact-feature index=%zu row139=%zu col139=%zu cached=%.17g current=%.17g\n",
                        start+i,(start+i)/139,(start+i)%139,
                        std::bit_cast<double>(saved),values[start+i]);
            }
        }
        if (differences)
            std::fprintf(stderr,"exact-feature total=%zu count=%zu\n",differences,values.size());
    }

    // Opt-in diagnostic only: no change to cache admission or equality.
    struct DiagnosticScope {
        ExactInferenceInput& owner;
        const char* kind;
        std::size_t count, start, field;
        bool was_equal;
        DiagnosticScope(ExactInferenceInput& o, const char* k, std::size_t n)
            : owner(o), kind(k), count(n), start(o.cursor_), field(++o.field_),
              was_equal(o.equal_) {}
        ~DiagnosticScope() {
            if (!was_equal || owner.equal_ || owner.output_) return;
            static const bool enabled = std::getenv("CARDS_EXACT_INPUT_DIAGNOSTICS") != nullptr;
            if (enabled)
                std::fprintf(stderr,
                    "exact-input mismatch field=%zu kind=%s count=%zu start=%zu cursor=%zu\n",
                    field, kind, count, start, owner.cursor_);
        }
    };
    std::size_t field_=0;

    static bool zero(const double* values,std::size_t count) {
        static constexpr std::array<std::uint64_t,64> zeros{};
        return !count || !std::memcmp(values,zeros.data(),count*sizeof(double));
    }
    template<class T> void scalar(T value) {
        if (!equal_) return;
        if (output_) write(value);
        else { const auto saved=read<T>(); equal_=equal_ && saved==value; }
    }
    template<class T> void write(T value) {
        ensure(sizeof(T));
        std::memcpy(output_->data()+cursor_,&value,sizeof(T));
        cursor_+=sizeof(T);
    }
    void ensure(std::size_t count) {
        if (count>output_->size()-cursor_)
            output_->resize(std::max({std::size_t{4096},cursor_+count,output_->size()*2}));
    }
    template<class T> T read() {
        T value{};
        if (!equal_ || sizeof(T)>input_.size()-cursor_) { equal_=false; return value; }
        std::memcpy(&value,input_.data()+cursor_,sizeof(T));
        cursor_+=sizeof(T);
        return value;
    }
    void bytes(const void* data,std::size_t count) {
        if (!equal_) return;
        if (output_) {
            ensure(count);
            if (count) std::memcpy(output_->data()+cursor_,data,count);
            cursor_+=count;
        } else if (count>input_.size()-cursor_) equal_=false;
        else {
            equal_=!count || !std::memcmp(data,input_.data()+cursor_,count);
            cursor_+=count;
        }
    }
    std::vector<std::uint8_t>* output_=nullptr;
    std::span<const std::uint8_t> input_;
    std::size_t cursor_=0;
    bool equal_=true;
};

}
