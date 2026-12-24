#include "arena_sparse_scope.hpp"
/*!
 * @file policy_value.cpp
 * @brief Run the native pooled and entity policy-value forward passes.
 *
 * Applies neural layers and aggregates feature rows by batch or action owner. The
 * pooled representations feed a state-value head and a policy head for legal actions.
 */
#include "policy_value.hpp"
#include "../ai/frontier_profile.hpp"

#include <algorithm>
#include <bit>
#include <chrono>
#include <cmath>
#include <ctime>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <set>
#include <span>
#include <stdexcept>
#include <vector>

#ifdef CARDS_INFERENCE_AVX2
#include <immintrin.h>
#endif

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

namespace {
using ReadRow = std::span<const double>;
using WriteRow = std::span<double>;
using Rows = PolicyValueRows;
using Layer = PolicyValueLayer;

std::uint64_t thread_cpu_ns() noexcept {
#ifdef _WIN32
    FILETIME creation{}, exit{}, kernel{}, user{};
    if (!GetThreadTimes(GetCurrentThread(), &creation, &exit, &kernel, &user)) return 0;
    const auto ticks = [](FILETIME time) {
        return (std::uint64_t{time.dwHighDateTime} << 32) | time.dwLowDateTime;
    };
    return (ticks(kernel) + ticks(user)) * 100;
#elif defined(CLOCK_THREAD_CPUTIME_ID)
    timespec time{};
    if (clock_gettime(CLOCK_THREAD_CPUTIME_ID, &time)) return 0;
    return static_cast<std::uint64_t>(time.tv_sec) * 1'000'000'000 + time.tv_nsec;
#else
    return 0;
#endif
}

class ForwardTimer {
    using Clock = std::chrono::steady_clock;
    ForwardComponentWork* work;
    Clock::time_point started;
    std::uint64_t cpu;
public:
    ForwardTimer(NeuralForwardWork* profile, ForwardComponentWork NeuralForwardWork::* stage, std::size_t rows)
        : work(profile && rows ? &(profile->*stage) : nullptr),
          started(work ? Clock::now() : Clock::time_point{}), cpu(work ? thread_cpu_ns() : 0) {
        if (work) {
            ++work->calls;
            work->rows += rows;
        }
    }
    ~ForwardTimer() {
        if (!work) return;
        const auto end_cpu = thread_cpu_ns();
        work->thread_cpu_ns += end_cpu >= cpu ? end_cpu - cpu : 0;
        work->wall_ns += std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - started).count();
    }
};

template<class T, class Modify>
void use_workspace(std::vector<T>& buffer, NeuralForwardWork* work, Modify modify) {
    P57_SCOPE(nn_workspace);
    const auto previous = buffer.capacity();
    modify();
    if (work && buffer.capacity() > previous) {
        ++work->workspace_allocations;
        work->workspace_bytes += buffer.capacity() * sizeof(T);
    }
}

/*!
 * @brief Own a contiguous scratch matrix and expose its rows to the inference routines.
 *
 * Owns a contiguous row-major buffer and exposes spans for individual rows.
 */
struct Matrix {
    std::size_t width;
    std::vector<double> local;
    std::span<double> values;

    static std::size_t length(std::size_t rows, std::size_t columns, const std::vector<double>& storage) {
        if (columns && rows > storage.max_size() / columns) throw std::length_error("model matrix");
        return rows * columns;
    }

    Matrix(std::size_t rows, std::size_t columns) : width(columns) {
        local.resize(length(rows, columns, local));
        values = local;
    }
    Matrix(std::vector<double>& storage, std::size_t rows, std::size_t columns, NeuralForwardWork* work = nullptr)
        : width(columns) {
        use_workspace(storage, work, [&] { storage.assign(length(rows, columns, storage), 0.); });
        values = storage;
    }
    Matrix(std::span<double> storage, std::size_t columns) : width(columns), values(storage) {}
    WriteRow row(std::size_t index) {
        return values.subspan(index * width, width);
    }
};

ReadRow row(const Rows& rows, std::size_t index) {
    return {rows.values + index * rows.width, rows.width};
}

/*!
 * @brief Validate the shape and backing pointer of a borrowed feature matrix.
 */
bool valid_rows(const Rows& rows) {
    return !rows.count || (rows.width && rows.values && rows.count <= std::numeric_limits<std::size_t>::max() / rows.width);
}

std::size_t index(const std::int64_t* column, std::size_t item, std::size_t limit) {
    if (!column || column[item] < 0 || static_cast<std::uint64_t>(column[item]) >= limit) {
        throw std::out_of_range("model reference");
    }
    return static_cast<std::size_t>(column[item]);
}

ReadRow endpoint(Matrix& entities, const std::int64_t* column, std::size_t item, std::size_t count) {
    if (column && column[item] == -1) return entities.row(count);
    return entities.row(index(column, item, count));
}

void add(WriteRow target, ReadRow source) {
    for (std::size_t i = 0; i < target.size(); ++i) target[i] += source[i];
}

void add_each(WriteRow target, ReadRow embeddings) {
    for (std::size_t i = 0; i < embeddings.size(); i += target.size()) add(target, embeddings.subspan(i, target.size()));
}

// Preserve the feature accumulation order and FP64 arithmetic. Vectorize
// independent output lanes, never reduce horizontally or contract into FMA.
inline void accumulate_feature(WriteRow target, double feature, const double* weights) {
    std::size_t i = 0;
#ifdef CARDS_INFERENCE_AVX2
    const auto f = _mm256_set1_pd(feature);
    for (; i + 4 <= target.size(); i += 4) {
        const auto old = _mm256_loadu_pd(target.data() + i);
        const auto w = _mm256_loadu_pd(weights + i);
        _mm256_storeu_pd(target.data() + i, _mm256_add_pd(old, _mm256_mul_pd(f, w)));
    }
#endif
    for (; i < target.size(); ++i) target[i] += feature * weights[i];
}

// Thread-local scope is installed only around the actual optimized forward.
// The packed weights have the same layout as the model's FP64 storage.
thread_local const double* mixed_weights = nullptr;
thread_local const float* mixed_packed = nullptr;
thread_local int mixed_mode = 0;

#ifdef CARDS_INFERENCE_AVX2
inline __m256 load_float8(const double* p) {
    return _mm256_insertf128_ps(_mm256_castps128_ps256(_mm256_cvtpd_ps(_mm256_loadu_pd(p))),
                               _mm256_cvtpd_ps(_mm256_loadu_pd(p+4)), 1);
}
inline void store_float8(double* dst, __m256 value) {
    _mm256_storeu_pd(dst, _mm256_cvtps_pd(_mm256_castps256_ps128(value)));
    _mm256_storeu_pd(dst+4, _mm256_cvtps_pd(_mm256_extractf128_ps(value,1)));
}

// H32: keep all 32 output lanes in four registers across the feature loop.
// Conversion is once per projection, not once per feature.
template<class Each>
inline void project32(WriteRow result, const double* weights, Each each) {
    const auto* packed = mixed_packed + (weights - mixed_weights);
    auto a = load_float8(result.data()), b = load_float8(result.data()+8);
    auto c = load_float8(result.data()+16), d = load_float8(result.data()+24);
    each([&](std::size_t column, double value) {
        const auto* row = packed + 32*column;
        const auto v = _mm256_set1_ps(static_cast<float>(value));
        a = _mm256_add_ps(a, _mm256_mul_ps(v, _mm256_loadu_ps(row)));
        b = _mm256_add_ps(b, _mm256_mul_ps(v, _mm256_loadu_ps(row+8)));
        c = _mm256_add_ps(c, _mm256_mul_ps(v, _mm256_loadu_ps(row+16)));
        d = _mm256_add_ps(d, _mm256_mul_ps(v, _mm256_loadu_ps(row+24)));
    });
    store_float8(result.data(),a); store_float8(result.data()+8,b);
    store_float8(result.data()+16,c); store_float8(result.data()+24,d);
}
#endif

template<bool SkipZeros = false>
void multiply_add(WriteRow target, ReadRow input, const double* weights) {
    const auto width = target.size();
#ifdef CARDS_INFERENCE_AVX2
    if (mixed_mode && width == 32) {
        project32(target, weights, [&](auto add_feature) {
            for (std::size_t i = 0; i < input.size(); ++i) {
                if constexpr (SkipZeros) { if (input[i] == 0.) continue; }
                add_feature(i, input[i]);
            }
        });
        return;
    }
#endif
    for (double feature : input) {
        const double* row = weights;
        weights += width;
        if constexpr (SkipZeros) {
            if (feature == 0.) continue;
        }
        accumulate_feature(target, feature, row);
    }
}

// Cache the linear contribution of each endpoint, without a bias or activation.
// The ready flags are scoped to one board encoding, even when storage is reused.
class EndpointProjections {
    using Storage = std::array<cards::detail::EntityProjection, 2>;
    Storage* cache;
    Matrix& entities;
    std::uint64_t* projections;
    std::uint64_t* reuses;
public:
    EndpointProjections(Storage* cache, Matrix& entities, std::size_t count, bool reset,
                        NeuralForwardWork* work, bool argument)
        : cache(cache), entities(entities),
          projections(work ? (argument ? &work->argument_endpoint_projections : &work->relation_endpoint_projections)
                           : nullptr),
          reuses(work ? (argument ? &work->argument_endpoint_reuses : &work->relation_endpoint_reuses) : nullptr) {
        if (!cache || !reset) return;
        for (auto& side : *cache) {
            use_workspace(side.rows, work, [&] { side.rows.resize(Matrix::length(count, entities.width, side.rows)); });
            use_workspace(side.ready, work, [&] { side.ready.assign(count, 0); });
        }
    }

    void accumulate(WriteRow result, std::size_t entity, std::size_t side, const double* weights) {
        if (!cache) {
            multiply_add<true>(result, entities.row(entity), weights);
            return;
        }
        auto& storage = (*cache)[side];
        auto contribution = std::span(storage.rows).subspan(entity * result.size(), result.size());
        if (!storage.ready[entity]) {
            std::ranges::fill(contribution, 0.);
            multiply_add<true>(contribution, entities.row(entity), weights);
            storage.ready[entity] = 1;
            if (projections) ++*projections;
        } else if (reuses) {
            ++*reuses;
        }
        add(result, contribution);
    }

    void accumulate(WriteRow result, const std::int64_t* column, std::size_t row, std::size_t count,
                    std::size_t side, const double* weights) {
        // Missing endpoints have an all-zero embedding and therefore no contribution.
        if (column && column[row] == -1) return;
        accumulate(result, index(column, row, count), side, weights);
    }
};

void activate(WriteRow values) {
    if (mixed_mode == 2) {
        for (double& value : values) value = static_cast<double>(std::tanh(static_cast<float>(value)));
        return;
    }
    for (double& value : values) value = std::tanh(value);
}

template<bool SkipZeros = false>
void encode(WriteRow result, const Layer& layer, std::initializer_list<ReadRow> parts, bool tanh = true) {
    if (!layer.weights || !layer.bias) throw std::invalid_argument("model layer");
    std::copy_n(layer.bias, result.size(), result.begin());
    const auto* weights = layer.weights;
    for (auto part : parts) {
        multiply_add<SkipZeros>(result, part, weights);
        weights += part.size() * result.size();
    }
    if (tanh) activate(result);
}

double dot(ReadRow left, ReadRow right) {
    double result = 0.;
    for (std::size_t i = 0; i < left.size(); ++i) result += left[i] * right[i];
    return result;
}

void embed_relation(WriteRow result, const PolicyValueWeights& weights, const Rows& rows,
                    std::size_t i, Matrix& entities, std::size_t entity_count) {
    encode<true>(result, weights.relation, {row(rows, i), endpoint(entities, rows.source, i, entity_count),
        endpoint(entities, rows.target, i, entity_count)});
}

void encode_sparse(WriteRow result, const Layer& layer, std::span<const cards::detail::SparseRelationFeature> features) {
    const auto hidden = result.size();
    std::copy_n(layer.bias, hidden, result.begin());
#ifdef CARDS_INFERENCE_AVX2
    if (mixed_mode && hidden == 32) {
        project32(result, layer.weights, [&](auto add_feature) {
            for (const auto& feature : features) add_feature(feature.column, feature.value);
        });
        return;
    }
#endif
    for (const auto& feature : features) {
        const auto* weights = layer.weights + feature.column * hidden;
        accumulate_feature(result, feature.value, weights);
    }
}

void embed_requirement_relation(WriteRow result, const Layer& layer, std::size_t feature_width,
                                const cards::detail::SparseRelationRow& row,
                                std::span<const cards::detail::SparseRelationFeature> features,
                                EndpointProjections& projections, NeuralForwardWork* sampled = nullptr) {
    const auto hidden = result.size();
    {
        ForwardTimer timing(sampled, &NeuralForwardWork::requirement_features, 1);
        encode_sparse(result, layer, features.subspan(row.offset, row.count));
    }
    const auto* endpoints = layer.weights + feature_width * hidden;
    {
        ForwardTimer timing(sampled, &NeuralForwardWork::requirement_endpoints, 1);
        projections.accumulate(result, row.source, 0, endpoints);
        projections.accumulate(result, row.target, 1, endpoints + hidden * hidden);
    }
    if (sampled) {
        {
            ForwardTimer overhead(sampled, &NeuralForwardWork::sampled_timer_overhead, 1);
        }
        for (const double value : result) {
            const auto magnitude = std::abs(value);
            ++sampled->activation_ranges[(magnitude >= .25) + (magnitude >= 1.) + (magnitude >= 2.) + (magnitude >= 4.)];
        }
        std::vector<float> approximate(hidden);
        std::ranges::transform(result, approximate.begin(), [](double value) { return static_cast<float>(value); });
        {
            ForwardTimer timing(sampled, &NeuralForwardWork::requirement_float_activation, 1);
            for (float& value : approximate) value = std::tanh(value);
        }
        {
            ForwardTimer timing(sampled, &NeuralForwardWork::requirement_activation, 1);
            activate(result);
        }
        for (std::size_t i = 0; i < hidden; ++i) {
            const auto error = std::abs(result[i] - approximate[i]);
            sampled->float_activation_abs_error += error;
            sampled->float_activation_max_error = std::max(sampled->float_activation_max_error, error);
        }
    } else {
        activate(result);
    }
}

ReadRow semantic_row(const Rows& rows, std::size_t i, std::size_t bundles, std::size_t hidden,
                     ReadRow embedded, Matrix& semantic_pool) {
    const auto bundle = index(rows.bundle, i, bundles);
    return embedded.empty() ? semantic_pool.row(bundle) : embedded.subspan(bundle * hidden, hidden);
}

// Two-way set associative tables with full collision verification.
using cards::detail::IncrementalCache;
using cards::detail::IncrementalEntry;
using cards::detail::SparseRelationFeature;
std::uint64_t mix_key(std::uint64_t h, std::uint64_t x) {
    return (h ^ x) * 1099511628211ULL;
}
// Opt-in diagnostic only: cumulative sampled wall times, per thread.
struct CacheDiagnostic {
    std::uint64_t queries=0, samples=0, hits=0, misses=0;
    std::uint64_t key_ns=0, hash_ns=0, lookup_ns=0, copy_ns=0, compute_ns=0, store_ns=0;
    static bool enabled() {
        static const bool on = [] { const auto* v=std::getenv("CARDS_EMBED_CACHE_DIAGNOSTICS"); return v && v[0]=='1'; }();
        return on;
    }
    using Clock = std::chrono::steady_clock;
    static std::uint64_t elapsed(Clock::time_point start) {
        return static_cast<std::uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now()-start).count());
    }
    void report(const char* kind) const {
        std::fprintf(stderr,"embedding-cache %s queries=%llu samples=%llu hits=%llu misses=%llu key_ns=%llu hash_ns=%llu lookup_ns=%llu copy_ns=%llu compute_ns=%llu store_ns=%llu\n",
            kind, (unsigned long long)queries,(unsigned long long)samples,(unsigned long long)hits,(unsigned long long)misses,
            (unsigned long long)key_ns,(unsigned long long)hash_ns,(unsigned long long)lookup_ns,(unsigned long long)copy_ns,(unsigned long long)compute_ns,(unsigned long long)store_ns);
    }
};
thread_local CacheDiagnostic cache_diagnostics[3];
std::span<const SparseRelationFeature> sparse_key(IncrementalCache& c, ReadRow input, std::uint64_t& hash, std::uint64_t source) {
    const bool sample = CacheDiagnostic::enabled() && (cache_diagnostics[0].queries % 64 == 0);
    const auto start = sample ? CacheDiagnostic::Clock::now() : CacheDiagnostic::Clock::time_point{};
    c.key_scratch.clear();
    hash = mix_key(mix_key(14695981039346656037ULL,source),0);
    static const bool block_scan = [] {
        const auto* v = std::getenv("CARDS_ENTITY_SPARSE_KEY");
        return v && v[0] == '1';
    }();
    const auto append = [&](std::size_t i) {
        c.key_scratch.push_back({static_cast<std::uint16_t>(i),input[i]});
        hash = mix_key(hash,static_cast<std::uint16_t>(i));
        hash = mix_key(hash,std::bit_cast<std::uint64_t>(input[i]));
    };
    std::size_t i = 0;
    if (block_scan) {
        // Construct a nonzero mask for eight columns at a time. Preserve
        // the scalar comparison semantics (including signed zero and NaN).
        for (; input.size() - i >= 8; i += 8) {
            unsigned mask = 0;
            for (unsigned j = 0; j < 8; ++j)
                mask |= static_cast<unsigned>(input[i+j] != 0.) << j;
            while (mask) {
                append(i + std::countr_zero(mask));
                mask &= mask - 1;
            }
        }
    }
    for (; i < input.size(); ++i) {
        if (input[i] != 0.) append(i);
    }
    if (sample) cache_diagnostics[0].key_ns += CacheDiagnostic::elapsed(start);
    return c.key_scratch;
}
// Relations retain the original sparse-key path and endpoint-aware hashing.
std::span<const SparseRelationFeature> sparse_key(IncrementalCache& c, ReadRow input) {
    auto& diag = cache_diagnostics[1];
    const bool enabled = CacheDiagnostic::enabled();
    const bool sample = enabled && diag.queries % 64 == 0;
    const auto start = sample ? CacheDiagnostic::Clock::now() : CacheDiagnostic::Clock::time_point{};
    c.key_scratch.clear();
    for (std::size_t i = 0; i < input.size(); ++i) {
        if (input[i] != 0.)
            c.key_scratch.push_back({static_cast<std::uint16_t>(i),input[i]});
    }
    if (sample) diag.key_ns += CacheDiagnostic::elapsed(start);
    if (enabled) {
        static thread_local std::uint64_t rows = 0, columns = 0, nonzeros = 0;
        ++rows;
        columns += input.size();
        nonzeros += c.key_scratch.size();
        if (rows % 4096 == 0)
            std::fprintf(stderr, "P64a relation rows=%llu columns=%llu nonzeros=%llu key_ns=%llu\n",
                (unsigned long long)rows, (unsigned long long)columns,
                (unsigned long long)nonzeros, (unsigned long long)diag.key_ns);
    }
    return c.key_scratch;
}
// P62c4a: consume encoder-maintained masks in ascending column order.
std::span<const SparseRelationFeature> sparse_key_masked(IncrementalCache& c, ReadRow input,
        std::span<const std::uint64_t> masks, std::uint64_t& hash, std::uint64_t source) {
    if (masks.size() != (input.size() + 63) / 64)
        return sparse_key(c,input,hash,source);
    const bool sample = CacheDiagnostic::enabled() && (cache_diagnostics[0].queries % 64 == 0);
    const auto start = sample ? CacheDiagnostic::Clock::now() : CacheDiagnostic::Clock::time_point{};
    c.key_scratch.clear();
    hash = mix_key(mix_key(14695981039346656037ULL,source),0);
    for (std::size_t w = 0; w < masks.size(); ++w) {
        for (auto bits = masks[w]; bits; bits &= bits - 1) {
            const auto i = w * 64 + std::countr_zero(bits);
            if (i >= input.size()) return sparse_key(c,input,hash,source);
            const auto column = static_cast<std::uint16_t>(i);
            c.key_scratch.push_back({column,input[i]});
            hash = mix_key(hash,column);
            hash = mix_key(hash,std::bit_cast<std::uint64_t>(input[i]));
        }
    }
    if (sample) cache_diagnostics[0].key_ns += CacheDiagnostic::elapsed(start);
    return c.key_scratch;
}
bool equal_key(std::span<const SparseRelationFeature> a, std::span<const SparseRelationFeature> b) {
    if (a.size() != b.size()) return false;
    for (std::size_t i = 0; i < a.size(); ++i)
        if (a[i].column != b[i].column || std::bit_cast<std::uint64_t>(a[i].value) !=
                                           std::bit_cast<std::uint64_t>(b[i].value)) return false;
    return true;
}
template<class Compute>
std::uint64_t cached_embedding(IncrementalCache& c, std::vector<IncrementalEntry>& table,
        std::size_t capacity, std::span<const SparseRelationFeature> key, std::uint64_t source,
        std::uint64_t target, WriteRow output, std::size_t queries, std::size_t hits, std::size_t cross, Compute compute, const std::uint64_t* prehashed = nullptr) {
    const auto kind = queries == cards::detail::inc_entity_queries ? 0 : queries == cards::detail::inc_relation_queries ? 1 : 2;
    auto* diag = CacheDiagnostic::enabled() ? &cache_diagnostics[kind] : nullptr;
    const bool sample = diag && (diag->queries++ % 64 == 0);
    if (sample) ++diag->samples;
    auto start = sample ? CacheDiagnostic::Clock::now() : CacheDiagnostic::Clock::time_point{};
    const auto lap = [&](std::uint64_t CacheDiagnostic::* field) {
        if (sample) { const auto now=CacheDiagnostic::Clock::now(); diag->*field += static_cast<std::uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(now-start).count()); start=now; }
    };
    const auto report = [&] { if (diag && diag->queries % 65536 == 0) diag->report(kind==0 ? "entity" : kind==1 ? "relation" : "requirement"); };
    ++c.last[queries];
    if (table.empty()) table.resize(capacity);
    auto hash = prehashed ? *prehashed : mix_key(mix_key(14695981039346656037ULL,source),target);
    if (!prehashed) for (const auto& feature : key) {
        hash = mix_key(hash,feature.column);
        hash = mix_key(hash,std::bit_cast<std::uint64_t>(feature.value));
    }
    hash ^= hash >> 33; hash *= 0xff51afd7ed558ccdULL; hash ^= hash >> 33;
    lap(&CacheDiagnostic::hash_ns);
    const auto offset = (hash & (capacity/2-1))*2;
    auto& a = table[offset]; auto& b = table[offset+1];
    ++c.age;
    for (auto* e : {&a,&b}) {
        if (e->identity && e->hash == hash && e->source == source && e->target == target && equal_key(e->key,key)) {
            ++c.last[hits];
            if (e->created_board != c.board) ++c.last[cross];
            e->age = c.age;
            lap(&CacheDiagnostic::lookup_ns);
            std::copy(e->embedding.begin(),e->embedding.end(),output.begin());
            lap(&CacheDiagnostic::copy_ns);
            if (sample) ++diag->hits;
            report();
            return e->identity;
        }
    }
    auto& e = !a.identity ? a : !b.identity ? b : (a.age < b.age ? a : b);
    if (e.identity) ++c.last[cards::detail::inc_evictions];
    lap(&CacheDiagnostic::lookup_ns);
    compute();
    lap(&CacheDiagnostic::compute_ns);
    e.key.assign(key.begin(),key.end());
    e.embedding.assign(output.begin(),output.end());
    e.hash=hash; e.source=source; e.target=target; e.age=c.age; e.identity=c.next_identity++; e.created_board=c.board;
    lap(&CacheDiagnostic::store_ns);
    if (sample) ++diag->misses;
    report();
    return e.identity;
}

// Project entities and pool relations into the state representation used by every action chunk.
void encode_board(const PolicyValueWeights& w, const PolicyValueBatch& b, Matrix& states,
                  Matrix& semantic_pool, Matrix& entities, ReadRow embedded, cards::detail::PredictionWorkspace& workspace,
                  std::array<const cards::detail::DeckFeatureEmbeddings*, 2> decks, std::size_t deck_relation_offset,
                  cards::detail::SparseRelationView requirements, NeuralForwardWork* work, int forward_options,
                  cards::detail::RelationPooling pooling, bool mean_entity_groups, cards::detail::StackContext stack_context,
                  IncrementalCache* cache) {
    P57_SCOPE(forward_board_other);
    const auto hidden = w.hidden;
    const auto state_count = b.states.count;
    const auto entity_count = b.entities.count;
    if (state_count > std::numeric_limits<std::size_t>::max() / b.groups
        || entity_count == std::numeric_limits<std::size_t>::max()) throw std::length_error("model batch");
    Matrix groups(workspace.groups, state_count * b.groups, hidden, work);
    Matrix relations(workspace.relations, state_count, hidden, work);
    auto& group_counts = workspace.group_counts;
    auto& relation_counts = workspace.relation_counts;
    auto& scratch = workspace.row;
    use_workspace(group_counts, work, [&] { group_counts.assign(state_count * b.groups, 0.); });
    use_workspace(relation_counts, work, [&] { relation_counts.assign(state_count, 0.); });
    use_workspace(scratch, work, [&] { scratch.resize(hidden); });
    {
        P57_SCOPE(nn_semantic);
        ForwardTimer timing(work, &NeuralForwardWork::semantic, b.semantics.count);
        for (std::size_t i = 0; i < b.semantics.count; ++i) {
            if (!embedded.empty()) throw std::invalid_argument("precomputed semantic bundles");
            encode(scratch, w.semantic, {row(b.semantics, i)});
            add(semantic_pool.row(index(b.semantics.owner, i, b.bundles)), scratch);
        }
    }
    static const bool hoist_entity_config = [] {
        const auto* v = std::getenv("CARDS_ENTITY_HOIST_CONFIG");
        return v && v[0] == '1' && v[1] == '\0';
    }();
    const auto read_sparse_projection = [] {
        const auto* mode = cards::detail::arena_sparse::flag("CARDS_ENTITY_SPARSE_PROJECTION");
        return mode && mode[0] == '1' && mode[1] == '\0';
    };
    static const bool projection_audit = [] {
        const auto* mode = std::getenv("CARDS_ENTITY_PROJECTION_AUDIT");
        return mode && mode[0] == '1' && mode[1] == '\0';
    }();
    const bool board_sparse_projection = [&] {
        P57_SCOPE(forward_entity_config);
        return hoist_entity_config && entity_count && read_sparse_projection();
    }();
    const bool board_sparse_available = workspace.entity_mask_values == b.entities.values
        && workspace.entity_sparse_rows.size() == b.entities.count;
    const bool board_sparse_only = b.entities.values == nullptr;
    if (hoist_entity_config && entity_count && board_sparse_only && (!board_sparse_available || projection_audit))
        throw std::invalid_argument("sparse-only entity batch requires sparse rows without projection audit");
    for (std::size_t i = 0; i < entity_count; ++i) {
        auto encoded = entities.row(i);
        {
            P57_SCOPE(nn_entity);
            ForwardTimer timing(work, &NeuralForwardWork::entity, 1);
            const bool sparse_projection = hoist_entity_config ? board_sparse_projection : read_sparse_projection();
            const bool sparse_available = board_sparse_available;
            const bool sparse_only = board_sparse_only;
            if (!hoist_entity_config && sparse_only && (!sparse_available || projection_audit))
                throw std::invalid_argument("sparse-only entity batch requires sparse rows without projection audit");
            const auto compute = [&] {
                const auto semantic = semantic_row(b.entities, i, b.bundles, hidden, embedded, semantic_pool);
                if (sparse_available && (sparse_only || sparse_projection || projection_audit)) {
                    if (!w.entity.weights || !w.entity.bias) throw std::invalid_argument("model layer");
                    encode_sparse(encoded, w.entity, workspace.entity_sparse_rows[i]);
                    multiply_add<true>(encoded, semantic, w.entity.weights + b.entities.width * hidden);
                    activate(encoded);
                    if (projection_audit) {
                        std::vector<double> reference(hidden);
                        encode<true>(reference, w.entity, {row(b.entities, i), semantic});
                        for (std::size_t j = 0; j < hidden; ++j)
                            if (std::bit_cast<std::uint64_t>(reference[j]) !=
                                std::bit_cast<std::uint64_t>(encoded[j]))
                                throw std::runtime_error("sparse entity projection mismatch");
                    }
                } else encode<true>(encoded, w.entity, {row(b.entities, i), semantic});
            };
            if (cache) {
                const auto bundle = index(b.entities.bundle,i,b.bundles);
                std::uint64_t hash;
                const auto stride = (b.entities.width + 63) / 64;
                const bool masked = stride && workspace.entity_mask_values == b.entities.values
                    && workspace.entity_masks.size() == b.entities.count * stride;
                const auto input = sparse_only ? ReadRow{} : row(b.entities,i);
                const bool direct = workspace.entity_mask_values == b.entities.values
                    && workspace.entity_sparse_rows.size() == b.entities.count;
                const auto build_key = [&]() {
                    if (direct) {
                        const bool sample = CacheDiagnostic::enabled() && (cache_diagnostics[0].queries % 64 == 0);
                        const auto start = sample ? CacheDiagnostic::Clock::now() : CacheDiagnostic::Clock::time_point{};
                        const std::span<const SparseRelationFeature> features = workspace.entity_sparse_rows[i];
                        hash = mix_key(mix_key(14695981039346656037ULL,bundle),0);
                        for (const auto& feature : features) {
                            hash = mix_key(hash,feature.column);
                            hash = mix_key(hash,std::bit_cast<std::uint64_t>(feature.value));
                        }
                        if (sample) cache_diagnostics[0].key_ns += CacheDiagnostic::elapsed(start);
                        return features;
                    }
                    return masked
                        ? sparse_key_masked(*cache,input,
                            workspace.entity_masks.subspan(i * stride,stride),hash,bundle)
                        : sparse_key(*cache,input,hash,bundle);
                };
                // Experimental bounded, thread-local cache of exact row keys.
                // Keys depend only on the feature bits and bundle, not model weights.
                static const bool reuse_keys = [] {
                    const auto* mode = std::getenv("CARDS_ENTITY_KEY_REUSE");
                    return mode && mode[0] == '1' && mode[1] == '\0';
                }();
                std::span<const SparseRelationFeature> key;
                if (!direct && reuse_keys && i < 512) {
                    struct SavedKey {
                        bool valid = false;
                        std::uint64_t bundle = 0, hash = 0;
                        std::vector<double> input;
                        std::vector<SparseRelationFeature> key;
                    };
                    static thread_local std::vector<SavedKey> saved(512);
                    auto& entry = saved[i];
                    const bool same = entry.valid && entry.bundle == bundle
                        && entry.input.size() == input.size()
                        && std::equal(input.begin(),input.end(),entry.input.begin(),
                            [](double a, double b) {
                                return std::bit_cast<std::uint64_t>(a) == std::bit_cast<std::uint64_t>(b);
                            });
                    if (!same) {
                        const auto fresh = build_key();
                        entry.valid = false;
                        entry.input.assign(input.begin(),input.end());
                        entry.key.assign(fresh.begin(),fresh.end());
                        entry.bundle = bundle;
                        entry.hash = hash;
                        entry.valid = true;
                    }
                    hash = entry.hash;
                    key = entry.key;
                } else key = build_key();
                cache->entity_ids[i] = cached_embedding(*cache,cache->entities,512,
                    key,bundle,0,encoded,
                    cards::detail::inc_entity_queries,cards::detail::inc_entity_hits,cards::detail::inc_entity_cross,compute,&hash);
            } else compute();
        }
        P57_SCOPE(nn_entity_pool);
        ForwardTimer timing(work, &NeuralForwardWork::entity_pool, 1);
        const auto group = index(b.entities.owner, i, group_counts.size());
        add(groups.row(group), encoded);
        ++group_counts[group];
    }
    const bool reuse_endpoints = (forward_options & neural_relation_endpoints)
        && (b.relations.count || !requirements.rows.empty());
    auto endpoints = [&] {
        P57_SCOPE(forward_endpoint_setup);
        return EndpointProjections(reuse_endpoints ? &workspace.relation_endpoints : nullptr,
                                   entities, entity_count, true, work, false);
    }();
    const bool sparse_context = [] {
        P57_SCOPE(forward_context_config);
        const char* v = cards::detail::arena_sparse::flag("CARDS_RELATION_SPARSE_CONTEXT");
        return v && v[0] == '1' && v[1] == 0;
    }();
    static const bool context_audit = [] {
        const char* v = std::getenv("CARDS_RELATION_CONTEXT_AUDIT");
        return v && v[0] == '1' && v[1] == 0;
    }();
    const bool relation_only = b.relations.count && b.relations.values == nullptr;
    if (relation_only && (workspace.relation_sparse_values != nullptr
        || workspace.relation_sparse_rows.size() != b.relations.count))
        throw std::invalid_argument("missing sparse relation input");
    const bool sparse_context_available = (sparse_context || relation_only)
        && workspace.relation_sparse_values == b.relations.values
        && workspace.relation_sparse_rows.size() == b.relations.count;
    const auto relation_feature = [&](std::size_t i, std::size_t column) -> double {
        if (!sparse_context_available) return row(b.relations, i)[column];
        const auto& features = workspace.relation_sparse_rows[i];
        const auto it = std::lower_bound(features.begin(), features.end(), column,
            [](const auto& feature, std::size_t c) { return feature.column < c; });
        const double value = it != features.end() && it->column == column ? it->value : 0.;
        if (context_audit && !relation_only) {
            const double reference = row(b.relations, i)[column];
            if (value != reference) throw std::runtime_error("P64d1 context mismatch");
            std::fprintf(stderr, "P64d1 PASS context\n");
        }
        return value;
    };
    const bool contextual = stack_context == cards::detail::StackContext::entity_mean && b.relations.count;
    auto& stack_sources = workspace.stack_sources;
    auto& context_counts = workspace.stack_context_counts;
    if (contextual) {
        P57_SCOPE(forward_context_scan);
        stack_sources.assign(entity_count, entity_count);
        for (std::size_t i = 0; i < b.relations.count; ++i) {
            if (relation_feature(i, cards::detail::stack_source_column) == 0.) continue;
            const auto source = index(b.relations.source, i, entity_count);
            const auto spell = index(b.relations.target, i, entity_count);
            const auto group = index(b.entities.owner, spell, group_counts.size()) % b.groups;
            if (group == 2 || group == 7) stack_sources[source] = spell;
        }
        context_counts.assign(entity_count, 0);
    }
    Matrix context(workspace.stack_context, contextual ? entity_count : 0, hidden, work);
    const auto endpoint_id = [&](std::int64_t ref) -> std::uint64_t {
        if (ref == -1) return 0;
        if (ref < 0 || static_cast<std::uint64_t>(ref) >= entity_count)
            throw std::out_of_range("incremental entity reference");
        return cache->entity_ids[static_cast<std::size_t>(ref)];
    };
    static const bool hoist_relation_config = [] {
        const char* v = std::getenv("CARDS_RELATION_HOIST_CONFIG");
        return v && v[0] == '1' && v[1] == 0;
    }();
    const bool board_relation_available = workspace.relation_sparse_values == b.relations.values
        && workspace.relation_sparse_rows.size() == b.relations.count;
    const auto read_relation_sparse_projection = [] {
        const char* v = cards::detail::arena_sparse::flag("CARDS_RELATION_SPARSE_PROJECTION");
        return v && v[0] == '1' && v[1] == 0;
    };
    const bool board_relation_sparse_projection = [&] {
        P57_SCOPE(forward_relation_config);
        return hoist_relation_config && b.relations.count && read_relation_sparse_projection();
    }();
    const auto read_relation_direct_relation = [] {
        const char* v = cards::detail::arena_sparse::flag("CARDS_RELATION_DIRECT_SPARSE");
        return v && v[0] == '1' && v[1] == 0;
    };
    const bool board_relation_direct_relation = [&] {
        P57_SCOPE(forward_relation_config);
        return hoist_relation_config && b.relations.count && read_relation_direct_relation();
    }();
    const auto add_relations = [&](std::size_t begin, std::size_t end) {
        for (auto i = begin; i < end; ++i) {
            {
                P57_SCOPE(nn_relation);
                ForwardTimer timing(work, &NeuralForwardWork::relation, 1);
                const auto compute = [&] {
                    if (reuse_endpoints) {
                        const bool sparse_projection = hoist_relation_config ? board_relation_sparse_projection : read_relation_sparse_projection();
                        static const bool projection_audit = [] {
                            const char* v = std::getenv("CARDS_RELATION_PROJECTION_AUDIT");
                            return v && v[0] == '1' && v[1] == 0;
                        }();
                        const bool sparse = (sparse_projection || relation_only)
                            && board_relation_available;
                        if (sparse) {
                            encode_sparse(scratch, w.relation, workspace.relation_sparse_rows[i]);
                            if (projection_audit && !relation_only) {
                                std::vector<double> reference(hidden);
                                encode<true>(reference, w.relation, {row(b.relations, i)}, false);
                                for (std::size_t k = 0; k < hidden; ++k)
                                    if (std::bit_cast<std::uint64_t>(reference[k]) != std::bit_cast<std::uint64_t>(scratch[k]))
                                        throw std::runtime_error("P64c projection mismatch");
                                std::fprintf(stderr, "P64c PASS projection\n");
                            }
                        } else encode<true>(scratch, w.relation, {row(b.relations, i)}, false);
                        const auto* weights = w.relation.weights + b.relations.width * hidden;
                        endpoints.accumulate(scratch, b.relations.source, i, entity_count, 0, weights);
                        endpoints.accumulate(scratch, b.relations.target, i, entity_count, 1, weights + hidden * hidden);
                        activate(scratch);
                    } else if (relation_only) {
                        // Preserve the original combined projection arithmetic on this fallback path.
                        std::vector<double> dense_row(b.relations.width, 0.);
                        for (const auto& feature : workspace.relation_sparse_rows[i])
                            dense_row[feature.column] = feature.value;
                        encode<true>(scratch, w.relation, {dense_row,
                            endpoint(entities, b.relations.source, i, entity_count),
                            endpoint(entities, b.relations.target, i, entity_count)});
                    } else embed_relation(scratch, w, b.relations, i, entities, entity_count);
                };
                if (cache && cache->mode == 2) {
                    const bool direct_relation = hoist_relation_config ? board_relation_direct_relation : read_relation_direct_relation();
                    static const bool audit_relation = [] {
                        const char* v = std::getenv("CARDS_RELATION_KEY_AUDIT");
                        return v && v[0] == '1' && v[1] == 0;
                    }();
                    const bool available = board_relation_available;
                    const auto key = (direct_relation || relation_only) && available
                        ? std::span<const SparseRelationFeature>(workspace.relation_sparse_rows[i])
                        : sparse_key(*cache,row(b.relations,i));
                    if (direct_relation && available && audit_relation && !relation_only) {
                        const auto reference = sparse_key(*cache,row(b.relations,i));
                        if (key.size() != reference.size()) throw std::runtime_error("P64b2 key size mismatch");
                        for (std::size_t k=0; k<key.size(); ++k)
                            if (key[k].column != reference[k].column ||
                                std::bit_cast<std::uint64_t>(key[k].value) != std::bit_cast<std::uint64_t>(reference[k].value))
                                throw std::runtime_error("P64b2 key mismatch");
                        std::fprintf(stderr,"P64b2 PASS key\n");
                    }
                    cached_embedding(*cache,cache->relations,2048,key,
                        endpoint_id(b.relations.source[i]),endpoint_id(b.relations.target[i]),scratch,
                        cards::detail::inc_relation_queries,cards::detail::inc_relation_hits,cards::detail::inc_relation_cross,compute);
                } else compute();
            }
            P57_SCOPE(nn_relation_pool);
            ForwardTimer timing(work, &NeuralForwardWork::relation_pool, 1);
            const auto owner = index(b.relations.owner, i, state_count);
            add(relations.row(owner), scratch);
            ++relation_counts[owner];
            if (contextual && relation_feature(i, cards::detail::stack_target_column) != 0.) {
                const auto source = index(b.relations.source, i, entity_count);
                const auto spell = stack_sources[source];
                if (spell < entity_count) {
                    add(context.row(spell), scratch);
                    ++context_counts[spell];
                }
            }
        }
    };
    add_relations(0, deck_relation_offset);
    for (std::size_t seat = 0; seat < decks.size(); ++seat) {
        if (const auto* deck = decks[seat]) {
            // Replay the original row order. Summing each deck separately changes
            // floating-point rounding and can change near ties in the search.
            const auto group = b.groups - decks.size() + seat;
            {
                P57_SCOPE(nn_entity_pool);
                ForwardTimer timing(work, &NeuralForwardWork::entity_pool, deck->entity_count);
                add_each(groups.row(group), deck->entities);
                group_counts[group] += static_cast<double>(deck->entity_count);
            }
            {
                P57_SCOPE(nn_relation_pool);
                ForwardTimer timing(work, &NeuralForwardWork::relation_pool, deck->relation_count);
                add_each(relations.row(0), deck->relations);
                relation_counts[0] += static_cast<double>(deck->relation_count);
            }
        }
    }
    add_relations(deck_relation_offset, b.relations.count);
    auto* detail = (forward_options & neural_detailed_profile) ? work : nullptr;
    constexpr std::size_t sample_stride = 67;
    if (detail) {
        using Features = std::span<const cards::detail::SparseRelationFeature>;
        const auto less = [](Features a, Features b) {
            return std::lexicographical_compare(a.begin(), a.end(), b.begin(), b.end());
        };
        std::set<Features, decltype(less)> unique;
        for (const auto& requirement : requirements.rows) {
            unique.insert(requirements.features.subspan(requirement.offset, requirement.count));
            detail->requirement_nonzeros += requirement.count;
        }
        detail->unique_requirement_features += unique.size();
        detail->requirement_activation_lanes += requirements.rows.size() * hidden;
    }
    for (const auto& requirement : requirements.rows) {
        {
            P57_SCOPE(nn_requirement);
            ForwardTimer timing(work, &NeuralForwardWork::requirement, 1);
            auto* sampled = detail && detail->requirement_feature_rows++ % sample_stride == 0 ? detail : nullptr;
            const auto compute = [&] {
                embed_requirement_relation(scratch, w.relation, b.relations.width, requirement, requirements.features, endpoints, sampled);
            };
            if (cache && cache->mode >= 2) {
                cached_embedding(*cache,cache->requirements,4096,
                    requirements.features.subspan(requirement.offset,requirement.count),
                    endpoint_id(requirement.source),endpoint_id(requirement.target),scratch,
                    cards::detail::inc_requirement_queries,cards::detail::inc_requirement_hits,cards::detail::inc_requirement_cross,compute);
            } else compute();
        }
        P57_SCOPE(nn_relation_pool);
        ForwardTimer timing(work, &NeuralForwardWork::relation_pool, 1);
        add(relations.row(0), scratch);
        ++relation_counts[0];
    }
    P57_SCOPE(nn_global);
    ForwardTimer timing(work, &NeuralForwardWork::global_state, state_count);
    for (std::size_t group = 0; group < group_counts.size(); ++group) {
        double& count = group_counts[group];
        if (mean_entity_groups && count > 0) {
            const double scale = 1. / count;
            for (double& value : groups.row(group)) value *= scale;
        }
        count = std::log1p(count);
    }
    for (std::size_t i = 0; i < state_count; ++i) {
        const double rows = relation_counts[i];
        const double count = std::log1p(rows);
        // All relation sources have contributed to one sum and one count at this point.
        if (rows > 0 && pooling != cards::detail::RelationPooling::sum) {
            double scale = 1.;
            switch (pooling) {
                case cards::detail::RelationPooling::mean: scale = 1. / rows; break;
                case cards::detail::RelationPooling::sqrt_count: scale = 1. / std::sqrt(rows); break;
                case cards::detail::RelationPooling::log_mean: scale = count / rows; break;
                case cards::detail::RelationPooling::sum: break;
            }
            for (double& value : relations.row(i)) value *= scale;
        }
        encode(states.row(i), w.state, {row(b.states, i),
            std::span(groups.values).subspan(i * b.groups * hidden, b.groups * hidden),
            std::span(group_counts).subspan(i * b.groups, b.groups), relations.row(i), ReadRow(&count, 1)});
    }
    // Board and value projections have consumed base entities. The action
    // chunks share this one residual update over each spell's public targets.
    if (contextual) {
        P57_SCOPE(nn_stack_context);
        for (std::size_t i = 0; i < entity_count; ++i) {
            const auto count = context_counts[i];
            if (!count) continue;
            const auto scale = 1. / static_cast<double>(count);
            const auto message = context.row(i);
            auto entity = entities.row(i);
            for (std::size_t j = 0; j < hidden; ++j) entity[j] += scale * message[j];
        }
    }
}

// Resolve each action's argument tree against the board embeddings already in the workspace.
void encode_actions(const PolicyValueWeights& w, const PolicyValueBatch& b, Matrix& actions, Matrix& semantic_pool,
                    Matrix& entities, ReadRow embedded, cards::detail::PredictionWorkspace& workspace,
                    NeuralForwardWork* work, int forward_options, bool reuse_state, ReadRow argument_semantics,
                    cards::detail::SparseArgumentView sparse_arguments) {
    P57_SCOPE(forward_action_other);
    auto* detail = (forward_options & neural_detailed_profile) ? work : nullptr;
    const bool memoize = (forward_options & neural_cache_argument_subtrees) != 0;
    if ((detail || memoize) && !reuse_state) workspace.argument_subtrees.clear();
    if (!b.actions.count && !b.arguments.count) return;
    const auto hidden = w.hidden;
    const auto entity_count = b.entities.count;
    auto& scratch = workspace.row;
    Matrix argument_pool(workspace.arguments, b.actions.count, hidden, work);
    const auto& arguments = b.arguments;
    const bool reuse_endpoints = (forward_options & neural_argument_endpoints) != 0;
    // Reset on a new board even if the first chunk contains no arguments.
    EndpointProjections endpoints(reuse_endpoints ? &workspace.argument_endpoints : nullptr,
                                  entities, entity_count, !reuse_state, work, true);
    auto encode_argument = [&](std::size_t item, WriteRow result, bool tanh) {
        P57_SCOPE(nn_argument);
        ForwardTimer timing(work, &NeuralForwardWork::argument, 1);
        const bool sparse = !sparse_arguments.ends.empty();
        const auto features = sparse ? ReadRow{} : row(arguments, item);
        const auto nonzeros = sparse ? sparse_arguments.row(item) : std::span<const cards::detail::SparseRelationFeature>{};
        if (work) {
            work->argument_feature_cells += arguments.width;
            work->argument_nonzeros += sparse ? nonzeros.size()
                : std::ranges::count_if(features, [](double value) { return value != 0.; });
        }
        if (!sparse && !reuse_endpoints && argument_semantics.empty()) {
            encode<true>(result, w.argument, {features, endpoint(entities, arguments.source, item, entity_count),
                endpoint(entities, arguments.target, item, entity_count),
                semantic_row(arguments, item, b.bundles, hidden, embedded, semantic_pool)}, tanh);
            return;
        }
        if (sparse) encode_sparse(result, w.argument, nonzeros);
        else encode<true>(result, w.argument, {features}, false);
        const auto* weights = w.argument.weights + arguments.width * hidden;
        endpoints.accumulate(result, arguments.source, item, entity_count, 0, weights);
        endpoints.accumulate(result, arguments.target, item, entity_count, 1, weights + hidden * hidden);
        if (argument_semantics.empty()) {
            multiply_add<true>(result, semantic_row(arguments, item, b.bundles, hidden, embedded, semantic_pool),
                               weights + 2 * hidden * hidden);
        } else {
            const auto bundle = index(arguments.bundle, item, b.bundles);
            add(result, argument_semantics.subspan(bundle * hidden, hidden));
            if (work) ++work->argument_semantic_reuses;
        }
        if (tanh) activate(result);
    };
    if (w.argument_tree) {
        P57_SCOPE(forward_tree_other);
        Matrix children(workspace.children, arguments.count, hidden, work);
        auto& depths = workspace.depths;
        auto& levels = workspace.levels;
        use_workspace(depths, work, [&] { depths.assign(arguments.count, 0); });
        for (auto& level : levels) level.clear();
        std::size_t level_count = 0;
        const bool identify_subtrees = (detail || memoize) && !sparse_arguments.ends.empty();
        std::vector<std::vector<std::size_t>> child_identities(identify_subtrees ? arguments.count : 0);
        std::set<std::size_t> chunk_identities;
        {
        P57_SCOPE(forward_tree_setup);
        for (std::size_t i = 0; i < arguments.count; ++i) {
            if (!arguments.parent) throw std::invalid_argument("argument forest");
            if (arguments.parent[i] != -1) {
                const auto parent = index(arguments.parent, i, i);
                if (arguments.owner[i] != arguments.owner[parent]) throw std::invalid_argument("argument owner");
                depths[i] = depths[parent] + 1;
            }
            if (depths[i] == levels.size()) use_workspace(levels, work, [&] { levels.emplace_back(); });
            auto& level = levels[depths[i]];
            use_workspace(level, work, [&] { level.push_back(i); });
            level_count = std::max(level_count, depths[i] + 1);
        }
        }
        // Visit children before their parent so the parent combines completed child embeddings.
        while (level_count) {
            for (const auto i : levels[--level_count]) {
                cards::detail::PredictionWorkspace::SubtreeEntry* subtree = nullptr;
                if (identify_subtrees) {
                    ForwardTimer timing(work, &NeuralForwardWork::argument_subtree_lookup, 1);
                    const auto features = sparse_arguments.row(i);
                    auto key = cards::detail::PredictionWorkspace::SubtreeKey{
                        arguments.source[i], arguments.target[i], arguments.bundle[i],
                        {features.begin(), features.end()}, std::move(child_identities[i])};
                    auto& directory = workspace.argument_subtrees;
                    const auto [it, inserted] = directory.try_emplace(
                        std::move(key), cards::detail::PredictionWorkspace::SubtreeEntry{directory.size(), {}});
                    subtree = &it->second;
                    if (detail) {
                        ++detail->argument_subtrees;
                        detail->unique_argument_subtrees += inserted;
                        detail->duplicate_subtrees_in_chunk += !chunk_identities.insert(subtree->identity).second;
                    }
                    if (arguments.parent[i] >= 0) child_identities[arguments.parent[i]].push_back(subtree->identity);
                }
                ReadRow embedding = scratch;
                if (memoize && subtree && !subtree->embedding.empty()) {
                    embedding = subtree->embedding;
                    if (work) ++work->subtree_cache_hits;
                } else {
                    encode_argument(i, scratch, false);
                    P57_SCOPE(nn_argument_tree);
                    ForwardTimer timing(work, &NeuralForwardWork::argument_tree, 1);
                    {
                        const auto width = hidden * hidden;
                        const bool sample = detail && detail->argument_tree_products / width % 67 == 0;
                        ForwardTimer projection(sample ? detail : nullptr, &NeuralForwardWork::argument_tree_matrix, 1);
                        multiply_add(scratch, children.row(i), w.argument_tree);
                        if (detail) detail->argument_tree_products += width;
                    }
                    activate(scratch);
                    if (memoize && subtree && subtree->identity < 4096) {
                        subtree->embedding.assign(scratch.begin(), scratch.end());
                        if (work) {
                            work->subtree_cache_bytes += hidden * sizeof(double);
                            ++work->subtree_cached_embeddings;
                        }
                    }
                }
                if (arguments.parent[i] == -1) {
                    add(argument_pool.row(index(arguments.owner, i, b.actions.count)), embedding);
                } else {
                    add(children.row(static_cast<std::size_t>(arguments.parent[i])), embedding);
                }
            }
        }
    } else {
        for (std::size_t i = 0; i < arguments.count; ++i) {
            encode_argument(i, scratch, true);
            add(argument_pool.row(index(arguments.owner, i, b.actions.count)), scratch);
        }
    }
    P57_SCOPE(nn_action);
    ForwardTimer timing(work, &NeuralForwardWork::action, b.actions.count);
    for (std::size_t i = 0; i < b.actions.count; ++i) {
        encode<true>(actions.row(i), w.action, {row(b.actions, i), endpoint(entities, b.actions.source, i, entity_count),
            semantic_row(b.actions, i, b.bundles, hidden, embedded, semantic_pool), argument_pool.row(i)});
    }
}

}

/*!
 * @brief Encode a shared semantic bundle into its model embedding.
 */
cards::detail::MixedProjectionScope::MixedProjectionScope(const double* weights, const float* packed,
        int mode) noexcept : previous_weights(mixed_weights), previous_packed(mixed_packed), previous_mode(mixed_mode) {
    mixed_weights = weights; mixed_packed = packed; mixed_mode = mode;
}
cards::detail::MixedProjectionScope::~MixedProjectionScope() {
    mixed_weights = previous_weights; mixed_packed = previous_packed; mixed_mode = previous_mode;
}
bool cards::detail::mixed_projection_available() noexcept {
#ifdef CARDS_INFERENCE_AVX2
    return true;
#else
    return false;
#endif
}

void cards::detail::semantic_embedding(const PolicyValueWeights& weights, std::span<const double> features,
                                       std::span<double> hidden) {
    encode<true>(hidden, weights.semantic, {features});
}

void cards::detail::prepare_argument_semantics(const PolicyValueWeights& weights, std::size_t feature_width,
        std::span<const double> semantics, std::vector<double>& projections) {
    const auto hidden = weights.hidden;
    const auto* matrix = weights.argument.weights + (feature_width + 2 * hidden) * hidden;
    projections.assign(semantics.size(), 0.);
    for (std::size_t offset = 0; offset < semantics.size(); offset += hidden) {
        multiply_add<true>(std::span(projections).subspan(offset, hidden), semantics.subspan(offset, hidden), matrix);
    }
}

void cards::detail::embed_deck_features(const PolicyValueWeights& weights, const PolicyValueRows& cards,
        const PolicyValueRows& links, std::span<const double> semantics, DeckFeatureEmbeddings& deck) {
    const auto hidden = weights.hidden;
    Matrix entities(cards.count + 1, hidden);
    Matrix relations(deck.relations, links.count, hidden);
    deck.entity_count = cards.count;
    deck.relation_count = links.count;
    for (std::size_t i = 0; i < cards.count; ++i) {
        const auto bundle = index(cards.bundle, i, semantics.size() / hidden);
        encode<true>(entities.row(i), weights.entity, {row(cards, i), semantics.subspan(bundle * hidden, hidden)});
    }
    for (std::size_t i = 0; i < links.count; ++i) {
        embed_relation(relations.row(i), weights, links, i, entities, cards.count);
    }
    const auto used = entities.values.first(cards.count * hidden);
    deck.entities.assign(used.begin(), used.end());
}

/*!
 * @brief Evaluate an entity batch using precomputed semantic embeddings.
 *
 * Runs inference with optional precomputed semantic embeddings for the entity schema.
 */
bool cards::detail::predict_embedded(const PolicyValueWeights& w, const PolicyValueBatch& b,
                                     std::span<const double> semantics, double* logits, double* values,
                                     PredictionWorkspace& workspace, std::array<const DeckFeatureEmbeddings*, 2> decks,
                                     std::size_t deck_relation_offset, SparseRelationView requirements,
                                     bool reuse_state, NeuralForwardWork* work, int forward_options,
                                     std::span<const double> argument_semantics, SparseArgumentView sparse_arguments,
                                     RelationPooling pooling, bool mean_entity_groups, StackContext stack_context,
                                     std::uint64_t incremental_epoch, int incremental_mode) {
    if (work) {
        ++work->batches;
        if (reuse_state) ++work->reused_state_batches;
        else ++work->state_batches;
    }
    if (!reuse_state) {
        P57_SCOPE(forward_state_setup);
        if (b.entities.count == std::numeric_limits<std::size_t>::max()) throw std::length_error("model batch");
        Matrix states(workspace.states, b.states.count, w.hidden, work);
        Matrix entities(workspace.entities, b.entities.count + 1, w.hidden, work);
        Matrix semantic_pool(workspace.semantics, semantics.empty() ? b.bundles : 0, w.hidden, work);
        IncrementalCache* cache = nullptr;
        auto& c = workspace.incremental;
        {
        P57_SCOPE(forward_cache_setup);
        c.last = {};
        if (incremental_epoch && incremental_mode && !semantics.empty() && !b.semantics.count
                && !(forward_options & neural_detailed_profile)
                && b.entities.width <= 65535 && b.relations.width <= 65535) {
            if (c.epoch != incremental_epoch || c.mode != incremental_mode || c.precision != mixed_mode ||
                    c.options != forward_options || c.hidden != w.hidden || c.entity_width != b.entities.width
                    || c.relation_width != b.relations.width) {
                c = IncrementalCache{};
                c.epoch=incremental_epoch; c.mode=incremental_mode; c.precision=mixed_mode;
                c.options=forward_options; c.hidden=w.hidden;
                c.entity_width=b.entities.width; c.relation_width=b.relations.width;
            }
            ++c.board;
            c.entity_ids.resize(b.entities.count);
            cache=&c;
        }
        }
        encode_board(w, b, states, semantic_pool, entities, semantics, workspace, decks, deck_relation_offset,
                     requirements, work, forward_options, pooling, mean_entity_groups, stack_context,cache);
    }
    Matrix states(std::span(workspace.states), w.hidden);
    Matrix entities(std::span(workspace.entities), w.hidden);
    Matrix semantic_pool(std::span(workspace.semantics), w.hidden);
    Matrix actions(workspace.actions, b.actions.count, w.hidden, work);
    encode_actions(w, b, actions, semantic_pool, entities, semantics, workspace, work, forward_options, reuse_state,
                   argument_semantics, sparse_arguments);
    const auto scale = [&] { P57_SCOPE(forward_output_setup); return std::sqrt(static_cast<double>(w.hidden)); }();
    const ReadRow value_head(w.value_head, w.hidden), policy_head(w.policy_head, w.hidden);
    if (!reuse_state) {
        P57_SCOPE(nn_value);
        ForwardTimer timing(work, &NeuralForwardWork::value, b.states.count);
        for (std::size_t i = 0; i < b.states.count; ++i) {
            values[i] = std::tanh(dot(states.row(i), value_head) + w.value_bias);
        }
    }
    P57_SCOPE(nn_policy);
    ForwardTimer timing(work, &NeuralForwardWork::policy, b.actions.count);
    for (std::size_t i = 0; i < b.actions.count; ++i) {
        const auto state = states.row(index(b.actions.owner, i, b.states.count));
        logits[i] = dot(actions.row(i), policy_head) + dot(actions.row(i), state) / scale;
    }
    return true;
}

double cards::detail::pooled_value(const PolicyValueWeights& weights, std::span<const double> features,
                                  std::span<double> hidden) {
    encode<true>(hidden, weights.state, {features});
    return std::tanh(dot(hidden, {weights.value_head, weights.hidden}) + weights.value_bias);
}

double cards::detail::pooled_logit(const PolicyValueWeights& weights, std::span<const double> features,
                                  std::span<const double> state_hidden, std::span<double> hidden, double scale) {
    encode<true>(hidden, weights.action, {features});
    return dot(hidden, {weights.policy_head, weights.hidden}) + dot(hidden, state_hidden) / scale;
}

/*!
 * @brief Validate and evaluate a caller-owned batch, computing semantic embeddings when needed.
 */
bool cards::detail::predict_rows(const PolicyValueWeights* weights, const PolicyValueBatch* batch,
                                double* logits, double* values, RelationPooling pooling, bool mean_entity_groups,
                                StackContext stack_context) {
    if (!weights || !batch || !weights->hidden || !weights->policy_head || !weights->value_head
        || !batch->states.count || !values || (batch->actions.count && !logits)) return false;
    const auto& w = *weights;
    const auto& b = *batch;
    if (!valid_rows(b.states) || !valid_rows(b.actions) || !valid_rows(b.semantics)
        || !valid_rows(b.entities) || !valid_rows(b.relations) || !valid_rows(b.arguments)
        || (b.arguments.count && !b.arguments.owner)) return false;
    try {
        if (b.groups) {
            cards::detail::PredictionWorkspace workspace;
            return predict_embedded(w, b, {}, logits, values, workspace, {}, 0, {}, false, nullptr, 0, {}, {}, pooling,
                                    mean_entity_groups, stack_context);
        }
        Matrix states(b.states.count, w.hidden);
        const auto scale = std::sqrt(static_cast<double>(w.hidden));
        std::vector<double> hidden(w.hidden);
        for (std::size_t i = 0; i < b.states.count; ++i) {
            values[i] = cards::detail::pooled_value(w, row(b.states, i), states.row(i));
        }
        for (std::size_t i = 0; i < b.actions.count; ++i) {
            const auto state = states.row(index(b.actions.owner, i, b.states.count));
            logits[i] = cards::detail::pooled_logit(w, row(b.actions, i), state, hidden, scale);
        }
        return true;
    } catch (const std::exception&) {
        return false;
    }
}

bool cards_policy_value_predict(const PolicyValueWeights* weights, const PolicyValueBatch* batch,
                                double* logits, double* values) {
    return cards::detail::predict_rows(weights, batch, logits, values, cards::detail::RelationPooling::sum);
}
