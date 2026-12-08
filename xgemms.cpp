// Copyright (C) 2026 Qianyv-Li8262
// SPDX-License-Identifier: LGPL-3.0-only

#include "xgemms.hpp"

#include <algorithm>
#include <immintrin.h>
#include <type_traits>

namespace xgemms {

// Map scalar types to their 256-bit SIMD vector without passing __m256 / __m256d
// through std::conditional_t, which strips GCC's vector_size attribute and
// triggers -Wignored-attributes.
template<class T> struct Vec256;
template<> struct Vec256<float>  { using type = __m256; };
template<> struct Vec256<double> { using type = __m256d; };

template<int N, Pack A, Pack B>
void sgemms(Shape<N> size, InputView<float, A> a, InputView<float, B> b,
            std::initializer_list<Output> outputs) {
    const int m = size.m, n = size.n, k = size.k;
    constexpr int MC = N ? std::min(N, 512) : 256;
    // Round 128 or 256 columns up to whole 16 x 6 microtiles.
    constexpr int NC = N == 128 ? 132 : 258;
    constexpr int KC = 32;
    const __m256i lanes = _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7);
    __m256 strip[KC][2];
    alignas(64) float pb[NC][KC];
    alignas(64) float product[NC][MC];

    if (m == 0 || n == 0) return;
    if (k == 0) {
        for (auto c : outputs)
            if (c.op == Op::copy)
                for (int j = 0; j < n; ++j)
                    for (int i = 0; i < m; ++i)
                        c.data[j * c.ld + i] = 0.0f;
        return;
    }

    // The first column panel saves A, the first row panel saves B.
    // Subsequent panels read the saved prefix and only evaluate its suffix.
    if constexpr (A == Pack::cache) {
        if (!a.cache.data || a.cache.ld < std::size_t(m) || a.cache.prefix > a.count)
            throw std::invalid_argument("invalid A cache");
        if (!a.cache.prefix) a.cache.prefix = a.count;
    }
    if constexpr (B == Pack::cache) {
        if (!b.cache.data || b.cache.ld < std::size_t(k) || b.cache.prefix > b.count)
            throw std::invalid_argument("invalid B cache");
        if (!b.cache.prefix) b.cache.prefix = b.count;
    }

    for (int col = 0; col < n;) {
        const int cols = std::min(NC, n - col);
        for (int row = 0; row < m;) {
            const int rows = std::min(MC, m - row);
            for (int inner = 0; inner < k;) {
                const int depth = N ? KC : std::min(KC, k - inner);

                // B is contiguous along K. Pad only the last group of six columns.
                for (int j = 0; j < cols; ++j) {
                    if constexpr (B == Pack::direct) {
                        const float* x = b.x + (col + j) * b.ldx + inner;
                        const float* y = b.op == Op::copy ? nullptr : b.y + (col + j) * b.ldy + inner;
                        if (N == 1024 && k - inner > KC) {
                            _mm_prefetch(reinterpret_cast<const char*>(x + KC), _MM_HINT_T1);
                            if (y) _mm_prefetch(reinterpret_cast<const char*>(y + KC), _MM_HINT_T1);
                        }
                        #pragma GCC unroll 8
                        for (int p = 0; p < depth; p += 8) {
                            const auto mask = _mm256_cmpgt_epi32(_mm256_set1_epi32(depth - p), lanes);
                            __m256 v = _mm256_maskload_ps(x + p, mask);
                            if (y) {
                                const __m256 w = _mm256_maskload_ps(y + p, mask);
                                v = b.op == Op::add ? _mm256_add_ps(v, w) : _mm256_sub_ps(v, w);
                            }
                            _mm256_store_ps(pb[j] + p, v);
                        }
                    } else {
                        // One pass over the terms feeds several independent K vectors.
                        constexpr int group = N ? KC / 8 : 1;
                        for (int p = 0; p < depth; p += group * 8) {
                            const auto mask = _mm256_cmpgt_epi32(_mm256_set1_epi32(depth - p), lanes);
                            __m256 sum[group]{};
                            std::size_t first = 0;
                            float* dst = nullptr;
                            if constexpr (B == Pack::cache) {
                                dst = b.cache.data + (col + j) * b.cache.ld + inner + p;
                                if (row) {
                                    for (int q = 0; q < group; ++q)
                                        sum[q] = _mm256_maskload_ps(dst + q * 8, mask);
                                    first = b.cache.prefix;
                                }
                            }
                            for (auto t = first; t < b.count; ++t) {
                                const auto& term = b.terms[t];
                                const float* src = term.data + (col + j) * term.ld + inner + p;
                                if (N == 1024 && p == 0 && k - inner > KC)
                                    _mm_prefetch(reinterpret_cast<const char*>(src + KC), _MM_HINT_T1);
                                #pragma GCC unroll 8
                                for (int q = 0; q < group; ++q) {
                                    const __m256 x = _mm256_maskload_ps(src + q * 8, mask);
                                    sum[q] = term.sign == Sign::plus ? _mm256_add_ps(sum[q], x)
                                                                     : _mm256_sub_ps(sum[q], x);
                                }
                                if constexpr (B == Pack::cache) {
                                    if (t + 1 == b.cache.prefix)
                                        for (int q = 0; q < group; ++q)
                                            _mm256_maskstore_ps(dst + q * 8, mask, sum[q]);
                                }
                            }
                            for (int q = 0; q < group; ++q)
                                _mm256_store_ps(pb[j] + p + q * 8, sum[q]);
                        }
                    }
                }
                for (int j = cols; j % 6 != 0; ++j)
                    for (int p = 0; p < depth; ++p) pb[j][p] = 0.0f;

                for (int i = 0; i < rows; i += 16) {
                    // Pack one 16-row strip of A and reuse it across all columns.
                    const int live = N ? 16 : std::min(16, rows - i);
                    const int next = std::min(8, live);  // Keep even a fully masked address in bounds.
                    const auto low = _mm256_cmpgt_epi32(_mm256_set1_epi32(live), lanes);
                    const auto high = _mm256_cmpgt_epi32(_mm256_set1_epi32(live - 8), lanes);
                    // Two YMM chains per K column. Runtime tails use one column.
                    constexpr int group = N && A != Pack::direct ? 2 : 1;
                    for (int p = 0; p < depth; p += group) {
                        if constexpr (A == Pack::direct) {
                            const float* x = a.x + (inner + p) * a.ldx + row + i;
                            const float* y = a.op == Op::copy ? nullptr : a.y + (inner + p) * a.ldy + row + i;
                            if (i + 16 < rows) {
                                _mm_prefetch(reinterpret_cast<const char*>(x + 16), _MM_HINT_T1);
                                if (y) _mm_prefetch(reinterpret_cast<const char*>(y + 16), _MM_HINT_T1);
                            }
                            __m256 u = _mm256_maskload_ps(x, low);
                            __m256 v = _mm256_maskload_ps(x + next, high);
                            if (y) {
                                const __m256 s = _mm256_maskload_ps(y, low);
                                const __m256 t = _mm256_maskload_ps(y + next, high);
                                u = a.op == Op::add ? _mm256_add_ps(u, s) : _mm256_sub_ps(u, s);
                                v = a.op == Op::add ? _mm256_add_ps(v, t) : _mm256_sub_ps(v, t);
                            }
                            strip[p][0] = u;
                            strip[p][1] = v;
                        } else {
                            __m256 u[group]{}, v[group]{};
                            std::size_t first = 0;
                            float* dst = nullptr;
                            if constexpr (A == Pack::cache) {
                                dst = a.cache.data + (inner + p) * a.cache.ld + row + i;
                                if (col) {
                                    for (int q = 0; q < group; ++q) {
                                        const float* ptr = dst + q * a.cache.ld;
                                        u[q] = _mm256_maskload_ps(ptr, low);
                                        v[q] = _mm256_maskload_ps(ptr + next, high);
                                    }
                                    first = a.cache.prefix;
                                }
                            }
                            for (auto t = first; t < a.count; ++t) {
                                const auto& term = a.terms[t];
                                #pragma GCC unroll 2
                                for (int q = 0; q < group; ++q) {
                                    const float* src = term.data + (inner + p + q) * term.ld + row + i;
                                    if ((N == 0 || N >= 512) && i + 16 < rows)
                                        _mm_prefetch(reinterpret_cast<const char*>(src + 16), _MM_HINT_T1);
                                    const __m256 x = _mm256_maskload_ps(src, low);
                                    const __m256 y = _mm256_maskload_ps(src + next, high);
                                    u[q] = term.sign == Sign::plus ? _mm256_add_ps(u[q], x)
                                                                   : _mm256_sub_ps(u[q], x);
                                    v[q] = term.sign == Sign::plus ? _mm256_add_ps(v[q], y)
                                                                   : _mm256_sub_ps(v[q], y);
                                }
                                if constexpr (A == Pack::cache) {
                                    if (t + 1 == a.cache.prefix) {
                                        for (int q = 0; q < group; ++q) {
                                            float* ptr = dst + q * a.cache.ld;
                                            _mm256_maskstore_ps(ptr, low, u[q]);
                                            _mm256_maskstore_ps(ptr + next, high, v[q]);
                                        }
                                    }
                                }
                            }
                            for (int q = 0; q < group; ++q) {
                                strip[p + q][0] = u[q];
                                strip[p + q][1] = v[q];
                            }
                        }
                    }

                    for (int j = 0; j < cols; j += 6) {
                        __m256 lo[6], hi[6];
                        #pragma GCC unroll 6
                        for (int t = 0; t < 6; ++t) {
                            const float* prev = product[j + t] + i;
                            lo[t] = inner ? _mm256_load_ps(prev) : _mm256_setzero_ps();
                            hi[t] = inner ? _mm256_load_ps(prev + 8) : _mm256_setzero_ps();
                        }
                        // 128 = 21*6 + 2. Decide the width once, outside the FMA loop.
                        if (N == 128 && j == 126) {
                            for (int p = 0; p < depth; ++p) {
                                const __m256 x = _mm256_broadcast_ss(&pb[j][p]);
                                const __m256 y = _mm256_broadcast_ss(&pb[j + 1][p]);
                                lo[0] = _mm256_fmadd_ps(strip[p][0], x, lo[0]);
                                hi[0] = _mm256_fmadd_ps(strip[p][1], x, hi[0]);
                                lo[1] = _mm256_fmadd_ps(strip[p][0], y, lo[1]);
                                hi[1] = _mm256_fmadd_ps(strip[p][1], y, hi[1]);
                            }
                        } else {
                            for (int p = 0; p < depth; ++p) {
                                const __m256 top = strip[p][0];
                                const __m256 bottom = strip[p][1];
                                #pragma GCC unroll 6
                                for (int t = 0; t < 6; ++t) {
                                    const __m256 rhs = _mm256_broadcast_ss(&pb[j + t][p]);
                                    lo[t] = _mm256_fmadd_ps(top, rhs, lo[t]);
                                    hi[t] = _mm256_fmadd_ps(bottom, rhs, hi[t]);
                                }
                            }
                        }

                        const int width = std::min(6, cols - j);
                        // Prefetch each destination during the penultimate K panel.
                        if (k - inner > KC && k - inner <= 2 * KC) {
                            for (auto c : outputs)
                                for (int t = 0; t < width; ++t) {
                                    const float* dst = c.data + (col + j + t) * c.ld + row + i;
                                    _mm_prefetch(reinterpret_cast<const char*>(dst), _MM_HINT_T1);
                                }
                        }
                        if (inner + depth < k) {
                            #pragma GCC unroll 6
                            for (int t = 0; t < 6; ++t) {
                                float* dst = product[j + t] + i;
                                _mm256_store_ps(dst, lo[t]);
                                _mm256_store_ps(dst + 8, hi[t]);
                            }
                            continue;
                        }

                        // The final panel sends the same product directly to every output.
                        for (auto c : outputs) {
                            for (int t = 0; t < width; ++t) {
                                float* dst = c.data + (col + j + t) * c.ld + row + i;
                                __m256 u = lo[t], v = hi[t];
                                if (c.op != Op::copy) {
                                    const __m256 x = _mm256_maskload_ps(dst, low);
                                    const __m256 y = _mm256_maskload_ps(dst + next, high);
                                    u = c.op == Op::add ? _mm256_add_ps(x, u) : _mm256_sub_ps(x, u);
                                    v = c.op == Op::add ? _mm256_add_ps(y, v) : _mm256_sub_ps(y, v);
                                }
                                _mm256_maskstore_ps(dst, low, u);
                                _mm256_maskstore_ps(dst + next, high, v);
                            }
                        }
                    }
                }
                inner += depth;
            }
            row += rows;
        }
        col += cols;
    }
}

template<int N, Pack A, Pack B>
void dgemms(Shape<N> size, InputView<double, A> a, InputView<double, B> b,
            std::initializer_list<DOutput> outputs) {
    const int m = size.m, n = size.n, k = size.k;
    constexpr int MC = N ? std::min(N, 256) : 128;
    // One 8 x 6 microtile occupies twelve YMM accumulators.
    constexpr int NC = N == 128 ? 132 : 258;
    constexpr int KC = 32;
    const __m256i lanes = _mm256_setr_epi64x(0, 1, 2, 3);
    __m256d strip[KC][2];
    alignas(64) double pb[NC][KC];
    alignas(64) double product[NC][MC];

    if (m == 0 || n == 0) return;
    if (k == 0) {
        for (auto c : outputs)
            if (c.op == Op::copy)
                for (int j = 0; j < n; ++j)
                    for (int i = 0; i < m; ++i)
                        c.data[j * c.ld + i] = 0.0;
        return;
    }

    // The first column panel saves A, the first row panel saves B.
    // Subsequent panels read the saved prefix and only evaluate its suffix.
    if constexpr (A == Pack::cache) {
        if (!a.cache.data || a.cache.ld < std::size_t(m) || a.cache.prefix > a.count)
            throw std::invalid_argument("invalid A cache");
        if (!a.cache.prefix) a.cache.prefix = a.count;
    }
    if constexpr (B == Pack::cache) {
        if (!b.cache.data || b.cache.ld < std::size_t(k) || b.cache.prefix > b.count)
            throw std::invalid_argument("invalid B cache");
        if (!b.cache.prefix) b.cache.prefix = b.count;
    }

    for (int col = 0; col < n;) {
        const int cols = std::min(NC, n - col);
        for (int row = 0; row < m;) {
            const int rows = std::min(MC, m - row);
            for (int inner = 0; inner < k;) {
                const int depth = N ? KC : std::min(KC, k - inner);

                // B is contiguous along K. Pad only the last group of six columns.
                for (int j = 0; j < cols; ++j) {
                    if constexpr (B == Pack::direct) {
                        const double* x = b.x + (col + j) * b.ldx + inner;
                        const double* y = b.op == Op::copy ? nullptr : b.y + (col + j) * b.ldy + inner;
                        if (N == 1024 && k - inner > KC) {
                            _mm_prefetch(reinterpret_cast<const char*>(x + KC), _MM_HINT_T1);
                            if (y) _mm_prefetch(reinterpret_cast<const char*>(y + KC), _MM_HINT_T1);
                        }
                        #pragma GCC unroll 8
                        for (int p = 0; p < depth; p += 4) {
                            const auto mask = _mm256_cmpgt_epi64(_mm256_set1_epi64x(depth - p), lanes);
                            __m256d v = _mm256_maskload_pd(x + p, mask);
                            if (y) {
                                const __m256d w = _mm256_maskload_pd(y + p, mask);
                                v = b.op == Op::add ? _mm256_add_pd(v, w) : _mm256_sub_pd(v, w);
                            }
                            _mm256_store_pd(pb[j] + p, v);
                        }
                    } else {
                        // One pass over the terms feeds several independent K vectors.
                        constexpr int group = N ? KC / 4 : 1;
                        for (int p = 0; p < depth; p += group * 4) {
                            const auto mask = _mm256_cmpgt_epi64(_mm256_set1_epi64x(depth - p), lanes);
                            __m256d sum[group]{};
                            std::size_t first = 0;
                            double* dst = nullptr;
                            if constexpr (B == Pack::cache) {
                                dst = b.cache.data + (col + j) * b.cache.ld + inner + p;
                                if (row) {
                                    for (int q = 0; q < group; ++q)
                                        sum[q] = _mm256_maskload_pd(dst + q * 4, mask);
                                    first = b.cache.prefix;
                                }
                            }
                            for (auto t = first; t < b.count; ++t) {
                                const auto& term = b.terms[t];
                                const double* src = term.data + (col + j) * term.ld + inner + p;
                                if (N == 1024 && p == 0 && k - inner > KC)
                                    _mm_prefetch(reinterpret_cast<const char*>(src + KC), _MM_HINT_T1);
                                #pragma GCC unroll 8
                                for (int q = 0; q < group; ++q) {
                                    const __m256d x = _mm256_maskload_pd(src + q * 4, mask);
                                    sum[q] = term.sign == Sign::plus ? _mm256_add_pd(sum[q], x)
                                                                     : _mm256_sub_pd(sum[q], x);
                                }
                                if constexpr (B == Pack::cache) {
                                    if (t + 1 == b.cache.prefix)
                                        for (int q = 0; q < group; ++q)
                                            _mm256_maskstore_pd(dst + q * 4, mask, sum[q]);
                                }
                            }
                            for (int q = 0; q < group; ++q)
                                _mm256_store_pd(pb[j] + p + q * 4, sum[q]);
                        }
                    }
                }
                for (int j = cols; j % 6 != 0; ++j)
                    for (int p = 0; p < depth; ++p) pb[j][p] = 0.0;

                for (int i = 0; i < rows; i += 8) {
                    // Pack one 8-row strip of A and reuse it across all columns.
                    const int live = N ? 8 : std::min(8, rows - i);
                    const int next = std::min(4, live);  // Keep even a fully masked address in bounds.
                    const auto low = _mm256_cmpgt_epi64(_mm256_set1_epi64x(live), lanes);
                    const auto high = _mm256_cmpgt_epi64(_mm256_set1_epi64x(live - 4), lanes);
                    // Two YMM chains per K column. Runtime tails use one column.
                    constexpr int group = N && A != Pack::direct ? 2 : 1;
                    for (int p = 0; p < depth; p += group) {
                        if constexpr (A == Pack::direct) {
                            const double* x = a.x + (inner + p) * a.ldx + row + i;
                            const double* y = a.op == Op::copy ? nullptr : a.y + (inner + p) * a.ldy + row + i;
                            if (i + 8 < rows) {
                                _mm_prefetch(reinterpret_cast<const char*>(x + 8), _MM_HINT_T1);
                                if (y) _mm_prefetch(reinterpret_cast<const char*>(y + 8), _MM_HINT_T1);
                            }
                            __m256d u = _mm256_maskload_pd(x, low);
                            __m256d v = _mm256_maskload_pd(x + next, high);
                            if (y) {
                                const __m256d s = _mm256_maskload_pd(y, low);
                                const __m256d t = _mm256_maskload_pd(y + next, high);
                                u = a.op == Op::add ? _mm256_add_pd(u, s) : _mm256_sub_pd(u, s);
                                v = a.op == Op::add ? _mm256_add_pd(v, t) : _mm256_sub_pd(v, t);
                            }
                            strip[p][0] = u;
                            strip[p][1] = v;
                        } else {
                            __m256d u[group]{}, v[group]{};
                            std::size_t first = 0;
                            double* dst = nullptr;
                            if constexpr (A == Pack::cache) {
                                dst = a.cache.data + (inner + p) * a.cache.ld + row + i;
                                if (col) {
                                    for (int q = 0; q < group; ++q) {
                                        const double* ptr = dst + q * a.cache.ld;
                                        u[q] = _mm256_maskload_pd(ptr, low);
                                        v[q] = _mm256_maskload_pd(ptr + next, high);
                                    }
                                    first = a.cache.prefix;
                                }
                            }
                            for (auto t = first; t < a.count; ++t) {
                                const auto& term = a.terms[t];
                                #pragma GCC unroll 2
                                for (int q = 0; q < group; ++q) {
                                    const double* src = term.data + (inner + p + q) * term.ld + row + i;
                                    if (i + 8 < rows)
                                        _mm_prefetch(reinterpret_cast<const char*>(src + 8), _MM_HINT_T1);
                                    const __m256d x = _mm256_maskload_pd(src, low);
                                    const __m256d y = _mm256_maskload_pd(src + next, high);
                                    u[q] = term.sign == Sign::plus ? _mm256_add_pd(u[q], x)
                                                                   : _mm256_sub_pd(u[q], x);
                                    v[q] = term.sign == Sign::plus ? _mm256_add_pd(v[q], y)
                                                                   : _mm256_sub_pd(v[q], y);
                                }
                                if constexpr (A == Pack::cache) {
                                    if (t + 1 == a.cache.prefix) {
                                        for (int q = 0; q < group; ++q) {
                                            double* ptr = dst + q * a.cache.ld;
                                            _mm256_maskstore_pd(ptr, low, u[q]);
                                            _mm256_maskstore_pd(ptr + next, high, v[q]);
                                        }
                                    }
                                }
                            }
                            for (int q = 0; q < group; ++q) {
                                strip[p + q][0] = u[q];
                                strip[p + q][1] = v[q];
                            }
                        }
                    }

                    for (int j = 0; j < cols; j += 6) {
                        __m256d lo[6], hi[6];
                        #pragma GCC unroll 6
                        for (int t = 0; t < 6; ++t) {
                            const double* prev = product[j + t] + i;
                            lo[t] = inner ? _mm256_load_pd(prev) : _mm256_setzero_pd();
                            hi[t] = inner ? _mm256_load_pd(prev + 4) : _mm256_setzero_pd();
                        }
                        for (int p = 0; p < depth; ++p) {
                            const __m256d top = strip[p][0];
                            const __m256d bottom = strip[p][1];
                            #pragma GCC unroll 6
                            for (int t = 0; t < 6; ++t) {
                                const __m256d rhs = _mm256_broadcast_sd(&pb[j + t][p]);
                                lo[t] = _mm256_fmadd_pd(top, rhs, lo[t]);
                                hi[t] = _mm256_fmadd_pd(bottom, rhs, hi[t]);
                            }
                        }

                        const int width = std::min(6, cols - j);
                        // Prefetch each destination during the penultimate K panel.
                        if (k - inner > KC && k - inner <= 2 * KC) {
                            for (auto c : outputs)
                                for (int t = 0; t < width; ++t) {
                                    const double* dst = c.data + (col + j + t) * c.ld + row + i;
                                    _mm_prefetch(reinterpret_cast<const char*>(dst), _MM_HINT_T1);
                                }
                        }
                        if (inner + depth < k) {
                            #pragma GCC unroll 6
                            for (int t = 0; t < 6; ++t) {
                                double* dst = product[j + t] + i;
                                _mm256_store_pd(dst, lo[t]);
                                _mm256_store_pd(dst + 4, hi[t]);
                            }
                            continue;
                        }

                        // The final panel sends the same product directly to every output.
                        for (auto c : outputs) {
                            for (int t = 0; t < width; ++t) {
                                double* dst = c.data + (col + j + t) * c.ld + row + i;
                                __m256d u = lo[t], v = hi[t];
                                if (c.op != Op::copy) {
                                    const __m256d x = _mm256_maskload_pd(dst, low);
                                    const __m256d y = _mm256_maskload_pd(dst + next, high);
                                    u = c.op == Op::add ? _mm256_add_pd(x, u) : _mm256_sub_pd(x, u);
                                    v = c.op == Op::add ? _mm256_add_pd(y, v) : _mm256_sub_pd(y, v);
                                }
                                _mm256_maskstore_pd(dst, low, u);
                                _mm256_maskstore_pd(dst + next, high, v);
                            }
                        }
                    }
                }
                inner += depth;
            }
            row += rows;
        }
        col += cols;
    }
}

template<int N, class T>
void dag::geam(Shape<N> shape, const Task& op, const Tile<T>* tiles) {
    // The product order gives x +/- y or x - y + z + w.
    const auto* src = op.src;
    const auto& x = tiles[src[0]];
    const auto& y = tiles[dag::id(src[1])];
    const auto& z = tiles[src[2]];
    const auto& w = tiles[src[3]];
    const auto& dst = tiles[op.dst[0]];

    // Finish eight independent vectors before writing the block.
    // Runtime shapes advance one vector at a time, then peel the tail.
    constexpr int lanes = 32 / sizeof(T);
    constexpr int group = N ? 8 : 1;
    using Vec = typename Vec256<T>::type;
    if (op.dst[1]) {
        // Winograd shares a load or a partial sum across two destinations.
        const auto& other = tiles[op.dst[1]];
        auto paired = [&](auto tag) {
            constexpr auto kind = decltype(tag)::value;
            for (int j = 0; j < shape.n; ++j) {
                const T* a = x.src + j * x.ld;
                const T* b = y.src + j * y.ld;
                const T* d = z.src + j * z.ld;
                T* u = dst.dst + j * dst.ld;
                T* v = other.dst + j * other.ld;
                int i = 0;
                for (; i <= shape.m - lanes; i += lanes) {
                    Vec r, s;
                    if constexpr (std::is_same_v<T, float>) {
                        const Vec A = _mm256_loadu_ps(a+i), B = _mm256_loadu_ps(b+i), D = _mm256_loadu_ps(d+i);
                        if constexpr (kind == WinB || kind == WinLast) r = _mm256_sub_ps(A,B);
                        else r = _mm256_add_ps(A,B);
                        if constexpr (kind == WinA) s = _mm256_sub_ps(r,D);
                        else if constexpr (kind == WinB) s = _mm256_sub_ps(D,r);
                        else s = _mm256_add_ps(A,D);
                        if constexpr (kind == WinMiddle) s = _mm256_add_ps(s, _mm256_loadu_ps(w.src+j*w.ld+i));
                        _mm256_storeu_ps(u+i,r);
                        _mm256_storeu_ps(v+i,s);
                    } else {
                        const Vec A = _mm256_loadu_pd(a+i), B = _mm256_loadu_pd(b+i), D = _mm256_loadu_pd(d+i);
                        if constexpr (kind == WinB || kind == WinLast) r = _mm256_sub_pd(A,B);
                        else r = _mm256_add_pd(A,B);
                        if constexpr (kind == WinA) s = _mm256_sub_pd(r,D);
                        else if constexpr (kind == WinB) s = _mm256_sub_pd(D,r);
                        else s = _mm256_add_pd(A,D);
                        if constexpr (kind == WinMiddle) s = _mm256_add_pd(s, _mm256_loadu_pd(w.src+j*w.ld+i));
                        _mm256_storeu_pd(u+i,r);
                        _mm256_storeu_pd(v+i,s);
                    }
                }
                for (; i < shape.m; ++i) {
                    u[i] = kind == WinB || kind == WinLast ? a[i] - b[i] : a[i] + b[i];
                    if constexpr (kind == WinA) v[i] = u[i] - d[i];
                    else if constexpr (kind == WinB) v[i] = d[i] - u[i];
                    else v[i] = a[i] + d[i];
                    if constexpr (kind == WinMiddle) v[i] += w.src[j*w.ld+i];
                }
            }
        };
        switch (op.kind) {
            case WinA:      return paired(std::integral_constant<Kind, WinA>{});
            case WinB:      return paired(std::integral_constant<Kind, WinB>{});
            case WinFirst:  return paired(std::integral_constant<Kind, WinFirst>{});
            case WinMiddle: return paired(std::integral_constant<Kind, WinMiddle>{});
            case WinLast:   return paired(std::integral_constant<Kind, WinLast>{});
            default: throw std::logic_error("invalid paired GEAM");
        }
    }
    const bool subtract = src[1] < 0;
    for (int j = 0; j < shape.n; ++j) {
        const T* a = x.src + j * x.ld;
        const T* b = y.src + j * y.ld;
        T* c = dst.dst + j * dst.ld;
        int i = 0;
        if (src[2]) {
            const T* d = z.src + j * z.ld;
            const T* e = w.src + j * w.ld;
            for (; i <= shape.m - group * lanes; i += group * lanes) {
                Vec value[group];
                #pragma GCC unroll 8
                for (int q = 0; q < group; ++q) {
                    const int r = i + q * lanes;
                    if constexpr (std::is_same_v<T, float>) {
                        __m256 v = _mm256_sub_ps(_mm256_loadu_ps(a + r), _mm256_loadu_ps(b + r));
                        v = _mm256_add_ps(v, _mm256_loadu_ps(d + r));
                        value[q] = _mm256_add_ps(v, _mm256_loadu_ps(e + r));
                    } else {
                        __m256d v = _mm256_sub_pd(_mm256_loadu_pd(a + r), _mm256_loadu_pd(b + r));
                        v = _mm256_add_pd(v, _mm256_loadu_pd(d + r));
                        value[q] = _mm256_add_pd(v, _mm256_loadu_pd(e + r));
                    }
                }
                #pragma GCC unroll 8
                for (int q = 0; q < group; ++q) {
                    if constexpr (std::is_same_v<T, float>) _mm256_storeu_ps(c + i + q * lanes, value[q]);
                    else _mm256_storeu_pd(c + i + q * lanes, value[q]);
                }
            }
            for (; i < shape.m; ++i) c[i] = a[i] - b[i] + d[i] + e[i];
        } else {
            for (; i <= shape.m - group * lanes; i += group * lanes) {
                Vec value[group];
                #pragma GCC unroll 8
                for (int q = 0; q < group; ++q) {
                    const int r = i + q * lanes;
                    if constexpr (std::is_same_v<T, float>) {
                        const __m256 u = _mm256_loadu_ps(a + r), v = _mm256_loadu_ps(b + r);
                        value[q] = subtract ? _mm256_sub_ps(u, v) : _mm256_add_ps(u, v);
                    } else {
                        const __m256d u = _mm256_loadu_pd(a + r), v = _mm256_loadu_pd(b + r);
                        value[q] = subtract ? _mm256_sub_pd(u, v) : _mm256_add_pd(u, v);
                    }
                }
                #pragma GCC unroll 8
                for (int q = 0; q < group; ++q) {
                    if constexpr (std::is_same_v<T, float>) _mm256_storeu_ps(c + i + q * lanes, value[q]);
                    else _mm256_storeu_pd(c + i + q * lanes, value[q]);
                }
            }
            for (; i < shape.m; ++i) c[i] = subtract ? a[i] - b[i] : a[i] + b[i];
        }
    }
}

// Only the packing mode and square size are specialized. Term counts are dynamic.
#define XGEMMS_PAIR(N, A, B)                                                               \
    template void sgemms(Shape<N>, InputView<float, Pack::A>, InputView<float, Pack::B>,   \
                         std::initializer_list<Output>);                                   \
    template void dgemms(Shape<N>, InputView<double, Pack::A>, InputView<double, Pack::B>, \
                         std::initializer_list<DOutput>);

#define XGEMMS_SIZE(N)                                                         \
    template void dag::geam(Shape<N>, const dag::Task&, const dag::Tile<float>*);  \
    template void dag::geam(Shape<N>, const dag::Task&, const dag::Tile<double>*); \
    XGEMMS_PAIR(N, direct, direct)                                                \
    XGEMMS_PAIR(N, direct, sum)                                                   \
    XGEMMS_PAIR(N, direct, cache)                                                 \
    XGEMMS_PAIR(N, sum, direct)                                                   \
    XGEMMS_PAIR(N, sum, sum)                                                      \
    XGEMMS_PAIR(N, sum, cache)                                                    \
    XGEMMS_PAIR(N, cache, direct)                                                 \
    XGEMMS_PAIR(N, cache, sum)                                                    \
    XGEMMS_PAIR(N, cache, cache)

XGEMMS_SIZE(0)
XGEMMS_SIZE(128)
XGEMMS_SIZE(256)
XGEMMS_SIZE(512)
XGEMMS_SIZE(1024)
#undef XGEMMS_SIZE
#undef XGEMMS_PAIR

} // namespace xgemms
