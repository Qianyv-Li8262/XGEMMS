// Basic correctness test for xgemms.
// Compile: g++ -O2 -std=c++17 -mavx2 -mfma -pthread test.cpp xgemms.cpp -o test

#include "xgemms.hpp"
#include <cmath>
#include <cstdio>
#include <random>
#include <vector>

template<class T>
static void naive_gemm(int m, int n, int k,
                       const T* a, int lda, const T* b, int ldb,
                       T* c, int ldc) {
    for (int j = 0; j < n; ++j)
        for (int i = 0; i < m; ++i) {
            T s{};
            for (int p = 0; p < k; ++p)
                s += a[p * lda + i] * b[j * ldb + p];
            c[j * ldc + i] = s;
        }
}

template<class T>
static double max_relerr(int m, int n, const T* ref, int ldr,
                         const T* test, int ldt) {
    double worst = 0;
    for (int j = 0; j < n; ++j)
        for (int i = 0; i < m; ++i) {
            double r = ref[j * ldr + i], t = test[j * ldt + i];
            worst = std::max(worst, std::abs(r - t) / std::max(1.0, std::abs(r)));
        }
    return worst;
}

static int failures = 0;

static void check(const char* label, double err, double tol) {
    bool ok = err < tol;
    printf("  %-44s relerr=%.2e (tol %.0e) %s\n", label, err, tol, ok ? "PASS" : "FAIL");
    if (!ok) ++failures;
}

template<class T>
static void test_rect(const char* tag, int m, int n, int k, int workers, double tol) {
    std::mt19937 rng(m * 1000 + n * 100 + k);
    std::uniform_real_distribution<T> dist(-1, 1);
    std::vector<T> a(m * k), b(k * n), ref(m * n), out(m * n);
    for (auto& x : a) x = dist(rng);
    for (auto& x : b) x = dist(rng);
    naive_gemm(m, n, k, a.data(), m, b.data(), k, ref.data(), m);

    auto plan = xgemms::compile(xgemms::Shape<>{m, n, k}, workers);
    xgemms::RectWorkspace<T> ws;
    plan.execute(a.data(), m, b.data(), k, out.data(), m, ws);

    char label[80];
    snprintf(label, sizeof label, "%s %dx%dx%d w=%d", tag, m, n, k, workers);
    check(label, max_relerr(m, n, ref.data(), m, out.data(), m), tol);
}

template<class T>
static void test_square(int n, int depth, int workers, double tol) {
    std::mt19937 rng(n * 100 + depth * 10 + workers);
    std::uniform_real_distribution<T> dist(-1, 1);
    std::vector<T> a(n * n), b(n * n), ref(n * n), out(n * n);
    for (auto& x : a) x = dist(rng);
    for (auto& x : b) x = dist(rng);
    naive_gemm(n, n, n, a.data(), n, b.data(), n, ref.data(), n);

    auto plan = xgemms::compile(n, depth, workers);
    xgemms::WorkspaceFor<T> ws;
    plan.execute(a.data(), (std::size_t)n, b.data(), (std::size_t)n,
                 out.data(), (std::size_t)n, ws);

    char label[80];
    const char* prec = sizeof(T) == 4 ? "fp32" : "fp64";
    snprintf(label, sizeof label, "%s n=%d d=%d w=%d", prec, n, depth, workers);
    check(label, max_relerr(n, n, ref.data(), n, out.data(), n), tol);
}

int main() {
    printf("=== Rectangular FP32 ===\n");
    test_rect<float>("fp32", 1, 1, 1, 1, 1e-6);
    test_rect<float>("fp32", 2, 2, 3, 1, 1e-6);
    test_rect<float>("fp32", 7, 5, 11, 1, 1e-5);
    test_rect<float>("fp32", 31, 33, 29, 1, 1e-5);
    test_rect<float>("fp32", 64, 64, 64, 1, 5e-5);
    test_rect<float>("fp32", 127, 129, 65, 1, 5e-5);
    test_rect<float>("fp32", 255, 257, 128, 1, 1e-4);
    test_rect<float>("fp32", 512, 512, 512, 1, 5e-4);
    test_rect<float>("fp32", 1000, 1000, 1000, 1, 2e-3);

    printf("\n=== Rectangular FP64 ===\n");
    test_rect<double>("fp64", 200, 180, 160, 1, 1e-13);
    test_rect<double>("fp64", 500, 500, 500, 1, 5e-13);

    printf("\n=== Square Strassen FP32 ===\n");
    test_square<float>(256, 1, 1, 5e-4);
    test_square<float>(512, 1, 1, 5e-4);
    test_square<float>(512, 2, 1, 5e-4);
    test_square<float>(1024, 1, 1, 1e-3);
    test_square<float>(1024, 2, 1, 1e-3);
    test_square<float>(2048, 2, 1, 2e-3);

    printf("\n=== Square Strassen FP64 ===\n");
    test_square<double>(256, 1, 1, 5e-13);
    test_square<double>(512, 1, 1, 5e-13);
    test_square<double>(512, 2, 1, 1e-12);

    printf("\n=== Multi-threaded ===\n");
    test_rect<float>("fp32", 1024, 1024, 1024, 2, 1e-3);
    test_rect<float>("fp32", 1024, 1024, 1024, 4, 1e-3);
    test_square<float>(2048, 2, 2, 2e-3);
    test_square<float>(2048, 2, 4, 2e-3);

    printf("\n%s\n", failures ? "*** SOME TESTS FAILED ***" : "All tests passed.");
    return failures ? 1 : 0;
}
