/*
 * mcm-gpu: Zero-Dependency CUDA C++17 World Community Grid — Mapping Cancer Markers (MCM1)
 * Combinatorial Multi-Gene Cancer Biomarker Signature Search Engine
 *
 * Implements:
 *   1. Massively parallel Leave-One-Out Cross-Validation (LOOCV) K-Nearest Neighbors (K=5)
 *      combinatorial multi-gene signature scoring (Balanced Accuracy, Sensitivity, Specificity, MCC)
 *      - 1 CUDA block = 1 candidate k-gene biomarker signature
 *      - Full k x N signature expression tile in shared memory (100% hardware broadcast, 0 bank conflicts)
 *      - Query patient features & top-K heap entirely in FP32 registers (0 local spills)
 *   2. Jurisica Lab MCM1 Gene-Inclusion Enrichment across 1,000,000+ random k-gene panels
 *      on real human Lung Adenocarcinoma vs. Normal & Current vs. Never-Smoker cohorts (GSE10072)
 *   3. Strict 70% Discovery / 30% Blind Held-Out Patient Validation on smoking carcinogenesis
 *   4. Exact 1T & 8T OpenMP CPU reference verifier
 *
 * License: MIT
 */

#include <cuda_runtime.h>
#include <omp.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <sstream>
#include <string>
#include <vector>

#define CUDA_CHECK(call)                                                      \
    do {                                                                      \
        cudaError_t err__ = (call);                                           \
        if (err__ != cudaSuccess) {                                           \
            fprintf(stderr, "CUDA error at %s:%d: %s\n", __FILE__, __LINE__,  \
                    cudaGetErrorString(err__));                               \
            exit(EXIT_FAILURE);                                               \
        }                                                                     \
    } while (0)

static constexpr int MAX_N = 128;
static constexpr int MAX_K = 24;
static constexpr int KNN_K = 5;

// ============================================================================
// Deterministic splitmix64 PRNG for on-device or host signature generation
// ============================================================================
__host__ __device__ __forceinline__ uint64_t splitmix64(uint64_t& x) {
    uint64_t z = (x += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

// ============================================================================
// CUDA Kernel: Evaluate N_sigs combinatorial k-gene biomarker signatures
// via exact Leave-One-Out Cross-Validation (LOOCV) K-NN (K=5)
//
// Each block (128 threads = 4 warps) evaluates 1 complete k-gene signature:
//   - Thread i (0 <= i < N) owns query patient i in registers `my_x[0..k-1]`
//   - All threads broadcast `sX[d][j]` from shared memory across j = 0..N-1
//   - Maintains sorted top-5 nearest neighbors strictly in registers
//   - Warp + block reduction computes exact TP, TN, FP, FN -> MCC & Balanced Acc
// ============================================================================
template <int SIG_K>
__global__ void mcm_loocv_knn_kernel(
    const float* __restrict__ X,       // [G x N] row-major, z-scored per gene
    const uint8_t* __restrict__ y,     // [N] binary class labels (0 or 1)
    const int* __restrict__ sigs,      // [num_sigs x SIG_K] gene indices
    int N,
    int num_sigs,
    float* __restrict__ out_mcc,       // [num_sigs]
    float* __restrict__ out_bacc,      // [num_sigs]
    int* __restrict__ out_conf         // optional [num_sigs x 4] (TP,TN,FP,FN) for parity
) {
    const int sid = blockIdx.x;
    if (sid >= num_sigs) return;

    const int tid = threadIdx.x; // 0..127

    __shared__ float sX[SIG_K][MAX_N];
    __shared__ uint8_t sY[MAX_N];
    __shared__ int s_genes[SIG_K];
    __shared__ int s_warp_counts[4][4]; // [warp][TP, TN, FP, FN]

    if (tid < SIG_K) {
        s_genes[tid] = sigs[static_cast<size_t>(sid) * SIG_K + tid];
    }
    if (tid < N) {
        sY[tid] = y[tid];
    }
    __syncthreads();

    // Load k x N submatrix coalesced into SMEM and keep query patient i in registers
    float my_x[SIG_K];
    if (tid < N) {
        #pragma unroll
        for (int d = 0; d < SIG_K; ++d) {
            float v = X[static_cast<size_t>(s_genes[d]) * N + tid];
            sX[d][tid] = v;
            my_x[d] = v;
        }
    }
    __syncthreads();

    int tp = 0, tn = 0, fp = 0, fn = 0;

    if (tid < N) {
        float best_d[KNN_K];
        uint8_t best_y[KNN_K];
        #pragma unroll
        for (int m = 0; m < KNN_K; ++m) {
            best_d[m] = 1e30f;
            best_y[m] = 0;
        }

        // Sweep all training patients j != tid (100% SMEM broadcast across all 128 threads!)
        for (int j = 0; j < N; ++j) {
            float dist2 = 0.0f;
            #pragma unroll
            for (int d = 0; d < SIG_K; ++d) {
                float diff = my_x[d] - sX[d][j];
                dist2 += diff * diff;
            }
            if (j == tid) dist2 = 1e30f;

            if (dist2 < best_d[KNN_K - 1]) {
                uint8_t yj = sY[j];
                // Register-only insertion sort into top-5
                best_d[4] = dist2;
                best_y[4] = yj;
                if (best_d[4] < best_d[3]) {
                    float td = best_d[3]; best_d[3] = best_d[4]; best_d[4] = td;
                    uint8_t ty = best_y[3]; best_y[3] = best_y[4]; best_y[4] = ty;
                    if (best_d[3] < best_d[2]) {
                        td = best_d[2]; best_d[2] = best_d[3]; best_d[3] = td;
                        ty = best_y[2]; best_y[2] = best_y[3]; best_y[3] = ty;
                        if (best_d[2] < best_d[1]) {
                            td = best_d[1]; best_d[1] = best_d[2]; best_d[2] = td;
                            ty = best_y[1]; best_y[1] = best_y[2]; best_y[2] = ty;
                            if (best_d[1] < best_d[0]) {
                                td = best_d[0]; best_d[0] = best_d[1]; best_d[1] = td;
                                ty = best_y[0]; best_y[0] = best_y[1]; best_y[1] = ty;
                            }
                        }
                    }
                }
            }
        }

        int votes = best_y[0] + best_y[1] + best_y[2] + best_y[3] + best_y[4];
        int pred = (votes >= 3) ? 1 : 0; // K=5 odd majority vote
        int truth = sY[tid];
        tp = (pred == 1 && truth == 1);
        tn = (pred == 0 && truth == 0);
        fp = (pred == 1 && truth == 0);
        fn = (pred == 0 && truth == 1);
    }

    // Warp shuffle reduction
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        tp += __shfl_down_sync(0xFFFFFFFFU, tp, off);
        tn += __shfl_down_sync(0xFFFFFFFFU, tn, off);
        fp += __shfl_down_sync(0xFFFFFFFFU, fp, off);
        fn += __shfl_down_sync(0xFFFFFFFFU, fn, off);
    }

    int wid = tid >> 5;
    int lane = tid & 31;
    if (lane == 0) {
        s_warp_counts[wid][0] = tp;
        s_warp_counts[wid][1] = tn;
        s_warp_counts[wid][2] = fp;
        s_warp_counts[wid][3] = fn;
    }
    __syncthreads();

    if (tid == 0) {
        int TP = s_warp_counts[0][0] + s_warp_counts[1][0] + s_warp_counts[2][0] + s_warp_counts[3][0];
        int TN = s_warp_counts[0][1] + s_warp_counts[1][1] + s_warp_counts[2][1] + s_warp_counts[3][1];
        int FP = s_warp_counts[0][2] + s_warp_counts[1][2] + s_warp_counts[2][2] + s_warp_counts[3][2];
        int FN = s_warp_counts[0][3] + s_warp_counts[1][3] + s_warp_counts[2][3] + s_warp_counts[3][3];

        float sens = (TP + FN > 0) ? static_cast<float>(TP) / static_cast<float>(TP + FN) : 0.0f;
        float spec = (TN + FP > 0) ? static_cast<float>(TN) / static_cast<float>(TN + FP) : 0.0f;
        float bacc = 0.5f * (sens + spec);

        float denom = sqrtf(static_cast<float>(TP + FP) * static_cast<float>(TP + FN) *
                            static_cast<float>(TN + FP) * static_cast<float>(TN + FN));
        float mcc = (denom > 0.0f) ? (static_cast<float>(TP * TN - FP * FN) / denom) : 0.0f;

        out_mcc[sid] = mcc;
        out_bacc[sid] = bacc;
        if (out_conf != nullptr) {
            out_conf[sid * 4 + 0] = TP;
            out_conf[sid * 4 + 1] = TN;
            out_conf[sid * 4 + 2] = FP;
            out_conf[sid * 4 + 3] = FN;
        }
    }
}

static void launch_mcm_kernel(int sig_k, const float* d_X, const uint8_t* d_y, const int* d_sigs,
                              int N, int num_sigs, float* d_mcc, float* d_bacc, int* d_conf) {
    switch (sig_k) {
        case 5:  mcm_loocv_knn_kernel<5><<<num_sigs, 128>>>(d_X, d_y, d_sigs, N, num_sigs, d_mcc, d_bacc, d_conf); break;
        case 10: mcm_loocv_knn_kernel<10><<<num_sigs, 128>>>(d_X, d_y, d_sigs, N, num_sigs, d_mcc, d_bacc, d_conf); break;
        case 15: mcm_loocv_knn_kernel<15><<<num_sigs, 128>>>(d_X, d_y, d_sigs, N, num_sigs, d_mcc, d_bacc, d_conf); break;
        case 20: mcm_loocv_knn_kernel<20><<<num_sigs, 128>>>(d_X, d_y, d_sigs, N, num_sigs, d_mcc, d_bacc, d_conf); break;
        default: fprintf(stderr, "Unsupported signature size k=%d\n", sig_k); exit(EXIT_FAILURE);
    }
}

// ============================================================================
// Exact CPU Reference LOOCV K-NN (K=5)
// ============================================================================
static void mcm_loocv_knn_cpu_one(
    const float* X,
    const uint8_t* y,
    const int* sig,
    int sig_k,
    int N,
    float& out_mcc,
    float& out_bacc,
    int* out_conf
) {
    float sub[MAX_K][MAX_N];
    for (int d = 0; d < sig_k; ++d) {
        const float* row = X + static_cast<size_t>(sig[d]) * N;
        for (int i = 0; i < N; ++i) sub[d][i] = row[i];
    }

    int TP = 0, TN = 0, FP = 0, FN = 0;
    for (int i = 0; i < N; ++i) {
        float best_d[KNN_K] = {1e30f, 1e30f, 1e30f, 1e30f, 1e30f};
        uint8_t best_y[KNN_K] = {0, 0, 0, 0, 0};

        for (int j = 0; j < N; ++j) {
            if (j == i) continue;
            float dist2 = 0.0f;
            for (int d = 0; d < sig_k; ++d) {
                float diff = sub[d][i] - sub[d][j];
                dist2 += diff * diff;
            }
            if (dist2 < best_d[KNN_K - 1]) {
                uint8_t yj = y[j];
                int pos = KNN_K - 1;
                best_d[pos] = dist2;
                best_y[pos] = yj;
                while (pos > 0 && best_d[pos] < best_d[pos - 1]) {
                    std::swap(best_d[pos], best_d[pos - 1]);
                    std::swap(best_y[pos], best_y[pos - 1]);
                    --pos;
                }
            }
        }
        int votes = best_y[0] + best_y[1] + best_y[2] + best_y[3] + best_y[4];
        int pred = (votes >= 3) ? 1 : 0;
        int truth = y[i];
        if (pred == 1 && truth == 1) ++TP;
        else if (pred == 0 && truth == 0) ++TN;
        else if (pred == 1 && truth == 0) ++FP;
        else ++FN;
    }

    float sens = (TP + FN > 0) ? static_cast<float>(TP) / static_cast<float>(TP + FN) : 0.0f;
    float spec = (TN + FP > 0) ? static_cast<float>(TN) / static_cast<float>(TN + FP) : 0.0f;
    out_bacc = 0.5f * (sens + spec);
    float denom = std::sqrt(static_cast<float>(TP + FP) * static_cast<float>(TP + FN) *
                            static_cast<float>(TN + FP) * static_cast<float>(TN + FN));
    out_mcc = (denom > 0.0f) ? (static_cast<float>(TP * TN - FP * FN) / denom) : 0.0f;
    if (out_conf) {
        out_conf[0] = TP; out_conf[1] = TN; out_conf[2] = FP; out_conf[3] = FN;
    }
}

// ============================================================================
// Blind Held-Out K-NN Evaluator (strict train-only z-scoring, 0 leakage!)
// ============================================================================
static void eval_blind_knn(
    const float* X_train, const uint8_t* y_train, int N_tr,
    const float* X_test,  const uint8_t* y_test,  int N_te,
    const std::vector<int>& sig,
    float& out_bacc, float& out_mcc, int& out_tp, int& out_tn, int& out_fp, int& out_fn
) {
    int k = static_cast<int>(sig.size());
    int TP = 0, TN = 0, FP = 0, FN = 0;
    for (int i = 0; i < N_te; ++i) {
        float best_d[KNN_K] = {1e30f, 1e30f, 1e30f, 1e30f, 1e30f};
        uint8_t best_y[KNN_K] = {0, 0, 0, 0, 0};
        for (int j = 0; j < N_tr; ++j) {
            float dist2 = 0.0f;
            for (int d = 0; d < k; ++d) {
                float diff = X_test[static_cast<size_t>(sig[d]) * N_te + i] -
                             X_train[static_cast<size_t>(sig[d]) * N_tr + j];
                dist2 += diff * diff;
            }
            if (dist2 < best_d[KNN_K - 1]) {
                int pos = KNN_K - 1;
                best_d[pos] = dist2;
                best_y[pos] = y_train[j];
                while (pos > 0 && best_d[pos] < best_d[pos - 1]) {
                    std::swap(best_d[pos], best_d[pos - 1]);
                    std::swap(best_y[pos], best_y[pos - 1]);
                    --pos;
                }
            }
        }
        int votes = best_y[0] + best_y[1] + best_y[2] + best_y[3] + best_y[4];
        int pred = (votes >= 3) ? 1 : 0;
        int truth = y_test[i];
        if (pred == 1 && truth == 1) ++TP;
        else if (pred == 0 && truth == 0) ++TN;
        else if (pred == 1 && truth == 0) ++FP;
        else ++FN;
    }
    float sens = (TP + FN > 0) ? static_cast<float>(TP) / static_cast<float>(TP + FN) : 0.0f;
    float spec = (TN + FP > 0) ? static_cast<float>(TN) / static_cast<float>(TN + FP) : 0.0f;
    out_bacc = 0.5f * (sens + spec);
    float denom = std::sqrt(static_cast<float>(TP + FP) * static_cast<float>(TP + FN) *
                            static_cast<float>(TN + FP) * static_cast<float>(TN + FN));
    out_mcc = (denom > 0.0f) ? (static_cast<float>(TP * TN - FP * FN) / denom) : 0.0f;
    out_tp = TP; out_tn = TN; out_fp = FP; out_fn = FN;
}

struct SampleMeta {
    int idx;
    int tumor;
    std::string smoking;
    std::string stage;
};

struct Dataset {
    int G = 0;
    int N = 0;
    std::vector<float> expr; // [G x N]
    std::vector<std::string> genes;
    std::vector<SampleMeta> samples;
};

static Dataset load_gse10072(const std::string& data_dir) {
    Dataset ds;
    std::ifstream fb(data_dir + "/gse10072_expr.bin", std::ios::binary);
    if (!fb) {
        fprintf(stderr, "Failed to open %s/gse10072_expr.bin\n", data_dir.c_str());
        exit(EXIT_FAILURE);
    }
    fb.read(reinterpret_cast<char*>(&ds.G), sizeof(int));
    fb.read(reinterpret_cast<char*>(&ds.N), sizeof(int));
    std::vector<int> labels(ds.N);
    ds.expr.resize(static_cast<size_t>(ds.G) * ds.N);
    fb.read(reinterpret_cast<char*>(labels.data()), sizeof(int) * ds.N);
    fb.read(reinterpret_cast<char*>(ds.expr.data()), sizeof(float) * ds.expr.size());

    std::ifstream fg(data_dir + "/gse10072_genes.txt");
    std::string line;
    while (std::getline(fg, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        ds.genes.push_back(line);
    }

    std::ifstream fs(data_dir + "/gse10072_samples.tsv");
    std::getline(fs, line); // header
    while (std::getline(fs, line)) {
        std::stringstream ss(line);
        std::string f0, f1, f2, f3, f4, f5;
        std::getline(ss, f0, '\t');
        std::getline(ss, f1, '\t');
        std::getline(ss, f2, '\t');
        std::getline(ss, f3, '\t');
        std::getline(ss, f4, '\t');
        std::getline(ss, f5, '\t');
        SampleMeta sm;
        sm.idx = std::atoi(f0.c_str());
        sm.tumor = std::atoi(f2.c_str());
        sm.smoking = f4;
        sm.stage = f5;
        ds.samples.push_back(sm);
    }
    return ds;
}

static void extract_cohort_zscored(
    const Dataset& ds,
    const std::vector<int>& sample_indices,
    const std::vector<uint8_t>& y_in,
    std::vector<float>& X_out,
    std::vector<uint8_t>& y_out,
    std::vector<float>* out_means = nullptr,
    std::vector<float>* out_stds = nullptr
) {
    int Ns = static_cast<int>(sample_indices.size());
    X_out.resize(static_cast<size_t>(ds.G) * Ns);
    y_out = y_in;
    if (out_means) out_means->resize(ds.G);
    if (out_stds)  out_stds->resize(ds.G);

    for (int g = 0; g < ds.G; ++g) {
        double sum = 0.0;
        for (int i = 0; i < Ns; ++i) sum += ds.expr[static_cast<size_t>(g) * ds.N + sample_indices[i]];
        double mean = sum / Ns;
        double ss = 0.0;
        for (int i = 0; i < Ns; ++i) {
            double d = ds.expr[static_cast<size_t>(g) * ds.N + sample_indices[i]] - mean;
            ss += d * d;
        }
        double sd = std::sqrt(ss / std::max(Ns - 1, 1));
        if (sd < 1e-6) sd = 1.0;
        if (out_means) (*out_means)[g] = static_cast<float>(mean);
        if (out_stds)  (*out_stds)[g]  = static_cast<float>(sd);
        for (int i = 0; i < Ns; ++i) {
            X_out[static_cast<size_t>(g) * Ns + i] =
                static_cast<float>((ds.expr[static_cast<size_t>(g) * ds.N + sample_indices[i]] - mean) / sd);
        }
    }
}

static std::vector<int> generate_random_signatures(int num_sigs, int sig_k, const std::vector<int>& pool, uint64_t seed) {
    int P = static_cast<int>(pool.size());
    std::vector<int> sigs(static_cast<size_t>(num_sigs) * sig_k);
    uint64_t rng = seed;
    for (int s = 0; s < num_sigs; ++s) {
        int* dst = &sigs[static_cast<size_t>(s) * sig_k];
        for (int d = 0; d < sig_k; ++d) {
            int cand;
            bool dup;
            do {
                cand = pool[splitmix64(rng) % static_cast<uint64_t>(P)];
                dup = false;
                for (int prev = 0; prev < d; ++prev) {
                    if (dst[prev] == cand) { dup = true; break; }
                }
            } while (dup);
            dst[d] = cand;
        }
    }
    return sigs;
}

struct ScaleBench {
    int sig_k;
    int num_sigs;
    double gpu_ms;
    double cpu8_ms;
    double cpu1_ms;
    double speedup_8t;
    double speedup_1t;
    double sigs_per_sec;
    int parity_sigs;
    int parity_conf_mismatches;
    double parity_max_mcc_err;
    double best_mcc;
    double best_bacc;
    double median_bacc;
};

int main(int argc, char** argv) {
    std::string data_dir = "/home/suzunik/grn-gpu/data";
    std::string out_json = "/home/suzunik/mcm-gpu/results/mcm_bench.json";
    int num_sigs = 1000000;
    int parity_sigs = 10000;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--data" && i + 1 < argc) data_dir = argv[++i];
        else if (a == "--out" && i + 1 < argc) out_json = argv[++i];
        else if (a == "--sigs" && i + 1 < argc) num_sigs = std::atoi(argv[++i]);
        else if (a == "--parity-sigs" && i + 1 < argc) parity_sigs = std::atoi(argv[++i]);
    }

    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    printf("======================================================================\n");
    printf(" mcm-gpu: CUDA WCG Mapping Cancer Markers (Combinatorial LOOCV K-NN)\n");
    printf(" GPU: %s (%d SMs, %.2f GB VRAM, sm_%d%d)\n",
           prop.name, prop.multiProcessorCount,
           prop.totalGlobalMem / (1024.0 * 1024.0 * 1024.0),
           prop.major, prop.minor);
    printf("======================================================================\n");

    Dataset ds = load_gse10072(data_dir);
    printf("Loaded GSE10072: G = %d unique human genes x N = %d lung tissue samples\n", ds.G, ds.N);

    // ------------------------------------------------------------------------
    // Benchmark 1: Full-Transcriptome MCM1 Scaling (k = 5, 10, 15, 20)
    //   1,000,000 random signatures per k (4,000,000 total!) on Tumor vs Normal (N=107)
    // ------------------------------------------------------------------------
    std::vector<int> all_samples(ds.N);
    std::vector<uint8_t> y_tumor(ds.N);
    for (int i = 0; i < ds.N; ++i) {
        all_samples[i] = i;
        y_tumor[i] = static_cast<uint8_t>(ds.samples[i].tumor);
    }
    std::vector<float> X_tumor;
    std::vector<uint8_t> y_t_out;
    extract_cohort_zscored(ds, all_samples, y_tumor, X_tumor, y_t_out);

    std::vector<int> full_pool(ds.G);
    std::iota(full_pool.begin(), full_pool.end(), 0);

    float* d_X = nullptr;
    uint8_t* d_y = nullptr;
    float* d_mcc = nullptr;
    float* d_bacc = nullptr;
    int* d_conf = nullptr;
    int* d_sigs = nullptr;

    CUDA_CHECK(cudaMalloc(&d_X, sizeof(float) * X_tumor.size()));
    CUDA_CHECK(cudaMalloc(&d_y, sizeof(uint8_t) * ds.N));
    CUDA_CHECK(cudaMalloc(&d_mcc, sizeof(float) * num_sigs));
    CUDA_CHECK(cudaMalloc(&d_bacc, sizeof(float) * num_sigs));
    CUDA_CHECK(cudaMalloc(&d_conf, sizeof(int) * parity_sigs * 4));
    CUDA_CHECK(cudaMalloc(&d_sigs, sizeof(int) * static_cast<size_t>(num_sigs) * MAX_K));

    CUDA_CHECK(cudaMemcpy(d_X, X_tumor.data(), sizeof(float) * X_tumor.size(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_y, y_t_out.data(), sizeof(uint8_t) * ds.N, cudaMemcpyHostToDevice));

    cudaEvent_t ev0, ev1;
    CUDA_CHECK(cudaEventCreate(&ev0));
    CUDA_CHECK(cudaEventCreate(&ev1));

    std::vector<int> ks = {5, 10, 15, 20};
    std::vector<ScaleBench> scale_results;
    std::vector<std::pair<std::string, double>> top_tumor_genes;

    printf("\n--- Benchmark 1: Full-Transcriptome MCM1 Search (Tumor 58 vs Normal 49, N=107) ---\n");
    for (int sig_k : ks) {
        auto h_sigs = generate_random_signatures(num_sigs, sig_k, full_pool, 0x123456789ABCDEFULL + sig_k * 997);
        CUDA_CHECK(cudaMemcpy(d_sigs, h_sigs.data(), sizeof(int) * h_sigs.size(), cudaMemcpyHostToDevice));

        // Warmup
        launch_mcm_kernel(sig_k, d_X, d_y, d_sigs, ds.N, 2048, d_mcc, d_bacc, nullptr);
        CUDA_CHECK(cudaDeviceSynchronize());

        // Full 1,000,000-signature GPU run
        CUDA_CHECK(cudaEventRecord(ev0));
        launch_mcm_kernel(sig_k, d_X, d_y, d_sigs, ds.N, num_sigs, d_mcc, d_bacc, nullptr);
        CUDA_CHECK(cudaEventRecord(ev1));
        CUDA_CHECK(cudaEventSynchronize(ev1));
        float gpu_ms = 0.0f;
        CUDA_CHECK(cudaEventElapsedTime(&gpu_ms, ev0, ev1));

        std::vector<float> h_mcc(num_sigs), h_bacc(num_sigs);
        CUDA_CHECK(cudaMemcpy(h_mcc.data(), d_mcc, sizeof(float) * num_sigs, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h_bacc.data(), d_bacc, sizeof(float) * num_sigs, cudaMemcpyDeviceToHost));

        // Exact GPU vs CPU Parity & CPU 8T / 1T timing
        launch_mcm_kernel(sig_k, d_X, d_y, d_sigs, ds.N, parity_sigs, d_mcc, d_bacc, d_conf);
        CUDA_CHECK(cudaDeviceSynchronize());
        std::vector<int> gpu_conf(parity_sigs * 4);
        CUDA_CHECK(cudaMemcpy(gpu_conf.data(), d_conf, sizeof(int) * parity_sigs * 4, cudaMemcpyDeviceToHost));

        std::vector<float> cpu_mcc(parity_sigs), cpu_bacc(parity_sigs);
        std::vector<int> cpu_conf(parity_sigs * 4);

        double t8_0 = omp_get_wtime();
        #pragma omp parallel for schedule(static) num_threads(8)
        for (int s = 0; s < parity_sigs; ++s) {
            mcm_loocv_knn_cpu_one(X_tumor.data(), y_t_out.data(),
                                  &h_sigs[static_cast<size_t>(s) * sig_k], sig_k, ds.N,
                                  cpu_mcc[s], cpu_bacc[s], &cpu_conf[s * 4]);
        }
        double t8_ms = (omp_get_wtime() - t8_0) * 1000.0;

        int c1_n = std::min(parity_sigs, 1500);
        double t1_0 = omp_get_wtime();
        for (int s = 0; s < c1_n; ++s) {
            float dm, db;
            mcm_loocv_knn_cpu_one(X_tumor.data(), y_t_out.data(),
                                  &h_sigs[static_cast<size_t>(s) * sig_k], sig_k, ds.N,
                                  dm, db, nullptr);
        }
        double t1_ms = (omp_get_wtime() - t1_0) * 1000.0;

        double est_cpu8_ms = t8_ms * (static_cast<double>(num_sigs) / parity_sigs);
        double est_cpu1_ms = t1_ms * (static_cast<double>(num_sigs) / c1_n);

        int conf_mismatches = 0;
        double max_mcc_err = 0.0;
        for (int s = 0; s < parity_sigs; ++s) {
            for (int c = 0; c < 4; ++c) {
                if (gpu_conf[s * 4 + c] != cpu_conf[s * 4 + c]) ++conf_mismatches;
            }
            max_mcc_err = std::max(max_mcc_err, std::fabs(static_cast<double>(h_mcc[s]) - cpu_mcc[s]));
        }

        // Summary stats
        auto bacc_copy = h_bacc;
        std::nth_element(bacc_copy.begin(), bacc_copy.begin() + num_sigs / 2, bacc_copy.end());
        double med_bacc = bacc_copy[num_sigs / 2];
        float best_mcc = *std::max_element(h_mcc.begin(), h_mcc.end());
        float best_bacc = *std::max_element(h_bacc.begin(), h_bacc.end());

        // For k=10: compute Jurisica Lab MCM1 Gene-Inclusion Enrichment in Top-1% signatures!
        if (sig_k == 10) {
            std::vector<int> order(num_sigs);
            std::iota(order.begin(), order.end(), 0);
            int top_n = num_sigs / 100; // top 10,000 signatures (Top-1%)
            std::nth_element(order.begin(), order.begin() + top_n, order.end(),
                             [&](int a, int b) { return h_mcc[a] > h_mcc[b]; });
            std::vector<int> gene_top_cnt(ds.G, 0);
            for (int i = 0; i < top_n; ++i) {
                int s = order[i];
                for (int d = 0; d < sig_k; ++d) {
                    gene_top_cnt[h_sigs[static_cast<size_t>(s) * sig_k + d]]++;
                }
            }
            double expected = static_cast<double>(top_n) * sig_k / ds.G;
            std::vector<int> gorder(ds.G);
            std::iota(gorder.begin(), gorder.end(), 0);
            std::partial_sort(gorder.begin(), gorder.begin() + 12, gorder.end(),
                              [&](int a, int b) { return gene_top_cnt[a] > gene_top_cnt[b]; });
            printf("  [MCM1 Top-1%% Gene-Inclusion Biomarkers (k=10, expected=%.2f hits)]: ", expected);
            for (int r = 0; r < 10; ++r) {
                int g = gorder[r];
                double enrich = gene_top_cnt[g] / expected;
                top_tumor_genes.push_back({ds.genes[g], enrich});
                printf("%s(%.1fx)%s", ds.genes[g].c_str(), enrich, (r < 9 ? ", " : "\n"));
            }
        }

        ScaleBench sb;
        sb.sig_k = sig_k;
        sb.num_sigs = num_sigs;
        sb.gpu_ms = gpu_ms;
        sb.cpu8_ms = est_cpu8_ms;
        sb.cpu1_ms = est_cpu1_ms;
        sb.speedup_8t = est_cpu8_ms / gpu_ms;
        sb.speedup_1t = est_cpu1_ms / gpu_ms;
        sb.sigs_per_sec = (num_sigs / (gpu_ms / 1000.0));
        sb.parity_sigs = parity_sigs;
        sb.parity_conf_mismatches = conf_mismatches;
        sb.parity_max_mcc_err = max_mcc_err;
        sb.best_mcc = best_mcc;
        sb.best_bacc = best_bacc;
        sb.median_bacc = med_bacc;
        scale_results.push_back(sb);

        printf("  k=%2d | 1,000,000 sigs | GPU: %6.1f ms (%.2fM sigs/s) | CPU 8T: %8.1f ms (%5.1fx) | CPU 1T: %9.1f ms (%6.1fx) | Parity: %d mis (max |dMCC|=%.2e) | Best BAcc=%.4f\n",
               sig_k, gpu_ms, sb.sigs_per_sec / 1e6,
               est_cpu8_ms, sb.speedup_8t, est_cpu1_ms, sb.speedup_1t,
               conf_mismatches, max_mcc_err, best_bacc);
    }

    // ------------------------------------------------------------------------
    // Benchmark 2: Hard Clinical Carcinogenesis Endpoint (Landi et al. Primary Endpoint)
    //   Current Smoker (40) vs. Never-Smoker (31) Lung Tissue (N = 71)
    //   Strict Stratified 70% Discovery (N=50) / 30% Blind Held-Out Test (N=21)
    //   Zero data leakage: z-scoring & feature pre-screen computed strictly on Discovery!
    // ------------------------------------------------------------------------
    printf("\n--- Benchmark 2: Blind Held-Out Validation — Current Smoker vs Never-Smoker (N=71) ---\n");
    std::vector<int> smoke_pos, smoke_neg;
    for (int i = 0; i < ds.N; ++i) {
        if (ds.samples[i].smoking.find("Current Smoker") != std::string::npos) smoke_pos.push_back(i);
        else if (ds.samples[i].smoking.find("Never Smoked") != std::string::npos) smoke_neg.push_back(i);
    }
    // Deterministic stratified 70/30 split (28 pos + 22 neg = 50 train; 12 pos + 9 neg = 21 blind test)
    std::vector<int> tr_idx, te_idx;
    std::vector<uint8_t> y_tr, y_te;
    for (size_t i = 0; i < smoke_pos.size(); ++i) {
        if (i % 10 < 7) { tr_idx.push_back(smoke_pos[i]); y_tr.push_back(1); }
        else            { te_idx.push_back(smoke_pos[i]); y_te.push_back(1); }
    }
    for (size_t i = 0; i < smoke_neg.size(); ++i) {
        if (i % 10 < 7) { tr_idx.push_back(smoke_neg[i]); y_tr.push_back(0); }
        else            { te_idx.push_back(smoke_neg[i]); y_te.push_back(0); }
    }
    int N_tr = static_cast<int>(tr_idx.size());
    int N_te = static_cast<int>(te_idx.size());

    std::vector<float> X_tr, tr_means, tr_stds;
    std::vector<uint8_t> y_tr_out;
    extract_cohort_zscored(ds, tr_idx, y_tr, X_tr, y_tr_out, &tr_means, &tr_stds);

    // Apply train-only mean/std to blind held-out test set
    std::vector<float> X_te(static_cast<size_t>(ds.G) * N_te);
    for (int g = 0; g < ds.G; ++g) {
        for (int i = 0; i < N_te; ++i) {
            X_te[static_cast<size_t>(g) * N_te + i] =
                (ds.expr[static_cast<size_t>(g) * ds.N + te_idx[i]] - tr_means[g]) / tr_stds[g];
        }
    }

    // Rank genes on DISCOVERY ONLY by Welch's |t|-statistic
    std::vector<std::pair<double, int>> t_scores(ds.G);
    for (int g = 0; g < ds.G; ++g) {
        double m1 = 0, m0 = 0;
        int n1 = 0, n0 = 0;
        for (int i = 0; i < N_tr; ++i) {
            float v = X_tr[static_cast<size_t>(g) * N_tr + i];
            if (y_tr_out[i]) { m1 += v; ++n1; } else { m0 += v; ++n0; }
        }
        m1 /= n1; m0 /= n0;
        double v1 = 0, v0 = 0;
        for (int i = 0; i < N_tr; ++i) {
            float v = X_tr[static_cast<size_t>(g) * N_tr + i];
            if (y_tr_out[i]) v1 += (v - m1) * (v - m1); else v0 += (v - m0) * (v - m0);
        }
        v1 /= (n1 - 1); v0 /= (n0 - 1);
        double tstat = std::fabs(m1 - m0) / std::sqrt(v1 / n1 + v0 / n0 + 1e-9);
        t_scores[g] = {tstat, g};
    }
    std::sort(t_scores.begin(), t_scores.end(), [](const auto& a, const auto& b) { return a.first > b.first; });

    // Top-150 discovery-screened pool for combinatorial 10-gene MCM1 search (1,000,000 panels!)
    std::vector<int> smoke_pool;
    for (int r = 0; r < 150; ++r) smoke_pool.push_back(t_scores[r].second);

    // Evaluate best single-gene baseline on Discovery + Blind Test
    float sg_bacc = 0, sg_mcc = 0;
    int sg_tp = 0, sg_tn = 0, sg_fp = 0, sg_fn = 0;
    eval_blind_knn(X_tr.data(), y_tr_out.data(), N_tr, X_te.data(), y_te.data(), N_te,
                   {t_scores[0].second}, sg_bacc, sg_mcc, sg_tp, sg_tn, sg_fp, sg_fn);

    // Screen 1,000,000 combinatorial 10-gene panels on Discovery set on GPU!
    float *d_Xtr = nullptr;
    uint8_t *d_ytr = nullptr;
    CUDA_CHECK(cudaMalloc(&d_Xtr, sizeof(float) * X_tr.size()));
    CUDA_CHECK(cudaMalloc(&d_ytr, sizeof(uint8_t) * N_tr));
    CUDA_CHECK(cudaMemcpy(d_Xtr, X_tr.data(), sizeof(float) * X_tr.size(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_ytr, y_tr_out.data(), sizeof(uint8_t) * N_tr, cudaMemcpyHostToDevice));

    auto h_smoke_sigs = generate_random_signatures(num_sigs, 10, smoke_pool, 0xCAFEBABE12345678ULL);
    CUDA_CHECK(cudaMemcpy(d_sigs, h_smoke_sigs.data(), sizeof(int) * h_smoke_sigs.size(), cudaMemcpyHostToDevice));

    CUDA_CHECK(cudaEventRecord(ev0));
    launch_mcm_kernel(10, d_Xtr, d_ytr, d_sigs, N_tr, num_sigs, d_mcc, d_bacc, nullptr);
    CUDA_CHECK(cudaEventRecord(ev1));
    CUDA_CHECK(cudaEventSynchronize(ev1));
    float smoke_gpu_ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&smoke_gpu_ms, ev0, ev1));

    std::vector<float> smoke_mcc(num_sigs), smoke_bacc(num_sigs);
    CUDA_CHECK(cudaMemcpy(smoke_mcc.data(), d_mcc, sizeof(float) * num_sigs, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(smoke_bacc.data(), d_bacc, sizeof(float) * num_sigs, cudaMemcpyDeviceToHost));

    // Build consensus MCM1 biomarker panel from Top-0.1% (1,000 highest-MCC) signatures on Discovery!
    std::vector<int> s_ord(num_sigs);
    std::iota(s_ord.begin(), s_ord.end(), 0);
    int top_k_sigs = 1000;
    std::partial_sort(s_ord.begin(), s_ord.begin() + top_k_sigs, s_ord.end(),
                      [&](int a, int b) { return smoke_mcc[a] > smoke_mcc[b]; });

    std::vector<int> g_freq(ds.G, 0);
    for (int i = 0; i < top_k_sigs; ++i) {
        int s = s_ord[i];
        for (int d = 0; d < 10; ++d) g_freq[h_smoke_sigs[static_cast<size_t>(s) * 10 + d]]++;
    }
    std::vector<int> consensus_genes = smoke_pool;
    std::sort(consensus_genes.begin(), consensus_genes.end(),
              [&](int a, int b) { return g_freq[a] > g_freq[b]; });

    std::vector<int> panel_10(consensus_genes.begin(), consensus_genes.begin() + 10);
    std::vector<int> top_single_panel_10(10);
    for (int d = 0; d < 10; ++d) top_single_panel_10[d] = h_smoke_sigs[static_cast<size_t>(s_ord[0]) * 10 + d];

    // Evaluate: (a) Best single gene, (b) Top-10 Welch t-test genes, (c) Best single MCM1 10-gene sig, (d) MCM1 Consensus 10-gene panel on BLIND TEST
    std::vector<int> welch_10;
    for (int r = 0; r < 10; ++r) welch_10.push_back(t_scores[r].second);

    float w10_bacc, w10_mcc, best10_bacc, best10_mcc, cons10_bacc, cons10_mcc;
    int tp, tn, fp, fn;
    eval_blind_knn(X_tr.data(), y_tr_out.data(), N_tr, X_te.data(), y_te.data(), N_te,
                   welch_10, w10_bacc, w10_mcc, tp, tn, fp, fn);
    eval_blind_knn(X_tr.data(), y_tr_out.data(), N_tr, X_te.data(), y_te.data(), N_te,
                   top_single_panel_10, best10_bacc, best10_mcc, tp, tn, fp, fn);
    eval_blind_knn(X_tr.data(), y_tr_out.data(), N_tr, X_te.data(), y_te.data(), N_te,
                   panel_10, cons10_bacc, cons10_mcc, tp, tn, fp, fn);

    printf("  Screened 1,000,000 10-gene smoking panels on Discovery (N=%d) in %.1f ms on GPU!\n", N_tr, smoke_gpu_ms);
    printf("  Discovery best LOOCV: BAcc=%.4f, MCC=%.4f\n", smoke_bacc[s_ord[0]], smoke_mcc[s_ord[0]]);
    printf("  BLIND Held-Out Test (N=%d patients, 0 leakage):\n", N_te);
    printf("    Best Single Gene (%s):         BAcc = %.4f, MCC = %.4f\n", ds.genes[t_scores[0].second].c_str(), sg_bacc, sg_mcc);
    printf("    Top-10 Univariate Welch t:     BAcc = %.4f, MCC = %.4f\n", w10_bacc, w10_mcc);
    printf("    MCM1 Top Single 10-Gene Sig:   BAcc = %.4f, MCC = %.4f\n", best10_bacc, best10_mcc);
    printf("    MCM1 Consensus 10-Gene Panel:  BAcc = %.4f, MCC = %.4f (TP=%d TN=%d FP=%d FN=%d)\n",
           cons10_bacc, cons10_mcc, tp, tn, fp, fn);
    printf("  MCM1 Consensus Smoking Biomarker Panel (Top-10): ");
    for (int i = 0; i < 10; ++i) {
        printf("%s(%d/1k)%s", ds.genes[panel_10[i]].c_str(), g_freq[panel_10[i]], (i < 9 ? ", " : "\n"));
    }

    // Save JSON report
    std::ofstream jf(out_json);
    jf << std::fixed << std::setprecision(5);
    jf << "{\n";
    jf << "  \"gpu\": \"" << prop.name << "\",\n";
    jf << "  \"G\": " << ds.G << ",\n";
    jf << "  \"N_tumor\": " << ds.N << ",\n";
    jf << "  \"scale_bench\": [\n";
    for (size_t i = 0; i < scale_results.size(); ++i) {
        const auto& s = scale_results[i];
        jf << "    {\n";
        jf << "      \"sig_k\": " << s.sig_k << ",\n";
        jf << "      \"num_sigs\": " << s.num_sigs << ",\n";
        jf << "      \"gpu_ms\": " << s.gpu_ms << ",\n";
        jf << "      \"cpu8_ms\": " << s.cpu8_ms << ",\n";
        jf << "      \"cpu1_ms\": " << s.cpu1_ms << ",\n";
        jf << "      \"speedup_8t\": " << s.speedup_8t << ",\n";
        jf << "      \"speedup_1t\": " << s.speedup_1t << ",\n";
        jf << "      \"sigs_per_sec\": " << s.sigs_per_sec << ",\n";
        jf << "      \"parity_sigs\": " << s.parity_sigs << ",\n";
        jf << "      \"parity_conf_mismatches\": " << s.parity_conf_mismatches << ",\n";
        jf << "      \"parity_max_mcc_err\": " << std::scientific << s.parity_max_mcc_err << std::fixed << ",\n";
        jf << "      \"best_mcc\": " << s.best_mcc << ",\n";
        jf << "      \"best_bacc\": " << s.best_bacc << ",\n";
        jf << "      \"median_bacc\": " << s.median_bacc << "\n";
        jf << "    }" << (i + 1 < scale_results.size() ? "," : "") << "\n";
    }
    jf << "  ],\n";
    jf << "  \"top_tumor_genes\": [";
    for (size_t i = 0; i < top_tumor_genes.size(); ++i) {
        jf << "[\"" << top_tumor_genes[i].first << "\", " << top_tumor_genes[i].second << "]";
        if (i + 1 < top_tumor_genes.size()) jf << ", ";
    }
    jf << "],\n";
    jf << "  \"smoking_blind\": {\n";
    jf << "    \"N_train\": " << N_tr << ",\n";
    jf << "    \"N_test\": " << N_te << ",\n";
    jf << "    \"gpu_ms\": " << smoke_gpu_ms << ",\n";
    jf << "    \"single_gene\": \"" << ds.genes[t_scores[0].second] << "\",\n";
    jf << "    \"single_gene_bacc\": " << sg_bacc << ",\n";
    jf << "    \"single_gene_mcc\": " << sg_mcc << ",\n";
    jf << "    \"welch10_bacc\": " << w10_bacc << ",\n";
    jf << "    \"welch10_mcc\": " << w10_mcc << ",\n";
    jf << "    \"best10_bacc\": " << best10_bacc << ",\n";
    jf << "    \"best10_mcc\": " << best10_mcc << ",\n";
    jf << "    \"consensus10_bacc\": " << cons10_bacc << ",\n";
    jf << "    \"consensus10_mcc\": " << cons10_mcc << ",\n";
    jf << "    \"consensus_genes\": [";
    for (int i = 0; i < 10; ++i) {
        jf << "[\"" << ds.genes[panel_10[i]] << "\", " << g_freq[panel_10[i]] << "]";
        if (i < 9) jf << ", ";
    }
    jf << "]\n";
    jf << "  }\n";
    jf << "}\n";
    jf.close();

    CUDA_CHECK(cudaFree(d_X));
    CUDA_CHECK(cudaFree(d_y));
    CUDA_CHECK(cudaFree(d_mcc));
    CUDA_CHECK(cudaFree(d_bacc));
    CUDA_CHECK(cudaFree(d_conf));
    CUDA_CHECK(cudaFree(d_sigs));
    CUDA_CHECK(cudaFree(d_Xtr));
    CUDA_CHECK(cudaFree(d_ytr));
    CUDA_CHECK(cudaEventDestroy(ev0));
    CUDA_CHECK(cudaEventDestroy(ev1));

    printf("\nSaved benchmark report to %s\n", out_json.c_str());
    return 0;
}
