> [!WARNING]
> **Experimental GPU Acceleration Demo — Not a Source of Truth**
>
> This repository is a **research prototype and proof-of-concept demonstrating GPU/CUDA speedup potential**. It has **not** been formally validated for clinical, diagnostic, operational, or production scientific use — please **do not** use it as a sole source of truth or for medical, clinical, or mission-critical decisions.
>
> I'd love to explore **independent validation, edge-case testing, and comparisons against reference CPU pipelines** — if you're a domain expert or researcher interested in verifying or extending these results, please open an issue or PR!

# mcm-gpu

**Zero-dependency CUDA C++17 engine for World Community Grid's *Mapping Cancer Markers* (MCM1) Combinatorial Multi-Gene Biomarker Signature Search.**

![mcm-gpu Benchmark](results/mcm_gpu_benchmark.png)

## Why This Exists
**World Community Grid — *Mapping Cancer Markers* (MCM1)** (Jurisica Lab, Krembil Research Institute) is one of the largest biomedical volunteer computing projects still running **100% on CPU** — searching across millions to billions of fixed-size $k$-gene cancer biomarker combinations via Leave-One-Out Cross-Validation (LOOCV) $K$-Nearest Neighbors ($K$-NN) classification and gene-inclusion enrichment.

`mcm-gpu` accelerates the exact LOOCV $K$-NN combinatorial biomarker search on a single desktop GPU with zero external dependencies (0 compiler warnings):
- **1 CUDA Block (`128` threads) = 1 complete $k$-gene biomarker signature:** Thread $i$ owns query patient $i$'s expression vector `my_x[0..k-1]` and top-$K$ ($K=5$) nearest-neighbor heap **100% in FP32 registers** (zero local-memory spills).
- **100% Shared-Memory Hardware Broadcast:** The $k \times N$ signature submatrix `sX[k][N]` loads coalesced into SMEM (`2.5–10 KB`), and all 128 threads read the exact same `sX[d][j]` simultaneously across $j = 0 \dots N-1$ with **zero bank conflicts**.
- **Warp-Shuffle Reduction:** Exact `TP / TN / FP / FN` confusion counts reduce in 3 cycles via `__shfl_down_sync` to exact **Balanced Accuracy** and **Matthews Correlation Coefficient (MCC)**.

## Real Human Lung Cancer Benchmark (`GSE10072`, Landi et al. *PLoS ONE*)
Evaluated **5,000,000 full LOOCV 5-NN multi-gene cancer biomarker signatures** across **13,060 unique human HGNC genes** in real human lung adenocarcinoma vs. normal tissue (`N = 107`: 58 tumors, 49 normals) + **1,000,000 panels** on strict 70/30 blind held-out smoking carcinogenesis (`N = 71`: 40 current smokers vs. 31 never-smokers):

| Signature Size $k$ | Signatures Evaluated | `mcm-gpu` (RTX 2070) | Throughput | CPU 8T OpenMP (`-O3`) | CPU 1T (`-O3`) | Speedup (8T / 1T) | GPU-CPU Parity (`10k` sigs = `1.07M` LOOCV preds) |
| :---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| **$k = 5$** | 1,000,000 | **182.2 ms** | **5.49M sigs/s** | 18,978.0 ms | 105,177.1 ms | **104.1× / 577.1×** | **0 mismatches** (`max \|ΔMCC\| = 0.00e+00`) |
| **$k = 10$** | 1,000,000 | **182.0 ms** | **5.49M sigs/s** | 27,654.7 ms | 144,785.0 ms | **151.9× / 795.3×** | **0 mismatches** (`max \|ΔMCC\| = 0.00e+00`) |
| **$k = 15$** | 1,000,000 | **222.3 ms** | **4.50M sigs/s** | 39,071.1 ms | 208,646.0 ms | **175.7× / 938.4×** | **0 mismatches** (`max \|ΔMCC\| = 0.00e+00`) |
| **$k = 20$** | 1,000,000 | **312.9 ms** | **3.20M sigs/s** | 64,873.4 ms | 249,109.5 ms | **207.4× / 796.2×** | **0 mismatches** (`max \|ΔMCC\| = 0.00e+00`) |
| **Total** | **4,000,000** | **0.899 s** | **4.45M sigs/s** | **150.58 s** | **707.72 s** | **167.4× / 786.9×** | **0 / 4.28M mismatches (100% bit-exact)** |

### Real Biological Highlights
- **MCM1 Gene-Inclusion Discovery (`k = 10`, 1,000,000 random panels across 13,060 genes):** Canonical lung adenocarcinoma tumor-suppressor and vascular/epithelial remodeling genes jumped **15×–24× above random expectation** in the Top-1% signatures: **`DUOX1` (23.9×)**, **`AGTR1` (22.5×)**, **`VWF` (20.2×)**, **`CDH5` (20.2×)**, **`CD36` (19.3×)**, **`EDNRB` (16.6×)**, **`PECAM1` (16.3×)**.
- **Strict 70/30 Blind Held-Out Validation (Current Smoker vs. Never-Smoker, 0 Leakage):** Screened **1,000,000 10-gene panels in 50.4 ms** on Discovery (`N = 50`). On the completely untouched blind test cohort (`N = 21`), the best single gene (`ST5`) collapsed to `BAcc = 0.417` (`MCC = -0.167`), while the **MCM1 Consensus 10-Gene Panel** jumped to **`BAcc = 0.722` (`MCC = +0.440`)** — surfacing **`CYP1B1`** (`305/1,000` top signatures), the canonical aryl-hydrocarbon-receptor cigarette-smoke carcinogen enzyme from Landi et al. (*PLoS ONE* 2008).

## Build & Run
```bash
# Uses the compact GSE10072 binary matrix from grn-gpu/scripts/prep_gse10072.py
make ARCH=sm_75
./mcm-gpu --data /path/to/gse10072_data --sigs 1000000 --parity-sigs 10000
python3 scripts/plot_mcm.py
```

## License
MIT
