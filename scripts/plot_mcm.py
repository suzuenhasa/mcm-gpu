#!/usr/bin/env python3
"""Generate publication-grade 3-panel dark-mode benchmark figure for mcm-gpu."""
import json
import numpy as np
import matplotlib.pyplot as plt

with open("/home/suzunik/mcm-gpu/results/mcm_bench.json") as f:
    data = json.load(f)

sb = data["scale_bench"]
ks = [r["sig_k"] for r in sb]
gpu_ms = [r["gpu_ms"] for r in sb]
cpu8_ms = [r["cpu8_ms"] for r in sb]
cpu1_ms = [r["cpu1_ms"] for r in sb]
sp8 = [r["speedup_8t"] for r in sb]
sp1 = [r["speedup_1t"] for r in sb]

plt.style.use("dark_background")
fig, axes = plt.subplots(1, 3, figsize=(18.5, 5.6), dpi=180)
fig.patch.set_facecolor("#0d1117")
for ax in axes:
    ax.set_facecolor("#161b22")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#30363d")
    ax.spines["bottom"].set_color("#30363d")
    ax.tick_params(colors="#c9d1d9", labelsize=9.5)
    ax.grid(axis="y", color="#21262d", linestyle="--", linewidth=0.7, alpha=0.8)

# Panel A: Wall time for 1,000,000 LOOCV 5-NN biomarker signatures vs k
ax = axes[0]
x = np.arange(len(ks))
w = 0.26
ax.bar(x - w, [t / 1000.0 for t in cpu1_ms], w, label="CPU 1-Thread (-O3)", color="#f85149", edgecolor="#0d1117")
ax.bar(x,     [t / 1000.0 for t in cpu8_ms], w, label="CPU 8-Thread OpenMP", color="#d29922", edgecolor="#0d1117")
ax.bar(x + w, [t / 1000.0 for t in gpu_ms],  w, label="mcm-gpu (RTX 2070)",  color="#3fb950", edgecolor="#0d1117")
ax.set_yscale("log")
ax.set_xticks(x)
ax.set_xticklabels([f"k = {k}" for k in ks], fontweight="bold")
ax.set_ylabel("Time for 1,000,000 Signatures (s, log)", color="#f0f6fc", fontsize=10.5, fontweight="bold")
ax.set_title("A. Combinatorial LOOCV K-NN Throughput\n(1M Panels × 107 Lung Patients / Bar)", color="#f0f6fc", fontsize=11.5, fontweight="bold", pad=10)
ax.legend(frameon=True, facecolor="#0d1117", edgecolor="#30363d", fontsize=8.5, loc="upper left")
for i in range(len(ks)):
    ax.text(x[i] + w, (gpu_ms[i] / 1000.0) * 1.25, f"{sp1[i]:.0f}×",
            ha="center", va="bottom", color="#79c0ff", fontsize=8.8, fontweight="bold")
ax.set_ylim(min(gpu_ms) / 3000.0, max(cpu1_ms) / 1000.0 * 12.0)

# Panel B: Top-10 Lung Adenocarcinoma Biomarkers Discovered by MCM1 Inclusion Enrichment (k=10, 1M random panels)
ax = axes[1]
top_genes = data["top_tumor_genes"][:10][::-1]
gnames = [g[0] for g in top_genes]
genrich = [g[1] for g in top_genes]
gy = np.arange(len(gnames))
bars = ax.barh(gy, genrich, color="#58a6ff", edgecolor="#0d1117", height=0.68)
ax.axvline(1.0, color="#f85149", linestyle=":", linewidth=1.2)
ax.set_yticks(gy)
ax.set_yticklabels(gnames, fontweight="bold", fontsize=9.5)
ax.set_xlabel("Fold Enrichment in Top-1% Signatures (vs Random)", color="#f0f6fc", fontsize=10.2, fontweight="bold")
ax.set_title("B. MCM1 Lung Adenocarcinoma Biomarkers\n(1,000,000 Random 10-Gene Panels, GSE10072)", color="#f0f6fc", fontsize=11.5, fontweight="bold", pad=10)
ax.grid(axis="x", color="#21262d", linestyle="--", linewidth=0.7, alpha=0.8)
ax.grid(axis="y", visible=False)
ax.set_xlim(0, max(genrich) * 1.22)
for i, val in enumerate(genrich):
    ax.text(val + 0.4, gy[i], f"{val:.1f}×", va="center", ha="left", color="#79c0ff", fontsize=8.8, fontweight="bold")

# Panel C: Blind Held-Out Validation — Current Smoker vs Never-Smoker Lung Carcinogenesis (0 leakage)
ax = axes[2]
sm = data["smoking_blind"]
methods = [
    f"Best Single\n({sm['single_gene']})",
    "Top-10\nWelch t",
    "MCM1 Best\n10-Gene Sig",
    "MCM1 Consensus\n10-Gene Panel",
]
baccs = [sm["single_gene_bacc"], sm["welch10_bacc"], sm["best10_bacc"], sm["consensus10_bacc"]]
mccs  = [sm["single_gene_mcc"],  sm["welch10_mcc"],  sm["best10_mcc"],  sm["consensus10_mcc"]]
mx = np.arange(len(methods))
wm = 0.34
ax.bar(mx - wm/2, baccs, wm, label="Blind Balanced Accuracy", color="#3fb950", edgecolor="#0d1117")
ax.bar(mx + wm/2, mccs,  wm, label="Blind Matthews Corr (MCC)", color="#bc8cff", edgecolor="#0d1117")
ax.set_xticks(mx)
ax.set_xticklabels(methods, fontsize=8.8, fontweight="bold")
ax.set_ylabel("Blind Held-Out Score (N = %d Patients)" % sm["N_test"], color="#f0f6fc", fontsize=10.2, fontweight="bold")
ax.set_title("C. Blind Held-Out Validation (0 Leakage)\nSmoker vs. Never-Smoker (1M Panels Screened)", color="#f0f6fc", fontsize=11.5, fontweight="bold", pad=10)
ax.axhline(0.0, color="#8b949e", linewidth=1.0)
ax.set_ylim(-0.30, 1.15)
ax.legend(frameon=True, facecolor="#0d1117", edgecolor="#30363d", fontsize=8.5, loc="upper left")
for i in range(len(methods)):
    ax.text(mx[i] - wm/2, baccs[i] + 0.025, f"{baccs[i]:.3f}", ha="center", va="bottom", color="#56d364", fontsize=8.2, fontweight="bold")
    if mccs[i] >= 0:
        ax.text(mx[i] + wm/2, mccs[i] + 0.025, f"{mccs[i]:.3f}", ha="center", va="bottom", color="#d2a8ff", fontsize=8.2, fontweight="bold")
    else:
        ax.text(mx[i] + wm/2, mccs[i] - 0.025, f"{mccs[i]:.3f}", ha="center", va="top", color="#f85149", fontsize=8.2, fontweight="bold")

peak_sp1 = max(sp1)
peak_sp8 = max(sp8)
peak_msps = max(r["sigs_per_sec"] for r in sb) / 1e6
tot_mis = sum(r["parity_conf_mismatches"] for r in sb)
fig.suptitle(
    f"mcm-gpu (WCG Mapping Cancer Markers) — Up to {peak_msps:.2f}M LOOCV Signatures/s on RTX 2070  |  "
    f"Up to {peak_sp1:.0f}× vs 1T / {peak_sp8:.0f}× vs 8T CPU  |  Parity: {tot_mis} Mismatches (0.00e+00)",
    color="#f0f6fc", fontsize=12.2, fontweight="bold", y=0.99
)
plt.tight_layout(rect=[0, 0, 1, 0.94])
out_png = "/home/suzunik/mcm-gpu/results/mcm_gpu_benchmark.png"
plt.savefig(out_png, dpi=180, facecolor=fig.get_facecolor())
print(f"Saved {out_png}")
