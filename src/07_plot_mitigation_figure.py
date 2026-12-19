"""Generate Figure 3: Real INEP Booklet Assembly vs. Difficulty-Balanced Anti-Cheating Algorithm (2018-2023)."""
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "grid.linestyle": "--",
})

csv_path = "results/optimal_booklet_evaluation_2018_2023.csv"
if not os.path.exists(csv_path):
    csv_path = "artifacts/file_generation/ttl=63d/intermediate/enem_multi/optimal_booklet_evaluation_2018_2023.csv"
df = pd.read_csv(csv_path)

fig, axes = plt.subplots(1, 3, figsize=(16.8, 5.0), dpi=220)
fig.patch.set_facecolor("white")

years = df["year"].values
x = np.arange(len(years))
w = 0.36

# Panel A: Max |corr(pos, b)| across 4 booklets
ax = axes[0]
ax.bar(x - w/2, df["inep_max_abs_r"], w, label="Real INEP Assembly", color="#E45756", alpha=0.9)
ax.bar(x + w/2, df["opt_max_abs_r"], w, label="Balanced Algorithm (<0.001)", color="#54A24B", alpha=0.9)
ax.set_xticks(x)
ax.set_xticklabels(years)
ax.set_ylabel("Max |corr(position, b)| across 4 booklets", fontsize=9.5)
ax.set_title("A. Difficulty-Position Correlation Eliminated", fontsize=11, fontweight="bold", pad=10)
ax.set_ylim(0, 0.56)
ax.legend(frameon=False, fontsize=9, loc="upper right")
for i, v in enumerate(df["inep_max_abs_r"]):
    ax.text(i - w/2, v + 0.012, f"{v:.2f}", ha="center", va="bottom", fontsize=8, fontweight="bold", color="#A82424")

# Panel B: Anchor-item (b < 1.0) mean position span across booklets
ax = axes[1]
ax.bar(x - w/2, df["inep_anchor_pos_span"], w, label="Real INEP Assembly", color="#E45756", alpha=0.9)
ax.bar(x + w/2, df["opt_anchor_pos_span"], w, label="Balanced Algorithm (<=0.25 pos)", color="#54A24B", alpha=0.9)
ax.set_xticks(x)
ax.set_xticklabels(years)
ax.set_ylabel("Max-Min Mean Position of Anchor Items (positions)", fontsize=9.5)
ax.set_title("B. Easy Anchor Items Equalized Across Colors", fontsize=11, fontweight="bold", pad=10)
ax.set_ylim(0, 38)
ax.legend(frameon=False, fontsize=9, loc="upper left")
for i, v in enumerate(df["inep_anchor_pos_span"]):
    ax.text(i - w/2, v + 0.8, f"{v:.1f}", ha="center", va="bottom", fontsize=8, fontweight="bold", color="#A82424")

# Panel C: Counterfactual 3PL EAP Max-Min Gap (MT 2022 & 2023)
ax = axes[2]
yr_cf = ["MT 2022\n(-85.4% gap)", "MT 2023\n(-84.3% gap)"]
inep_sim = [11.59, 7.91]
opt_sim = [1.69, 1.24]
xc = np.arange(2)
b1 = ax.bar(xc - 0.19, inep_sim, 0.36, label="Real INEP Positions (3PL Sim)", color="#E45756", alpha=0.9)
b2 = ax.bar(xc + 0.19, opt_sim, 0.36, label="Balanced Algorithm (3PL Sim)", color="#54A24B", alpha=0.9)
ax.set_xticks(xc)
ax.set_xticklabels(yr_cf, fontsize=10)
ax.set_ylabel("Max-Min Booklet Gap in 3PL IRT Score (pts)", fontsize=9.5)
ax.set_title("C. Counterfactual 3PL Score Distortion Cut by ~85%", fontsize=11, fontweight="bold", pad=10)
ax.set_ylim(0, 14)
ax.legend(frameon=False, fontsize=8.8, loc="upper right")
for bar in list(b1) + list(b2):
    h = bar.get_height()
    ax.text(bar.get_x() + bar.get_width()/2, h + 0.3, f"{h:.2f} pts", ha="center", va="bottom", fontsize=8.5, fontweight="bold")

fig.suptitle("Policy Solution: Difficulty-Stratified Booklet Assembly Preserves Anti-Cheating Security (0 Collisions) While Cutting 3PL Bias by ~85%",
             fontsize=11.8, fontweight="bold", y=1.02)
plt.tight_layout()

out_fig = "figures/fig3_optimal_booklet_mitigation.png" if os.path.exists("figures") else "artifacts/file_generation/ttl=63d/output/fig3_optimal_booklet_mitigation.png"
plt.savefig(out_fig, dpi=220, bbox_inches="tight")
print("Saved", out_fig)
