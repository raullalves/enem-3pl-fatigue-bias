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

OUT = "results"
df_pos = pd.read_csv(f"{OUT}/panel_position_2018_2023.csv")
df_bk = pd.read_csv(f"{OUT}/panel_booklets_2018_2023.csv")
df_cl = pd.read_csv(f"{OUT}/mt_cliff_2018_2023.csv")

fig, axes = plt.subplots(1, 3, figsize=(17.5, 5.5), dpi=220)
fig.patch.set_facecolor("white")

# ---------------------------------------------------------
# PANEL A: 6-Year Stability of Pure Position Effect (2018-2023)
# ---------------------------------------------------------
ax = axes[0]
years = [2018, 2019, 2020, 2021, 2022, 2023]
colors_area = {"LC": "#E45756", "CH": "#F58518", "MT": "#4C78A8", "CN": "#54A24B"}
markers_area = {"LC": "o", "CH": "s", "MT": "^", "CN": "D"}
labels_area = {"LC": "LC (média -3,93 p.p.)", "CH": "CH (média -3,07 p.p.)",
               "MT": "MT (média -2,31 p.p.)", "CN": "CN (média -1,06 p.p.)"}

for area in ["LC", "CH", "MT", "CN"]:
    sub = df_pos[df_pos["area"] == area].sort_values("year")
    ax.plot(sub["year"], sub["pos30_pp"], marker=markers_area[area], lw=2.2,
            color=colors_area[area], label=labels_area[area])

ax.axhline(0, color="black", lw=0.9)
ax.set_xticks(years)
ax.set_ylabel("Variação no acerto (p.p. por +30 posições)", fontsize=9.5)
ax.set_xlabel("Edição do ENEM", fontsize=9.5)
ax.set_title("A. Efeito de Posição Puro (2018 a 2023)", fontsize=11, fontweight="bold", pad=10)
ax.set_ylim(-6.3, 0.4)
ax.legend(frameon=False, fontsize=8.5, loc="lower left")

# ---------------------------------------------------------
# PANEL B: Non-linear Fatigue Curve in Mathematics (2018-2023)
# ---------------------------------------------------------
ax = axes[1]
g_cl = df_cl.groupby("block5")["delta_pp"].agg(["mean", "min", "max"]).reset_index()
blocks = [1] + g_cl["block5"].tolist()
means = [0.0] + g_cl["mean"].tolist()
mins = [0.0] + g_cl["min"].tolist()
maxs = [0.0] + g_cl["max"].tolist()

x_lbls = ["1-5", "6-10", "11-15", "16-20", "21-25", "26-30", "31-35", "36-40", "41-45"]
ax.fill_between(blocks, mins, maxs, color="#4C78A8", alpha=0.18, label="Faixa min-max (6 anos)")
ax.plot(blocks, means, marker="o", lw=2.5, color="#2B4C7E", label="Média 2018 a 2023")
ax.axhline(0, color="black", lw=0.9)
ax.set_xticks(blocks)
ax.set_xticklabels(x_lbls, fontsize=8.5, rotation=25)
ax.set_xlabel("Posição da questão dentro do bloco de Matemática", fontsize=9.5)
ax.set_ylabel("Acerto relativo ao bloco 1-5 (p.p.)", fontsize=9.5)
ax.set_title("B. Curva de Fadiga em Matemática (Two-Way FE)", fontsize=11, fontweight="bold", pad=10)
ax.set_ylim(-4.5, 0.5)
ax.legend(frameon=False, fontsize=8.8, loc="lower left")

# ---------------------------------------------------------
# PANEL C: Meta-Regression of 24 MT Booklets (2018-2023)
# ---------------------------------------------------------
ax = axes[2]
mt_bk = df_bk[df_bk["area"] == "MT"].copy()
cor_palette = {"AZUL": "#1F77B4", "AMARELA": "#E6AB02", "ROSA": "#D62779", "CINZA": "#6E6E6E"}

for cor, grp in mt_bk.groupby("cor"):
    ax.scatter(grp["corr_pos_b"], grp["tri_adj_vs_base_c"], s=75,
               color=cor_palette.get(cor, "black"), edgecolor="white", lw=0.8,
               label=f"Caderno {cor.title()}", zorder=4)

# Regression line
m, b = np.polyfit(mt_bk["corr_pos_b"], mt_bk["tri_adj_vs_base_c"], 1)
xr = np.linspace(-0.45, 0.52, 50)
ax.plot(xr, m*xr + b, color="#222222", ls="--", lw=1.8, alpha=0.85,
        label=f"Inclinação: +{m:.2f} pts/r (R²=0,54, p=4,9e-5)")

# Annotate 2022 & 2023 extremes
for _, r in mt_bk.iterrows():
    if (r["year"] == 2022 and r["cor"] in ["CINZA", "AZUL"]) or (r["year"] == 2023 and r["cor"] in ["ROSA", "AMARELA"]) or (r["year"] == 2018 and r["cor"] == "AMARELA"):
        dx, dy = (6, 4) if r["corr_pos_b"] < 0.35 else (-48, 6)
        if r["year"] == 2022 and r["cor"] == "CINZA": dx, dy = (-52, -12)
        ax.annotate(f"{r['cor'][:3]} {int(r['year'])%100}", (r["corr_pos_b"], r["tri_adj_vs_base_c"]),
                    xytext=(dx, dy), textcoords="offset points", fontsize=7.8, fontweight="bold", color="#333333")

ax.axhline(0, color="gray", lw=0.8, alpha=0.6)
ax.axvline(0, color="gray", lw=0.8, alpha=0.6)
ax.set_xlabel("corr(Posição, Dificuldade b) do caderno de MT\n(< 0: fáceis no fim | > 0: fáceis no início)", fontsize=9)
ax.set_ylabel("Desvio na Nota TRI MT ajustada pelo Dia 1 (pts)", fontsize=9.5)
ax.set_title("C. 24 Cadernos de MT (2018 a 2023): Placebo de Cor", fontsize=11, fontweight="bold", pad=10)
ax.legend(frameon=False, fontsize=7.8, loc="upper left")

fig.suptitle("Painel ENEM 2018 a 2023 (N = 17.166.930 participantes): Fadiga Progressiva e Viés de Coerência TRI 3PL",
             fontsize=12.5, fontweight="bold", y=1.01)
plt.tight_layout()
out_path = "figures/fig1_panel_2018_2023.png"
plt.savefig(out_path, dpi=220, bbox_inches="tight")
print("Saved", out_path)
