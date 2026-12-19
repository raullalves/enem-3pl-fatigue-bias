import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

BASE = "results"

df_all = pd.read_csv(f"{BASE}/agg_overall_2023.csv")
df_q = pd.read_csv(f"{BASE}/agg_by_quintile_2023.csv")

# Filter out abandoned items (IN_ITEM_ABAN == 1) and LC foreign language items (pos 1..5)
def clean_df(df):
    d = df[df["IN_ITEM_ABAN"] == 0].copy()
    d = d[~((d["SG_AREA"] == "LC") & (d["pos_in_block"] <= 5))].copy()
    d["acc_pp"] = d["acc_rate"] * 100.0
    d["blank_pp"] = d["blank_rate"] * 100.0
    d["pos10"] = d["pos_in_block"] / 10.0  # effect per +10 positions
    d["pos30"] = d["pos_in_block"] / 30.0  # effect per +30 positions (early vs late)
    d["pos_sq"] = d["pos10"] ** 2
    d["prev_words_100"] = d["prev_word_count"] / 100.0
    d["prev5_words_100"] = d["prev5_mean_words"] / 100.0
    d["prev10_words_100"] = d["prev10_mean_words"] / 100.0
    d["cum_words_1000"] = d["cum_words_before"] / 1000.0
    return d

all_c = clean_df(df_all)
q_c = clean_df(df_q)

print("==================================================================")
print("1. PURE POSITION EFFECT (Two-Way FE: Item FE + Booklet Color FE)")
print("   Dependent variable: Accuracy in percentage points (p.p.)")
print("==================================================================")
for area in ["LC", "CH", "CN", "MT"]:
    sub = all_c[all_c["SG_AREA"] == area].copy()
    m = smf.ols("acc_pp ~ pos30 + C(CO_ITEM) + C(CO_PROVA)", data=sub).fit(
        cov_type="cluster", cov_kwds={"groups": sub["CO_ITEM"]}
    )
    mb = smf.ols("blank_pp ~ pos30 + C(CO_ITEM) + C(CO_PROVA)", data=sub).fit(
        cov_type="cluster", cov_kwds={"groups": sub["CO_ITEM"]}
    )
    # Also quadratic check
    mq = smf.ols("acc_pp ~ pos10 + pos_sq + C(CO_ITEM) + C(CO_PROVA)", data=sub).fit(
        cov_type="cluster", cov_kwds={"groups": sub["CO_ITEM"]}
    )
    print(f"\n[{area}] N_obs={len(sub)} ({sub['CO_ITEM'].nunique()} valid items x 4 booklets):")
    print(f"  Accuracy per +30 pos: {m.params['pos30']:+.3f} p.p. (SE={m.bse['pos30']:.3f}, t={m.tvalues['pos30']:.2f}, p={m.pvalues['pos30']:.4g})")
    print(f"  Blank rate per +30 pos: {mb.params['blank_pp' if 'blank_pp' in mb.params else 'pos30']:+.3f} p.p. (SE={mb.bse['pos30']:.3f}, t={mb.tvalues['pos30']:.2f}, p={mb.pvalues['pos30']:.4g})")
    print(f"  Quadratic (pos10, pos10^2): b1={mq.params['pos10']:+.3f} (p={mq.pvalues['pos10']:.3g}), b2={mq.params['pos_sq']:+.3f} (p={mq.pvalues['pos_sq']:.3g})")

# Pooled across all 4 areas
m_pool = smf.ols("acc_pp ~ pos30 + C(CO_ITEM) + C(CO_PROVA)", data=all_c).fit(
    cov_type="cluster", cov_kwds={"groups": all_c["CO_ITEM"]}
)
print(f"\n[POOLED ALL 4 AREAS] N_obs={len(all_c)} ({all_c['CO_ITEM'].nunique()} items):")
print(f"  Accuracy per +30 pos: {m_pool.params['pos30']:+.3f} p.p. (SE={m_pool.bse['pos30']:.3f}, t={m_pool.tvalues['pos30']:.2f}, p={m_pool.pvalues['pos30']:.4g})")

print("\n==================================================================")
print("2. 'VALLEY OF DEATH': POSITION EFFECT BY EXOGENOUS ABILITY QUINTILE")
print("   (Quintiles defined by OTHER-DAY TRI score; Two-Way FE within each quintile)")
print("==================================================================")
for area in ["LC", "CH", "CN", "MT"]:
    print(f"\n--- {area} (Accuracy change in p.p. per +30 positions) ---")
    for q in [1, 2, 3, 4, 5]:
        sub = q_c[(q_c["SG_AREA"] == area) & (q_c["quintile"] == q)].copy()
        m = smf.ols("acc_pp ~ pos30 + C(CO_ITEM) + C(CO_PROVA)", data=sub).fit(
            cov_type="cluster", cov_kwds={"groups": sub["CO_ITEM"]}
        )
        mean_acc = sub["acc_pp"].mean()
        mean_oth = sub["mean_other_ab"].mean()
        print(f"  Q{q} (Other-day mean={mean_oth:5.1f}, Mean Acc={mean_acc:5.1f}%): {m.params['pos30']:+.3f} p.p. (SE={m.bse['pos30']:.3f}, t={m.tvalues['pos30']:+.2f}, p={m.pvalues['pos30']:.4g})")

print("\n==================================================================")
print("3. TASK-SWITCHING / IMMEDIATE PRECEDING ITEM (q-1) ON BOUNDARY ITEMS")
print("   (Restricted to items with >1 distinct prev_item across booklets)")
print("   Two-Way FE (Item FE + Booklet FE) + controlling for pos_in_block")
print("==================================================================")
# Identify boundary items (items that have >1 distinct prev_item across the 4 booklets)
prev_counts = all_c.groupby("CO_ITEM")["prev_item"].nunique()
boundary_items = prev_counts[prev_counts > 1].index
bnd = all_c[all_c["CO_ITEM"].isin(boundary_items) & all_c["prev_word_count"].notna() & all_c["prev_b"].notna()].copy()
bnd["calc_switch"] = (bnd["has_calc"] != bnd["prev_has_calc"]).astype(int)
bnd["text_to_calc"] = ((bnd["has_calc"] == 1) & (bnd["prev_has_calc"] == 0)).astype(int)

print(f"Total boundary item-booklet obs (pooled): {len(bnd)} ({bnd['CO_ITEM'].nunique()} items)")
m_prev_pool = smf.ols(
    "acc_pp ~ pos30 + prev_words_100 + prev_b + prev_has_image + C(CO_ITEM) + C(CO_PROVA)",
    data=bnd
).fit(cov_type="cluster", cov_kwds={"groups": bnd["CO_ITEM"]})
for var in ["pos30", "prev_words_100", "prev_b", "prev_has_image"]:
    print(f"  [POOLED] {var:16s}: {m_prev_pool.params[var]:+.4f} p.p. (SE={m_prev_pool.bse[var]:.4f}, t={m_prev_pool.tvalues[var]:+.2f}, p={m_prev_pool.pvalues[var]:.4g})")

for area in ["LC", "CH", "CN", "MT"]:
    sub = bnd[bnd["SG_AREA"] == area]
    if len(sub) < 20:
        continue
    m = smf.ols("acc_pp ~ pos30 + prev_words_100 + prev_b + prev_has_image + C(CO_ITEM) + C(CO_PROVA)", data=sub).fit(
        cov_type="cluster", cov_kwds={"groups": sub["CO_ITEM"]}
    )
    print(f"\n  [{area}] (N_items={sub['CO_ITEM'].nunique()}):")
    for var in ["pos30", "prev_words_100", "prev_b", "prev_has_image"]:
        print(f"    {var:16s}: {m.params[var]:+.4f} p.p. (SE={m.bse[var]:.4f}, t={m.tvalues[var]:+.2f}, p={m.pvalues[var]:.4g})")

# Specifically test text -> calc switch in Day 2 (CN + MT)
bnd_d2 = bnd[bnd["SG_AREA"].isin(["CN", "MT"])].copy()
m_sw = smf.ols("acc_pp ~ pos30 + text_to_calc + prev_words_100 + prev_b + C(CO_ITEM) + C(CO_PROVA)", data=bnd_d2).fit(
    cov_type="cluster", cov_kwds={"groups": bnd_d2["CO_ITEM"]}
)
print(f"\n  [Day 2 CN+MT text_to_calc switch] N_items={bnd_d2['CO_ITEM'].nunique()}:")
for var in ["pos30", "text_to_calc", "prev_words_100", "prev_b"]:
    print(f"    {var:16s}: {m_sw.params[var]:+.4f} p.p. (SE={m_sw.bse[var]:.4f}, t={m_sw.tvalues[var]:+.2f}, p={m_sw.pvalues[var]:.4g})")

print("\n==================================================================")
print("4. PRECEDING BLOCK COGNITIVE LOAD (Rolling 5 & 10 items + Cum Words)")
print("   Controlling for Item FE + Booklet FE + Linear & Quadratic Position")
print("==================================================================")
for w_label, cols in [
    ("Rolling 5 items", ["prev5_words_100", "prev5_mean_b", "prev5_frac_image"]),
    ("Rolling 10 items", ["prev10_words_100", "prev10_mean_b", "prev10_frac_image"]),
    ("Cumulative words (per +1000 words before item)", ["cum_words_1000"]),
]:
    print(f"\n--- {w_label} ---")
    for area_name, sub in [("POOLED", all_c)] + [(a, all_c[all_c["SG_AREA"] == a]) for a in ["LC", "CH", "CN", "MT"]]:
        sub_v = sub.dropna(subset=cols).copy()
        rhs = " + ".join(["pos10", "pos_sq"] + cols + ["C(CO_ITEM)", "C(CO_PROVA)"])
        m = smf.ols(f"acc_pp ~ {rhs}", data=sub_v).fit(
            cov_type="cluster", cov_kwds={"groups": sub_v["CO_ITEM"]}
        )
        parts = [f"{c}={m.params[c]:+.3f} (p={m.pvalues[c]:.3g})" for c in cols]
        print(f"  [{area_name:6s}] " + " | ".join(parts))

print("\n==================================================================")
print("5. DISTRIBUTION OF WITHIN-ITEM MAX-MIN ACCURACY SWINGS ACROSS BOOKLETS")
print("   (After removing booklet-level mean shift via Booklet FE)")
print("==================================================================")
# Compute residualized accuracy (removing booklet mean difference)
for area in ["LC", "CH", "CN", "MT"]:
    sub = all_c[all_c["SG_AREA"] == area].copy()
    # Subtract booklet mean accuracy
    sub["acc_demeaned_booklet"] = sub["acc_pp"] - sub.groupby("CO_PROVA")["acc_pp"].transform("mean")
    g = sub.groupby("CO_ITEM").agg(
        swing=("acc_demeaned_booklet", lambda x: x.max() - x.min()),
        raw_swing=("acc_pp", lambda x: x.max() - x.min()),
        pos_span=("pos_in_block", lambda x: x.max() - x.min()),
        early_acc=("acc_demeaned_booklet", lambda x: x.iloc[np.argmin(sub.loc[x.index, "pos_in_block"].values)]),
        late_acc=("acc_demeaned_booklet", lambda x: x.iloc[np.argmax(sub.loc[x.index, "pos_in_block"].values)]),
    )
    g["late_minus_early"] = g["late_acc"] - g["early_acc"]
    print(f"\n[{area}] Within-item swing across 4 booklets (booklet-FE adjusted):")
    print(f"  Mean max-min swing: {g['swing'].mean():.2f} p.p. | Median: {g['swing'].median():.2f} p.p. | Max: {g['swing'].max():.2f} p.p.")
    print(f"  Items with swing >= 3.0 p.p.: {(g['swing'] >= 3.0).sum()}/{len(g)} | >= 5.0 p.p.: {(g['swing'] >= 5.0).sum()}/{len(g)}")
    print(f"  Mean (Late pos - Early pos): {g['late_minus_early'].mean():+.2f} p.p. | % of items where Late < Early: {(g['late_minus_early'] < 0).mean()*100:.1f}%")
    # Show top 3 items with largest late-minus-early drop
    top3 = g.sort_values("late_minus_early").head(3)
    for item_id, row in top3.iterrows():
        print(f"    Top drop CO_ITEM={item_id}: late-early={row['late_minus_early']:+.2f} p.p. (pos_span={int(row['pos_span'])})")
