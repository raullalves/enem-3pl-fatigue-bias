import time
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

YEARS_CONFIG = [
    (2018, "data"),
    (2019, "data"),
    (2020, "data"),
    (2021, "data"),
    (2022, "data"),
    (2023, "data"),
]

USECOLS = [
    "CO_PROVA_LC", "CO_PROVA_CH", "CO_PROVA_CN", "CO_PROVA_MT",
    "NU_NOTA_LC", "NU_NOTA_CH", "NU_NOTA_CN", "NU_NOTA_MT",
    "TX_RESPOSTAS_LC", "TX_RESPOSTAS_CH", "TX_RESPOSTAS_CN", "TX_RESPOSTAS_MT",
]

def fast_ols_booklet(y, codes_arr, base_code, other_codes, covs_list):
    """Exact OLS via normal equations (X'X)^-1 X'y in <0.1s even on 4M rows."""
    n = len(y)
    cols = [np.ones(n, dtype=np.float64)]
    for c in other_codes:
        cols.append((codes_arr == c).astype(np.float64))
    for cov in covs_list:
        cols.append(cov.astype(np.float64))
    X = np.column_stack(cols)
    beta = np.linalg.solve(X.T @ X, X.T @ y.astype(np.float64))
    # Return dict code -> coef (relative to base_code)
    out = {base_code: 0.0}
    for i, c in enumerate(other_codes):
        out[c] = float(beta[1 + i])
    return out

panel_booklet_rows = []
panel_pos_rows = []
mt_cliff_rows = []
total_n_all_years = 0

t0_global = time.time()

for year, folder in YEARS_CONFIG:
    ty = time.time()
    itens = pd.read_csv(f"{folder}/ITENS_PROVA_{year}.csv", sep=";", encoding="latin1")
    p_zip = f"{folder}/PARTICIPANTES_{year}.zip"
    
    peek = pd.read_csv(p_zip, usecols=USECOLS[:4], nrows=100_000)
    REG = {}
    for area in ["LC", "CH", "CN", "MT"]:
        top4 = peek[f"CO_PROVA_{area}"].value_counts().head(4).index.astype(int).tolist()
        top4.sort()
        REG[area] = top4
    
    bmeta = {}
    meta_dfs = []
    for area in ["LC", "CH", "CN", "MT"]:
        po = {'LC': 1, 'CH': 46, 'CN': 91, 'MT': 136}[area]
        for code in REG[area]:
            sub = itens[itens["CO_PROVA"] == code].copy()
            if area == "LC":
                sub = sub[sub["TP_LINGUA"].isna() | (sub["TP_LINGUA"] == 0)]
            sub = sub.sort_values("CO_POSICAO").drop_duplicates("CO_POSICAO").reset_index(drop=True)
            sub["pos_in_block"] = sub["CO_POSICAO"] - po + 1
            gab_str = "".join(sub["TX_GABARITO"].fillna("X").astype(str).tolist())
            vmask = (sub["IN_ITEM_ABAN"].fillna(0).values == 0)
            cor = str(sub["TX_COR"].iloc[0]).strip().upper()
            if "AZUL" in cor: cor = "AZUL"
            elif "AMAREL" in cor: cor = "AMARELA"
            elif "ROSA" in cor: cor = "ROSA"
            elif "BRANC" in cor: cor = "BRANCA"
            elif "CINZ" in cor: cor = "CINZA"
            bmeta[(area, code)] = {
                "gab": np.frombuffer(gab_str.encode("ascii", errors="replace"), dtype=np.uint8),
                "vmask": vmask,
                "cor": cor,
            }
            sub["TX_COR_NORM"] = cor
            meta_dfs.append(sub[["SG_AREA", "CO_PROVA", "CO_POSICAO", "CO_ITEM", "IN_ITEM_ABAN", "NU_PARAM_A", "NU_PARAM_B", "NU_PARAM_C", "pos_in_block", "TX_COR_NORM"]])
    df_meta = pd.concat(meta_dfs, ignore_index=True)
    
    cn_all = {(a, c): 0 for a in REG for c in REG[a]}
    cc_all = {(a, c): np.zeros(45, dtype=np.int64) for a in REG for c in REG[a]}
    cb_all = {(a, c): np.zeros(45, dtype=np.int64) for a in REG for c in REG[a]}
    DOT, STAR = ord("."), ord("*")
    ind_chunks = []
    
    for ch in pd.read_csv(p_zip, usecols=USECOLS, chunksize=500_000):
        m = (
            ch["CO_PROVA_LC"].isin(REG["LC"]) & ch["CO_PROVA_CH"].isin(REG["CH"]) &
            ch["CO_PROVA_CN"].isin(REG["CN"]) & ch["CO_PROVA_MT"].isin(REG["MT"]) &
            (ch["NU_NOTA_LC"] > 0) & (ch["NU_NOTA_CH"] > 0) &
            (ch["NU_NOTA_CN"] > 0) & (ch["NU_NOTA_MT"] > 0)
        )
        sub = ch.loc[m].copy()
        if len(sub) == 0:
            continue
        for area in ["LC", "CH", "CN", "MT"]:
            hits = np.zeros(len(sub), dtype=np.int16)
            pv = sub[f"CO_PROVA_{area}"].values
            rv = sub[f"TX_RESPOSTAS_{area}"].astype(str).values
            for code in REG[area]:
                mc = (pv == code)
                if not np.any(mc):
                    continue
                gab = bmeta[(area, code)]["gab"]
                vm = bmeta[(area, code)]["vmask"]
                strs = rv[mc]
                if area == "LC":
                    ok = np.array([len(s) in (45, 50) for s in strs])
                    if not np.any(ok):
                        continue
                    strs_ok = [s[-40:] for s in strs[ok]]
                    arr = np.frombuffer("".join(strs_ok).encode("ascii", errors="replace"), dtype=np.uint8).reshape(len(strs_ok), 40)
                    corr_mat = (arr == gab[5:])
                    cn_all[(area, code)] += len(strs_ok)
                    cc_all[(area, code)][5:] += corr_mat.sum(axis=0)
                    cb_all[(area, code)][5:] += ((arr == DOT) | (arr == STAR)).sum(axis=0)
                    idx = np.where(mc)[0][ok]
                    hits[idx] = (corr_mat & vm[5:]).sum(axis=1)
                else:
                    ok = np.array([len(s) == 45 for s in strs])
                    if not np.any(ok):
                        continue
                    strs_ok = strs[ok]
                    arr = np.frombuffer("".join(strs_ok).encode("ascii", errors="replace"), dtype=np.uint8).reshape(len(strs_ok), 45)
                    corr_mat = (arr == gab)
                    cn_all[(area, code)] += len(strs_ok)
                    cc_all[(area, code)] += corr_mat.sum(axis=0)
                    cb_all[(area, code)] += ((arr == DOT) | (arr == STAR)).sum(axis=0)
                    idx = np.where(mc)[0][ok]
                    hits[idx] = (corr_mat & vm).sum(axis=1)
            sub[f"HITS_{area}"] = hits
        ind_chunks.append(sub[[
            "CO_PROVA_LC", "CO_PROVA_CH", "CO_PROVA_CN", "CO_PROVA_MT",
            "NU_NOTA_LC", "NU_NOTA_CH", "NU_NOTA_CN", "NU_NOTA_MT",
            "HITS_LC", "HITS_CH", "HITS_CN", "HITS_MT"
        ]])
    
    df_ind = pd.concat(ind_chunks, ignore_index=True)
    n_y = len(df_ind)
    total_n_all_years += n_y
    
    # Item-level dataset
    rows_i = []
    for area in ["LC", "CH", "CN", "MT"]:
        po = {'LC': 1, 'CH': 46, 'CN': 91, 'MT': 136}[area]
        for code in REG[area]:
            n = cn_all[(area, code)]
            cc = cc_all[(area, code)]
            cb = cb_all[(area, code)]
            for idx in range(45):
                rows_i.append({
                    "SG_AREA": area, "CO_PROVA": code, "CO_POSICAO": po + idx,
                    "N": n, "acc_pp": cc[idx] / n * 100.0, "blank_pp": cb[idx] / n * 100.0
                })
    df_i = pd.DataFrame(rows_i).merge(df_meta, on=["SG_AREA", "CO_PROVA", "CO_POSICAO"], how="left")
    df_i_clean = df_i[(df_i["IN_ITEM_ABAN"] == 0) & ~((df_i["SG_AREA"] == "LC") & (df_i["pos_in_block"] <= 5))].copy()
    df_i_clean["pos30"] = df_i_clean["pos_in_block"] / 30.0
    p_clip = np.clip(df_i_clean["acc_pp"] / 100.0, 0.01, 0.99)
    df_i_clean["acc_logit"] = np.log(p_clip / (1.0 - p_clip))
    
    for area in ["LC", "CH", "CN", "MT"]:
        sub = df_i_clean[df_i_clean["SG_AREA"] == area].dropna(subset=["NU_PARAM_B"]).copy()
        sub["b_c"] = sub["NU_PARAM_B"] - sub["NU_PARAM_B"].mean()
        m_lin = smf.ols("acc_pp ~ pos30 + C(CO_ITEM) + C(CO_PROVA)", data=sub).fit(cov_type="cluster", cov_kwds={"groups": sub["CO_ITEM"]})
        m_log = smf.ols("acc_logit ~ pos30 + C(CO_ITEM) + C(CO_PROVA)", data=sub).fit(cov_type="cluster", cov_kwds={"groups": sub["CO_ITEM"]})
        m_int = smf.ols("acc_pp ~ pos30 + pos30:b_c + C(CO_ITEM) + C(CO_PROVA)", data=sub).fit(cov_type="cluster", cov_kwds={"groups": sub["CO_ITEM"]})
        panel_pos_rows.append({
            "year": year, "area": area, "N_students": n_y, "N_items": sub["CO_ITEM"].nunique(),
            "pos30_pp": m_lin.params["pos30"], "pos30_se": m_lin.bse["pos30"], "pos30_p": m_lin.pvalues["pos30"],
            "pos30_logit": m_log.params["pos30"], "pos30_logit_p": m_log.pvalues["pos30"],
            "int_pos_b": m_int.params["pos30:b_c"], "int_pos_b_p": m_int.pvalues["pos30:b_c"],
        })
    
    # MT non-linear block-of-5 profile
    mt_sub = df_i_clean[df_i_clean["SG_AREA"] == "MT"].copy()
    mt_sub["block5"] = ((mt_sub["pos_in_block"] - 1) // 5) + 1
    m_cl = smf.ols("acc_pp ~ C(block5, Treatment(reference=1)) + C(CO_ITEM) + C(CO_PROVA)", data=mt_sub).fit(
        cov_type="cluster", cov_kwds={"groups": mt_sub["CO_ITEM"]}
    )
    for b5 in range(2, 10):
        k = f"C(block5, Treatment(reference=1))[T.{b5}]"
        mt_cliff_rows.append({"year": year, "block5": b5, "delta_pp": m_cl.params.get(k, np.nan)})
    
    # Fast exact OLS on ALL N participants for booklet TRI effects
    for area, ocols in [("LC", ["NU_NOTA_CN", "NU_NOTA_MT"]), ("CH", ["NU_NOTA_CN", "NU_NOTA_MT"]),
                        ("CN", ["NU_NOTA_LC", "NU_NOTA_CH"]), ("MT", ["NU_NOTA_LC", "NU_NOTA_CH"])]:
        base_c = REG[area][0]
        other_cs = REG[area][1:]
        y_tri = df_ind[f"NU_NOTA_{area}"].values
        y_hits = df_ind[f"HITS_{area}"].values
        c_arr = df_ind[f"CO_PROVA_{area}"].values
        o1 = df_ind[ocols[0]].values
        o2 = df_ind[ocols[1]].values
        oth_avg = (o1 + o2) / 2.0
        
        b_tri_adj = fast_ols_booklet(y_tri, c_arr, base_c, other_cs, [o1, o2])
        b_tri_coh = fast_ols_booklet(y_tri, c_arr, base_c, other_cs, [o1, o2, y_hits])
        b_hits_adj = fast_ols_booklet(y_hits, c_arr, base_c, other_cs, [o1, o2])
        
        q05, q95 = np.quantile(y_hits, [0.05, 0.95])
        mt_mask = (y_hits >= q05) & (y_hits <= q95)
        b_tri_trim = fast_ols_booklet(y_tri[mt_mask], c_arr[mt_mask], base_c, other_cs, [o1[mt_mask], o2[mt_mask]])
        
        for code in REG[area]:
            sub_m = df_i_clean[(df_i_clean["SG_AREA"] == area) & (df_i_clean["CO_PROVA"] == code)].dropna(subset=["NU_PARAM_B"])
            r_pos_b = float(np.corrcoef(sub_m["pos_in_block"], sub_m["NU_PARAM_B"])[0, 1])
            cor = bmeta[(area, code)]["cor"]
            mc = (c_arr == code)
            panel_booklet_rows.append({
                "year": year, "area": area, "co_prova": code, "cor": cor,
                "N_booklet": int(mc.sum()),
                "corr_pos_b": r_pos_b,
                "mean_tri": float(np.mean(y_tri[mc])),
                "median_tri": float(np.median(y_tri[mc])),
                "mean_other_tri": float(np.mean(oth_avg[mc])),
                "median_other_tri": float(np.median(oth_avg[mc])),
                "mean_hits": float(np.mean(y_hits[mc])),
                "pct_low_hits_le7": float((y_hits[mc] <= 7).mean() * 100.0),
                "tri_adj_vs_base": b_tri_adj[code],
                "tri_coh_vs_base": b_tri_coh[code],
                "hits_adj_vs_base": b_hits_adj[code],
                "tri_trim_vs_base": b_tri_trim[code],
            })
    print(f"Done ENEM {year} (N={n_y:,}) in {time.time()-ty:.1f}s", flush=True)

OUT = "results"
df_pos = pd.DataFrame(panel_pos_rows)
df_bk = pd.DataFrame(panel_booklet_rows)
df_cl = pd.DataFrame(mt_cliff_rows)

for col in ["tri_adj_vs_base", "tri_coh_vs_base", "hits_adj_vs_base", "tri_trim_vs_base", "median_tri", "mean_tri", "mean_other_tri"]:
    df_bk[col + "_c"] = df_bk[col] - df_bk.groupby(["year", "area"])[col].transform("mean")

df_pos.to_csv(f"{OUT}/panel_position_2018_2023.csv", index=False)
df_bk.to_csv(f"{OUT}/panel_booklets_2018_2023.csv", index=False)
df_cl.to_csv(f"{OUT}/mt_cliff_2018_2023.csv", index=False)

print(f"\n==================================================================")
print(f"GRAND TOTAL PARTICIPANTS PROCESSED (2018-2023): {total_n_all_years:,} in {time.time()-t0_global:.1f}s")
print(f"==================================================================")

print("\n=== 1. PURE POSITION EFFECT ACROSS 6 YEARS (2018-2023) ===")
print(df_pos.pivot(index="year", columns="area", values="pos30_pp")[["LC", "CH", "CN", "MT"]].to_string(float_format=lambda x: f"{x:+.2f}"))
print("\nMean across 6 years:")
print(df_pos.groupby("area")[["pos30_pp", "pos30_logit", "int_pos_b"]].mean().loc[["LC", "CH", "CN", "MT"]].to_string(float_format=lambda x: f"{x:+.3f}"))

print("\n=== 2. META-REGRESSION ACROSS ALL 24 BOOKLETS PER AREA (6 YEARS x 4 COLORS) ===")
for area in ["LC", "CH", "CN", "MT"]:
    sub = df_bk[df_bk["area"] == area].copy()
    m1 = smf.ols("tri_adj_vs_base_c ~ corr_pos_b", data=sub).fit()
    m2 = smf.ols("tri_adj_vs_base_c ~ corr_pos_b + C(cor)", data=sub).fit()
    m3 = smf.ols("tri_coh_vs_base_c ~ corr_pos_b", data=sub).fit()
    m4 = smf.ols("tri_trim_vs_base_c ~ corr_pos_b", data=sub).fit()
    m5 = smf.ols("median_tri_c ~ corr_pos_b", data=sub).fit()
    m6 = smf.ols("hits_adj_vs_base_c ~ corr_pos_b", data=sub).fit()
    print(f"\n[{area}] (N = {len(sub)} booklets across 6 years):")
    print(f"  M1 (TRI adj Other-Day)       : slope={m1.params['corr_pos_b']:+6.2f} pts/unit r | R2={m1.rsquared:.3f} | t={m1.tvalues['corr_pos_b']:+5.2f} | p={m1.pvalues['corr_pos_b']:.4g}")
    print(f"  M2 (+ Color FE placebo ctrl) : slope={m2.params['corr_pos_b']:+6.2f} pts/unit r | R2={m2.rsquared:.3f} | t={m2.tvalues['corr_pos_b']:+5.2f} | p={m2.pvalues['corr_pos_b']:.4g}")
    print(f"  M3 (TRI Pure Coherence)      : slope={m3.params['corr_pos_b']:+6.2f} pts/unit r | R2={m3.rsquared:.3f} | t={m3.tvalues['corr_pos_b']:+5.2f} | p={m3.pvalues['corr_pos_b']:.4g}")
    print(f"  M4 (TRI Trimmed 5%-95% hits) : slope={m4.params['corr_pos_b']:+6.2f} pts/unit r | R2={m4.rsquared:.3f} | t={m4.tvalues['corr_pos_b']:+5.2f} | p={m4.pvalues['corr_pos_b']:.4g}")
    print(f"  M5 (Median TRI)              : slope={m5.params['corr_pos_b']:+6.2f} pts/unit r | R2={m5.rsquared:.3f} | t={m5.tvalues['corr_pos_b']:+5.2f} | p={m5.pvalues['corr_pos_b']:.4g}")
    print(f"  M6 (Raw Hits adj Other-Day)  : slope={m6.params['corr_pos_b']:+6.3f} q/unit r   | R2={m6.rsquared:.3f} | t={m6.tvalues['corr_pos_b']:+5.2f} | p={m6.pvalues['corr_pos_b']:.4g}")

print("\n=== 3. ALL 24 MATHEMATICS BOOKLETS (2018-2023) ===")
mt_bk = df_bk[df_bk["area"] == "MT"].sort_values(["year", "corr_pos_b"])
print(mt_bk[["year", "cor", "corr_pos_b", "mean_tri", "median_tri", "mean_other_tri", "tri_adj_vs_base_c", "tri_coh_vs_base_c", "tri_trim_vs_base_c", "hits_adj_vs_base_c"]].to_string(index=False, float_format=lambda x: f"{x:+.2f}" if abs(x) < 100 else f"{x:.2f}"))

print("\n=== 4. MT NON-LINEAR POSITION PROFILE (Mean across 2018-2023, vs Block 1 [pos 1-5]) ===")
print(df_cl.groupby("block5")["delta_pp"].agg(["mean", "min", "max"]).to_string(float_format=lambda x: f"{x:+.2f}"))
