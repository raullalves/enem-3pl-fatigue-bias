import numpy as np
import pandas as pd

def compute_eap_3pl(resp_correct_mat, a, b, c, valid_mask, theta_grid=None):
    """
    Exact 3PL EAP estimator on a fine quadrature grid with N(0,1) prior.
    resp_correct_mat: (N, M) bool/int8 array of 1=correct, 0=incorrect
    a, b, c: (M,) float arrays
    valid_mask: (M,) bool array
    """
    if theta_grid is None:
        theta_grid = np.linspace(-4.5, 4.5, 91)  # step 0.1
    # Prior N(0, 1)
    log_prior = -0.5 * (theta_grid ** 2)
    
    a_v = a[valid_mask]
    b_v = b[valid_mask]
    c_v = c[valid_mask]
    R = resp_correct_mat[:, valid_mask].astype(np.float64)  # (N, M_valid)
    
    # P(theta, j) = c_j + (1 - c_j) / (1 + exp(-a_j * (theta - b_j)))
    # Note: INEP uses D=1.0 (logistic metric, let's also check D=1.7 if needed!)
    # Shape: (M_valid, G)
    z = a_v[:, None] * (theta_grid[None, :] - b_v[:, None])
    P = c_v[:, None] + (1.0 - c_v[:, None]) / (1.0 + np.exp(-np.clip(z, -30, 30)))
    P = np.clip(P, 1e-12, 1.0 - 1e-12)
    logP = np.log(P)      # (M_valid, G)
    logQ = np.log(1.0 - P) # (M_valid, G)
    
    # Log-likelihood: R @ logP + (1 - R) @ logQ -> (N, G)
    # Process in batches of 10k to keep RAM tiny
    N = R.shape[0]
    eap = np.zeros(N, dtype=np.float64)
    for start in range(0, N, 10000):
        end = min(start + 10000, N)
        Rb = R[start:end]
        ll = Rb @ logP + (1.0 - Rb) @ logQ + log_prior[None, :]
        ll -= ll.max(axis=1, keepdims=True)
        w = np.exp(ll)
        eap[start:end] = (w @ theta_grid) / w.sum(axis=1)
    return eap

for year, folder, reg_mt in [
    (2022, "data", [1075, 1076, 1077, 1078]),
    (2023, "data", [1211, 1212, 1213, 1214]),
]:
    print(f"\n==================================================================")
    print(f"FORENSIC 3PL EAP AUDIT: ENEM {year} MATHEMATICS")
    print(f"==================================================================")
    itens = pd.read_csv(f"{folder}/ITENS_PROVA_{year}.csv", sep=";", encoding="latin1")
    
    # Load 200,000 valid participants (50k per booklet roughly)
    df = pd.read_csv(
        f"{folder}/PARTICIPANTES_{year}.zip",
        usecols=["CO_PROVA_MT", "NU_NOTA_MT", "NU_NOTA_LC", "NU_NOTA_CH", "TX_RESPOSTAS_MT"],
        nrows=250_000
    )
    df = df[df["CO_PROVA_MT"].isin(reg_mt) & (df["NU_NOTA_MT"] > 0) & (df["NU_NOTA_LC"] > 0) & (df["NU_NOTA_CH"] > 0)].copy()
    
    # Compute EAP per booklet using official NU_PARAM_A, B, C
    eap_all = np.zeros(len(df), dtype=np.float64)
    hits_all = np.zeros(len(df), dtype=np.int16)
    
    item_stats = []
    for code in reg_mt:
        sub_i = itens[itens["CO_PROVA"] == code].sort_values("CO_POSICAO").reset_index(drop=True)
        cor = sub_i["TX_COR"].iloc[0]
        gab = np.frombuffer("".join(sub_i["TX_GABARITO"].fillna("X").astype(str).tolist()).encode("ascii"), dtype=np.uint8)
        vmask = (sub_i["IN_ITEM_ABAN"].fillna(0).values == 0) & sub_i["NU_PARAM_A"].notna().values & sub_i["NU_PARAM_B"].notna().values
        a = sub_i["NU_PARAM_A"].fillna(1.0).values
        b = sub_i["NU_PARAM_B"].fillna(0.0).values
        c = sub_i["NU_PARAM_C"].fillna(0.2).values
        
        mc = (df["CO_PROVA_MT"].values == code)
        strs = df["TX_RESPOSTAS_MT"].astype(str).values[mc]
        ok = np.array([len(s) == 45 for s in strs])
        arr = np.frombuffer("".join(strs[ok]).encode("ascii", errors="replace"), dtype=np.uint8).reshape(int(ok.sum()), 45)
        corr_mat = (arr == gab)
        
        eap_b = compute_eap_3pl(corr_mat, a, b, c, vmask)
        idx = np.where(mc)[0][ok]
        eap_all[idx] = eap_b
        hits_all[idx] = (corr_mat & vmask).sum(axis=1)
        
        # Save item accuracy for forensic inspection
        acc_vec = corr_mat.mean(axis=0) * 100.0
        for j in range(45):
            item_stats.append({
                "CO_ITEM": sub_i.loc[j, "CO_ITEM"],
                "CO_PROVA": code,
                "TX_COR": cor,
                "pos": int(sub_i.loc[j, "CO_POSICAO"]) - 135,
                "a": a[j], "b": b[j], "c": c[j], "valid": bool(vmask[j]),
                "acc_pp": acc_vec[j],
            })
    
    df["EAP_theta"] = eap_all
    df["HITS_MT"] = hits_all
    df = df[df["EAP_theta"] != 0].copy()
    
    # Fit single global linear mapping: NU_NOTA_MT ~ EAP_theta across ALL 4 booklets combined!
    slope, intercept = np.polyfit(df["EAP_theta"], df["NU_NOTA_MT"], 1)
    df["PRED_TRI"] = intercept + slope * df["EAP_theta"]
    df["RESID_TRI"] = df["NU_NOTA_MT"] - df["PRED_TRI"]
    r2_global = np.corrcoef(df["EAP_theta"], df["NU_NOTA_MT"])[0, 1] ** 2
    rmse_global = np.sqrt((df["RESID_TRI"] ** 2).mean())
    
    print(f"Global 3PL EAP -> Official NU_NOTA_MT fit (N={len(df):,}):")
    print(f"  NU_NOTA_MT = {intercept:.2f} + {slope:.2f} * theta_EAP  |  R2 = {r2_global:.6f}  |  RMSE = {rmse_global:.2f} pts")
    print("\nCHECK FORENSIC #1: Does official NU_NOTA_MT match recalculated 3PL EAP in EVERY booklet?")
    for code in reg_mt:
        s = df[df["CO_PROVA_MT"] == code]
        cor = itens[itens["CO_PROVA"] == code]["TX_COR"].iloc[0]
        r2_b = np.corrcoef(s["EAP_theta"], s["NU_NOTA_MT"])[0, 1] ** 2
        sl_b, ic_b = np.polyfit(s["EAP_theta"], s["NU_NOTA_MT"], 1)
        print(f"  {code} ({cor:7s}, n={len(s):5d}): Official_TRI={s['NU_NOTA_MT'].mean():.2f} | "
              f"Recalc_EAP_TRI={s['PRED_TRI'].mean():.2f} | RESIDUAL(Off-Recalc)={s['RESID_TRI'].mean():+.2f} pts | "
              f"R2={r2_b:.5f} | slope={sl_b:.2f}")
    
    # Inspect the extreme booklets item-by-item for 2022 (Cinza 1078 vs Azul 1075) and 2023 (Rosa 1213 vs Amarela 1212)
    df_is = pd.DataFrame(item_stats)
    df_is = df_is[df_is["valid"]].copy()
    if year == 2022:
        c_hi, c_lo = 1078, 1075
        lbl_hi, lbl_lo = "CINZA", "AZUL"
    else:
        c_hi, c_lo = 1213, 1212
        lbl_hi, lbl_lo = "ROSA", "AMARELA"
    
    hi = df_is[df_is["CO_PROVA"] == c_hi].set_index("CO_ITEM")
    lo = df_is[df_is["CO_PROVA"] == c_lo].set_index("CO_ITEM")
    comp = hi[["pos", "a", "b", "c", "acc_pp"]].join(lo[["pos", "acc_pp"]], lsuffix=f"_{lbl_hi}", rsuffix=f"_{lbl_lo}")
    comp["delta_acc"] = comp[f"acc_pp_{lbl_hi}"] - comp[f"acc_pp_{lbl_lo}"]
    comp["delta_pos"] = comp[f"pos_{lbl_hi}"] - comp[f"pos_{lbl_lo}"]  # negative means earlier in HI booklet
    
    print(f"\nCHECK FORENSIC #2: Top 10 items with largest accuracy gap ({lbl_hi} minus {lbl_lo}) in {year}:")
    print(comp.sort_values("delta_acc", ascending=False).head(10).to_string(float_format=lambda x: f"{x:+.2f}" if abs(x) < 100 else f"{x:.2f}"))
    print(f"\nBottom 5 items (where {lbl_lo} beat {lbl_hi}) in {year}:")
    print(comp.sort_values("delta_acc", ascending=True).head(5).to_string(float_format=lambda x: f"{x:+.2f}" if abs(x) < 100 else f"{x:.2f}"))
    print(f"\nSummary of {lbl_hi} vs {lbl_lo} item gaps ({year}):")
    print(f"  Sum of delta_acc / 100 (raw hits diff): {comp['delta_acc'].sum()/100.0:+.3f} questions")
    print(f"  Corr(delta_acc, delta_pos): {np.corrcoef(comp['delta_acc'], comp['delta_pos'])[0,1]:+.3f}")
    print(f"  Mean a={comp['a'].mean():.2f}, Mean b={comp['b'].mean():.2f}, Max b={comp['b'].max():.2f}, Min b={comp['b'].min():.2f}")
