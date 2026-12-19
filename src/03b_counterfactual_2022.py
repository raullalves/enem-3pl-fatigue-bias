"""Exact 3PL EAP counterfactual anchor-item decomposition for ENEM 2022 Mathematics (Blue 1075 vs Gray 1078)."""
import numpy as np
import pandas as pd

DATA_DIR = "data"

def main():
    itens = pd.read_csv(f"{DATA_DIR}/ITENS_PROVA_2022.csv", sep=";", encoding="latin1")
    df = pd.read_csv(
        f"{DATA_DIR}/PARTICIPANTES_2022.zip",
        usecols=["CO_PROVA_MT", "NU_NOTA_MT", "TX_RESPOSTAS_MT"],
        nrows=250_000,
    )
    df = df[df["CO_PROVA_MT"].isin([1075, 1078]) & (df["NU_NOTA_MT"] > 0)].copy()

    def get_mat_and_params(code):
        sub_i = itens[itens["CO_PROVA"] == code].sort_values("CO_POSICAO").reset_index(drop=True)
        gab = np.frombuffer("".join(sub_i["TX_GABARITO"].fillna("X").astype(str).tolist()).encode("ascii"), dtype=np.uint8)
        vmask = (sub_i["IN_ITEM_ABAN"].fillna(0).values == 0) & sub_i["NU_PARAM_A"].notna().values
        strs = df.loc[df["CO_PROVA_MT"] == code, "TX_RESPOSTAS_MT"].astype(str).values
        ok = np.array([len(s) == 45 for s in strs])
        arr = np.frombuffer("".join(strs[ok]).encode("ascii", errors="replace"), dtype=np.uint8).reshape(int(ok.sum()), 45)
        R = (arr == gab)
        order = np.argsort(sub_i["CO_ITEM"].values)
        sub_i = sub_i.iloc[order].reset_index(drop=True)
        return R[:, order], sub_i, vmask[order]

    R_az, meta_az, vmask = get_mat_and_params(1075)
    R_cz, _, _ = get_mat_and_params(1078)

    a = meta_az["NU_PARAM_A"].values
    b = meta_az["NU_PARAM_B"].values
    c = meta_az["NU_PARAM_C"].values

    theta_grid = np.linspace(-4.5, 4.5, 91)
    log_prior = -0.5 * (theta_grid ** 2)
    z = a[vmask, None] * (theta_grid[None, :] - b[vmask, None])
    P = np.clip(c[vmask, None] + (1.0 - c[vmask, None]) / (1.0 + np.exp(-np.clip(z, -30, 30))), 1e-12, 1.0 - 1e-12)
    logP, logQ = np.log(P), np.log(1.0 - P)

    def eap_tri(R_mat):
        Rv = R_mat[:, vmask].astype(np.float64)
        eap = np.zeros(Rv.shape[0])
        for s in range(0, Rv.shape[0], 10000):
            e = min(s + 10000, Rv.shape[0])
            ll = Rv[s:e] @ logP + (1.0 - Rv[s:e]) @ logQ + log_prior[None, :]
            ll -= ll.max(axis=1, keepdims=True)
            w = np.exp(ll)
            eap[s:e] = (w @ theta_grid) / w.sum(axis=1)
        return 500.03 + 129.63 * eap

    acc_az, acc_cz = R_az.mean(axis=0), R_cz.mean(axis=0)
    diff_acc = acc_cz - acc_az
    rng = np.random.default_rng(42)

    def apply_cf(R_base, item_mask):
        R_cf = R_base.copy()
        for j in np.where(item_mask & vmask)[0]:
            d = diff_acc[j]
            if d > 0:
                p_flip = min(1.0, d / max(1e-9, 1.0 - acc_az[j]))
                zeros = np.where(~R_cf[:, j])[0]
                R_cf[zeros[rng.random(len(zeros)) < p_flip], j] = True
            elif d < 0:
                p_flip = min(1.0, (-d) / max(1e-9, acc_az[j]))
                ones = np.where(R_cf[:, j])[0]
                R_cf[ones[rng.random(len(ones)) < p_flip], j] = False
        return R_cf

    base_az, base_cz = eap_tri(R_az).mean(), eap_tri(R_cz).mean()
    obs_gap = base_cz - base_az
    cf1 = eap_tri(apply_cf(R_az, b < 1.0)).mean() - base_az
    cf2 = eap_tri(apply_cf(R_az, b >= 1.0)).mean() - base_az
    cf3 = eap_tri(apply_cf(R_az, np.ones(len(b), dtype=bool))).mean() - base_az

    print(f"Observed Gap (Gray - Blue, MT 2022): {obs_gap:+.2f} pts")
    print(f"CF1 (6 easy anchor items, b < 1.0) : {cf1:+.2f} pts ({cf1/obs_gap*100:.1f}%)")
    print(f"CF2 (37 harder items, b >= 1.0)    : {cf2:+.2f} pts ({cf2/obs_gap*100:.1f}%)")
    print(f"CF3 (all 43 valid items)           : {cf3:+.2f} pts ({cf3/obs_gap*100:.1f}%)")

if __name__ == "__main__":
    main()
