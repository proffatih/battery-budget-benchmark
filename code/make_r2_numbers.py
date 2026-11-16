"""R2 macros and the common-target-cell transfer table.

Writes manuscript/numbers_r2.tex and manuscript/table_common.tex from
  results/r1_loco_cells.csv, r1_ablation_noI_loco.csv  (configuration selection on CS2)
  results/r1_transfer_cells.csv, r1_ablation_noI_scen.csv (transfer, within-CX2, mixed)
  results/r2_quant_pooled.csv                           (16-bit input quantisation)
  results/r1_online_cells.csv                           (retained sample counts, causal scheme)
"""
import os, warnings
import numpy as np, pandas as pd
import r1_lib as L
warnings.filterwarnings("ignore")
RES = L.RES; MAN = os.path.join(L.R1, "manuscript"); os.makedirs(MAN, exist_ok=True)
M = []
def mac(k, v): M.append(f"\\newcommand{{\\{k}}}{{{v}}}")
def f4(x): return f"{x:.4f}"
def pool(x, c="sse_clip"): return float(np.sqrt(x[c].sum() / x.ncyc.sum()))
def rmse_sse(x): return float(np.sqrt(x.sse.sum() / x.ncyc.sum()))
WORDS = {"0": "zero", "1": "one", "2": "two", "3": "three", "4": "four", "5": "five", "6": "six", "7": "seven"}

# ---------------------------------------------------------------- configuration selection (as in R1)
d = pd.read_csv(os.path.join(RES, "r1_loco_cells.csv"))
P = d[(d.rep == "ref") & (d.seed == 0)].groupby(["window", "n", "model"]).apply(rmse_sse).rename("r").reset_index()
sel = P.loc[P.groupby("model").r.idxmin()].set_index("model")
ab = pd.read_csv(os.path.join(RES, "r1_ablation_noI_loco.csv"))
abp = ab.groupby(["window", "n", "model"]).apply(rmse_sse).rename("r").reset_index()
sel8 = abp.loc[abp.groupby("model").r.idxmin()].set_index("model")
tr = pd.read_csv(os.path.join(RES, "r1_transfer_cells.csv"))
abs_ = pd.read_csv(os.path.join(RES, "r1_ablation_noI_scen.csv"))

# ---------------------------------------------------------------- common target cells
COM = ["CX2_34", "CX2_36", "CX2_37"]
def common(fs, S):
    rows = []
    for m, s in S.iterrows():
        x = tr[(tr.featset == fs) & (tr.seed == 0) & (tr.model == m) & (tr.window == s.window) & (tr.n == s.n)]
        r = dict(model=m, loco=s.r, des=pool(x[(x.scenario == "from_cs2") & x.cell.isin(COM)]))
        for sc in ["cx2_loco", "mixed_loco"]:
            y = x[x.scenario == sc] if fs == "raw" else abs_[(abs_.scenario == sc) & (abs_.model == m)]
            r[sc] = pool(y[y.cell.isin(COM)])
        rows.append(r)
    return pd.DataFrame(rows).set_index("model")
C10 = common("raw", sel); C8 = common("noI", sel8)
C10.to_csv(os.path.join(RES, "r2_common_cells_ten.csv")); C8.to_csv(os.path.join(RES, "r2_common_cells_eight.csv"))
for tag, C in [("Ten", C10), ("Eight", C8)]:
    mac(f"com{tag}Des", f4(C.des.median())); mac(f"com{tag}Cx", f4(C.cx2_loco.median()))
    mac(f"com{tag}Mix", f4(C.mixed_loco.median()))
    mac(f"com{tag}Worse", WORDS[str(int((C.des > C.cx2_loco).sum()))]); mac(f"com{tag}N", WORDS[str(len(C))])
    mac(f"com{tag}MixBetter", WORDS[str(int((C.mixed_loco < C.cx2_loco).sum()))])
r8 = C8.des / C8.cx2_loco
mac("comEightRatioMed", f"{r8.median():.1f}"); mac("comEightRatioLo", f"{r8.min():.1f}"); mac("comEightRatioHi", f"{r8.max():.1f}")
mac("comEightBetterModel", r8.idxmin()); mac("comEightLocoMed", f4(C8.loco.median()))
mac("comEightDesOverLoco", f"{(C8.des / C8.loco).median():.1f}"); mac("comEightCxOverLoco", f"{(C8.cx2_loco / C8.loco).median():.1f}")

NAME = {"ridge_dur1": "duration only"}
T = ["\\begin{table}[H]",
     "\\caption{Transfer, within-CX2 and mixed-design errors on the common target cells CX2\\_34/36/37"
     " (1C discharge), pooled RMSE after clipping, with the configuration of each estimator selected on CS2"
     " alone. Design shift: fitted on CS2\\_35--38. Within-CX2: leave-one-cell-out over CX2\\_16/34/36/37,"
     " evaluated on the three common cells. Mixed: the same, with the four CS2 cells added to every training"
     " set. Per-cell values are given in Supplementary Table S9.\\label{tab:common}}",
     "\\centering", "\\footnotesize", "\\setlength{\\tabcolsep}{4pt}",
     "\\begin{tabular}{lccccccc}", "\\toprule",
     " & \\multicolumn{3}{c}{\\textbf{Ten features}} & & \\multicolumn{3}{c}{\\textbf{Eight features}} \\\\",
     "\\cmidrule{2-4}\\cmidrule{6-8}",
     "\\textbf{Estimator} & \\textbf{Design shift} & \\textbf{Within-CX2} & \\textbf{Mixed} & &"
     " \\textbf{Design shift} & \\textbf{Within-CX2} & \\textbf{Mixed} \\\\", "\\midrule"]
for m in ["ridge", "mlp8", "mlp32x16", "svr", "rf", "hgb", "ridge_dur1"]:
    a = C10.loc[m]
    b = (f"{C8.loc[m].des:.4f} & {C8.loc[m].cx2_loco:.4f} & {C8.loc[m].mixed_loco:.4f}" if m in C8.index else "--- & --- & ---")
    T.append(f"\\texttt{{{NAME.get(m, m)}}} & {a.des:.4f} & {a.cx2_loco:.4f} & {a.mixed_loco:.4f} & & {b} \\\\")
T.append(f"Median & {C10.des.median():.4f} & {C10.cx2_loco.median():.4f} & {C10.mixed_loco.median():.4f} & & "
         f"{C8.des.median():.4f} & {C8.cx2_loco.median():.4f} & {C8.mixed_loco.median():.4f} \\\\")
T += ["\\bottomrule", "\\end{tabular}", "\\end{table}"]
open(os.path.join(MAN, "table_common.tex"), "w").write("\n".join(T) + "\n")

# ---------------------------------------------------------------- 16-bit input quantisation
q = pd.read_csv(os.path.join(RES, "r2_quant_pooled.csv")); q["absd"] = q["diff"].abs()
det = q[~q.model.str.startswith("mlp")]; mlp = q[q.model.str.startswith("mlp")]
mac("qInDetMax", f4(det.absd.max()))
S = d[d.rep == "ref"].groupby(["window", "n", "model", "seed"]).apply(rmse_sse).rename("r").reset_index()
sd = S.groupby(["window", "n", "model"]).r.std().rename("sd").reset_index()
mm = mlp.merge(sd, on=["window", "n", "model"])
mac("qInMlpWithin", str(int((mm.absd <= 2 * mm.sd).sum()))); mac("qInMlpN", str(len(mm)))
mac("qInMlpMax", f4(mm.absd.max()))
qs = q.merge(sel.reset_index()[["model", "window", "n"]], on=["model", "window", "n"])
mac("qInSelMax", f4(qs.absd.max()))
mac("qInBestFloat", f4(q.rmse_float.min())); mac("qInBestQ", f4(q.rmse_q16.min()))
mac("qInMedDiff", f"{q['diff'].median():+.5f}")

# ---------------------------------------------------------------- causal retained counts
on = pd.read_csv(os.path.join(RES, "r1_online_cells.csv"))
o4 = on[(on.part == "online") & (on.rate_s == 30) & (on.n == 4)]
mac("onFourKeptMin", str(int(o4.kept_median.min()))); mac("onFourKeptMed", f"{o4.kept_median.median():.0f}")
mac("onFourKeptMax", str(int(o4.kept_max.max())))
po = on[(on.part == "online") & (on.rate_s == 30) & (on.qmode == "counter")].groupby(["window", "n", "model"]).apply(
    lambda x: np.sqrt(x.sse.sum() / x.ncyc.sum())).rename("r").reset_index()
w4 = po[(po.window == "wide") & (po.n == 4)]
mac("onFourBestWide", f4(w4.r.min())); mac("onFourBestWideModel", w4.loc[w4.r.idxmin()].model)
mac("onBufBytesFour", str(8 * (2 * 4 + 1)))

open(os.path.join(MAN, "numbers_r2.tex"), "w").write("% generated by code/make_r2_numbers.py\n" + "\n".join(M) + "\n")
print("\n".join(M))
