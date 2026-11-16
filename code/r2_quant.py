"""R2: does 16-bit quantisation of the stored measurements change the errors?

The primary benchmark computes the features from the logged floating-point
values. Section 2.3 sizes the stored payload as N triplets of 16-bit unsigned
integers (LSB 0.1 mV, 0.1 mA, 0.02 mAh) plus window entry/exit as whole
seconds. Here the stored samples are quantised to exactly that format before
the features are computed, and the leave-one-cell-out benchmark is repeated for
all 84 budget x estimator configurations (seed 0, reference float64 model, so
that only the input quantisation differs).

Charge is stored relative to window entry (Q - Q_1), so the 1.31 Ah span
covers every window. With 0.1 mV voltage steps, the 1 uV guard on the
incremental-capacity ratio means that pairs with identical quantised voltage
contribute zero.
"""
import os, itertools
from multiprocessing import Pool
import numpy as np, pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
import r1_lib as L

LSB_V, LSB_I, LSB_Q = 1e-4, 1e-4, 2e-5          # V, A, Ah
U16 = 65535

def q16(x, lsb):
    k = np.round(np.asarray(x, float) / lsb)
    if k.min() < 0 or k.max() > U16:
        raise ValueError(f"16-bit range exceeded: {k.min()}..{k.max()}")
    return k * lsb

def build(meta, w, n, quant):
    X = np.empty((len(meta), 10)); sat = 0
    for k, (i, dur) in enumerate(zip(meta["row"].values, meta[f"w_{w}_{n}_dur"].values)):
        V, I, Q = L.window_arrays(int(i), w, n)
        dur = float(dur)
        if quant:
            V = q16(V, LSB_V); I = q16(I, LSB_I); Q = q16(Q - Q[0], LSB_Q)
            dur = float(np.round(dur))
        X[k] = L.features(V, I, Q, dur)
    return X

def run_budget(args):
    w, n = args
    meta = L.screen(L.load_all(), "v1")
    cs2 = meta[meta.cell.isin(L.MAIN_CELLS)].reset_index(drop=True)
    y = cs2.soh.values; cells = cs2.cell.values
    rows = []
    for quant in (False, True):
        X = build(cs2, w, n, quant)
        for name in L.MODELS + ["ridge_dur1"]:
            p = np.full(len(y), np.nan)
            for c in L.MAIN_CELLS:
                tr, te = cells != c, cells == c
                cols = slice(0, 1) if name == "ridge_dur1" else slice(None)
                sc = StandardScaler().fit(X[tr][:, cols])
                if name == "ridge_dur1":
                    m = Ridge(alpha=1.0).fit(sc.transform(X[tr][:, cols]), y[tr])
                else:
                    m, _ = L.fit(name, sc.transform(X[tr]), y[tr], 0)
                p[te] = m.predict(sc.transform(X[te][:, cols]))
            for c in L.MAIN_CELLS:
                s = cells == c
                rows.append(dict(window=w, n=n, model=name, quant=quant, cell=c, ncyc=int(s.sum()),
                                 sse=float(np.sum((p[s] - y[s]) ** 2))))
    print("done", w, n, flush=True)
    return rows

if __name__ == "__main__":
    budgets = list(itertools.product(L.WINDOWS, L.NS))
    with Pool(int(os.environ.get("NPROC", 6))) as pool:
        out = pool.map(run_budget, budgets)
    df = pd.DataFrame([r for o in out for r in o])
    df.to_csv(os.path.join(L.RES, "r2_quant_cells.csv"), index=False)
    pooled = (df.groupby(["window", "n", "model", "quant"])
                .apply(lambda x: np.sqrt(x.sse.sum() / x.ncyc.sum())).rename("rmse").reset_index()
                .pivot_table(index=["window", "n", "model"], columns="quant", values="rmse").reset_index())
    pooled.columns = ["window", "n", "model", "rmse_float", "rmse_q16"]
    pooled["diff"] = pooled.rmse_q16 - pooled.rmse_float
    pooled.to_csv(os.path.join(L.RES, "r2_quant_pooled.csv"), index=False)
    print(pooled.describe())
    print("max |diff|", pooled["diff"].abs().max())
