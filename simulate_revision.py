"""Extra analyses requested by Reviewer 1 (paper 1404). simulate.py is unchanged.

 V  engine check: reproduces the accepted paper's numbers with its own inputs
 S  strategies with literature-based SIA, replicate variability, paired differences
 B  break-even: how noisy may total-cornea measurement be before estimating wins
 G  global sensitivity: all uncertain inputs varied together (Latin hypercube)
 X  external check against a published 131-eye outcome series (not used for tuning)

All powers are full cylinder C at the corneal plane in double-angle space.
Published repeatability of J0/J45 is for C/2, so it is doubled here.

Run: python simulate_revision.py   (writes results_revision/)
"""
import csv
import os

import numpy as np

from simulate import PARAMS, make_population, mag_axis, vec

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results_revision")
os.makedirs(OUT, exist_ok=True)
SEED = 2026
STRATS = {"A": (0, 0), "B": (0, 1), "C": (1, 0), "D": (1, 1), "E": (2, 1)}

# SIA as a 2-D normal: centroid + scatter per component.
# Kamiya 2021 (3.0 mm incisions): temporal mean magnitude 0.48 +/- 0.30, centroid
# 0.23 @ 82; superior 0.57 +/- 0.30, centroid 0.47 @ 1.
# scatter^2 = (mean^2 + sd^2 - centroid^2)/2 - 2*kerat_noise^2 / 2 readings' noise


def sia_scatter(m, s, c, kn):
    return np.sqrt((m**2 + s**2 - c**2) / 2 - 2 * kn**2)


KN = PARAMS["kerat_noise"]
SIA = {"Temporal": (0.23, 82.0, sia_scatter(0.48, 0.30, 0.23, KN)),
       "Superior": (0.47, 1.0, sia_scatter(0.57, 0.30, 0.47, KN))}
POST_NOISE = np.sqrt(PARAMS["tomo_noise"]**2 - KN**2)   # extra noise of posterior reading


def draw(rng, n):
    """Every random number, drawn once, so all strategies share them."""
    return dict(sia=rng.normal(size=(n, 2)), k=rng.normal(size=(n, 2)),
                post=rng.normal(size=(n, 2)), al=rng.normal(size=n), rot=rng.normal(size=n),
                u=rng.random(n), sgn=rng.choice([-1, 1], n), big=rng.random(n))


def axis_error(z, align_sd, rot_sd, p_big, lo=10.0, hi=25.0):
    rot = np.where(z["u"] < p_big, z["sgn"] * (lo + (hi - lo) * z["big"]), rot_sd * z["rot"])
    return align_sd * z["al"] + rot


def run(ant, pca, sia, z, strat, kn, pn, ax_err, plan_pca, plan_sia, step=0.5, min_cyl=0.0):
    """Return residual vectors and the residual the plan predicted."""
    p, s = STRATS[strat]
    k = ant + kn * z["k"]
    if p == 1:
        k = k + plan_pca
    elif p == 2:
        k = k + pca + pn * z["post"]
    target = k + (plan_sia if s else 0)
    c, a = mag_axis(target)
    cyl = np.maximum(np.round(c / step) * step, min_cyl)
    return ant + pca + sia - vec(cyl, a + ax_err), target - vec(cyl, a)


def pct(v, lim=0.5):
    return 100 * np.mean(mag_axis(v)[0] <= lim)


def save(name, header, rows):
    with open(os.path.join(OUT, name), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)
    print(f"\n{name}\n  " + " | ".join(header))
    for r in rows:
        print("  " + " | ".join(str(x) for x in r))


def site_inputs(site, n, rng, z):
    pop = make_population(rng, n)
    c, ax, sc = SIA[site]
    return pop["ant"], pop["pca"], vec(c, ax) + sc * z["sia"], vec(c, ax)


PCA_PLAN = vec(PARAMS["pca_mean"], 180.0)
ALIGN = {"Manual": PARAMS["align_manual_sd"], "Guided": PARAMS["align_guided_sd"]}


def part_v(n=200000):
    rows = []
    paper = {("Temporal", "A"): 76.5, ("Temporal", "D"): 78.0, ("Temporal", "E"): 81.9,
             ("Superior", "A"): 34.6, ("Superior", "D"): 72.9, ("Superior", "E"): 77.4}
    for site, ax, m, s in (("Temporal", 90.0, 0.15, 0.10), ("Superior", 180.0, 0.30, 0.15)):
        rng = np.random.default_rng(SEED)
        pop = make_population(rng, n, {**PARAMS, "sia_axis": ax, "sia_mean": m, "sia_sd": s})
        z = draw(rng, n)
        e = axis_error(z, 1.5, 2.5, 0.03)
        for st in "ADE":
            r, _ = run(pop["ant"], pop["pca"], pop["sia"], z, st, KN, POST_NOISE, e,
                       PCA_PLAN, vec(m, ax))
            # E in the paper used one noise draw of the same total size
            rows.append([site, st, paper[site, st], round(pct(r), 1)])
    save("V_engine_check.csv", ["Incision", "Strategy", "Paper_pct", "New_engine_pct"], rows)


def part_s(n=20000, reps=200, n_rep=100):
    rows, pair = [], []
    for site in SIA:
        rng = np.random.default_rng(SEED)
        z = draw(rng, n)
        ant, pca, sia, ps = site_inputs(site, n, rng, z)
        within = {}
        for al, sd in ALIGN.items():
            e = axis_error(z, sd, 2.5, 0.03)
            for st in STRATS:
                r, _ = run(ant, pca, sia, z, st, KN, POST_NOISE, e, PCA_PLAN, ps)
                m = mag_axis(r)[0]
                within[al, st] = m
                c, a = mag_axis(r.mean(0))
                small = [100 * np.mean(m[i * n_rep:(i + 1) * n_rep] <= 0.5) for i in range(reps)]
                q = np.percentile(m, [25, 50, 75])
                rows.append([site, al, st, f"{m.mean():.2f}+/-{m.std():.2f}",
                             f"{q[1]:.2f} ({q[0]:.2f}-{q[2]:.2f})", f"{100*np.mean(m<=.5):.1f}",
                             f"{100*np.mean(m<=1):.1f}", f"{c:.2f}@{a:.0f}",
                             f"{np.percentile(small,2.5):.0f}-{np.percentile(small,97.5):.0f}"])
        comps = [(("Guided", x), ("Guided", y)) for x, y in
                 (("E", "D"), ("D", "A"), ("B", "A"), ("C", "A"))]
        comps += [(("Guided", s), ("Manual", s)) for s in STRATS]
        for p, q in comps:
            d = 100 * ((within[p] <= .5).astype(float) - (within[q] <= .5))
            dm = within[p] - within[q]
            f = lambda x: 1.96 * x.std(ddof=1) / np.sqrt(n)
            pair.append([site, f"{p[1]} {p[0]} - {q[1]} {q[0]}", f"{d.mean():+.1f}",
                         f"{d.mean()-f(d):+.1f} to {d.mean()+f(d):+.1f}",
                         f"{dm.mean():+.3f}", f"{dm.mean()-f(dm):+.3f} to {dm.mean()+f(dm):+.3f}"])
    save("S_strategies.csv", ["Incision", "Alignment", "Strategy", "Mean+/-SD_D", "Median(IQR)_D",
                              "Pct<=0.50", "Pct<=1.00", "Centroid", "95%range_in_100-eye_series"], rows)
    save("S_paired.csv", ["Incision", "Comparison", "Diff_pct_pts", "95%CI",
                          "Diff_mean_D", "95%CI_D"], pair)


def part_b(n=100000):
    rows = []
    for site in SIA:
        rng = np.random.default_rng(SEED + 5)
        z = draw(rng, n)
        ant, pca, sia, ps = site_inputs(site, n, rng, z)
        e = axis_error(z, 1.5, 2.5, 0.03)
        d = pct(run(ant, pca, sia, z, "D", KN, 0, e, PCA_PLAN, ps)[0])
        grid = np.arange(0, 0.41, 0.02)
        diff = np.array([pct(run(ant, pca, sia, z, "E", KN, g, e, PCA_PLAN, ps)[0]) - d
                         for g in grid])
        i = np.argmax(diff < 0)
        be = grid[i-1] + 0.02 * diff[i-1] / (diff[i-1] - diff[i]) if (diff < 0).any() else np.nan
        rows.append([site, round(d, 1), f"{diff[0]:+.1f}", f"{np.interp(.08,grid,diff):+.1f}",
                     f"{np.interp(POST_NOISE,grid,diff):+.1f}", f"{diff[10]:+.1f}", f"{be:.2f}"])
    save("B_breakeven.csv", ["Incision", "D_pct", "E-D_noise0", "E-D_noise0.08",
                             f"E-D_noise{POST_NOISE:.2f}", "E-D_noise0.20",
                             "Breakeven_extra_noise_D"], rows)


# low, high for each uncertain input; all varied together
RANGES = {"Corneal cylinder median (D)": (1.25, 2.50), "PCA mean (D)": (0.19, 0.34),
          "PCA SD (D)": (0.10, 0.17), "PCA against-the-rule share": (0.80, 0.95),
          "SIA centroid (D)": (0.10, 0.30), "SIA scatter (D)": (0.05, 0.37),
          "Keratometry noise (D)": (0.06, 0.26), "Posterior noise (D)": (0.08, 0.20),
          "Alignment SD (deg)": (1.0, 7.0), "Rotation SD (deg)": (1.5, 4.0),
          "Large-rotation share": (0.0, 0.06)}


def part_g(sets=1500, n=4000):
    rng = np.random.default_rng(SEED + 9)
    names = list(RANGES)
    u = np.column_stack([(rng.permutation(sets) + rng.random(sets)) / sets for _ in names])
    lo, hi = np.array(list(RANGES.values())).T
    X = lo + u * (hi - lo)
    Y = np.empty((sets, 5))
    for j, x in enumerate(X):
        med, pm, pdv, pa, sc, ss, kn, pn, al, rs, pb = x
        r = np.random.default_rng(10_000 + j)
        z = draw(r, n)
        pop = make_population(r, n, {**PARAMS, "ant_median": med, "pca_mean": pm,
                                     "pca_sd": pdv, "p_pca_atr": pa})
        sia = vec(sc, 90.0) + ss * z["sia"]
        e = axis_error(z, al, rs, pb)
        ps = vec(0.20, 90.0)              # surgeon plans with fixed nominal values
        for i, st in enumerate(STRATS):
            Y[j, i] = pct(run(pop["ant"], pop["pca"], sia, z, st, kn, pn, e, PCA_PLAN, ps)[0])

    rk = lambda a: np.argsort(np.argsort(a, axis=0), axis=0).astype(float)
    R = rk(X)
    R = (R - R.mean(0)) / R.std(0)

    def prcc(y):
        y = rk(y)
        out = []
        for i in range(R.shape[1]):
            Z = np.column_stack([np.ones(sets), np.delete(R, i, 1)])
            res = lambda v: v - Z @ np.linalg.lstsq(Z, v, rcond=None)[0]
            out.append(np.corrcoef(res(R[:, i]), res(y))[0, 1])
        return np.array(out)

    pD, pE, pd_ = prcc(Y[:, 3]), prcc(Y[:, 4]), prcc(Y[:, 4] - Y[:, 3])
    o = np.argsort(-np.abs(pD))
    save("G_prcc.csv", ["Input", "Range", "PRCC_D", "PRCC_E", "PRCC_(E-D)"],
         [[names[i], f"{lo[i]}-{hi[i]}", f"{pD[i]:+.2f}", f"{pE[i]:+.2f}", f"{pd_[i]:+.2f}"] for i in o])
    q = lambda v: "{:.1f} ({:.1f} to {:.1f})".format(*np.percentile(v, [50, 2.5, 97.5]))
    rows = [[f"Strategy {s}, % <=0.50 D", q(Y[:, i]), ""] for i, s in enumerate(STRATS)]
    for t, v in (("E better than D", Y[:, 4] - Y[:, 3]), ("D better than A", Y[:, 3] - Y[:, 0]),
                 ("A better than B (SIA only)", Y[:, 0] - Y[:, 1]),
                 ("A better than C (PCA only)", Y[:, 0] - Y[:, 2])):
        rows.append([t, q(v), f"{100*np.mean(v > 0):.0f}% of {sets} input sets"])
    save("G_summary.csv", ["Quantity", "Median (95% range)", "Holds in"], rows)


def part_x(n=200000):
    """Castro-Alonso 2026: 131 eyes, pre-op 2.47+/-0.96 D (1.09-5.72), 2.4 mm incision,
    Barrett planning, enVista toric (0.75 D steps at the lens, 1.25 D minimum)."""
    s2 = np.log(1 + (0.96 / 2.47) ** 2)
    ratio = 1.39                           # lens-plane to corneal-plane (Langenbucher 2021)
    P = {**PARAMS, "ant_median": 2.47 / np.exp(s2 / 2), "ant_sigma_log": np.sqrt(s2),
         "ant_min": 1.09, "ant_max": 5.72}
    obs = ["Observed (n=131)", "0.34+/-0.28", "88.6", "0.44", "66-73"]
    rows = [obs]
    for lab, (c, ax, sc) in {"SIA scatter 0.10 D": (0.13, 95.0, 0.10),
                             "SIA scatter 0.32 D": SIA["Temporal"]}.items():
        rng = np.random.default_rng(SEED + 20)
        z = draw(rng, n)
        pop = make_population(rng, n, P)
        sia = vec(c, ax) + sc * z["sia"]
        for al, sd in ALIGN.items():
            r, pred = run(pop["ant"], pop["pca"], sia, z, "D", KN, 0,
                          axis_error(z, sd, 2.5, 0.03), PCA_PLAN, vec(c, ax),
                          step=0.75 / ratio, min_cyl=1.25 / ratio)
            m = mag_axis(r)[0]
            rows.append([f"Model, {lab}, {al}", f"{m.mean():.2f}+/-{m.std():.2f}", f"{pct(r):.1f}",
                         f"{np.sqrt(np.mean(m**2)):.2f}", f"{pct(r - pred):.0f}"])
    save("X_external_check.csv", ["Source", "Residual_D", "Pct<=0.50", "RMS_D",
                                  "Prediction_error<=0.50_pct"], rows)


if __name__ == "__main__":
    print("SIA centroid, axis, scatter:", {k: tuple(round(float(x), 2) for x in v) for k, v in SIA.items()})
    print("Extra posterior noise:", round(float(POST_NOISE), 3))
    part_v(); part_s(); part_b(); part_x(); part_g()
