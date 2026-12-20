"""Final tables and figures for the camera-ready paper 1404.

Main case: published SIA centroids, low scatter (0.10 D per component):
  temporal 0.13 D @ 95 (Koch 2015), superior 0.47 D @ 1 (Kamiya 2021).
Run after simulate_revision.py:  python make_revision_outputs.py
Writes results_revision/final/ (CSV tables, 600-dpi PNG and vector PDF figures).
"""
import csv
import os

import numpy as np
import matplotlib.pyplot as plt

import simulate_revision as sr
from simulate import PARAMS, ang_diff, mag_axis, make_population, vec

FINAL = os.path.join(sr.OUT, "final")
os.makedirs(FINAL, exist_ok=True)
sr.OUT = FINAL                                   # sr.save() now writes here
SIA = {"Temporal": (0.13, 95.0, 0.10), "Superior": (0.47, 1.0, 0.10)}
N, KN, PN = 20000, sr.KN, sr.POST_NOISE
C = ["#0072B2", "#E69F00", "#009E73", "#CC79A7", "#56B4E9"]
INK, MUTED = "#222222", "#666666"
NAMES = {"A": "Anterior only", "B": "Anterior + mean SIA", "C": "Anterior + mean PCA",
         "D": "Anterior + mean PCA + mean SIA", "E": "Measured total cornea + mean SIA"}

plt.rcParams.update({
    "font.family": "Arial", "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8,
    "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 7.5,
    "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
    "grid.color": "#DDDDDD", "grid.linewidth": 0.5, "axes.axisbelow": True,
    "lines.linewidth": 1.6, "savefig.bbox": "tight", "savefig.pad_inches": 0.03})


def out(fig, name):
    fig.savefig(os.path.join(FINAL, name + ".png"), dpi=600)
    fig.savefig(os.path.join(FINAL, name + ".pdf"))
    plt.close(fig)


# ---------------- simulate once; every strategy shares the same random draws
D = {}
for site, (c, ax_, sc) in SIA.items():
    rng = np.random.default_rng(sr.SEED)
    z = sr.draw(rng, N)
    pop = make_population(rng, N)
    D[site] = dict(z=z, pop=pop, sia=vec(c, ax_) + sc * z["sia"], ps=vec(c, ax_), r={})
    for al, sd in sr.ALIGN.items():
        e = sr.axis_error(z, sd, 2.5, 0.03)
        for st in sr.STRATS:
            D[site]["r"][al, st] = sr.run(pop["ant"], pop["pca"], D[site]["sia"], z, st, KN, PN,
                                          e, sr.PCA_PLAN, vec(c, ax_))[0]


def tables():
    rows, pair = [], []
    for site, d in D.items():
        m = {k: mag_axis(v)[0] for k, v in d["r"].items()}
        for al in sr.ALIGN:
            for st in sr.STRATS:
                x = m[al, st]
                p, p1 = np.mean(x <= .5), np.mean(x <= 1)
                c, a = mag_axis(d["r"][al, st].mean(0))
                small = [100 * np.mean(x[i * 100:(i + 1) * 100] <= .5) for i in range(200)]
                q = np.percentile(x, [25, 50, 75])
                rows.append([site, al, st, f"{x.mean():.2f} ± {x.std():.2f}",
                             f"{q[1]:.2f} ({q[0]:.2f}–{q[2]:.2f})",
                             f"{100*p:.1f} ± {196*np.sqrt(p*(1-p)/N):.1f}", f"{100*p1:.1f}",
                             f"{c:.2f} × {a:.0f}°",
                             f"{np.percentile(small,2.5):.0f}–{np.percentile(small,97.5):.0f}"])
        comps = [(("Guided", a), ("Guided", b)) for a, b in (("E", "D"), ("D", "A"), ("B", "A"), ("C", "A"))]
        comps += [(("Guided", s), ("Manual", s)) for s in sr.STRATS]
        for a, b in comps:
            v = 100 * ((m[a] <= .5).astype(float) - (m[b] <= .5))
            h = 1.96 * v.std(ddof=1) / np.sqrt(N)
            pair.append([site, f"{a[1]} {a[0]} - {b[1]} {b[0]}", f"{v.mean():+.1f}",
                         f"{v.mean()-h:+.1f} to {v.mean()+h:+.1f}"])
    sr.save("strategies.csv", ["Incision", "Alignment", "Strategy", "Mean ± SD (D)", "Median (IQR) (D)",
                               "≤0.50 D (%)", "≤1.00 D (%)", "Centroid (D)", "100-eye range (%)"], rows)
    sr.save("paired_differences.csv", ["Incision", "Comparison", "Difference (points)", "95% CI"], pair)

    rows = []
    d = D["Superior"]
    for st in "ADE":
        m, a = mag_axis(d["r"]["Guided", st])
        for k in ("WTR", "ATR", "Oblique"):
            i = d["pop"]["kind"] == k
            flip = ang_diff(a[i], d["pop"]["pre_axis"][i]) > 45
            big = m[i] > .5
            rows.append([st, k, int(i.sum()), f"{m[i].mean():.2f}", f"{100*np.mean(~big):.1f}",
                         f"{100*np.mean(big & flip):.1f}", f"{100*np.mean(big & ~flip):.1f}"])
    sr.save("axis_direction_superior_guided.csv", ["Strategy", "Axis", "n", "Mean (D)", "≤0.50 D (%)",
                                                   "Over >0.50 D (%)", "Under >0.50 D (%)"], rows)


def one_at_a_time():
    res = {}
    for site, d in D.items():
        z, pop, sia, ps = d["z"], d["pop"], d["sia"], d["ps"]
        zero = np.zeros(N)
        base = dict(strat="E", kn=0, pn=0, ax_err=zero, plan_pca=sr.PCA_PLAN, plan_sia=sia, step=1e-6)
        cases = {"Posterior cornea ignored": dict(strat="B"),
                 "Population-mean posterior value": dict(strat="D"),
                 "SIA ignored": dict(plan_sia=np.zeros(2)), "Mean SIA used": dict(plan_sia=ps),
                 "Keratometry noise": dict(kn=KN), "Posterior noise": dict(pn=PN),
                 "Cylinder step 0.50 D": dict(step=0.5),
                 "Manual alignment (SD 4°)": dict(ax_err=4.0 * z["al"]),
                 "Guided alignment (SD 1.5°)": dict(ax_err=1.5 * z["al"]),
                 "Postoperative rotation": dict(ax_err=sr.axis_error(z, 0, 2.5, 0.03))}
        for k, ch in cases.items():
            m = mag_axis(sr.run(pop["ant"], pop["pca"], sia, z, **{**base, **ch})[0])[0]
            res.setdefault(k, {})[site] = (m.mean(), 100 * np.mean(m > .5))
    order = sorted(res, key=lambda k: -res[k]["Temporal"][0])
    sr.save("one_at_a_time.csv", ["Error source", "Temporal mean (D)", "Temporal >0.50 D (%)",
                                  "Superior mean (D)", "Superior >0.50 D (%)"],
            [[k, *(f"{v:.{p}f}" for s in SIA for v, p in zip(res[k][s], (2, 1)))] for k in order])
    return order, res


def breakeven(n=100000):
    rows = []
    for site, (c, a, sc) in SIA.items():
        rng = np.random.default_rng(sr.SEED + 5)
        z = sr.draw(rng, n)
        pop = make_population(rng, n)
        sia, ps = vec(c, a) + sc * z["sia"], vec(c, a)
        e = sr.axis_error(z, 1.5, 2.5, 0.03)
        f = lambda st, g: sr.pct(sr.run(pop["ant"], pop["pca"], sia, z, st, KN, g, e, sr.PCA_PLAN, ps)[0])
        g = np.arange(0, .41, .02)
        df = np.array([f("E", x) for x in g]) - f("D", 0)
        i = np.argmax(df < 0)
        rows.append([site, f"{np.interp(.08, g, df):+.1f}", f"{np.interp(PN, g, df):+.1f}",
                     f"{g[i-1] + .02*df[i-1]/(df[i-1]-df[i]):.2f}"])
    sr.save("breakeven.csv", ["Incision", "E-D at 0.08 D noise", f"E-D at {PN:.2f} D noise",
                              "Break-even extra noise (D)"], rows)


def figures(order, oat):
    th = np.linspace(0, 45, 181)
    fig, ax = plt.subplots(figsize=(3.45, 2.5))
    for i, c in enumerate((1, 2, 3, 4)):
        y = 2 * c * np.sin(np.deg2rad(th))
        ax.plot(th, y, color=C[i])
        ax.text(45.6, y[-1], f"{c}.00 D", va="center", fontsize=8)
    ax.axhline(.5, color=MUTED, lw=.9, ls="--")
    ax.text(44.5, .40, "0.50 D", ha="right", va="top", fontsize=7.5, color=MUTED)
    ax.set(xlabel="IOL misalignment (°)", ylabel="Residual astigmatism (D)", xlim=(0, 45), ylim=(0, 6))
    out(fig, "fig1_rotation")

    R, Pc = np.meshgrid(np.linspace(0, 20, 161), np.linspace(0, .6, 121))
    fig, axs = plt.subplots(1, 2, figsize=(7.1, 2.6), sharey=True, layout="constrained")
    for a, (lab, axis) in zip(axs, (("(a) With-the-rule", 90), ("(b) Against-the-rule", 180))):
        g = mag_axis(vec(2., axis) + vec(Pc, 180.) - vec(2., axis + R))[0]
        im = a.pcolormesh(R, Pc, g, cmap="Blues", vmin=0, vmax=2, shading="auto", rasterized=True)
        cs = a.contour(R, Pc, g, levels=[.5, 1.], colors=INK, linewidths=1)
        a.clabel(cs, fmt="%.2f D", fontsize=8)
        a.set(title=lab, xlabel="IOL rotation (°)")
        a.grid(False)
    axs[0].set_ylabel("Uncorrected posterior\nastigmatism (D)")
    fig.colorbar(im, ax=axs).set_label("Residual astigmatism (D)")
    out(fig, "fig2_interaction")

    fig, ax = plt.subplots(figsize=(3.45, 2.5))
    for k, site in enumerate(SIA):
        v = [sr.pct(D[site]["r"]["Guided", s]) for s in sr.STRATS]
        b = ax.bar(np.arange(5) + (k - .5) * .4, v, .37, color=C[k], label=f"{site} incision")
        ax.bar_label(b, fmt="%.0f", fontsize=8, padding=1)
    ax.set_xticks(range(5), list(sr.STRATS))
    ax.set(xlabel="Planning strategy", ylabel="Eyes with residual ≤ 0.50 D (%)", ylim=(0, 100))
    ax.grid(axis="x", visible=False)
    ax.legend(frameon=False, ncol=2, loc="lower center", bbox_to_anchor=(.5, 1.0))
    out(fig, "fig3_strategies")

    fig, axs = plt.subplots(1, 2, figsize=(7.1, 2.6), sharey=True, layout="constrained")
    for a, site, t in zip(axs, SIA, "ab"):
        for i, (s, ls) in enumerate(zip(sr.STRATS, ("-", "--", "-.", ":", (0, (5, 1, 1, 1, 1, 1))))):
            m = np.sort(mag_axis(D[site]["r"]["Guided", s])[0])
            a.plot(m, np.arange(1, N + 1) / N * 100, color=C[i], ls=ls, label=f"{s}: {NAMES[s]}")
        a.axvline(.5, color=MUTED, lw=.9, ls="--")
        a.set(title=f"({t}) {site} incision", xlabel="Residual astigmatism (D)", xlim=(0, 1.5), ylim=(0, 100))
    axs[0].set_ylabel("Cumulative eyes (%)")
    fig.legend(*axs[0].get_legend_handles_labels(), loc="outside lower center", ncol=3, frameon=False)
    out(fig, "fig4_cumulative")

    fig, axs = plt.subplots(1, 2, figsize=(7.1, 3.3), sharey=True, layout="constrained")
    for a, s, col, t in zip(axs, "AE", (C[0], C[2]), "ab"):
        r = D["Superior"]["r"]["Guided", s]
        a.scatter(*r[:2500].T, s=3, color=col, alpha=.35, lw=0, rasterized=True)
        a.scatter(*r.mean(0), s=80, color="black", marker="+", lw=1.8, zorder=3)
        a.add_patch(plt.Circle((0, 0), .5, fill=False, ec=INK, lw=1, ls="--"))
        c, x = mag_axis(r.mean(0))
        a.set(title=f"({t}) Strategy {s}: centroid {c:.2f} D" + (f" × {x:.0f}°" if c >= .05 else ""),
              xlabel="C cos 2α (D)", xlim=(-1.6, 1.6), ylim=(-1.6, 1.6), aspect="equal")
    axs[0].set_ylabel("C sin 2α (D)")
    out(fig, "fig5_double_angle")

    fig, ax = plt.subplots(figsize=(3.45, 3.5))
    y = np.arange(len(order))[::-1]
    for k, site in enumerate(SIA):
        v = [oat[o][site][0] for o in order]
        b = ax.barh(y + (.5 - k) * .4, v, .37, color=C[k], label=f"{site} incision")
        ax.bar_label(b, fmt="%.2f", fontsize=7.5, padding=2)
    ax.set_yticks(y, order)
    ax.set(xlabel="Mean residual astigmatism (D)", xlim=(0, .56))
    ax.grid(axis="y", visible=False)
    ax.legend(frameon=False, loc="lower right")
    out(fig, "fig6_one_at_a_time")

    src = os.path.join(os.path.dirname(FINAL), "G_prcc.csv")
    rows = list(csv.DictReader(open(src, encoding="utf-8")))
    fig, ax = plt.subplots(figsize=(3.45, 3.0))
    y = np.arange(len(rows))[::-1]
    v = [float(r["PRCC_D"]) for r in rows]
    ax.barh(y, v, .62, color=[C[0] if x < 0 else C[1] for x in v])
    for yy, x in zip(y, v):
        ax.text(x + (.03 if x > 0 else -.03), yy, f"{x:+.2f}".replace("-", "−"), va="center",
                ha="left" if x > 0 else "right", fontsize=7.5)
    ax.axvline(0, color=INK, lw=.8)
    ax.set_yticks(y, [r["Input"].replace("(deg)", "(°)") for r in rows])
    ax.set(xlabel="Partial rank correlation with eyes ≤ 0.50 D", xlim=(-1.2, .45))
    ax.grid(axis="y", visible=False)
    out(fig, "fig7_combined_sensitivity")


if __name__ == "__main__":
    tables()
    o, res = one_at_a_time()
    breakeven()
    figures(o, res)
    print("\nwrote", FINAL)
