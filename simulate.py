"""
Computational analysis of residual astigmatism after toric IOL implantation
under rotational and corneal variations.

Method: astigmatic power-vector (double-angle) analysis + Monte Carlo
simulation of a virtual cataract population. All powers are expressed at the
corneal plane. Every parameter that comes from the literature is collected in
PARAMS below so it can be cited and changed in one place.

Run:  python simulate.py          (outputs go to ./results)
"""
import csv
import os

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
os.makedirs(OUT, exist_ok=True)

SEED = 2026
N_EYES = 20000

# ---------------------------------------------------------------------------
# Model parameters  (CITE A SOURCE FOR EACH IN THE METHODS SECTION)
# ---------------------------------------------------------------------------
PARAMS = dict(
    # Anterior corneal astigmatism of toric candidates (D), log-normal, clipped
    ant_median=1.75, ant_sigma_log=0.35, ant_min=1.0, ant_max=4.0,
    # Share of eyes by axis orientation of the steep anterior meridian
    p_wtr=0.40, p_atr=0.40,  # remainder oblique
    axis_spread_deg=12.0,
    # Posterior corneal astigmatism (Koch et al. 2012: mean ~0.30 D,
    # steep posterior meridian vertical in ~87% -> net against-the-rule effect)
    pca_mean=0.30, pca_sd=0.15, p_pca_atr=0.87,
    # Surgically induced astigmatism, temporal clear-corneal incision:
    # flattens the horizontal meridian -> net steepening at 90 deg.
    # Mean SIA *vector* ~0.13 D @ 95 for 2.4 mm temporal CCI (Koch 2015).
    # Superior incision values are set in SITES below.
    sia_mean=0.15, sia_sd=0.10, sia_axis=90.0, sia_axis_sd=10.0,
    # Measurement noise, SD per power-vector component (D)
    kerat_noise=0.12,   # automated keratometry / optical biometry
    tomo_noise=0.18,    # tomography total corneal power (posterior adds noise)
    # Toric IOL cylinder availability at corneal plane (D step)
    iol_step=0.50,
    # Intraoperative alignment error SD (deg)
    align_manual_sd=4.0, align_guided_sd=1.5,
    # Early postoperative rotation: mixture of small rotations and a tail
    rot_sd=2.5, p_large_rot=0.03, large_rot_min=10.0, large_rot_max=25.0,
)

# Colour-blind-safe categorical order (Okabe-Ito), fixed, never cycled
C = ["#0072B2", "#E69F00", "#009E73", "#CC79A7", "#56B4E9", "#D55E00"]
INK, MUTED, GRID = "#222222", "#666666", "#DDDDDD"

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 9, "axes.edgecolor": MUTED,
    "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
    "lines.linewidth": 2, "figure.dpi": 150, "savefig.dpi": 300,
    "savefig.bbox": "tight",
})


# ---------------------------------------------------------------------------
# Vector helpers (double-angle representation)
# ---------------------------------------------------------------------------
def vec(mag, axis_deg):
    a = np.deg2rad(2.0 * np.asarray(axis_deg, dtype=float))
    mag = np.asarray(mag, dtype=float)
    return np.stack([mag * np.cos(a), mag * np.sin(a)], axis=-1)


def mag_axis(v):
    mag = np.hypot(v[..., 0], v[..., 1])
    axis = (np.rad2deg(np.arctan2(v[..., 1], v[..., 0])) / 2.0) % 180.0
    return mag, axis


def ang_diff(a, b):
    """Smallest difference between two axes (0-90 deg)."""
    d = np.abs((np.asarray(a) - np.asarray(b)) % 180.0)
    return np.minimum(d, 180.0 - d)


# ---------------------------------------------------------------------------
# Virtual population
# ---------------------------------------------------------------------------
def make_population(rng, n, P=PARAMS):
    mag = np.exp(rng.normal(np.log(P["ant_median"]), P["ant_sigma_log"], n))
    mag = np.clip(mag, P["ant_min"], P["ant_max"])
    u = rng.random(n)
    kind = np.where(u < P["p_wtr"], "WTR",
                    np.where(u < P["p_wtr"] + P["p_atr"], "ATR", "Oblique"))
    axis = np.empty(n)
    sp = P["axis_spread_deg"]
    w, a, o = kind == "WTR", kind == "ATR", kind == "Oblique"
    axis[w] = 90 + rng.normal(0, sp, w.sum())
    axis[a] = (180 + rng.normal(0, sp, a.sum())) % 180
    obl = rng.uniform(30, 60, o.sum())
    axis[o] = np.where(rng.random(o.sum()) < 0.5, obl, obl + 90)
    ant = vec(mag, axis)

    pmag = np.clip(rng.normal(P["pca_mean"], P["pca_sd"], n), 0, None)
    paxis = np.where(rng.random(n) < P["p_pca_atr"],
                     (180 + rng.normal(0, sp, n)) % 180, rng.uniform(0, 180, n))
    pca = vec(pmag, paxis)

    smag = np.clip(rng.normal(P["sia_mean"], P["sia_sd"], n), 0, None)
    sia = vec(smag, P["sia_axis"] + rng.normal(0, P["sia_axis_sd"], n))
    return dict(ant=ant, pca=pca, sia=sia, kind=kind, pre_axis=axis % 180)


def simulate(pop, rng, plan_pca="tomo", plan_sia="mean", noise=True,
             step=PARAMS["iol_step"], align_sd=PARAMS["align_manual_sd"],
             rotation=True, P=PARAMS):
    n = len(pop["kind"])
    true_total = pop["ant"] + pop["pca"] + pop["sia"]  # what the IOL must cancel

    # --- what the surgeon measures / assumes ---------------------------------
    ant_meas = pop["ant"] + (rng.normal(0, P["kerat_noise"], (n, 2)) if noise else 0)
    if plan_pca == "none":
        k = ant_meas
    elif plan_pca == "mean":       # population-average posterior adjustment
        k = ant_meas + vec(P["pca_mean"], 180.0)
    elif plan_pca == "true":       # individual posterior known exactly
        k = ant_meas + pop["pca"]
    elif plan_pca == "tomo":       # measured total corneal astigmatism
        k = pop["ant"] + pop["pca"] + (
            rng.normal(0, P["tomo_noise"], (n, 2)) if noise else 0)
    else:
        raise ValueError(plan_pca)

    if plan_sia == "none":
        target = k
    elif plan_sia == "mean":
        target = k + vec(P["sia_mean"], P["sia_axis"])
    elif plan_sia == "true":
        target = k + pop["sia"]
    else:
        raise ValueError(plan_sia)

    p_plan, ax_plan = mag_axis(target)
    p_iol = np.round(p_plan / step) * step if step else p_plan

    # --- where the lens ends up ---------------------------------------------
    ax_err = rng.normal(0, align_sd, n) if align_sd else np.zeros(n)
    if rotation:
        rot = rng.normal(0, P["rot_sd"], n)
        big = rng.random(n) < P["p_large_rot"]
        rot[big] = rng.choice([-1, 1], big.sum()) * rng.uniform(
            P["large_rot_min"], P["large_rot_max"], big.sum())
        ax_err = ax_err + rot
    iol = vec(p_iol, ax_plan + ax_err)

    resid = true_total - iol
    r_mag, r_axis = mag_axis(resid)
    return dict(resid=resid, mag=r_mag, axis=r_axis, axis_err=ax_err)


def summarise(r):
    m = r["mag"]
    n = len(m)
    p05 = np.mean(m <= 0.50)
    p10 = np.mean(m <= 1.00)
    cen = r["resid"].mean(axis=0)
    cmag, cax = mag_axis(cen)
    ci = lambda p: 1.96 * np.sqrt(p * (1 - p) / n)
    return dict(mean=m.mean(), sd=m.std(ddof=1), median=np.median(m),
                p05=100 * p05, p05_ci=100 * ci(p05),
                p10=100 * p10, p10_ci=100 * ci(p10),
                centroid=cmag, centroid_axis=cax)


def write_csv(name, header, rows):
    with open(os.path.join(OUT, name), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)


# ---------------------------------------------------------------------------
# Experiment 1 - rotation alone (analytic + simulation check)
# ---------------------------------------------------------------------------
def exp1_rotation():
    theta = np.linspace(0, 90, 181)
    cyls = [1.0, 2.0, 3.0, 4.0]
    fig, ax = plt.subplots(figsize=(4.6, 3.2))
    for i, c in enumerate(cyls):
        # numerical: cornea c@90, IOL c rotated by theta
        r, _ = mag_axis(vec(c, 90) - vec(c, 90 + theta))
        ax.plot(theta, r, color=C[i], label=f"{c:.0f} D")
        assert np.allclose(r, 2 * c * np.sin(np.deg2rad(theta)))  # 2C sin(theta)
    ax.axvline(30, color=MUTED, lw=0.8, ls="--")
    ax.text(31, 7.3, "30°: residual = intended\ncorrection", color=MUTED, fontsize=7.5,
            va="top")
    ax.set_xlabel("IOL axis misalignment (degrees)")
    ax.set_ylabel("Residual astigmatism (D)")
    ax.set_xlim(0, 90)
    ax.set_ylim(0, 8)
    ax.legend(title="Corneal astigmatism", frameon=False, fontsize=8)
    fig.savefig(os.path.join(OUT, "fig1_rotation.png"))
    plt.close(fig)

    rows = []
    for t in [1, 3, 5, 10, 15, 20, 30, 45]:
        loss = 100 * 2 * np.sin(np.deg2rad(t))
        rows.append([t, *[round(2 * c * np.sin(np.deg2rad(t)), 2) for c in cyls],
                     round(loss, 1)])
    write_csv("table1_rotation.csv",
              ["Rotation_deg", "Resid_1D", "Resid_2D", "Resid_3D", "Resid_4D",
               "Residual_as_pct_of_intended"], rows)
    return rows


# ---------------------------------------------------------------------------
# Experiment 2 - interaction: rotation x posterior corneal astigmatism (PCA)
# planned on anterior keratometry only, 2.0 D anterior astigmatism
# ---------------------------------------------------------------------------
def exp2_interaction():
    rot = np.linspace(0, 20, 81)
    pca = np.linspace(0, 0.6, 61)
    R, Pc = np.meshgrid(rot, pca)
    grids = {}
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.0), sharey=True)
    for ax, (label, axis) in zip(axes, [("With-the-rule (steep 90°)", 90),
                                        ("Against-the-rule (steep 180°)", 180)]):
        ant = vec(2.0, axis)
        total = ant + vec(Pc, 180.0)           # PCA acts against-the-rule
        iol = vec(2.0, axis + R)               # IOL chosen from anterior only
        g, _ = mag_axis(total - iol)
        grids[label] = g
        im = ax.pcolormesh(R, Pc, g, cmap="Blues", vmin=0, vmax=1.6, shading="auto")
        cs = ax.contour(R, Pc, g, levels=[0.5, 1.0], colors=INK, linewidths=0.8)
        ax.clabel(cs, fmt="%.1f D", fontsize=7)
        ax.set_title(label, fontsize=9, color=INK)
        ax.set_xlabel("IOL rotation (degrees)")
        ax.grid(False)
    axes[0].set_ylabel("Unaccounted posterior\ncorneal astigmatism (D)")
    cb = fig.colorbar(im, ax=axes, shrink=0.9)
    cb.set_label("Residual astigmatism (D)")
    fig.savefig(os.path.join(OUT, "fig2_rotation_x_pca.png"))
    plt.close(fig)

    rows = []
    for lbl, g in grids.items():
        for p in [0.0, 0.3, 0.5]:
            for t in [0, 5, 10]:
                i, j = np.argmin(abs(pca - p)), np.argmin(abs(rot - t))
                rows.append([lbl, p, t, round(g[i, j], 2)])
    write_csv("table2_rotation_x_pca.csv",
              ["Eye", "PCA_D", "Rotation_deg", "Residual_D"], rows)
    return rows


# ---------------------------------------------------------------------------
# Experiment 3 - Monte Carlo: planning strategy x alignment method
# ---------------------------------------------------------------------------
STRATEGIES = [
    ("A", "Anterior keratometry only", "none", "none"),
    ("B", "Anterior + mean SIA", "none", "mean"),
    ("C", "Anterior + mean PCA", "mean", "none"),
    ("D", "Anterior + mean PCA + mean SIA", "mean", "mean"),
    ("E", "Measured total cornea + mean SIA", "tomo", "mean"),
]
# Temporal incision flattens 180 -> steepens 90; superior flattens 90 -> steepens 180
# (name, SIA steepening axis, mean SIA magnitude D, SD D)
# Superior incisions are larger than temporal (assumed 2x; Piao & Joo 2020 show
# site dependence)
SITES = [("Temporal", 90.0, 0.15, 0.10), ("Superior", 180.0, 0.30, 0.15)]


def exp3_montecarlo():
    rows, results, pops = [], {}, {}
    for site, sia_axis, sia_mean, sia_sd in SITES:
        P = {**PARAMS, "sia_axis": sia_axis, "sia_mean": sia_mean, "sia_sd": sia_sd}
        pop = make_population(np.random.default_rng(SEED), N_EYES, P)
        pops[site] = pop
        for code, name, pp, ps in STRATEGIES:
            for align, sd in [("Manual marking", PARAMS["align_manual_sd"]),
                              ("Image-guided", PARAMS["align_guided_sd"])]:
                rng = np.random.default_rng(SEED + 1)  # common random numbers
                r = simulate(pop, rng, plan_pca=pp, plan_sia=ps, align_sd=sd, P=P)
                s = summarise(r)
                results[(site, code, align)] = (r, s)
                rows.append([site, code, name, align, round(s["mean"], 2),
                             round(s["sd"], 2), round(s["median"], 2),
                             f"{s['p05']:.1f} ± {s['p05_ci']:.1f}",
                             f"{s['p10']:.1f} ± {s['p10_ci']:.1f}",
                             round(s["centroid"], 2), round(s["centroid_axis"], 0)])
    write_csv("table3_strategies.csv",
              ["Incision", "Code", "Planning strategy", "Alignment", "Mean_D",
               "SD_D", "Median_D", "Pct_le_0.50D (95%CI)", "Pct_le_1.00D (95%CI)",
               "Centroid_D", "Centroid_axis_deg"], rows)

    # Figure 3: % eyes <= 0.50 D, image-guided, by incision site
    fig, ax = plt.subplots(figsize=(5.4, 3.0))
    x = np.arange(len(STRATEGIES))
    w = 0.36
    for k, ((site, *_), col) in enumerate(zip(SITES, [C[0], C[1]])):
        vals = [results[(site, s[0], "Image-guided")][1]["p05"] for s in STRATEGIES]
        errs = [results[(site, s[0], "Image-guided")][1]["p05_ci"] for s in STRATEGIES]
        b = ax.bar(x + (k - 0.5) * w, vals, w * 0.94, color=col,
                   label=f"{site} incision", yerr=errs, capsize=2,
                   error_kw=dict(ecolor=MUTED, lw=0.8))
        ax.bar_label(b, fmt="%.0f", fontsize=7, color=INK, padding=2)
    ax.set_xticks(x, [s[0] for s in STRATEGIES])
    ax.set_xlabel("Planning strategy (see Table 3)")
    ax.set_ylabel("Eyes with residual ≤ 0.50 D (%)")
    ax.set_ylim(0, 100)
    ax.grid(axis="x", visible=False)
    ax.legend(frameon=False, fontsize=8, loc="upper left", ncol=2)
    fig.savefig(os.path.join(OUT, "fig3_strategies.png"))
    plt.close(fig)

    # Figure 4: cumulative distribution, temporal incision, image-guided
    fig, ax = plt.subplots(figsize=(4.6, 3.2))
    for i, s in enumerate(STRATEGIES):
        m = np.sort(results[("Temporal", s[0], "Image-guided")][0]["mag"])
        ax.plot(m, np.arange(1, len(m) + 1) / len(m) * 100, color=C[i],
                label=f"{s[0]}: {s[1]}")
    ax.axvline(0.5, color=MUTED, lw=0.8, ls="--")
    ax.set_xlim(0, 1.5)
    ax.set_ylim(0, 100)
    ax.set_xlabel("Residual astigmatism (D)")
    ax.set_ylabel("Cumulative eyes (%)")
    ax.legend(frameon=False, fontsize=7, loc="lower right")
    fig.savefig(os.path.join(OUT, "fig4_cdf.png"))
    plt.close(fig)

    # Figure 5: double-angle plots, superior incision, strategy A vs E
    fig, axes = plt.subplots(1, 2, figsize=(6.6, 3.3), sharex=True, sharey=True)
    for ax, code, col in zip(axes, ["A", "E"], [C[0], C[4]]):
        r, s = results[("Superior", code, "Image-guided")]
        v = r["resid"][:3000]
        ax.scatter(v[:, 0], v[:, 1], s=3, color=col, alpha=0.35, lw=0)
        cen = r["resid"].mean(axis=0)
        ax.scatter(*cen, s=60, color=INK, marker="+", lw=1.8, zorder=3)
        ax.add_patch(plt.Circle((0, 0), 0.5, fill=False, ec=MUTED, lw=0.8, ls="--"))
        ax.set_aspect("equal")
        ax.set_xlim(-1.5, 1.5)
        ax.set_ylim(-1.5, 1.5)
        ax.axhline(0, color=GRID, lw=0.8)
        ax.axvline(0, color=GRID, lw=0.8)
        ax.set_title(f"Strategy {code}: centroid {s['centroid']:.2f} D × "
                     f"{s['centroid_axis']:.0f}°", fontsize=8.5, color=INK)
        ax.set_xlabel("C·cos2α (D)   (+ = steep 180° / ATR)")
    axes[0].set_ylabel("C·sin2α (D)")
    fig.savefig(os.path.join(OUT, "fig5_double_angle.png"))
    plt.close(fig)
    return rows, results, pops


# ---------------------------------------------------------------------------
# Experiment 4 - residual by pre-operative axis type (bias of PCA neglect)
# superior incision, where PCA and SIA do not cancel
# ---------------------------------------------------------------------------
def exp4_axis_type(pops, results):
    rows = []
    pop = pops["Superior"]
    for code in ["A", "D", "E"]:
        r, _ = results[("Superior", code, "Image-guided")]
        for kind in ["WTR", "ATR", "Oblique"]:
            k = pop["kind"] == kind
            # over-correction: residual axis flipped (> 45 deg) from pre-op axis
            flipped = ang_diff(r["axis"][k], pop["pre_axis"][k]) > 45
            big = r["mag"][k] > 0.5
            rows.append([code, kind, int(k.sum()), round(r["mag"][k].mean(), 2),
                         round(100 * np.mean(~big), 1),
                         round(100 * np.mean(flipped & big), 1),
                         round(100 * np.mean(~flipped & big), 1)])
    write_csv("table4_axis_type.csv",
              ["Strategy", "Preop_axis", "n", "Mean_resid_D", "Pct_le_0.50D",
               "Pct_overcorrected_gt_0.50D", "Pct_undercorrected_gt_0.50D"], rows)
    return rows


# ---------------------------------------------------------------------------
# Experiment 5 - one-at-a-time sensitivity analysis
# ---------------------------------------------------------------------------
def exp5_sensitivity(pop):
    ideal = dict(plan_pca="true", plan_sia="true", noise=False, step=None,
                 align_sd=0.0, rotation=False)
    factors = [
        ("Posterior cornea ignored", dict(plan_pca="none")),
        ("Population-mean PCA used", dict(plan_pca="mean")),
        ("SIA ignored", dict(plan_sia="none")),
        ("Population-mean SIA used", dict(plan_sia="mean")),
        ("Keratometry noise", dict(noise=True)),
        ("IOL cylinder step 0.50 D", dict(step=0.5)),
        ("Manual alignment (SD 4°)", dict(align_sd=PARAMS["align_manual_sd"])),
        ("Image-guided alignment (SD 1.5°)", dict(align_sd=PARAMS["align_guided_sd"])),
        ("Postoperative rotation", dict(rotation=True)),
    ]
    rows = []
    for name, change in factors:
        rng = np.random.default_rng(SEED + 2)
        r = simulate(pop, rng, **{**ideal, **change})
        rows.append([name, round(r["mag"].mean(), 3),
                     round(100 * np.mean(r["mag"] > 0.5), 1)])
    rows.sort(key=lambda x: x[1])
    write_csv("table5_sensitivity.csv",
              ["Error source (alone)", "Mean_residual_D", "Pct_gt_0.50D"], rows)

    fig, ax = plt.subplots(figsize=(5.4, 3.2))
    y = np.arange(len(rows))
    b = ax.barh(y, [r[1] for r in rows], 0.6, color=C[0])
    ax.bar_label(b, labels=[f"{r[1]:.2f} D" for r in rows], fontsize=7,
                 color=INK, padding=3)
    ax.set_yticks(y, [r[0] for r in rows])
    ax.set_xlabel("Mean residual astigmatism when acting alone (D)")
    ax.set_xlim(0, max(r[1] for r in rows) * 1.25)
    ax.grid(axis="y", visible=False)
    fig.savefig(os.path.join(OUT, "fig6_sensitivity.png"))
    plt.close(fig)
    return rows


def main():
    rng = np.random.default_rng(SEED)
    pop = make_population(rng, N_EYES)
    t1 = exp1_rotation()
    t2 = exp2_interaction()
    t3, res, pops = exp3_montecarlo()
    t4 = exp4_axis_type(pops, res)
    t5 = exp5_sensitivity(pop)

    m, _ = mag_axis(pop["ant"])
    print(f"Population: n={N_EYES}, anterior cyl mean {m.mean():.2f} D, "
          + ", ".join(f"{k} {np.mean(pop['kind'] == k) * 100:.0f}%"
                      for k in ["WTR", "ATR", "Oblique"]))
    for name, t in [("Table 1", t1), ("Table 2", t2), ("Table 3", t3),
                    ("Table 4", t4), ("Table 5", t5)]:
        print(f"\n{name}")
        for row in t:
            print("  ", row)


if __name__ == "__main__":
    main()
