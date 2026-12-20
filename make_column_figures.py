"""Redraw the two-panel figures (2, 4 and 5) at journal column width.

Run after make_revision_outputs.py.
"""
import numpy as np
import matplotlib.pyplot as plt
import make_revision_outputs as mo
from simulate import mag_axis, vec

plt.rcParams.update({"font.size": 7.5, "axes.labelsize": 7.5, "axes.titlesize": 7.5, "xtick.labelsize": 7, "ytick.labelsize": 7,
                     "legend.fontsize": 7.5})
R, Pc = np.meshgrid(np.linspace(0, 20, 81), np.linspace(0, .6, 61))
fig, axs = plt.subplots(1, 2, figsize=(3.45, 2.35), sharey=True, layout="constrained")
for a, (lab, ax_) in zip(axs, (("(a) WTR eye", 90), ("(b) ATR eye", 180))):
    z = mag_axis(vec(2., ax_) + vec(Pc, 180.) - vec(2., ax_ + R))[0]
    im = a.pcolormesh(R, Pc, z, cmap="Blues", vmin=0, vmax=2, shading="auto", rasterized=True)
    a.clabel(a.contour(R, Pc, z, levels=[.5, 1.], colors=mo.INK, linewidths=.9), fmt="%.2f D", fontsize=7)
    a.set(title=lab, xlabel="IOL rotation (°)", xticks=(0, 5, 10, 15, 20))
    a.grid(False)
axs[0].set_ylabel("Uncorrected PCA (D)")
fig.colorbar(im, ax=axs, location="bottom", shrink=.8, aspect=30).set_label("Residual astigmatism (D)")
mo.out(fig, "col_fig2")
fig, axs = plt.subplots(1, 2, figsize=(3.45, 2.3), sharey=True, layout="constrained")
for a, site, t in zip(axs, mo.SIA, "ab"):
    for i, (k, ls) in enumerate(zip("ABCDE", ("-", "--", "-.", ":", (0, (5, 1, 1, 1, 1, 1))))):
        v = np.sort(mag_axis(mo.D[site]["r"]["Guided", k])[0])
        a.plot(v, np.arange(1, mo.N + 1) / mo.N * 100, color=mo.C[i], ls=ls, label=k)
    a.axvline(.5, color=mo.MUTED, lw=.8, ls="--")
    a.set(title=f"({t}) {site}", xlabel="Residual (D)", xlim=(0, 1.5), ylim=(0, 100), xticks=(0, .5, 1, 1.5))
axs[0].set_ylabel("Cumulative eyes (%)")
fig.legend(*axs[0].get_legend_handles_labels(), loc="outside lower center", ncol=5, frameon=False, columnspacing=1)
mo.out(fig, "col_fig4")
fig, axs = plt.subplots(1, 2, figsize=(3.45, 2.0), sharey=True, layout="constrained")
for a, k, col, t in zip(axs, "AE", (mo.C[0], mo.C[2]), "ab"):
    v = mo.D["Superior"]["r"]["Guided", k]
    a.scatter(*v[:2500].T, s=1.5, color=col, alpha=.4, lw=0, rasterized=True)
    a.scatter(*v.mean(0), s=50, color="black", marker="+", lw=1.4, zorder=3)
    a.add_patch(plt.Circle((0, 0), .5, fill=False, ec=mo.INK, lw=.9, ls="--"))
    a.set(title=f"({t}) Strategy {k}", xlabel="C cos 2α (D)", xlim=(-1.6, 1.6), ylim=(-1.6, 1.6), aspect="equal",
          xticks=(-1, 0, 1), yticks=(-1, 0, 1))
axs[0].set_ylabel("C sin 2α (D)")
mo.out(fig, "col_fig5")
