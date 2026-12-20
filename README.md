# Toric IOL residual astigmatism simulation

Code and result tables for the paper *Computational Analysis of Residual Astigmatism in Toric Intraocular Lens Implantation Under Rotational and Corneal Variations*.

A power-vector (double-angle) model and a Monte Carlo simulation of virtual eyes are used to study how posterior corneal astigmatism, surgically induced astigmatism (SIA), measurement noise, lens power steps, misalignment and rotation combine after toric intraocular lens (IOL) implantation.

**This is a research simulation. It is not a medical device and must not be used to plan surgery.** It contains no patient data.

Result tables and figures are in `results.zip`. The scripts recreate the same folders.

## Run

Tested with Python 3.13.

```bash
pip install -r requirements.txt
python simulate.py
python simulate_revision.py
python make_revision_outputs.py
python make_column_figures.py
```

Run the scripts in this order. All random numbers use fixed seeds based on 2026, so the results are repeatable.

| Script | What it does | Output |
|---|---|---|
| `simulate.py` | Base model, input parameters (`PARAMS`) and the earlier analysis | `results/` |
| `simulate_revision.py` | Engine check, high-scatter SIA case, break-even noise, combined sensitivity (1,500 input sets), comparison with a published clinical series | `results_revision/` |
| `make_revision_outputs.py` | Main-case tables and figures | `results_revision/final/` |
| `make_column_figures.py` | Two-panel figures at column width | `results_revision/final/` |

`results/` holds the earlier analysis with older SIA values. The paper's main results are in `results_revision/final/`.

## Main case

| Input | Value |
|---|---|
| Virtual eyes | 20,000 |
| SIA, temporal incision | 0.13 D at 95 degrees |
| SIA, superior incision | 0.47 D at 1 degree |
| SIA scatter (assumed) | 0.10 D per vector component |
| Keratometry noise (assumed) | 0.12 D per vector component |
| Additional posterior noise (assumed) | 0.13 D per vector component |
| Alignment error, manual / image-guided | SD 4.0 / 1.5 degrees |
| Postoperative rotation | 97%: SD 2.5 degrees; 3%: 10 to 25 degrees |
| Lens cylinder step | 0.50 D at the corneal plane |

Planning strategies: **A** anterior cornea only, **B** A + mean SIA, **C** A + mean posterior correction, **D** A + both means, **E** measured total cornea + mean SIA.

## Conventions

- Cylinder is positive, in dioptres, at the corneal plane. The axis is the steep meridian, 0 to 180 degrees.
- Vector: `(C cos 2a, C sin 2a)`. A positive first component means against-the-rule astigmatism.
- Residual = anterior + posterior + SIA - lens correction.

## Known limits

- Compared with a published series of 131 eyes, the model is pessimistic (71.1% against 88.6% of eyes within 0.50 D).
- Lens tilt, decentration and individual lens-to-cornea cylinder ratios are not modelled.
- The model has not been validated on patient-level data.

## AI assistance

The code was written with help from an AI tool (Claude, Anthropic).
