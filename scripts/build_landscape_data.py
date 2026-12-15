#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.10"
# dependencies = ["numpy>=1.26", "pandas>=2.0"]
# ///
"""Build the data payload for the interactive 3D fitness-landscape prototype.

Reads ``data/fitness_data.csv`` (32,768 SARS-CoV-2 RBD genotypes over the 15
mutations separating Wuhan Hu-1 from Omicron BA.1) and emits
``viz/landscape_data.json``, fetched by ``viz/index.html``.

Fitness uses the thermodynamic form from Mohanty & Shakhnovich's ``fld-a``
(``evotrap.py``, ``calc_fitness``), in which every term is a real occupancy
ratio, concentration over dissociation constant:

    F = h / (1 + h + sum_i a_i),   h = [ACE2]/Kd_ACE2,   a_i = [Ab_i]/Kd_Ab_i

Because dG = RT ln Kd, the Boltzmann factor exp(-dG/RT) in ``evotrap.py`` is
exactly 1/Kd, so the measured Tite-seq dissociation constants can be used
directly and every concentration is in molar. That is the point of this
parameterisation: the sliders mean something physical.

This is deliberately NOT the Wang et al. (2024) logistic form that produced the
dataset's ``pred_f`` column. That form softens ln Kd by a fitted T = 1.6 rather
than RT, so its concentration parameters carry fractional units and can never be
molar. See README.md for both equations and the relationship between them.

Run with:  uv run scripts/build_landscape_data.py
"""

from __future__ import annotations

import base64
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
CSV = ROOT / "data" / "fitness_data.csv"
OUT = ROOT / "viz" / "landscape_data.json"

# RT at 298 K in kcal/mol, as used by fld-a. Kept for documentation: the model
# below consumes Kd directly, so RT never enters the arithmetic.
RT_KCAL = 0.592

# Host receptor concentration, fixed at fld-a's HOST_CONC.
ACE2_CONC = 1e-8  # molar

ACE2_LOG = "log10Kd_ACE2"
AB_LOG = ["log10Kd_CB6", "log10Kd_CoV555", "log10Kd_REGN10987", "log10Kd_S309"]
AB_LABELS = ["CB6 (LY-CoV016)", "LY-CoV555", "REGN10987", "S309"]
# Affinities too weak to measure are pinned at -log10 Kd = 5.
FLOOR_LOG10 = 5.0

# A fifth antibody, designed by fld-a's MCMC rather than measured. Its four
# affinities come from fld-a's calibrated Potts model; see
# scripts/extract_flda_antibody.py, which writes this file.
FLDA_JSON = ROOT / "data" / "flda_antibody.json"
FLDA_LABEL = "FLD-a (designed)"

AB_ALL_LABELS = [*AB_LABELS, FLDA_LABEL]
N_AB = len(AB_ALL_LABELS)

N_LOCI = 15
# Reference antibody environment: the four measured antibodies at 10 nM, and the
# designed one switched off, so the default view is the landscape as it was
# before FLD-a existed. Raising its slider is the comparison.
DEFAULT_REF_AB = np.array([1e-8] * len(AB_LOG) + [0.0])


def parse_genotypes(series: pd.Series) -> np.ndarray:
    """'[0 1 0 ...]' -> (n, 15) uint8 array."""
    return np.array(
        [list(map(int, g.strip("[]").split())) for g in series], dtype=np.uint8
    )


def genotype_codes(bits: np.ndarray) -> np.ndarray:
    """Pack bits into a 15-bit code. Locus j occupies bit (14 - j)."""
    weights = (1 << (N_LOCI - 1 - np.arange(N_LOCI))).astype(np.uint32)
    return (bits.astype(np.uint32) * weights).sum(axis=1).astype(np.uint16)


def mutation_names(df: pd.DataFrame, bits: np.ndarray) -> list[str]:
    """Recover the per-locus mutation name from the single-mutant rows."""
    names: list[str | None] = [None] * N_LOCI
    singles = df.index[bits.sum(axis=1) == 1]
    for i in singles:
        locus = int(np.argmax(bits[df.index.get_loc(i)]))
        raw = str(df.at[i, "mutations_x"])
        name = raw.strip("[]").replace("'", "").strip()
        if names[locus] is None:
            names[locus] = name
    return [n if n else f"locus{j}" for j, n in enumerate(names)]


def flda_ka(bits: np.ndarray, names: list[str]) -> np.ndarray:
    """1/Kd for the designed antibody, one value per genotype.

    fld-a's Potts model discriminates only at RBD 484/485/486/493, and only 484
    and 493 vary across this hypercube, so the result takes four distinct values
    and is flat along the other thirteen loci. That is the published model's
    reach, not a shortcut taken here.
    """
    spec = json.loads(FLDA_JSON.read_text())
    try:
        j484 = names.index(spec["loci"]["484"])
        j493 = names.index(spec["loci"]["493"])
    except ValueError:
        raise SystemExit(
            f"{FLDA_JSON.name} expects loci {spec['loci']['484']} and "
            f"{spec['loci']['493']}, which are not among this dataset's mutations"
        ) from None

    log10ka = np.empty(len(bits))
    for b484 in (0, 1):
        for b493 in (0, 1):
            mask = (bits[:, j484] == b484) & (bits[:, j493] == b493)
            log10ka[mask] = spec["values"][f"{b484}{b493}"]["log10Ka"]
    return np.power(10.0, log10ka)


def fitness(ka_ace: np.ndarray, ka_ab: np.ndarray, ace_conc: float,
            ab_conc: np.ndarray) -> np.ndarray:
    """F = h / (1 + h + sum_i a_i), all terms being concentration / Kd."""
    h = ace_conc * ka_ace
    return h / (1.0 + h + ka_ab @ np.asarray(ab_conc, float))


def pca_2d(X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return (n, 2) scores and the full explained-variance ratio vector."""
    Xc = X - X.mean(axis=0)
    U, s, Vt = np.linalg.svd(Xc, full_matrices=False)
    var = s**2
    evr = var / var.sum()
    scores = Xc @ Vt[:2].T
    return scores, evr


def b64_f32(a: np.ndarray) -> str:
    return base64.b64encode(np.ascontiguousarray(a, dtype="<f4").tobytes()).decode()


def b64_u16(a: np.ndarray) -> str:
    return base64.b64encode(np.ascontiguousarray(a, dtype="<u2").tobytes()).decode()


def main() -> None:
    print(f"reading {CSV.relative_to(ROOT)} ...")
    needed = [ACE2_LOG, *AB_LOG, "genotype", "mutations_x", "n_mutations"]
    df = pd.read_csv(CSV, usecols=needed)

    n_before = len(df)
    df = df.dropna(subset=[ACE2_LOG, *AB_LOG]).reset_index(drop=True)
    print(f"  rows: {len(df)} (dropped {n_before - len(df)} with missing affinities)")

    bits = parse_genotypes(df["genotype"])
    codes = genotype_codes(bits)
    if len(np.unique(codes)) != len(codes):
        raise SystemExit("genotype codes are not unique")
    full_cube = len(codes) == 1 << N_LOCI and np.array_equal(
        np.sort(codes), np.arange(1 << N_LOCI, dtype=np.uint16)
    )
    print(f"  complete hypercube: {full_cube}")

    names = mutation_names(df, bits)
    print(f"  mutations: {', '.join(names)}")

    # ---- association constants ---------------------------------------------
    # The CSV's log10Kd_* columns hold -log10 Kd, so 1/Kd = 10**(column).
    ka_ace = np.power(10.0, df[ACE2_LOG].to_numpy(float))
    ka_ab = np.empty((len(df), N_AB))
    for k, col in enumerate(AB_LOG):
        ka_ab[:, k] = np.power(10.0, df[col].to_numpy(float))
        frac = float((df[col].to_numpy(float) <= FLOOR_LOG10 + 1e-4).mean())
        print(f"  {AB_LABELS[k]:<18} floored {frac:6.1%}  "
              f"median Kd {1.0 / np.median(ka_ab[:, k]):.3g} M")
    # The designed antibody is computed, not measured, so the detection floor
    # does not apply to it.
    ka_ab[:, -1] = flda_ka(bits, names)
    n_flda = len(np.unique(ka_ab[:, -1]))
    print(f"  {FLDA_LABEL:<18} {n_flda} distinct   "
          f"median Kd {1.0 / np.median(ka_ab[:, -1]):.3g} M  "
          f"(varies only at 484/493)")
    print(f"  {'ACE2':<18} {'':14} median Kd {1.0 / np.median(ka_ace):.3g} M")

    f_ref = fitness(ka_ace, ka_ab, ACE2_CONC, DEFAULT_REF_AB)
    print(f"  reference condition ([ACE2]=10 nM, measured antibodies 10 nM, "
          f"FLD-a off): "
          f"F {f_ref.min():.4f} .. {f_ref.max():.4f}")

    # Unlike the Wang logistic form, removing all antibody does NOT flatten the
    # landscape here: F = h/(1+h) still varies with ACE2 affinity.
    f_noab = fitness(ka_ace, ka_ab, ACE2_CONC, np.zeros(N_AB))
    print(f"  no antibody: F {f_noab.min():.4f} .. {f_noab.max():.4f} "
          f"(std {f_noab.std():.4f}) — a real landscape, not flat")

    # ---- projections -------------------------------------------------------
    onehot = np.zeros((len(df), 2 * N_LOCI))
    for j in range(N_LOCI):
        onehot[:, 2 * j] = 1 - bits[:, j]
        onehot[:, 2 * j + 1] = bits[:, j]
    xy_onehot, evr_onehot = pca_2d(onehot)
    print(
        f"  one-hot PCA   PC1={evr_onehot[0]:.4f} PC2={evr_onehot[1]:.4f} "
        f"sum={evr_onehot[:2].sum():.4f}  (degenerate: axes are arbitrary)"
    )

    weights = np.array(
        [f_ref[bits[:, j] == 1].mean() - f_ref[bits[:, j] == 0].mean() for j in range(N_LOCI)]
    )
    xy_eff, evr_eff = pca_2d(bits.astype(float) * weights)
    print(
        f"  effect-weighted PCA  PC1={evr_eff[0]:.4f} PC2={evr_eff[1]:.4f} "
        f"sum={evr_eff[:2].sum():.4f}"
    )
    order = np.argsort(-np.abs(weights))
    top = ", ".join(f"{names[j]} {weights[j]:+.4f}" for j in order[:3])
    print(f"  largest effect weights: {top}")

    payload = {
        "n": int(len(df)),
        "nLoci": N_LOCI,
        "model": "mohanty",
        "RT": RT_KCAL,
        "aceConc": ACE2_CONC,
        "fullCube": bool(full_cube),
        "mutations": names,
        "antibodies": AB_ALL_LABELS,
        "defaultAb": DEFAULT_REF_AB.tolist(),
        "effectWeights": [float(w) for w in weights],
        "evr": {
            "onehot": [float(x) for x in evr_onehot[:4]],
            "onehotSum2": float(evr_onehot[:2].sum()),
            "effect": [float(x) for x in evr_eff[:4]],
            "effectSum2": float(evr_eff[:2].sum()),
        },
        "codes": b64_u16(codes),
        "cols": {
            "xOnehot": b64_f32(xy_onehot[:, 0]),
            "yOnehot": b64_f32(xy_onehot[:, 1]),
            "xEffect": b64_f32(xy_eff[:, 0]),
            "yEffect": b64_f32(xy_eff[:, 1]),
            "kaAce": b64_f32(ka_ace),
            **{f"ka{k}": b64_f32(ka_ab[:, k]) for k in range(N_AB)},
        },
    }

    OUT.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(payload, separators=(",", ":"))
    OUT.write_text(text)
    print(f"wrote {OUT.relative_to(ROOT)}  ({len(text) / 1e6:.2f} MB)")


if __name__ == "__main__":
    main()
