#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.10"
# dependencies = ["numpy>=1.26", "pandas>=2.0", "matplotlib>=3.8"]
# ///
"""Is a Walsh order-share objective a usable stand-in for counting local peaks?

Tuning antibody concentrations to minimise local peaks -- fewer peaks means
fewer escape routes for the virus -- needs thousands of evaluations of a 2^15
landscape. This asks whether a *compressed* objective, scoring only the Walsh
variance shares by epistatic order, reaches the same concentrations as the full
peak count, and whether it costs less.

    full        F -> count genotypes that beat all L single-mutation neighbours
    compressed  F -> FWHT -> mean epistatic order, sum_k k * share[k]

Both must build F over all 2^L genotypes first, so only the step after that
differs. Neither is obviously cheaper on paper: both are O(L*2^L), but counting
peaks materialises an (2^L, L) float64 gather -- 3.9 MB per evaluation at L=15
-- while the transform makes L in-place passes over a single 2^L array, 262 kB.
The memory traffic favours the transform; the arithmetic does not. Hence the
measurement.

Reduced L marginalises the Kd arrays, not F. Keeping the first L loci puts the
dropped ones in the high bits of the cube index, so the marginal is a reshape
and a mean. F is nonlinear in Kd, so this is the landscape of averaged binding
constants rather than the average of landscapes -- a real distinction, and the
reason each evaluation genuinely costs 2^L instead of always costing 2^15.

Fitness is the thermodynamic form from Mohanty & Shakhnovich's fld-a, matching
scripts/build_landscape_data.py:

    F = h / (1 + h + sum_i a_i),   h = [ACE2]/Kd_ACE2,   a_i = [Ab_i]/Kd_Ab_i

Only the four measured antibodies are searched; the designed FLD-a antibody is
held at zero.

Run with:  uv run scripts/compare_objectives.py
"""

from __future__ import annotations

import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
CSV = ROOT / "data" / "fitness_data.csv"
PNG = Path(__file__).resolve().parent / "compare_objectives.png"

N_LOCI = 15
N_CUBE = 1 << N_LOCI
ACE2_CONC = 1e-8          # fld-a HOST_CONC
FLOOR_LOG10 = 5.0

ACE2_LOG = "log10Kd_ACE2"
AB_LOG = ["log10Kd_CB6", "log10Kd_CoV555", "log10Kd_REGN10987", "log10Kd_S309"]
AB_NAMES = ["CB6", "LY-CoV555", "REGN10987", "S309"]

LOG_LO, LOG_HI = -12.0, -4.0
N_ITER = 1000
SEED = 20241214
L_LIST = [8, 10, 12, 15]

# notebooks/walsh_spectrum.ipynb cell 2
plt.rcParams.update({
    "figure.dpi": 110, "savefig.dpi": 110, "font.size": 10,
    "axes.grid": True, "grid.alpha": 0.25, "grid.linewidth": 0.6,
    "axes.spines.top": False, "axes.spines.right": False,
})
BLUE, ORANGE, GREEN, GREY = "#2a78d6", "#eb6834", "#2e8b57", "#6b7780"


# ---- transforms, from notebooks/walsh_spectrum.ipynb cell 4 ----------------
def fwht(a: np.ndarray) -> np.ndarray:
    """Fast Walsh-Hadamard transform (unnormalised), in hypercube index order."""
    a = np.array(a, dtype=np.float64, copy=True)
    h = 1
    while h < a.size:
        a = a.reshape(-1, 2 * h)
        x, y = a[:, :h].copy(), a[:, h:].copy()
        a[:, :h], a[:, h:] = x + y, x - y
        h *= 2
    return a.reshape(-1)


def order_table(L: int) -> np.ndarray:
    """Epistatic order |S| for every coefficient index of a 2^L cube."""
    idx = np.arange(1 << L)
    out = np.zeros(1 << L, dtype=np.int64)
    for j in range(L):
        out += (idx >> j) & 1
    return out


# ---- fitness, from scripts/build_landscape_data.py -------------------------
def fitness(ka_ace: np.ndarray, ka_ab: np.ndarray, ace_conc: float,
            ab_conc: np.ndarray) -> np.ndarray:
    """F = h / (1 + h + sum_i a_i), all terms being concentration / Kd."""
    h = ace_conc * ka_ace
    return h / (1.0 + h + ka_ab @ np.asarray(ab_conc, float))


def parse_genotypes(series: pd.Series) -> np.ndarray:
    """'[0 1 0 ...]' -> (n, 15) uint8 array."""
    return np.array(
        [list(map(int, g.strip("[]").split())) for g in series], dtype=np.uint8
    )


# ---- the two objectives ----------------------------------------------------
class Level:
    """Everything needed to evaluate both objectives at one value of L.

    Each objective's lookup table is built here, once, so neither is charged in
    the timing for setup the other avoids.
    """

    def __init__(self, L: int, ka_ace: np.ndarray, ka_ab: np.ndarray):
        self.L = L
        self.size = 1 << L
        self.ka_ace = ka_ace
        self.ka_ab = ka_ab
        # full: neighbour index table, (2^L, L)
        idx = np.arange(self.size)
        self.neighbours = np.stack([idx ^ (1 << j) for j in range(L)], axis=1)
        # compressed: popcount table and the order vector
        self.order = order_table(L)
        self.ks = np.arange(1, L + 1)

    def peaks(self, conc: np.ndarray) -> float:
        f = fitness(self.ka_ace, self.ka_ab, ACE2_CONC, conc)
        return float((f[:, None] > f[self.neighbours]).all(axis=1).sum())

    def mean_order(self, conc: np.ndarray) -> float:
        f = fitness(self.ka_ace, self.ka_ab, ACE2_CONC, conc)
        b = fwht(f) / self.size
        power = b * b
        var = power[1:].sum()
        if var <= 0:
            return 0.0
        shares = np.bincount(self.order[1:], weights=power[1:],
                             minlength=self.L + 1)[1:] / var
        return float((self.ks * shares).sum())


OBJECTIVES = {"full": "peaks", "compressed": "mean_order"}


# ---- simulated annealing ---------------------------------------------------
def draw_stream(rng: np.random.Generator, n_iter: int, dim: int):
    """Pre-draw every random number both runs will consume.

    Seeding one generator inside each loop is not enough: the objectives accept
    different moves, so the draw counts drift apart and the proposal sequences
    stop being comparable after the first divergence. Pre-drawing makes
    'identical proposal sequence' literally true.
    """
    steps = rng.normal(0.0, 1.0, size=(n_iter, dim))
    accepts = rng.random(n_iter)
    return steps, accepts


def anneal(level: Level, which: str, start: np.ndarray, steps: np.ndarray,
           accepts: np.ndarray, t0: float):
    score = getattr(level, OBJECTIVES[which])
    cur = start.copy()
    cur_val = score(cur)
    best, best_val = cur.copy(), cur_val
    n = len(steps)
    times = np.empty(n)
    for i in range(n):
        temp = t0 * (1.0 - i / n) + 1e-12
        prop = np.clip(cur + steps[i] * 0.6, LOG_LO, LOG_HI)
        t_start = time.perf_counter()
        val = score(np.power(10.0, prop))
        times[i] = (time.perf_counter() - t_start) * 1000.0
        d = val - cur_val
        if d <= 0 or accepts[i] < np.exp(-d / temp):
            cur, cur_val = prop, val
            if val < best_val:
                best, best_val = prop.copy(), val
    return best, best_val, times


def calibrate(level: Level, which: str, probes: np.ndarray) -> float:
    """T0 from the objective's own spread.

    Peak count is an integer in the tens; mean order is a float near 1.5. One
    shared schedule would make the search far more adventurous on one than the
    other and would confound 'the objectives disagree' with 'the search was
    tuned differently'.
    """
    score = getattr(level, OBJECTIVES[which])
    vals = np.array([score(np.power(10.0, p)) for p in probes])
    return float(max(vals.std(), 1e-9))


# ---- checks ----------------------------------------------------------------
def self_test(level15: Level) -> None:
    """If the transform is wrong, nothing downstream means anything."""
    rng = np.random.default_rng(0)
    L_small = 4
    g = rng.normal(size=1 << L_small)
    sign = np.array([[(-1) ** bin(s & x).count("1") for x in range(1 << L_small)]
                     for s in range(1 << L_small)])
    assert np.allclose(fwht(g), sign @ g), "FWHT disagrees with the direct definition"

    f = fitness(level15.ka_ace, level15.ka_ab, ACE2_CONC, np.full(4, 1e-8))
    b = fwht(f) / N_CUBE
    parseval = abs((b * b).sum() - (f * f).mean())
    roundtrip = np.abs(fwht(b) - f).max()
    assert parseval < 1e-9, f"Parseval off by {parseval:.3e}"
    assert roundtrip < 1e-9, f"round trip off by {roundtrip:.3e}"
    print(f"  FWHT matches the direct definition; Parseval {parseval:.2e}, "
          f"round trip {roundtrip:.2e}")


def main() -> None:
    print(f"reading {CSV.relative_to(ROOT)} ...")
    df = pd.read_csv(CSV, usecols=[ACE2_LOG, *AB_LOG, "genotype"])
    df = df.dropna(subset=[ACE2_LOG, *AB_LOG]).reset_index(drop=True)
    bits = parse_genotypes(df["genotype"])

    # LSB-first cube index: locus j at bit j. This is the notebooks' convention,
    # and the one the FWHT, the order table and the reshape below all assume.
    # It is NOT build_landscape_data.py's genotype_codes(), which is MSB-first.
    cube_idx = (bits.astype(np.int64) << np.arange(N_LOCI)).sum(axis=1)
    assert np.array_equal(np.sort(cube_idx), np.arange(N_CUBE)), "not a complete hypercube"
    print(f"  {len(df):,} genotypes over {N_LOCI} loci")

    def to_cube(values: np.ndarray) -> np.ndarray:
        out = np.empty(N_CUBE)
        out[cube_idx] = values
        return out

    ka_ace_full = to_cube(np.power(10.0, df[ACE2_LOG].to_numpy(float)))
    ka_ab_full = np.column_stack(
        [to_cube(np.power(10.0, df[c].to_numpy(float))) for c in AB_LOG]
    )

    # Keeping the first L loci in dataset order puts the dropped loci in the
    # high bits, so marginalising is a reshape and a mean. The choice of which
    # loci to keep is arbitrary but reproducible -- stated, not hidden.
    def reduce_to(L: int) -> Level:
        drop = N_LOCI - L
        ace = ka_ace_full.reshape(1 << drop, 1 << L).mean(axis=0)
        ab = np.column_stack([
            ka_ab_full[:, k].reshape(1 << drop, 1 << L).mean(axis=0)
            for k in range(len(AB_LOG))
        ])
        return Level(L, ace, ab)

    levels = {L: reduce_to(L) for L in L_LIST}
    lv15 = levels[15]

    print("\nself-test")
    self_test(lv15)
    assert np.array_equal(lv15.ka_ace, ka_ace_full), "L=15 reduction must be a no-op"
    assert np.array_equal(lv15.ka_ab, ka_ab_full), "L=15 reduction must be a no-op"
    print("  L=15 marginalisation is the identity, as it must be")

    ref = np.full(4, 1e-8)
    print(f"  local peaks at the 10 nM reference cocktail: "
          f"{lv15.peaks(ref):.0f}   (the viz reports 41)")
    print(f"  mean epistatic order there: {lv15.mean_order(ref):.4f}")

    # ---- the two searches, on one shared random stream ---------------------
    rng = np.random.default_rng(SEED)
    start = rng.uniform(LOG_LO, LOG_HI, size=4)
    probes = rng.uniform(LOG_LO, LOG_HI, size=(30, 4))
    steps, accepts = draw_stream(rng, N_ITER, 4)

    print(f"\nannealing {N_ITER} iterations over 4 log10 concentrations, "
          f"clamped to [{LOG_LO:.0f}, {LOG_HI:.0f}]")
    print(f"  start  {np.array2string(start, precision=3)}")

    results = {}
    for which in OBJECTIVES:
        t0 = calibrate(levels[15], which, probes)
        best, best_val, times = anneal(levels[15], which, start, steps, accepts, t0)
        results[which] = {"x": best, "val": best_val, "times": times, "t0": t0}
        print(f"  {which:<11} T0 = {t0:.4g}  (from its own spread over 30 probes)")

    # The proposal stream must have been identical for both.
    assert steps.shape == (N_ITER, 4) and accepts.shape == (N_ITER,)
    print(f"  both runs consumed the same {N_ITER} proposals and {N_ITER} uniforms")

    # ---- 1. agreement ------------------------------------------------------
    xf, xc = results["full"]["x"], results["compressed"]["x"]
    print("\n1. FINAL CONCENTRATIONS  (log10 M)")
    print(f"   {'antibody':<12}{'full':>10}{'compressed':>13}{'diff':>9}")
    for k, name in enumerate(AB_NAMES):
        print(f"   {name:<12}{xf[k]:>10.3f}{xc[k]:>13.3f}{xc[k] - xf[k]:>+9.3f}")
    print(f"   {'':<12}{'':>10}{'':>13}{'':>9}")
    print(f"   max coordinate difference: {np.abs(xc - xf).max():.3f} log10 units")

    # Coordinates can differ while outcomes match, so judge on the shared
    # target: what peak count does each optimum actually achieve?
    pf, pc = lv15.peaks(np.power(10.0, xf)), lv15.peaks(np.power(10.0, xc))
    mf, mc = lv15.mean_order(np.power(10.0, xf)), lv15.mean_order(np.power(10.0, xc))
    print("\n   Judged on the shared target -- local peak count at each optimum:")
    print(f"   {'optimum found by':<20}{'peaks':>8}{'mean order':>13}")
    print(f"   {'full':<20}{pf:>8.0f}{mf:>13.4f}")
    print(f"   {'compressed':<20}{pc:>8.0f}{mc:>13.4f}")
    print(f"   {'reference 10 nM':<20}{lv15.peaks(ref):>8.0f}{lv15.mean_order(ref):>13.4f}")
    verdict = "the same answer" if pc == pf else f"a landscape with {pc - pf:+.0f} peaks"
    print(f"\n   -> optimising the compressed objective reaches {verdict}.")

    # ---- 2. cost at L=15 ---------------------------------------------------
    print("\n2. COST PER EVALUATION  (L = 15, over "
          f"{N_ITER:,} evaluations each)")
    print(f"   {'objective':<13}{'mean ms':>10}{'median':>10}{'p95':>10}")
    for which in OBJECTIVES:
        t = results[which]["times"]
        print(f"   {which:<13}{t.mean():>10.3f}{np.median(t):>10.3f}"
              f"{np.percentile(t, 95):>10.3f}")
    ratio = results["compressed"]["times"].mean() / results["full"]["times"].mean()
    cheaper = "cheaper" if ratio < 1 else "more expensive"
    print(f"\n   -> compressed is {1/ratio if ratio < 1 else ratio:.2f}x {cheaper}.")

    # ---- 3. scaling with L -------------------------------------------------
    print("\n3. SCALING WITH L  (mean ms per evaluation, 40 evaluations each)")
    print(f"   {'L':>4}{'genotypes':>12}{'full ms':>11}{'compressed ms':>15}{'ratio':>8}")
    scaling = {w: [] for w in OBJECTIVES}
    probe_conc = np.power(10.0, probes[:40 if len(probes) >= 40 else len(probes)])
    for L in L_LIST:
        lv = levels[L]
        row = {}
        for which in OBJECTIVES:
            score = getattr(lv, OBJECTIVES[which])
            for p in probe_conc[:3]:      # warm up, not timed
                score(p)
            ts = []
            for _ in range(40 // len(probe_conc) + 1):
                for p in probe_conc:
                    t_start = time.perf_counter()
                    score(p)
                    ts.append((time.perf_counter() - t_start) * 1000.0)
            row[which] = float(np.mean(ts[:40]))
            scaling[which].append(row[which])
        print(f"   {L:>4}{lv.size:>12,}{row['full']:>11.3f}"
              f"{row['compressed']:>15.3f}{row['compressed']/row['full']:>8.2f}")

    # ---- plot --------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(7, 4.2))
    ax.plot(L_LIST, scaling["full"], lw=2, marker="o", ms=6, color=BLUE,
            label="full — count local peaks")
    ax.plot(L_LIST, scaling["compressed"], lw=2, marker="o", ms=6, color=ORANGE,
            label="compressed — Walsh order shares")
    ax.set_yscale("log")
    ax.set_xticks(L_LIST)
    ax.set_xlabel("Loci $L$  (landscape has $2^L$ genotypes)")
    ax.set_ylabel("ms per evaluation")
    ax.set_title("Both objectives must build $F$ first; only the step after differs")
    ax.legend(frameon=False, fontsize=9)
    fig.suptitle("Figure — Cost of the two objectives against landscape size", y=1.02)
    fig.tight_layout()
    fig.savefig(PNG, bbox_inches="tight")
    print(f"\nwrote {PNG.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
