#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.10"
# dependencies = ["numpy>=1.26", "torch>=2.2"]
# ///
"""Extract one fld-a *designed* antibody and score it on the fld_viz loci.

Mohanty & Shakhnovich's ``fld-a`` designs antibodies by MCMC over an 11-residue
paratope, scoring them with a Potts model trained on the LY-CoV555 epitope. That
model sees only four antigen contact residues -- RBD 484, 485, 486 and 493 (see
``antibody_preprocessing/antibody_contact_residues.txt``).

fld_viz's hypercube varies 15 RBD sites, of which exactly two are in that set:
``S:E484A`` and ``S:Q493R``. So a designed antibody's affinity over our 32,768
genotypes takes only **four** distinct values, one per (E484A, Q493R) bit pair,
and is flat along the other thirteen axes. That is a real property of the
published model, not an approximation made here.

This script runs once, against a local ``fld-a`` checkout, and writes those four
numbers to ``data/flda_antibody.json``. ``build_landscape_data.py`` then reads
that small file, so the regular build needs neither torch nor the fld-a clone.

Provenance note: ``evotrap.py`` writes its designed antibodies to
``evotrap/evotrap_data_wt.pkl``, which is **not** committed to fld-a. But
``evotrap_plots_wt.ipynb`` loads that pickle and echoes the whole dict, and the
arrays this script needs (``h_ensemble``, ``C_exponent_list``,
``best_designed_ab_list``) are printed in full, with no numpy ellipsis. We parse
them back out of the stored cell output and verify the shapes.

Run with:  uv run scripts/extract_flda_antibody.py
"""

from __future__ import annotations

import argparse
import ast
import json
import re
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "data" / "flda_antibody.json"

# fld-a's alphabet and geometry (evotrap.py).
AA = list("CMFILVWYAGTSNQDEHRKP")
L_AG, L_AB, K = 4, 11, 20
RT_KCAL = 0.592  # fld-a's `temperature`, kcal/mol
LN10 = np.log(10.0)

# The four antigen positions the Potts model sees, in its own order, and the
# fld_viz locus (if any) that varies each one. 485 and 486 are invariant across
# the hypercube, so they stay at wild type.
WT_ANTIGEN = {484: "E", 485: "G", 486: "F", 493: "Q"}
VARIABLE = {484: ("S:E484A", "A"), 493: ("S:Q493R", "R")}

NB_REL = "evotrap_plots_wt.ipynb"
KEYS = [
    "N_ITERATIONS", "C_exponent_list", "target_seq_list", "target_seq_list_single",
    "h_ensemble", "h_ensemble_single", "peak_fitness", "wt_fitness", "peak_dG_host",
    "wt_dG_host", "peak_dG_ab", "wt_dG_ab", "best_designed_ab_list",
]


def cell_output_text(nb_path: Path) -> str:
    """Concatenated stdout/repr text of the cell whose source is bare `evotrap_data`."""
    nb = json.loads(nb_path.read_text())
    for cell in nb["cells"]:
        if "".join(cell.get("source", [])).strip() != "evotrap_data":
            continue
        text = ""
        for out in cell.get("outputs", []):
            text += "".join(out.get("text", []))
            text += "".join(out.get("data", {}).get("text/plain", []))
        if "'h_ensemble':" in text:
            return text
    raise SystemExit(f"no `evotrap_data` cell with stored output in {nb_path}")


def numpy_block(text: str, key: str) -> np.ndarray:
    """Pull one `'key': array([...])` value out of a printed dict repr."""
    start = text.index(f"'{key}':") + len(key) + 4
    later = [text.index(f"'{k}':") for k in KEYS
             if k != key and text.find(f"'{k}':") > start]
    body = text[start: min(later) if later else len(text)].strip().rstrip("}").rstrip(",").strip()

    if not body.startswith("array(") or not body.endswith(")"):
        raise SystemExit(f"{key}: expected an array repr, got {body[:60]!r}")
    inner = body[len("array("):-1]
    if "..." in inner:
        raise SystemExit(
            f"{key}: numpy truncated this array with an ellipsis, so it cannot be "
            "recovered from the notebook. Re-run fld-a's evotrap.py to regenerate "
            "evotrap/evotrap_data_wt.pkl and read it directly."
        )
    inner = re.sub(r"\s+", " ", inner)
    return np.array(ast.literal_eval(inner.replace("nan", "None")), dtype=object).astype(float)


def one_hot(seq_idx: list[int]) -> np.ndarray:
    x = np.zeros((len(seq_idx), K))
    for i, a in enumerate(seq_idx):
        x[i, int(a)] = 1.0
    return x


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--fld-a", type=Path, default=ROOT.parent / "fld-a",
                    help="path to a local fld-a checkout (default: ../fld-a)")
    ap.add_argument("--conc-index", type=int, default=None,
                    help="index into C_exponent_list (default: nearest 1e-8 M)")
    ap.add_argument("--iteration", type=int, default=None,
                    help="design iteration, 1-based (default: best_designed_ab_list)")
    args = ap.parse_args()

    flda: Path = args.fld_a.resolve()
    nb = flda / NB_REL
    pt = flda / "models" / "calibrated_antibody_potts.pt"
    for p in (nb, pt):
        if not p.exists():
            raise SystemExit(f"missing {p} -- pass --fld-a with the right checkout")

    # ---- recover the designed paratopes ------------------------------------
    text = cell_output_text(nb)
    h_ensemble = numpy_block(text, "h_ensemble")          # (nC, nIter+1, L_AB)
    conc_list = numpy_block(text, "C_exponent_list")      # (nC,)
    best = numpy_block(text, "best_designed_ab_list")     # (nC,)
    n_c, n_it, l_ab = h_ensemble.shape
    if l_ab != L_AB or n_c != len(conc_list):
        raise SystemExit(f"unexpected h_ensemble shape {h_ensemble.shape}")
    print(f"parsed h_ensemble {h_ensemble.shape} from {NB_REL}")

    ci = args.conc_index if args.conc_index is not None else int(
        np.argmin(np.abs(np.log10(conc_list) - np.log10(1e-8))))
    it = args.iteration if args.iteration is not None else int(best[ci])
    if not (1 <= it < n_it):
        raise SystemExit(f"iteration {it} out of range 1..{n_it - 1}")

    paratope = h_ensemble[ci, it].astype(int).tolist()
    if np.isnan(h_ensemble[ci, it]).any():
        raise SystemExit(f"paratope at conc {ci}, iteration {it} is all-NaN (index 0 is the seed)")
    letters = "".join(AA[a] for a in paratope)
    print(f"design concentration {conc_list[ci]:.3g} M (index {ci}), iteration {it}")
    print(f"paratope indices {paratope}")
    print(f"paratope letters  {letters}")

    # ---- score it with fld-a's calibrated Potts model ----------------------
    sys.path.insert(0, str(flda))
    import torch  # noqa: E402  (import after sys.path so energy_predictors resolves)

    model = torch.load(pt, map_location="cpu", weights_only=False)
    potts = model.model if hasattr(model, "model") else model
    potts.eval()

    h_oh = one_hot(paratope)
    rows, combos = [], []
    for b484 in (0, 1):
        for b493 in (0, 1):
            aa484 = VARIABLE[484][1] if b484 else WT_ANTIGEN[484]
            aa493 = VARIABLE[493][1] if b493 else WT_ANTIGEN[493]
            antigen = [AA.index(aa484), AA.index(WT_ANTIGEN[485]),
                       AA.index(WT_ANTIGEN[486]), AA.index(aa493)]
            rows.append(np.concatenate([one_hot(antigen), h_oh], axis=0))
            combos.append((b484, b493, aa484, aa493))

    x = torch.tensor(np.stack(rows), dtype=torch.float64)
    if x.shape[1:] != (L_AG + L_AB, K):
        raise SystemExit(f"bad input shape {tuple(x.shape)}")
    with torch.no_grad():
        dg = potts.forward(x).numpy().astype(float)

    # evotrap uses exp(-dG/RT) with REF_CONC = 1 M, so 1/Kd = exp(-dG/RT).
    # fld_viz's log10Kd_* columns actually hold -log10 Kd, i.e. log10 of 1/Kd.
    log10ka = -dg / (RT_KCAL * LN10)

    print(f"\n{'E484A':>6} {'Q493R':>6}  {'seq':>6} {'dG':>10} {'-log10Kd':>10} {'Kd':>12}")
    values = {}
    for (b484, b493, aa484, aa493), g, lk in zip(combos, dg, log10ka):
        seq = f"{aa484}..{aa493}"
        print(f"{b484:>6} {b493:>6}  {seq:>6} {g:>10.4f} {lk:>10.4f} {10.0 ** -lk:>12.3e}")
        values[f"{b484}{b493}"] = {"dG": float(g), "log10Ka": float(lk)}

    payload = {
        "label": "FLD-a (designed)",
        "note": ("Antibody designed by fld-a's MCMC and scored with its calibrated "
                 "Potts model, which discriminates only at RBD 484/485/486/493. Only "
                 "484 and 493 vary in this hypercube, so affinity takes four values "
                 "and is flat along the other thirteen loci."),
        "RT_kcal": RT_KCAL,
        "paratope_indices": paratope,
        "paratope_letters": letters,
        "paratope_residues": ["YA101", "EA102", "AA103", "RA104", "YA109", "YA110",
                              "YB32", "SB91", "YB92", "SB93", "TB94"],
        "antigen_wildtype": {str(k): v for k, v in WT_ANTIGEN.items()},
        "loci": {"484": VARIABLE[484][0], "493": VARIABLE[493][0]},
        # keyed "<E484A bit><Q493R bit>"
        "values": values,
        "provenance": {
            "repo": "fld-a (Mohanty & Shakhnovich)",
            "source": f"{NB_REL}, stored output of the `evotrap_data` cell",
            "model": "models/calibrated_antibody_potts.pt",
            "design_concentration_M": float(conc_list[ci]),
            "conc_index": ci,
            "iteration": it,
            "iteration_source": ("best_designed_ab_list" if args.iteration is None
                                 else "--iteration"),
        },
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(payload, indent=2) + "\n")
    print(f"\nwrote {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
