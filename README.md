# fld_viz

Open source software for visualizing SARS-CoV-2 fitness landscapes under varying antibody pressures.

Every combination of the 15 RBD mutations separating Wuhan Hu-1 from Omicron BA.1 — all
2<sup>15</sup> = 32,768 genotypes — rendered as a fitness landscape, with antibody concentrations as
live controls.

## The fitness function

Fitness uses the thermodynamic form from Mohanty & Shakhnovich's
[`fld-a`](https://github.com/vaibhav-mohanty/fld-a) (`evotrap.py`, `calc_fitness`). A virion's RBD
is either free, bound by the host receptor, or blocked by an antibody; fitness is the fraction
bound to ACE2:

$$F(s) \;=\; \frac{h(s)}{1 + h(s) + \sum_i a_i(s)}$$

$$h(s) \;=\; \frac{[\mathrm{ACE2}]}{K_D^{\mathrm{ACE2}}(s)}, \qquad
  a_i(s) \;=\; \frac{[\mathrm{Ab}_i]}{K_D^{\mathrm{Ab}_i}(s)}$$

for genotype $s$, host receptor concentration $[\mathrm{ACE2}]$ and antibody concentrations
$[\mathrm{Ab}_i]$.

**Why the dissociation constants appear directly.** `evotrap.py` writes each term as a Boltzmann
factor, $[X]\,e^{-\Delta G(s)/RT}/C_\mathrm{ref}$. Since $\Delta G = RT \ln K_D$,

$$e^{-\Delta G/RT} \;=\; e^{-\ln K_D} \;=\; \frac{1}{K_D},$$

so the exponential collapses to $1/K_D$ and the measured Tite-seq dissociation constants can be
used without an intermediate energy model. Every term is then a dimensionless occupancy ratio,
concentration over $K_D$, **and every concentration is in molar** — which is the entire reason for
choosing this form.

| quantity | value | source |
|---|---|---|
| $RT$ | 0.592 kcal/mol (298 K) | `fld-a`, `temperature` |
| $C_\mathrm{ref}$ | 1 M | `fld-a`, `REF_CONC` |
| $[\mathrm{ACE2}]$ | 10 nM | `fld-a`, `HOST_CONC` |
| $[\mathrm{Ab}_i]$ | 1 pM – 100 µM (slider) | `fld-a` sweeps 10 pM – 10 µM |
| $K_D$ | per genotype, per partner | `data/fitness_data.csv` |

$K_D$ comes from the `log10Kd_*` columns, which hold $-\log_{10} K_D$, so
$1/K_D = 10^{(\text{column})}$. Median $K_D$: ACE2 1.7 nM, CB6 12.8 nM, LY-CoV555 72.8 nM,
REGN10987 0.43 nM, S309 1.33 nM, FLD-a 21.6 pM. Affinities too weak to measure are pinned at
$-\log_{10} K_D = 5$; that floor affects 49.6% of genotypes for CB6, 39.5% for LY-CoV555, 27.7% for
REGN10987 and none for S309. The floor does not apply to FLD-a, which is computed rather than
measured — see below.

**Zero antibody is not a flat landscape** under this model. With every $a_i = 0$,
$F = h/(1+h)$, which still varies with ACE2 affinity — from 0.001 to 0.991 across the 32,768
genotypes.

## The designed antibody

The first four antibodies are real and measured by Tite-seq. The fifth, **FLD-a (designed)**, is
not: it is an antibody produced by the MCMC paratope design in
[`fld-a`](https://github.com/vaibhav-mohanty/fld-a) (Mohanty & Shakhnovich, *Biophysical fitness
landscape design traps viral evolution*) and scored with that paper's calibrated Potts model. It
answers the request in `project_proposal/comments.md`: show what happens with a designed antibody
instead of the standard ones.

`scripts/extract_flda_antibody.py` runs once against a local `fld-a` checkout and writes
`data/flda_antibody.json`; `build_landscape_data.py` reads that small file, so the regular build
needs neither PyTorch nor the sibling clone. The paratope shipped here is `LWMRWYYGYME`, the
`best_designed_ab_list` pick at a design concentration of 10 nM.

**It varies at only two loci.** The Potts model was trained on the LY-CoV555 epitope and sees four
antigen positions — RBD 484, 485, 486 and 493. Only `S:E484A` and `S:Q493R` vary across this
hypercube, so the designed antibody's affinity takes exactly **four** distinct values and is flat
along the other thirteen axes. This is the reach of the published model, not an approximation made
here. (Fitness itself still varies along all fifteen, because ACE2 affinity does.)

| E484A | Q493R | $\Delta G$ (kcal/mol) | $K_D$ |
|---|---|---|---|
| — | — | −14.92 | 11.4 pM |
| — | ✓ | −15.16 | 7.5 pM |
| ✓ | — | −13.02 | 280 pM |
| ✓ | ✓ | −13.23 | 196 pM |

So E484A, the Omicron escape mutation that floors LY-CoV555 entirely, costs the designed antibody
about 1.9 kcal/mol — roughly 25× in affinity — and it still binds sub-nanomolar. That is the
trapping result, and it is visible in the default view: at an equal 10 nM dose, this one antibody
pulls the fitness peak to **0.749**, below the **0.942** the four measured antibodies reach
together.

Because `DEFAULT_REF_AB` leaves FLD-a switched off, the effect-weighted PCA coordinates and
explained-variance figures are bit-identical to those computed before it was added.

## Relationship to the Wang et al. model

The dataset's `pred_f` column comes from a different equation —
[Wang, Huot, Mohanty & Shakhnovich (2024)](https://doi.org/10.1073/pnas.2314518121), implemented in
[`COVID19-Biophysical-Model`](https://github.com/Dianzhuo-Wang/COVID19-Biophysical-Model):

$$F \;=\; a\,\frac{1 + C e^{x_0/T}}{C e^{x_0/T} + \sum_i K_i e^{x_i/T} + 1},
  \qquad x_i = \ln K_D^{(i)},\quad T = 1.6$$

Two differences matter:

1. **$T = 1.6$ is a fitted softening parameter, not $RT$.** Each term is therefore
   $\propto K_D^{-1/1.6}$ rather than $K_D^{-1}$, so $C$ and $K_i$ carry units of
   M<sup>0.625</sup> and **cannot** be expressed as molar concentrations.
2. **Zero antibody is exactly flat.** With all $K_i = 0$ the numerator and denominator coincide and
   $F = a$ for every genotype.

`pred_f` is fitted **twice** — separately for genotypes with and without S:T478K — on the 1,121
variants actually observed (`count > 0`), against `real_f = s + 1` from prevalence data, and the two
predictions concatenated (`code/main_epistasis.ipynb`, cell 5). Reproducing that procedure recovers
the column exactly (R² = 1.000000, max difference 1.3e-10):

| | a | C (ACE2) | CB6 | LY-CoV555 | REGN10987 | S309 |
|---|---|---|---|---|---|---|
| without T478K | 1.5738 | 5.487e−7 | 5.629e−8 | 4.510e−8 | 7.185e−8 | 4.732e−7 |
| with T478K | 2.2707 | 6.647e−7 | 9.508e−8 | 6.770e−8 | 6.936e−8 | 4.358e−7 |

A single global fit of the same functional form reaches only R² ≈ 0.14, because the data is
generated by two parameter sets. This is worth knowing before attempting to compare against
`pred_f`.

## Analysis

**Walsh–Hadamard spectrum.** A landscape over $L$ binary loci is a function on the hypercube, and
the Walsh functions $\chi_S(x) = (-1)^{\sum_{j \in S} x_j}$ are the eigenvectors of that hypercube's
graph Laplacian with eigenvalue $2|S|$. The decomposition $f = \sum_S \beta_S \chi_S$ is therefore
the graph Fourier transform on the genotype graph itself: exact, lossless, and defined on
single-mutation steps. The order $|S|$ is the epistatic order, and mean order
$\langle|S|\rangle = \sum_k k\,a_k$ summarises ruggedness in one number. It also determines the
roughness exactly:

$$\big\langle (f_u - f_v)^2 \big\rangle_{\text{edges}} \;=\; \frac{4}{L}\,\mathrm{Var}(f)\,\langle |S| \rangle$$

**Why not PCA.** PCA of the genotype encoding is exactly degenerate here: all 15 eigenvalues are
identical, so PC1 and PC2 hold 13.3% of the variance and any rotation is an equally valid pair of
axes. That is a property of the hypercube — its automorphism group permutes the loci freely, so no
symmetry-respecting layout can single out two directions.

**Layout.** The 15-bit genotype is split into 8 bits across and 7 bits up, giving every genotype its
own cell on a 256×128 grid. Both axes are **Gray-coded**: with plain binary only 50.3% of
neighbouring cells would be true single-mutation neighbours, but Gray coding makes it 100%, and the
grid then displays 65,152 of the 245,760 hypercube edges with no false adjacencies.

**Wright–Fisher.** Haploid populations start at the wild type and evolve by selection and mutation,
with replicate *i* sharing a random seed between the two environments so comparisons are paired.

## Layout

```
data/fitness_data.csv             affinity data (Moulana et al., via Wang et al.)
data/flda_antibody.json           the designed antibody, extracted from fld-a
scripts/build_landscape_data.py   builds viz/landscape_data.json
scripts/extract_flda_antibody.py  regenerates data/flda_antibody.json (needs ../fld-a)
viz/index.html                    the interactive tool
viz/landscape_data.json           generated payload (~1.8 MB)
notebooks/                        PCA and Walsh-spectrum analyses
```

Rebuild the payload with:

```sh
uv run scripts/build_landscape_data.py
```

Both scripts declare their dependencies inline (PEP 723), so neither needs environment setup.
`extract_flda_antibody.py` is the only one that pulls in PyTorch, and it only needs to be re-run to
swap in a different designed antibody:

```sh
uv run scripts/extract_flda_antibody.py --fld-a ../fld-a [--conc-index N] [--iteration N]
```

`viz/landscape_data.json` is committed deliberately: the Pages workflow uploads `viz/` as-is and
never runs the Python, so a stale payload would ship a stale site.

## References

- V. Mohanty and E. I. Shakhnovich. *Biophysical fitness landscape design traps viral evolution.*
  PNAS 123(26):e2611571123, 2026. Code: [vaibhav-mohanty/fld-a](https://github.com/vaibhav-mohanty/fld-a)
- D. Wang, M. Huot, V. Mohanty and E. I. Shakhnovich. *Biophysical principles predict fitness of
  SARS-CoV-2 variants.* PNAS 121(23):e2314518121, 2024.
  Code: [Dianzhuo-Wang/COVID19-Biophysical-Model](https://github.com/Dianzhuo-Wang/COVID19-Biophysical-Model)
- A. Moulana et al. *Compensatory Epistasis Omicron.* https://github.com/desai-lab/compensatory_epistasis_omicron
- A. Moulana et al. *Omicron Antibody Landscape.* https://github.com/desai-lab/omicron_ab_landscape
