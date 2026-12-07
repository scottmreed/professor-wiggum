"""Chemistry by Design (CbyD) as an external, product-blind benchmark.

CbyD (https://github.com/chemistry-by-design/cbyd, CC BY 4.0; Williams et al.,
arXiv:2611.24996) holds 3,502 total-synthesis routes and 56,640 one-step
synthetic transformations. A transformation is an endpoint pair (reactants and
recorded product, with an automatic atom map), **not** an elementary
arrow-pushing mechanism. So this package can score product prediction and the
internal validity of a predicted mechanism, but never fidelity to a reference
mechanism: CbyD has none.

Modules:

* :mod:`.ingest` — pinned import, per-record QC and inclusion tiers, manifest.
* :mod:`.blind` — the product-blind model input and the leak check.
* :mod:`.splits` — grouped, deterministic splits with a sealed holdout.
* :mod:`.scoring` — ``cbyd_quality_v1`` product comparison (strict and relaxed).

Nothing here calls a model or the network. CbyD is external literature data,
not FlowER, so it never replaces the official leaderboard or its holdouts.
Design: ChemIllusion ``docs/superpowers/specs/2026-12-07-cbyd-wiggum-benchmark-diversity-fearofgnomes-prd.md``.
"""

DATASET_NAME = "CbyD"
SOURCE_REPOSITORY = "https://github.com/chemistry-by-design/cbyd"
DATASET_LICENSE = "CC BY 4.0"
DATASET_LICENSE_URL = "https://creativecommons.org/licenses/by/4.0/"
DATASET_CITATION = (
    "Williams, R. E. et al. Chemistry by Design (CbyD): A Machine-Readable Dataset of "
    "Expert-Curated Total Synthesis Routes. arXiv:2611.24996 (2026)"
)
