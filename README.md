# Photocathode detailed-balance reconstruction

This project contains implementations of the detailed-balance and kinetic models associated
with Kopcha *et al.*, “Trading voltage for charge carrier lifetime in model
polymer photocathodes,” *EES Solar* (2026),
<https://doi.org/10.1039/d6el00149a>.

## Figure 1b-d reproduction

Run:

```bash
python python/reproduce_kopcha_figure1.py
```

The model implementation is in
[`python/kopcha_pec.py`](python/kopcha_pec.py). Generated transparent PNG/PDF
figures and numerical metrics are written to [`output/`](output/). Equations,
parameter provenance, inferred values, and API documentation are in
[`wiki/kopcha_pec.md`](wiki/kopcha_pec.md).

The current reproduction uses a 131 nm BHJ layer and a 98 nm ETL layer, as
specified by the user.

## Igor Pro implementation

The Igor Pro 9 translation is in
[`Igor/KopchaPEC.ipf`](Igor/KopchaPEC.ipf). Load and compile the procedure,
then run `KopchaRunFigure1()`. Usage, persistent waves, function reference,
translation choices, and verification landmarks are documented in
[`wiki/KopchaPEC_Igor.md`](wiki/KopchaPEC_Igor.md).

The figure generator performs a rendered overlap check before export. Panel
annotations must retain explicit spine padding, and the internally placed
color scale must remain within the plot while clearing every trace and panel
label. A detected overlap stops generation with an error.

## Tests

Run:

```bash
python -m pytest python/tests/test_kopcha_pec.py
```

The tests verify detailed-balance trends from Figure 1b-c.
