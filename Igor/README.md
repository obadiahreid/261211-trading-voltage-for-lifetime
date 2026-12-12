# Kopcha PEC Igor implementation

Load [`KopchaPEC.ipf`](./KopchaPEC.ipf) into Igor Pro 9 and compile the
procedure. Run:

```igor
KopchaRunFigure1()
```

This evaluates the 131 nm BHJ / 98 nm ETL reconstruction, stores waves under
`root:packages:KopchaPEC`, and creates the three Figure 1 graphs.

Run the numerical parity check with:

```igor
KopchaVerifyPythonLandmarks()
```

The expected Python outputs are recorded in
[`kopcha_python_landmarks.json`](./kopcha_python_landmarks.json). Complete API,
equation, mapping, and validation documentation is in
[`../wiki/KopchaPEC_Igor.md`](../wiki/KopchaPEC_Igor.md).
