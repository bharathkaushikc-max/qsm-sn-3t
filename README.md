# QSM of substantia nigra iron at 3 T

Code for *Quantitative susceptibility mapping of substantia nigra iron: recovery measured against
ground truth at 3 T* (MSc Biomedical Engineering, Imperial College London).

The project asks what a QSM pipeline actually recovers where the true susceptibility is known, along
two independent arms: a simulated brain in which nigral susceptibility is prescribed exactly, and a
six-tube gadolinium phantom in which it follows from the chemistry. The dipole inversion is written
from scratch in base MATLAB, with no QSM library behind it.

## Layout

```
src/matlab/            the solver and its operators
experiments/digital/   the simulation arm (resolution / field / SNR sweep)
experiments/phantom/   the 3 T gadolinium phantom arm and its controls
figures/               one script per report figure
tests/                 operator correctness checks
hpc/                   cluster job wrappers for the sweep (PBS)
```

## What produces what

| Report item | Script |
|---|---|
| Figure 1, the χ → ΔB → φ chain | `figures/fig_schematic_chain.py` |
| Figure 2, the two experimental arms | `figures/fig_methods_flow.py` |
| Figure 3, cylinder geometric factor | `figures/fig_cylinder_gfac.py` |
| Figures 4 and 5, digital recovery and R₂* | `figures/fig_report_digital.py` |
| Figure 6, why two harmonic operators fail | `figures/fig_harmonic_operators.py` |
| Figure 7, measured against true susceptibility | `figures/fig_curve_walls.py` |
| Figure 8, reference-placement sweep | `figures/fig_ref_sweep_report.py` |
| Table 5, Challenge 2.0 benchmark | `experiments/digital/degrade_gates.m` |
| Tables 2, 3, 6, the condition matrix, nigra region and recovery | `experiments/digital/degrade_*.m` |
| Table 7, measured tube orientation | `experiments/phantom/gd_axes.py` |
| Table 8, susceptibility per tube | `experiments/phantom/gd_chi_walls.py` |
| Table 9, reference schemes on synthetic data | `experiments/phantom/gd_ref_scheme_synth.py` |

## Running it

Python 3.10+ and MATLAB R2021b or later. No QSM toolbox is required.

```bash
pip install -r requirements.txt
export QSM_PROJECT_ROOT=/path/to/your/data/root
```

Every Python script resolves its input and output directories from `QSM_PROJECT_ROOT`, falling back
to the repository root. Expected layout under that root:

```
data/raw/              Siemens .dat and the reconstructed DICOM series
data/qsm_challenge2/   QSM Reconstruction Challenge 2.0 Stage 1 (see Data below)
results/degrade/       simulation arm outputs
results/gd/            phantom arm outputs
```

### Simulation arm

```bash
matlab -batch "addpath('src/matlab','experiments/digital'); degrade_run_all('results/degrade')"
matlab -batch "addpath('src/matlab','experiments/digital'); degrade_merge('results/degrade')"
python experiments/digital/digital_r2s_sweep.py
```

`degrade_run_all` begins with a hard-stop gate that pins the absolute noise scale every other
condition derives from, so a failure there halts the sweep rather than producing quiet nonsense.

### Phantom arm

```bash
python experiments/phantom/gd_load.py          # DICOM -> mid86.npz
python experiments/phantom/gd_make_gui3.py     # mark the tube wall on a perpendicular section
python experiments/phantom/gd_axes.py          # tube orientation, from the data
python experiments/phantom/gd_chi_walls.py     # susceptibility per tube
python experiments/phantom/gd_ref_sweep.py     # reference-placement dependence
```

### Controls

Four controls test the measurement rather than the sample, and are what the elimination argument in
the report rests on.

| Control | Script |
|---|---|
| Reference geometry, on synthetic data with a known answer | `gd_ref_scheme_synth.py` |
| Region marking, over 400 simulated re-markings | `gd_jitter.py` |
| R₂* estimator bias, on simulated tubes of known R₂* | `gd_r2s_synth.py` |
| Coil combination, redone from raw k-space with ESPIRiT | `espirit_01..04_*.py` |

Two further checks cover the phase convention (`gd_phase_convention.py`) and the reference annulus
placement relative to the tube wall (`gd_ringcheck.py`).

### Tests

```bash
matlab -batch "addpath('src/matlab','tests'); test_grad_adjoint; test_r2star_weighted"
```

`test_grad_adjoint` verifies the gradient operator's adjoint against the dot-product identity on a
volume that is neither cubic nor a power of two, chosen so an axis mix-up cannot pass unnoticed.

## Data

No data is included in this repository.

- **QSM Reconstruction Challenge 2.0** is distributed by the organisers; obtain Stage 1 from them
  and place it at `data/qsm_challenge2/`. Their evaluation metric is used unmodified for the
  benchmark in Table 5 and is not redistributed here.
- **Phantom acquisition** is Siemens raw and DICOM data from a MAGNETOM Verio, available on request.

## What is deliberately not here

This is a cleaned subset of a larger working repository, not the whole of it.

- **Third-party code.** The Siemens raw-data reader (`mapVBVD`), the NIfTI writer and the Challenge
  organisers' error metric are used but not redistributed.
- **Superseded attempts.** Three segmentation approaches and two earlier marking tools preceded the
  ones here; only the versions whose output the report uses are included. `gd_cylfit.py` is kept
  because the jitter control depends on it, but the tube orientations it produced were retracted
  during the project in favour of the direct measurement in `gd_axes.py`.
- **Dead code.** A modular `step1..step7` design was superseded by a monolithic pipeline and never
  executed; it is not carried over.
- **Diagnostics.** Exploratory and one-off inspection scripts are omitted.

## Licence

MIT, see [LICENSE](LICENSE). The report itself is not covered by this licence.
