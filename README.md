# STAR-RIS V2X Downlink Simulation

Python experiment harness for a vehicular downlink with a multi-antenna BS and STAR-RIS (reflection + transmission users), matching the system model and sweeps in your prompt.

## What is implemented

- **Channels**: BS→RIS (`H_BR`), RIS→user (`h_r`, `h_t`), Rayleigh fading + distance path loss, Doppler vs. mobility
- **STAR-RIS**: 2-bit discrete phases `{0, π/2, π, 3π/2}`, reflection vs. transmission users
- **Objective**: Sum-rate from per-user SINR with multi-user interference
- **Methods**: Classical alternating optimization, QAOA block phase search (statevector), hybrid (QAOA + classical)
- **Experiments**: SNR, RIS size, speed, user-count sweeps — metrics: sum-rate, iterations, runtime, normalized energy

## Quick start

```bash
cd C:\Users\alyna\star-ris-v2x-sim
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python run_experiments.py --quick
```

Full runs (longer):

```bash
python run_experiments.py
python run_experiments.py --exp snr
```

Outputs:

- `results/*.csv` — tabular metrics per sweep
- `figures/*.png` — comparison plots per metric

## Parameters

Defaults live in `config.py` (BS antennas 4, RIS 16, K_r=K_t=2, 5.9 GHz, 200×200 m area, etc.). Override by editing `SimConfig` or extending `run_experiments.py`.

## Layout

```
config.py              # simulation defaults
run_experiments.py     # CLI entry
src/
  channels.py          # channel generation + effective channels
  mobility.py          # motion + Doppler
  metrics.py           # SINR, sum-rate, energy
  simulator.py         # per-slot orchestration
  optim/               # classical, qaoa, hybrid
  experiments/         # sweeps + plotting
```

## Note on SNR and QAOA

**SNR**: Each slot sets `σ²` from the target `snr_db` and the instantaneous MRT signal power so sweeps are meaningful as channel strength changes.

**QAOA**: Full RIS phase space is combinatorial. The code uses **block QAOA** (4 elements, 8 qubits) with NumPy statevector simulation, and discrete search for larger blocks — experiment-grade, not a hardware deployment.
