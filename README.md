# STAR-RIS Assisted V2X Communications using Classical, QAOA, and Hybrid Optimization

## Overview

This project implements a STAR-RIS (Simultaneously Transmitting and Reflecting Reconfigurable Intelligent Surface) assisted Vehicle-to-Everything (V2X) communication system.

The simulator evaluates and compares three optimization approaches:

- Classical Alternating Optimization
- Quantum Approximate Optimization Algorithm (QAOA)
- Hybrid QAOA + Classical Refinement

The primary objective is to maximize network sum rate while analyzing computational complexity, runtime, convergence behavior, and normalized energy consumption under varying wireless network conditions.

![RIS Sweep Results](docs/ris_sweep_avg_sum_rate.png)

---

## Motivation

Future intelligent transportation systems require:

- High spectral efficiency
- Low latency communication
- Reliable wireless connectivity
- Efficient spectrum utilization

STAR-RIS technology enables intelligent control of wireless propagation by simultaneously transmitting and reflecting signals, while quantum-inspired optimization methods provide alternative approaches for solving complex non-convex optimization problems.

This project investigates whether QAOA-based and Hybrid optimization techniques can outperform traditional optimization methods in STAR-RIS assisted V2X communication scenarios.

---

## What is Implemented

### Channel Modeling

- BS → RIS channel (`H_BR`)
- RIS → Reflection users (`h_r`)
- RIS → Transmission users (`h_t`)
- Rayleigh fading
- Distance-dependent path loss
- Doppler effects due to mobility

### STAR-RIS Configuration

- 2-bit discrete phase shifts
- Phase levels: `{0, π/2, π, 3π/2}`
- Reflection-region users
- Transmission-region users

### Optimization Objective

Maximize system sum rate using:

- Beamforming optimization
- STAR-RIS phase optimization
- Power-constrained transmission

Performance is evaluated using:

- Average Sum Rate
- Average Runtime
- Average Iterations
- Normalized Energy Cost

---

## Optimization Methods

### Classical Optimization

Uses iterative alternating optimization between beamforming updates and RIS phase updates.

### QAOA Optimization

Implements a Quantum Approximate Optimization Algorithm inspired phase search strategy using:

- Block decomposition
- State-vector simulation
- Discrete phase optimization
- Quantum-inspired search-space exploration

### Hybrid Optimization

Combines:

1. QAOA-based phase initialization
2. Classical optimization refinement

to balance exploration and convergence efficiency.

---

## Experimental Evaluation

The simulator performs four experiment suites:

### SNR Sweep
Evaluates performance under varying Signal-to-Noise Ratios.

### RIS Size Sweep
Evaluates the impact of STAR-RIS size.

### Vehicle Speed Sweep
Analyzes robustness under changing mobility conditions.

### User Count Sweep
Evaluates scalability as the number of users increases.

Metrics collected:

- Average Sum Rate
- Runtime
- Iterations
- Energy Cost

---

## Sample Results

### SNR Sweep – Average Sum Rate

![SNR Sum Rate](docs/snr_sweep_avg_sum_rate.png)

### RIS Size Sweep – Average Sum Rate

![RIS Sum Rate](docs/ris_sweep_avg_sum_rate.png)

### SNR Sweep – Normalized Energy Cost

![SNR Energy](docs/snr_sweep_avg_energy.png)

### RIS Size Sweep – Normalized Energy Cost

![RIS Energy](docs/ris_sweep_avg_energy.png)

---

## Key Findings

- Classical optimization consistently achieves the lowest runtime and energy cost.
- QAOA achieves competitive sum-rate performance but incurs higher computational overhead.
- Hybrid optimization frequently achieves the highest sum rate, particularly for larger STAR-RIS configurations.
- Performance gains become more noticeable as RIS size and network complexity increase.
- A clear trade-off exists between throughput performance and computational complexity.

---

## Installation

```bash
git clone https://github.com/alyna0903/star-ris-v2x-sim.git
cd star-ris-v2x-sim

python -m venv .venv
.venv\Scripts\activate

pip install -r requirements.txt
```

## Running Experiments

Run all experiments:

```bash
python run_experiments.py
```

Run individual sweeps:

```bash
python run_experiments.py --exp snr
python run_experiments.py --exp ris
python run_experiments.py --exp speed
python run_experiments.py --exp user
```

Quick test:

```bash
python run_experiments.py --quick
```

---

## Project Structure

```text
star-ris-v2x-sim/
│
├── docs/
├── figures/
├── results/
│
├── src/
│   ├── channels.py
│   ├── mobility.py
│   ├── metrics.py
│   ├── simulator.py
│   │
│   ├── optim/
│   │   ├── classical.py
│   │   ├── qaoa.py
│   │   └── hybrid.py
│   │
│   └── experiments/
│       ├── runner.py
│       └── plots.py
│
├── config.py
├── requirements.txt
├── run_experiments.py
└── README.md
```

---

## Technologies Used

- Python
- NumPy
- Pandas
- Matplotlib
- STAR-RIS Systems
- V2X Communications
- Quantum-Inspired Optimization
- Wireless Communication Modeling

---

## Author

**Alyna Gupta**

B.Tech Computer Science Engineering

Areas of Interest:
- Wireless Communications
- Quantum Computing
- Optimization Algorithms
- Data Analytics
- Intelligent Transportation Systems
