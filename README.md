# CASA-OS

CASA-OS is a transferable constraint-aware orchestration system for self-driving laboratories (SDLs). Each
SDL is described to CASA-OS by a laboratory specification of its workflow, instruments and operational
constraints. The scheduling kernel CASA encodes the declared constraints separately from the scheduling
state, so that a policy trained on one SDL schedules other SDLs without retraining. A deterministic
feasibility layer ensures that released schedules satisfy the declared constraints. The CASA-OS runtime
executes the released operations on the instruments through SiLA 2, verifies the executed workflow and
returns the results to Bayesian optimization (BO).

This repository contains the code and trained policies used in the article and the data shown in its
figures and tables.

## Repository

| Directory | Contents |
|---|---|
| `casa/` | Scheduling kernel CASA: constraint encoding, feasibility layer, network, rolling-horizon release and training |
| `casa_os/` | CASA-OS runtime: command check, dispatch to the instruments, execution tracking and rescheduling, failure handling, execution log, verification and recovery, BO and the client of the photometric instrument |
| `sdl/` | Simulated SDL of training and of the scheduling benchmarks: experiments, instruments, operational constraints and the MILP formulation |
| `specific/` | Source-specific DRL scheduler (baseline); `specific/training/` holds its training code |
| `benchmark/` | Event-driven scheduling benchmarks and the scheduling methods compared in them |
| `laboratories/` | Instrument modules of the closed-loop SDLs (Suzuki–Miyaura coupling, Buchwald–Hartwig amination, perovskite thin-film synthesis) and of the hardware-in-the-loop SDL, one module per instrument, each served through SiLA 2 |
| `configs/` | Laboratory specifications of all SDLs |
| `checkpoints/` | Trained policies of CASA (`casa.pt`) and of the source-specific DRL scheduler (`specific.pt`) |
| `scripts/` | Training, scheduling benchmarks, ablation, closed-loop and hardware-in-the-loop studies, and verification of execution logs |
| `data/` | Data shown in the figures and tables, and the execution and communication logs of the hardware-in-the-loop study (see `data/README.md`) |

## Installation

Python 3.9 and the packages in `requirements.txt`:

```
pip install -r requirements.txt
```

The MILP formulation and the release of training experiments use Gurobi, which requires a Gurobi license at the
size of the benchmarks.

## Reproducing the results

All commands are run from the repository root.

Training (Supplementary Note 3). `--update cpu` runs the update without a GPU.

```
python scripts/train_casa.py --run casa
python scripts/train_casa.py --run casa_no_constraint --ablation no_constraint
python scripts/train_casa.py --run casa_no_tau --ablation no_tau
python scripts/train_specific.py
```

Each run writes its checkpoints under `results/training/<run>/` (`train_specific.py` under
`results/training/specific/`); `checkpoints/` holds the two policies used in the article.

Cross-SDL scheduling benchmark (Fig. 3a, Supplementary Table 7) and interacting-constraint benchmark (Fig. 4b,
Supplementary Table 9), for each method `casa`, `specific` and `milp`:

```
python scripts/run_benchmark.py --benchmark main --method casa --workers 5
python scripts/run_benchmark.py --benchmark unavailability --method casa --workers 5
```

Ablation (Fig. 3b, Supplementary Table 8), for each variant `no_feasibility`, `no_constraint` and `no_tau`. The
variant without the feasibility layer uses the policy of CASA; the other two use the policies
trained with `--ablation` above:

```
python scripts/run_ablation.py --variant no_feasibility --workers 5
```

Closed-loop studies (Fig. 5, Supplementary Table 10): 45 campaigns of CASA-OS, each in real time (60 s per
laboratory minute). For each execution deviation (standard deviation 3%, 5% or 10%), the laboratory
specification of each campaign specifies the truncation bound (9%, 15% or 30%) as the allowable processing-time deviation of
CASA-OS:

```
python scripts/run_closed_loop.py --workers 5
```

Hardware-in-the-loop study (Fig. 6, Supplementary Table 14): ten campaigns of 12 experiments. `--go` uses the
remotely operated photometric instrument Claude-Light; without it, an offline stand-in replaces the instrument.
The laboratory specification (`configs/closed_loop/hil_unavailability.yaml`) specifies an allowable processing-time deviation of 2%:

```
python scripts/run_hil.py --go
```

The benchmarks write one JSON file per campaign under `results/`. The closed-loop and hardware-in-the-loop
studies write, for each campaign, its laboratory specification, the ordered execution log (`run.jsonl`) and
the result with its verification (`result.json`); the hardware-in-the-loop study also writes the requests
exchanged with Claude-Light (`wire.jsonl`).

Verification of execution logs against the laboratory specification (Supplementary Note 4.4), by default of
the ten CASA-OS campaigns of the hardware-in-the-loop study in `data/`:

```
python scripts/verify_logs.py
python scripts/verify_logs.py --sdl suzuki results/closed_loop/deviation_0.05/suzuki_seed11111/run.jsonl
```

## ChemOS and GEMS

The two existing orchestration systems compared in the article are not part of this repository. They were
deployed from their public repositories without changes to their scheduling mechanisms:

- ChemOS 2.0: https://github.com/malcolmsimgithub/ChemOS2.0
- GEMS: https://github.com/bioinfo-tsukuba/GEMS-python

In the scheduling benchmarks, a scheduling method is a function `kernel(env)` that is called at every
decision epoch with the simulated SDL and returns a dictionary with the keys `success`, `released_jobs`,
`makespan`, `schedule`, `k_value` and `combinations_tried`. With `b = Benchmark(sdl, benchmark)`
(`benchmark/methods.py`; `benchmark` is `main` or `unavailability`), `b.run_episode(kernel, seed, *b.workload(seed))`
runs a campaign of the benchmark with any such function on the same workload as the other methods; the ChemOS
built-in dispatch and the GEMS penalty-aware scheduler are used in this way.

In the closed-loop and hardware-in-the-loop studies, the instruments of an SDL are started as SiLA 2
servers, and the orchestrator connects to them as a client from its own environment:

```
INSTRUMENT_EXECUTION_DEVIATION=0.05 python -m laboratories.common.serve_fleet suzuki --seed 11111 --endpoints instruments.json
python -m laboratories.hil.serve_fleet --seed 11111 --endpoints instruments.json --go
```

`INSTRUMENT_EXECUTION_DEVIATION` sets the standard deviation of the relative execution deviation of the
instrument modules in the closed-loop studies (0.03, 0.05 or 0.10). `instruments.json` lists the address and
the supported operations of every instrument. ChemOS dispatches the operations of each experiment to these
addresses through its workflow mechanism, and GEMS schedules them with its own scheduler. Both use the same
laboratory specifications (`configs/closed_loop/`), with the expected processing times, and the same BO
(`casa_os/bo.py`; `casa_os/bo_hil.py` in the hardware-in-the-loop study) as CASA-OS.

## License

MIT (see `LICENSE`).
