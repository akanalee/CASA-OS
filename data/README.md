# Data

The data shown in the figures and tables of the article and its Supplementary Information, and the logs of the
hardware-in-the-loop study.

| File | Figure / table |
|---|---|
| `benchmark/benchmark_summary.csv` | Supplementary Table 7; Fig. 3a |
| `benchmark/benchmark_per_trial.csv` | Fig. 3a (trials) |
| `ablation/ablation_summary.csv` | Supplementary Table 8; Fig. 3b |
| `ablation/ablation_per_trial.csv` | Fig. 3b (trials) |
| `interacting_constraints/interacting_constraints_summary.csv` | Supplementary Table 9; Fig. 4b |
| `interacting_constraints/interacting_constraints_per_trial.csv` | Fig. 4b (trials) |
| `closed_loop/closed_loop_summary.csv` | Supplementary Table 10 |
| `closed_loop/closed_loop_per_campaign.csv` | Fig. 5b (campaigns) |
| `closed_loop/closed_loop_per_experiment.csv` | Fig. 5a and 5c |
| `hardware_in_the_loop/hil_summary.csv` | Supplementary Table 14 |
| `hardware_in_the_loop/hil_per_campaign.csv` | Fig. 6b(i) (campaigns) |
| `hardware_in_the_loop/hil_per_experiment.csv` | Fig. 6b(ii), 6b(iii) and 6c |
| `hardware_in_the_loop/hil_calibration_sweep.csv` | Supplementary Table 12; Fig. 6a inset |
| `hardware_in_the_loop/hil_measurement_error.csv` | Supplementary Table 13 |
| `hardware_in_the_loop/execution_logs/` | Ordered execution logs of the 30 campaigns of Fig. 6 and Supplementary Table 14 |
| `hardware_in_the_loop/claude_light_communication/` | Requests exchanged with Claude-Light in the same 30 campaigns |
| `training/hyperparameters.csv` | Supplementary Table 1 |
| `sdl_workflows/thin_film_deposition_workflow.csv` | Supplementary Table 2 |
| `sdl_workflows/phase_transfer_benzylation_workflow.csv` | Supplementary Table 3 |
| `sdl_workflows/buchwald_hartwig_workflow.csv` | Supplementary Table 4 |
| `sdl_workflows/suzuki_miyaura_workflow.csv` | Supplementary Table 5 |
| `sdl_workflows/perovskite_workflow.csv` | Supplementary Table 6 |
| `sdl_workflows/hardware_in_the_loop_workflow.csv` | Supplementary Table 11 |

## Logs of the hardware-in-the-loop study

One file per orchestration system and campaign, named `<system>_seed<seed>.jsonl` (`casa_os`, `chemos`,
`gems`; the seeds are those of `hil_per_campaign.csv`).

`execution_logs/`: one JSON record per line with its sequence number `seq`, the event type, the laboratory time
`t` (min), the event data and the wall-clock time. The event types are `run_start`, `pool_register` (the
instruments), `job_arrival` (an experiment is generated), `op_dispatch` (`scheduled_start` and `scheduled_end`: the
dispatch time and that time plus the scheduled duration, which is the expected processing time for ChemOS and GEMS
and the scheduled duration of Supplementary Note 4.2 for CASA-OS; for CASA-OS also `planned_start` and
`planned_end`: the start and completion in the released schedule) and `op_complete` (`actual_start` and
`actual_end` reported by the instrument). The ChemOS and GEMS logs can also contain `fault`, which records an operation
that did not complete, with its outcome (`refused` when the instrument did not take the operation). The CASA-OS
logs also contain `job_complete`, `instrument_state` (`running` or `maintenance`) and `run_end`.
`python scripts/verify_logs.py` checks the ten CASA-OS logs against the laboratory specification.

`claude_light_communication/`: one record per request to Claude-Light, with the request and response times, the
laboratory time `campaign_min` (min), the light-source command (`rgb`) and the ten-channel reading of the spectral
sensor. `op_id` gives the purpose of the request: `warmup0` to `warmup11` (warm-up reads), `cal0` to `cal8`
(calibration points), `verify` (validation of a calibration), `ref` (mid-range reference read) or `meas` (sample
measurement); `seq` numbers the records of a campaign. `kind` is `calibration` for the requests of the calibration before the campaign and
`measurement` for all requests during the campaign; during the campaign, `experiment_id` and `commanded` (the
commanded response) give the sample being measured or, for `ref` and recalibration requests, the sample that the
request precedes. Records with `kind` `decode` follow each sample measurement, carry its `seq`, and give the commanded
response, the recovered response and their difference.
