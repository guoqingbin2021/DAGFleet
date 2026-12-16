# DAGFleet

Research code for *DAGFleet: Approaching Vehicles Before Contact for UAV Workflow Delivery*.

## Quick check

Extract the entire ZIP. Run these commands from the directory containing `run.py` in a Python 3.10 environment. The reference machine used Python 3.10.19. After you install the dependencies, the CPU replay uses the enclosed inputs and checkpoints offline.

```sh
python -m pip install -r requirements.txt
python run.py --verify
```

This command checks the file hashes, input splits and selected models. It then simulates eight cases for the same 15-minute window with workload seed 1461. For the first case (`df`), expect 58 deliveries out of 104 jobs and 122 reservations. The check compares counts and workload hashes. Runtime varies with hardware.

## Reproduce the evaluation

```sh
python run.py --replay --workers 8
```

On Windows, double-click `RUN_ALL.bat` to start the CPU evaluation with the default worker count. It uses the Python interpreter on PATH. You can set `DAGFLEET_V11_PYTHON` to the full path of an alternative interpreter. Use `RUN_ALL.bat --verify` for the quick check.

The full run involves tens of thousands of simulations. The launcher writes to `outputs/replay` and refuses to overwrite an existing run. To repeat the evaluation, add `--out outputs/second_run`. Use an unmodified extraction and leave Python assertions enabled. The source hashes depend on the original line endings.

| Output under the run directory | Contents |
| --- | --- |
| `test/results.csv`, `test/daily.csv`, `test/groups.csv` | Main 28-date evaluation, paired comparisons and workload groups |
| `sensitivity/summary.csv` | Queue length and payload sweeps |
| `fusion/summary.csv` | Approach scoring and reservation caps before screening |
| `monthend/summary.csv` | Evaluation on eight further dates |
| `booking/selection.json`, `booking/{aug,end}/pairs.csv` | May validation choice and paired reservation tests |
| `junecheck/summary.csv` | Fixed screen on four additional start times over 14 dates |
| `virtual/summary.csv` | Two virtual-force placement controls on the 28-date and 8-date panels |

The launcher uses the new run's `test`, `fusion` and `monthend` directories for the reservation comparison. It checks the May selection from that run before starting the June panel. The final console report pairs jobs served with and without approach credit.

In the reference run, `df` delivered 29,007 of 61,700 workflows. The mean of daily delivery rates was 46.88%. The pooled rate was 47.01%. The six primary comparisons use paired dates and Holm correction. Later comparisons are exploratory. The 28-date, 8-date and 14-date panels use Porto taxi traces and can share vehicles. The additional June windows contain distinct trips.

## Optional training and plots

- To train PPO-C and the GRU predictors from scratch, install a CUDA-compatible build of PyTorch 2.5.1 and run `python run.py --train --workers 20`. Use 5 to 40 CPU workers. The launcher trains five PPO-C policies (seeds 731 through 735) and five GRU predictors (841 through 845), then uses their new weights in the relevant evaluations. PPO-P uses its five packaged checkpoints in both modes. Its training implementation is in `src/study10/compactlearn.py`. New training results can vary across hardware and libraries.
- To regenerate the seven experimental figures in the main paper, install `matplotlib==3.10.8` and run `python run.py --plots`. The PDFs appear in `outputs/figures`. This command uses the enclosed reference records, including the historical flight audits. The reference rendering used Times New Roman.

## Code and data

The controller is in `src/study11/policy.py`. The simulator and safety checks are in `src/study10`, `src/study8` and `src/revision`. The numbered directories preserve the original imports. The launcher runs the V11 experiments. The package includes processed inputs, selected models, summary tables and the detailed records needed for plotting. It omits the raw source archives and the complete historical development logs. The historical flight audit is supplied as reference records.

- **Mobility.** Moreira-Matias et al., [Taxi Service Trajectory, ECML PKDD 2015](https://doi.org/10.24432/C55W25), UCI Machine Learning Repository, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). We filtered missing observations, converted positions to local coordinates and extracted 15-second windows.
- **Task durations.** Microsoft [Azure Functions 2019](https://github.com/Azure/AzurePublicDataset/blob/master/AzureFunctionsDataset2019.md), Shahrad et al., USENIX ATC 2020. We paired day-one estimates with day-two execution times and split profiles by owner. The CC BY 4.0 terms are in `src/study8/jobs/LICENSE`. The workflows use generated dependency templates.
- **Terrain.** NASA/NGA [Shuttle Radar Topography Mission](https://doi.org/10.5066/F7K072R7), SRTM3 tile N29E117. The simulator uses a resampled 256 by 256 elevation grid over a 5 km square. The terrain and Porto roads are geographically independent.
- **Search baselines.** [MBD](https://github.com/LeCAR-Lab/model-based-diffusion/tree/c1eb913783f1713f7a1ebb657b34e0188d52cd8b) and [DRE-BO-SSL](https://github.com/jungtaekkim/DRE-BO-SSL/tree/8857d0c0430580b411ca1ee78c010ba8d5e9d67a) use pinned source fragments and local one-step adapters. The Apache 2.0 and MIT licenses accompany the respective upstream files under `src/revision/sota_a/upstream` and `src/revision/sota_b/cache`.
- **Placement baselines.** `src/study11/virtual_force.py` adapts the virtual forces of [Liang et al., ICCCN 2023](https://doi.org/10.1109/ICCCN58024.2023.10230178). Both variants share the candidates, flight checks and reservation model with DAGFleet. VTUDA-G uses centralized training. The comparison excludes the original federated training and SINR association.

OpenAI Codex assisted with implementing the simulation, training, statistical analysis and reproduction scripts.
