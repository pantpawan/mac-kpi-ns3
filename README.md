# MAC-layer KPI classification benchmark: ns-3 experiments

Code for the paper *Comparative Benchmarking of Classical Machine Learning Classifiers for MAC-Layer KPI Classification in Simulated IEEE 802.11n/ac/ax WLANs* (P. K. Pant, M. C. Joshi, N. Tiwari).

The repository regenerates the single-BSS dataset with ns-3 3.46 and runs the benchmark and the supplementary experiments:

| Script (`analysis/`) | What it does | Output (`results/`, `paper_figures/`) |
|---|---|---|
| `build_dataset.py` | merges the runs, applies the labels and the RSSI rule | `dataset_accounting.json`, `data/dataset.csv` |
| `exp_r11_uniform_tuning.py` | uniform grouped hyperparameter search (run first) | `tuned_params.json`, `r11_uniform_tuning.json` |
| `exp_main_benchmark.py` | accuracy, Clopper-Pearson intervals, McNemar tests, test-seed rotation, per-standard accuracy | `main_benchmark.json`, `predictions_seed5.csv` |
| `exp_r8_config_heldout.py` | unseen (N, L) pairs and unseen densities | `r8_config_heldout.json` |
| `exp_r9_full_metrics.py` | full metrics, logistic-regression and majority baselines | `r9_full_metrics.json` |
| `exp_r10_run_bootstrap.py` | run-level (cluster) bootstrap, paired differences | `r10_run_bootstrap.json` |
| `exp_ablation.py` | feature ablation, leave-one-standard-out | `ablation.json`, `cross_standard.json` |
| `exp_extended_range.py` | behaviour of the -88 dBm rule when stations lie out of range (example runs, not benchmark data) | `extended_range.json`, `extended_range_windows.csv` |
| `exp_r12_latency.py` | batch and single-sample latency, model size | `r12_latency.json` |
| `exp_r13_boosting.py` | gradient boosting, tuned as in R11, run-level comparison (run before R14-R18) | `tuned_hgb.json`, `r13_boosting.json` |
| `exp_r14_split_leakage.py` | random sample-level split against run-wise split | `r14_split_leakage.json` |
| `exp_r15_imbalance.py` | oversampling of the rare classes | `r15_imbalance.json` |
| `exp_r16_one_step_ahead.py` | class of the next window against persistence | `r16_one_step_ahead.json` |
| `exp_r17_regression.py` | regression of throughput fraction and loss rate | `r17_regression.json` |
| `exp_r18_transfer_normalised.py` | leave-one-standard-out transfer with normalised inputs | `r18_transfer_normalised.json` |

## 1. Build ns-3 and the scenario

```bash
git clone --branch ns-3.46 https://gitlab.com/nsnam/ns-3-dev.git ns-3.46
cd ns-3.46
./ns3 configure -d optimized --enable-modules=wifi,applications,internet,mobility,propagation --disable-examples --disable-tests
cp /path/to/this/repo/ns3/mac-kpi-sim.cc scratch/
./ns3 build scratch/mac-kpi-sim
./build/scratch/ns3.46-mac-kpi-sim-optimized --standard=ax --nSta=10 --load=0.5 --seed=1 --header=1 --out=test.csv
```

Scenario parameters (manuscript Table 2) are command-line options: `--standard` (n|ac|ax), `--nSta`, `--load`, `--seed`, `--simTime` (15), `--warmup` (1), `--apX`/`--apY` (AP position, default 10,10), `--area` (20 m), `--rxSensitivity` (-88 dBm), `--noiseFigure` (7 dB), `--refLoss` (46.6777 dB).

## 2. Run the full sweep (1,500 runs)

```bash
NS3_DIR=/path/to/ns-3.46 JOBS=8 ./scripts/run_sweep.sh data/raw
```

Each run writes 14 one-second windows. The sweep can be resumed. Run time per run on a 2.1 GHz core ranges from about 2 s (802.11n, N=5) to about 140 s (802.11ax, N=50). The full sweep took 6 hours on 4 cores. Preloading jemalloc (`LD_PRELOAD=.../libjemalloc.so.2`) saves about 10% and gives identical output.

Random numbers: `RngSeed` is the seed level (1-5) and `RngRun` is a unique index of the configuration, so every run has its own station placement and backoff draws.

Extended-range example runs (405 runs, about 5 minutes on 4 cores): AP in the corner of a square of side 100, 150 or 200 m.

```bash
NS3_DIR=/path/to/ns-3.46 JOBS=4 ./scripts/run_extended_range.sh data/raw_extended
cd analysis && python exp_extended_range.py ../data/raw_extended
```

The raw output is in `data/raw_extended_405_runs.tgz`. The 840 windows removed at 150 m match the count in the paper's original dataset only by coincidence; these runs do not verify the original removal.

## 3. Run the analysis

```bash
pip install -r requirements.txt
./scripts/run_analysis.sh data/raw
```

Set `MACKPI_PARAMS=manuscript` to use the fixed hyperparameters of the earlier manuscript instead of the tuned ones.

The released results were produced with Python 3.13 and scikit-learn 1.8.0. `data/raw_1500_runs.tgz` holds the raw output of all 1,500 runs and `data/dataset.csv` the merged dataset, so the analysis can be repeated without simulating: `tar xzf data/raw_1500_runs.tgz -C data`.

## Feature definitions (per 1-s window, measured at the AP unless stated)

| Column | Definition |
|---|---|
| `thr_frac` | bytes received by the AP sink x 8 / PHY rate (throughput-class label: <0.30 low, 0.30-0.70 medium, >0.70 high) |
| `loss_rate` | 1 - packets received / packets sent by all station apps (label: <1%, 1-5%, >5%) |
| `retx_per_sta` | failed PPDU attempts at the stations (MpduResponseTimeout + PsduResponseTimeout) / N |
| `mpdu_fail_per_sta` | failed MPDUs (MacTxDataFailed; counts every MPDU of a failed A-MPDU) / N |
| `coll_per_sta` | AP PHY reception failures (RxError) / N (collision label: >= 5/s = high) |
| `cu_pct` | % of the window the AP PHY is not idle |
| `cw_mean` | mean BE contention window traced at the stations |
| `rssi_dbm`, `snr_db` | mean over stations of each station's mean data-frame signal / SNR at the AP |
| `rssi_link_dbm`, `n_sta_below_sens` | mean received power over ALL stations from the link budget, and the number of stations below the sensitivity (extended-range runs only; the released 1,500-run files predate these two columns) |
| `n_sta_heard` | stations with at least one decoded data frame in the window (diagnostic, not a model input) |

Points to know when reading the data:

- `coll_per_sta` counts every PHY reception failure at the AP. With a fixed MCS, this includes frames from distant stations whose SNR is too low, not only collisions.
- `rssi_dbm` and `snr_db` average only the stations that the AP decoded in that window.
- With the AP at the centre of the 20 m x 20 m area (the default), the weakest possible RSSI is about -61 dBm, so the -88 dBm rule removes nothing. Use `--apX/--apY/--area/--refLoss` for other geometries.
- Stations use the ns-3 default FqCoDel queue disc above the 500-packet MAC queue.

- The dataset is a new simulation. It does not reproduce the RSSI range, the 840 removed observations or the class balance of the main dataset in the paper (Section 4.1), whose original script is not available. It corresponds to Sections 4.2 and 4.3 (R13 to R18).
- An offered load of 30% without loss gives a throughput fraction of almost exactly 0.30, which is a class threshold, so labels at that load are noisy.

## License

GNU General Public License v2.0 only (GPL-2.0-only), Copyright (c) 2026 Pawan Kumar Pant. See [LICENSE](LICENSE).
This is the same licence as ns-3, so the scenario program can be built and distributed together with ns-3 without conflict.
