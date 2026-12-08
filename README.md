# Rheed-Folo

FOLO, the spot-locating CNN of FastRHEED: a 320×320 frame in, a 40×40 grid of spot scores out
(one cell = 8 px).

## Train

Run from this directory with `../.venv/bin/python` (or any env with TF 2.14 + QKeras):

```bash
python train_hybrid.py    configs/hybrid.yaml      # real + synthetic frames (the default model)
python train_real.py      configs/real.yaml        # real frames only
python train_synthetic.py configs/synthetic.yaml   # synthetic frames only
```

Each run writes `Models/<output.model_name>/`: the saved model, a copy of the config,
`history.json`, `test_metrics.json` and example plots. To evaluate a saved model without
retraining, set `training.train: false` and `training.load_from: Models/<name>`.

## Benchmark over seeds

Training results vary a lot from seed to seed, so compare changes with `run_trials.py`. It
trains 30 seeds, runs each model through `Rheed-Eval/inference.py`, and reports how many
synthetic spots each model finds within 4/8/12/16/20 px. On an interactive allocation the seeds
run in parallel:

```bash
salloc -C gpu -q interactive -t 240 --nodes 4 --ntasks-per-node=1 --gpus-per-node=4 -A <account> --no-shell
python run_trials.py --out $SCRATCH/trials/<name> --jobid <id> \
    --train train_hybrid.py --config configs/hybrid.yaml --workers-per-gpu 2
```

`--out` gets `hit_rates.md` / `hit_rates.csv`, TopCrop overlay PDFs and every trained model.
Rerun the same command to resume after a crash; `--eval-only` re-scores the models after a change
to the eval code.

## FPGA export

```bash
python hls_convert.py Models/hybrid_flow_model [--build]
```

This writes a Vitis HLS project. `--build` also runs synthesis, which needs the Xilinx tools; the
conversion also needs `hls4ml`, which is not in the shared `.venv`.
