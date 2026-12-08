# Rheed-Folo: notes for Claude

FOLO, the spot-locating CNN: 320×320 frame → 40×40 grid of spot scores (8 px cells, sigmoid).
This repo is a submodule of FastRHEED, whose `.claude/CLAUDE.md` (not in git) has the compute
rules, the benchmark method and the history. Branches: `main`, level with `abdel_dev`.

## Environment

- Use `../.venv/bin/python` and run from this directory: config paths such as
  `../data/STO_STO_test6_06292022-standard-compressed.h5` are relative to the cwd.
- `hls4ml` is not in the venv, so `hls_convert.py` needs another env. `main.py` is a stub.

## Training scripts

| Script | Config | Data |
|---|---|---|
| `train_real.py` | `configs/real.yaml` | real STO frames, zero-padded 300→320, pseudo-labels |
| `train_synthetic.py` | `configs/synthetic.yaml` | 320×320 sums of rotated 2D Gaussians, exact labels |
| `train_hybrid.py` | `configs/hybrid.yaml` | `hybrid.synthetic_fraction` (0.5) synthetic, rest real |

- All three share one model (`build_model` in `train_synthetic.py`): the residual `baby_yolo`
  with stride-2 QConv blocks, `block_filters [4, 6, 8]`, 8 bits, and a float 1×1 head with a
  sigmoid. They also share the training loop (Adam 1e-3, clipnorm 1, early stopping with patience
  10, ReduceLROnPlateau).
- `real.yaml` and `hybrid.yaml` use `integer_bits` 2 and the α-BCE + reward loss (`alpha_pos`
  0.97, `reward_coef` 0.2). `synthetic.yaml` still has `integer_bits` 0 and weighted BCE
  (`pos_weight` 5).
- Frames are fed as counts / 256, with **no** per-frame max normalization (the `norm_none`
  decision, `70592b3`).
- Real labels: `log1p` of a crop, Gaussian-smoothed, thresholded, then one label at each blob's
  smoothed **peak** (not its centre of mass). Real frames are augmented by a circular roll.
- `hybrid.yaml` is `real.yaml` plus the `gaussians` section of `synthetic.yaml`. The hybrid test
  set is separate: `dataset.test_size` real frames and as many synthetic ones.
- Output: `Models/<output.model_name>/` holds the SavedModel, `config.yaml`, `history.json`,
  `test_metrics.json` and `plots/` (`plots/real/`, `plots/synthetic/` for hybrid). Set
  `training.train: false` and `training.load_from` to only evaluate.
- Tracked models: `hybrid_flow_model` (the default everywhere), `real_flow_model`,
  `gen_flow_model`.

## `run_trials.py`: the FOLO benchmark

Use it to judge any FOLO change. Single runs are too noisy.

```bash
python run_trials.py --out $SCRATCH/trials/<name> --jobid <id> \
    --train train_hybrid.py --config configs/hybrid.yaml --workers-per-gpu 2
```

- Trains `--seeds` (30) seeds and evaluates each through Rheed-Eval's `inference.run_pipeline`:
  - on `sim_3`, `sim_4`, `sim_5`, `sim_5b` and `sim_7` from `synthetic_ood.h5` (24 spots, with
    ground truth);
  - on 5 real frames (`growth_1:1000`, `growth_2:1000`, `growth_2:6000`, `growth_6:1000`,
    `growth_6:6000`), with N = 3.
- Hit rate at r px: a truth spot is found if a selected FOLO cell centre is within r px
  (nearest pick, not one-to-one). The score uses the FOLO cells only, so the GaussNN fit doesn't
  affect it.
- Scheduling:
  - one slot per (node, GPU) × `--workers-per-gpu`: 3 for real data, 2 for hybrid or synthetic
    (host memory);
  - workers pull seeds from a queue and run `srun --overlap -w <node>` with the worker's own
    `--only-seed`;
  - `fcntl` locks per seed; Ctrl-C terminates the steps;
  - without `--jobid` / `$SLURM_JOB_ID`, seeds run one after another locally.
- Outputs:
  - `hit_rates.md` / `.csv`;
  - `topcrop_overlay_synth.pdf` and `topcrop_overlay_real.pdf`;
  - `models/seed_<k>/`, plus `models/r<r>px_{best,median,worst}` links;
  - `trials.json` (arguments, seeds, git describe of Folo and Eval).
- Resumable: rerun the same command. `--eval-only` re-scores every model after a change to
  `inference.py`.
- `evaluate()` keeps working with older `inference.py` versions through `hasattr` checks
  (`load_gauss`, `load_gauss_norm`, `folo_pad`). Keep that pattern, because forensics chains check
  out old Eval commits.
- `--out` must be on a shared file system (`$SCRATCH`); compute nodes can't see the login node's
  `/tmp`.
- Compare variants with unpaired standard errors, with the control rerun in the same campaign:
  GPU training is not deterministic.

## `hls_convert.py`

- Turns a model dir into a Vitis HLS project: Vitis backend, `io_stream`, Latency strategy, 2 ns
  clock, part `xcku035-fbva676-2-e`, project name `folo`, into `folo_hls4ml_<model>/`.
- `--build` runs synthesis; `--no-compile` only writes the project; `--inputs x.npy` uses your own
  frames; `--reuse-factor` and `--fifo-opt` are also exposed (the FIFO optimization runs a cosim,
  so it needs the tools).
- Without the Xilinx tools it still compiles the C emulation and writes the QKeras-vs-HLS
  difference (`compare.json` / `.npz`) and testbench vectors (`tb_data/`).
- Xilinx root: `--xilinx`, or `XILINX_HLS`, `XILINX_VITIS` and `XILINX_VIVADO`.
- The input is `ap_fixed<16,6>` (hls4ml's default). The firmware writes the 8-bit count into it,
  which the core reads as count/1024, ×4 dimmer than training (see the super-repo's
  `doc/sw_fw_diff.md`).

## History worth knowing

- The FOLO forensics (`bad_to_good` chains) found that the fine-placement gap to `old_benchmark`
  came from the label wrap rule.
- Late chain items (roll before pad, no padding / a 38×38 grid, grid label roll) hurt the residual
  model.
- Normalization study on hybrid data, 8 px / 12 px hit rates:
  - `norm_real` 92.4 / 99.3%;
  - `norm_all` 90.3 / 99.3%;
  - `norm_none` 86.8 / 95.3%.
- The user then made `norm_none` the main line (`70592b3`).
