"""Lightweight pipeline runtime recorder -> {log_dir}/runtime.json.

Records wall-clock timing for each pipeline stage in a single merged JSON so
runtimes are persisted (not just printed / left in TensorBoard events). Safe to
call per-epoch and across preemption/resume (per-epoch times are keyed by epoch,
so a resumed run overwrites/extends its own entries rather than duplicating).

Schema (keys added lazily as stages run):
{
  "diffusion_training": {                  # tpre / tpost (lib/trainer_module)
      "num_epochs": 200,
      "epoch_times_s": {"1": 61.2, ...},   # per-epoch wall time
      "epochs_recorded": 200,
      "total_train_s": 12240.0,
      "mean_epoch_s": 61.2
  },
  "mlp_training": {...},                    # posthoc MLP (same shape)
  "attribution": {"total_s": 86.2, "num_draws": 32, "regime": "aligned"},
  "kfac_preprocess": {"total_s": 512.0}
}
"""
import os, json, time


def _hw_info():
    """GPU / node identity so runtimes are comparable across heterogeneous nodes
    (e.g. L40S vs H100) and debuggable. Best-effort; never raises."""
    info = {}
    try:
        import torch
        if torch.cuda.is_available():
            info["gpu"] = torch.cuda.get_device_name(0)
            info["gpu_count"] = int(torch.cuda.device_count())
    except Exception:
        pass
    node = os.environ.get("SLURMD_NODENAME") or os.environ.get("SLURM_NODELIST")
    if node:
        info["node"] = node
    return info


def runtime_test_epochs():
    """RUNTIME_TEST_EPOCHS env: >0 enables runtime-TEST mode (measure a few
    epochs / rerun attribution, extrapolate, and save ONLY runtime_test.json —
    no checkpoints, attrib-ids, samples, or MLP saves). 0/unset = normal."""
    try:
        return max(0, int(os.environ.get("RUNTIME_TEST_EPOCHS", "0") or "0"))
    except ValueError:
        return 0


def save_test(log_dir, stage, *, epoch_times_s=None, num_epochs=None,
              total_s=None, extra=None, is_global_zero=True):
    """Write a runtime-TEST record to {log_dir}/runtime_test.json (a NEW file —
    never touches runtime.json, checkpoints, or results). For training pass
    epoch_times_s + num_epochs (extrapolates est_total = mean*num_epochs); for
    attribution pass total_s (measured in full)."""
    if not is_global_zero or not log_dir:
        return
    path = os.path.join(log_dir, "runtime_test.json")
    data = {}
    if os.path.exists(path):
        try:
            with open(path) as fh:
                data = json.load(fh)
        except Exception:
            data = {}
    rec = {"mode": "runtime_test"}
    if epoch_times_s:
        t = [round(float(x), 3) for x in epoch_times_s]
        mean = sum(t) / len(t)
        rec.update(measured_epochs=len(t), num_epochs=num_epochs,
                   epoch_times_s=t, mean_epoch_s=round(mean, 3))
        if num_epochs:
            rec["est_total_train_s"] = round(mean * num_epochs, 1)
            rec["est_total_train_h"] = round(mean * num_epochs / 3600, 3)
    if total_s is not None:
        rec["total_s"] = round(float(total_s), 2)
    if extra:
        rec.update(extra)
    rec["hardware"] = _hw_info()
    rec["updated_unix"] = round(time.time(), 1)
    data[stage] = rec
    tmp = path + ".tmp"
    with open(tmp, "w") as fh:
        json.dump(data, fh, indent=2)
    os.replace(tmp, path)


def log_epoch_scalars(log_dir, epoch, scalars, stage="mlp_training",
                      is_global_zero=True):
    """Durably append per-epoch training scalars to {log_dir}/train_log.json.

    Separate file from runtime.json (timings only). Atomic read-merge-write,
    and not matched by prepare_folder's cleanup globs — so loss curves survive
    preemption AND requeue, unlike TB event files. No-op off rank 0."""
    if not is_global_zero or not log_dir:
        return
    path = os.path.join(log_dir, "train_log.json")
    data = {}
    if os.path.exists(path):
        try:
            with open(path) as fh:
                data = json.load(fh)
        except Exception:
            data = {}
    s = data.setdefault(stage, {})
    s[str(int(epoch))] = {k: round(float(v), 6) for k, v in scalars.items()}
    tmp = path + ".tmp"
    with open(tmp, "w") as fh:
        json.dump(data, fh, indent=1)
    os.replace(tmp, path)   # atomic


def update_runtime(log_dir, stage, *, epoch=None, epoch_time_s=None,
                   total_s=None, extra=None, is_global_zero=True):
    """Merge runtime info for `stage` into {log_dir}/runtime.json.

    Pass (epoch, epoch_time_s) to append a per-epoch time and refresh the
    total/mean; pass total_s for one-shot stage timings; pass extra={...} for
    stage metadata (regime, num_draws, ...). No-op off rank 0."""
    if not is_global_zero or not log_dir:
        return
    path = os.path.join(log_dir, "runtime.json")
    data = {}
    if os.path.exists(path):
        try:
            with open(path) as fh:
                data = json.load(fh)
        except Exception:
            data = {}
    s = data.setdefault(stage, {})
    if epoch is not None and epoch_time_s is not None:
        et = s.setdefault("epoch_times_s", {})
        et[str(int(epoch))] = round(float(epoch_time_s), 3)
        times = list(et.values())
        s["epochs_recorded"] = len(times)
        s["total_train_s"] = round(sum(times), 2)
        s["mean_epoch_s"] = round(sum(times) / len(times), 3)
    if total_s is not None:
        s["total_s"] = round(float(total_s), 2)
    if extra:
        s.update(extra)
    s["hardware"] = _hw_info()
    s["updated_unix"] = round(time.time(), 1)
    tmp = path + ".tmp"
    with open(tmp, "w") as fh:
        json.dump(data, fh, indent=2)
    os.replace(tmp, path)   # atomic; survives concurrent readers
