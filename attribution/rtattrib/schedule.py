def compute_lambda(step, total_steps, conf_attrib):
    """Return λ(t) ∈ [0, 1] for the contrastive loss weight at the current step.

    Modes (conf_attrib.attribution_loss_schedule):
      none           — λ = 1 always (default, reproduces original behavior)
      linear         — ramp from 0 → 1 over [start_ratio, end_ratio] of training
      warmup_linear  — hold 0 during [0, start_ratio), then ramp to 1 by end_ratio
    """
    schedule = getattr(conf_attrib, "attribution_loss_schedule", "none")
    if schedule == "none" or total_steps is None or total_steps <= 0:
        return 1.0

    start_ratio = getattr(conf_attrib, "contrastive_loss_start_ratio", 0.0)
    end_ratio = getattr(conf_attrib, "contrastive_loss_end_ratio", 1.0)
    progress = step / total_steps  # ∈ [0, 1)

    if schedule in ("linear", "warmup_linear"):
        if progress < start_ratio:
            return 0.0
        if end_ratio <= start_ratio or progress >= end_ratio:
            return 1.0
        return (progress - start_ratio) / (end_ratio - start_ratio)

    raise ValueError(f"Unknown attribution_loss_schedule: {schedule!r}")
