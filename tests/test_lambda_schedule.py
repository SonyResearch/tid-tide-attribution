"""Unit tests for compute_lambda schedule logic."""
import sys, os, importlib.util
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

# Import schedule directly to avoid torch dependency in rtattrib/__init__.py
from types import SimpleNamespace
_spec = importlib.util.spec_from_file_location(
    "schedule",
    os.path.join(os.path.dirname(__file__), "..", "attribution", "rtattrib", "schedule.py"),
)
_mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_mod)
compute_lambda = _mod.compute_lambda


def make_conf(schedule="none", start=0.0, end=1.0):
    return SimpleNamespace(
        attribution_loss_schedule=schedule,
        contrastive_loss_start_ratio=start,
        contrastive_loss_end_ratio=end,
    )


# ── none ──────────────────────────────────────────────────────────────────────

def test_none_always_one():
    conf = make_conf("none")
    for step in [0, 50, 100, 999]:
        assert compute_lambda(step, 1000, conf) == 1.0, f"step={step}"


def test_none_with_null_total():
    conf = make_conf("none")
    assert compute_lambda(0, None, conf) == 1.0


# ── linear ────────────────────────────────────────────────────────────────────

def test_linear_boundaries():
    conf = make_conf("linear", start=0.0, end=1.0)
    assert compute_lambda(0, 100, conf) == 0.0
    assert compute_lambda(100, 100, conf) == 1.0


def test_linear_midpoint():
    conf = make_conf("linear", start=0.0, end=1.0)
    lam = compute_lambda(50, 100, conf)
    assert abs(lam - 0.5) < 1e-9


def test_linear_with_start_ratio():
    # ramp from step 20 to step 80 (start=0.2, end=0.8)
    conf = make_conf("linear", start=0.2, end=0.8)
    assert compute_lambda(0, 100, conf) == 0.0   # before start
    assert compute_lambda(20, 100, conf) == 0.0  # at start
    lam = compute_lambda(50, 100, conf)           # midpoint of ramp
    assert abs(lam - 0.5) < 1e-9
    assert compute_lambda(80, 100, conf) == 1.0  # at end
    assert compute_lambda(99, 100, conf) == 1.0  # after end


# ── warmup_linear ─────────────────────────────────────────────────────────────

def test_warmup_linear_hold_zero():
    conf = make_conf("warmup_linear", start=0.3, end=0.9)
    for step in [0, 15, 29]:
        assert compute_lambda(step, 100, conf) == 0.0, f"step={step}"


def test_warmup_linear_ramp():
    conf = make_conf("warmup_linear", start=0.3, end=0.9)
    lam_mid = compute_lambda(60, 100, conf)  # progress=0.6, halfway through [0.3,0.9]
    assert abs(lam_mid - 0.5) < 1e-9
    assert compute_lambda(90, 100, conf) == 1.0
    assert compute_lambda(99, 100, conf) == 1.0


# ── null total_steps ─────────────────────────────────────────────────────────

def test_null_total_returns_one():
    conf = make_conf("linear", start=0.0, end=1.0)
    assert compute_lambda(50, None, conf) == 1.0


if __name__ == "__main__":
    import traceback
    tests = [v for k, v in list(globals().items()) if k.startswith("test_")]
    passed = failed = 0
    for t in tests:
        try:
            t()
            print(f"  PASS  {t.__name__}")
            passed += 1
        except Exception:
            print(f"  FAIL  {t.__name__}")
            traceback.print_exc()
            failed += 1
    print(f"\n{passed} passed, {failed} failed")
