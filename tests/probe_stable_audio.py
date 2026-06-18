"""Probe the Stable Audio 3 DiT (flow-matching audio diffusion) with our
GradientProbe to see how it maps onto our KFAC/TracIn attribution hooks.

Reports, for one forward+backward at a given batch size:
  * how many layers are "trackable" (match GradientProbe.TARGET_TYPES)
  * the captured (a = input activation, g = output grad) shape per layer
  * the size of one snapshot (sum of retained a,g over all layers)
  * the KFAC accumulator footprint (A: d_in^2 + G: d_out^2 per layer)

Usage:
  python probe_stable_audio.py [--config model_config.json] [--batch 4]
                               [--seq_len 256] [--device cuda]

If --config points to a Stable Audio 3 model_config.json, the real DiT config
(config["model"]["diffusion"]["config"]) is used. Otherwise a representative
"small"-scale config is used (clearly flagged in the output).
"""
import os, sys, json, argparse

# HERE = os.path.dirname(os.path.abspath(__file__))
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# our hooks live in the main project; the SA3 model code is vendored under stable-audio-3/
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "stable-audio-3"))

import torch
from attribution.rtattrib.hooks import GradientProbe, is_sa3_layernorm

# Representative SA-small-ish DiT config (used only when no real --config is given).
REPRESENTATIVE = dict(
    io_channels=64,            # VAE latent channels
    patch_size=1,
    embed_dim=1024,
    depth=24,
    num_heads=16,
    cond_token_dim=768,        # T5 text-conditioning dim (enables cross-attention)
    project_cond_tokens=True,
    global_cond_dim=0,
    transformer_type="continuous_transformer",
    diffusion_objective="rectified_flow",
)


def load_dit_config(path):
    cfg = json.load(open(path))
    dcfg = cfg["model"]["diffusion"]["config"]
    dcfg = dict(dcfg)
    dcfg.setdefault("diffusion_objective",
                    cfg["model"]["diffusion"].get("diffusion_objective", "rectified_flow"))
    return dcfg


def format_byte_size(nbytes):
    for u in ["B", "KB", "MB", "GB"]:
        if nbytes < 1024:
            return f"{nbytes:.1f} {u}"
        nbytes /= 1024
    return f"{nbytes:.1f} TB"


def audit_coverage(model, captured_names):
    """Find every parameterized module our GradientProbe hooks CANNOT track.

    A module's weights are recoverable from the probe iff (a) it is an instance of
    GradientProbe.TARGET_TYPES (so fwd/bwd hooks get registered) *and* (b) it actually
    fired during the pass (its name is in `captured_names`). Anything else — custom
    norm classes, Conv1d, or raw nn.Parameters hung directly on a container module —
    is invisible to attribution.

    We look at *direct* trainable params (recurse=False) so each parameter is charged to
    exactly the module that owns it, and bucket modules into:
      tracked    : isinstance(TARGET_TYPES) and the hook fired
      no_grad    : isinstance(TARGET_TYPES) but the hook never fired (dead/unused param)
      untracked  : wrong type entirely — no hook, gradient is silently dropped
    """
    TT = GradientProbe.TARGET_TYPES
    tracked = {"modules": 0, "params": 0}
    no_grad = {"modules": 0, "params": 0, "names": []}
    untracked_params = 0
    by_type = {}   # type_name -> {"modules": n, "params": n, "examples": [(name, [param names])]}

    for name, mod in model.named_modules():
        direct = [(pn, p) for pn, p in mod.named_parameters(recurse=False) if p.requires_grad]
        if not direct:
            continue
        nparam = sum(p.numel() for _, p in direct)
        if isinstance(mod, TT):
            if name in captured_names:
                tracked["modules"] += 1
                tracked["params"] += nparam
            else:
                no_grad["modules"] += 1
                no_grad["params"] += nparam
                no_grad["names"].append(name)
        else:
            untracked_params += nparam
            tname = type(mod).__name__
            b = by_type.setdefault(tname, {"modules": 0, "params": 0, "examples": []})
            b["modules"] += 1
            b["params"] += nparam
            if len(b["examples"]) < 2:
                b["examples"].append((name, [pn for pn, _ in direct]))

    return tracked, no_grad, untracked_params, by_type


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=str, default=None, help="SA3 model_config.json")
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--seq_len", type=int, default=256, help="latent sequence length")
    ap.add_argument("--cond_len", type=int, default=64, help="cross-attn cond tokens")
    ap.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    from stable_audio_3.models.dit import DiffusionTransformer

    if args.config:
        dcfg = load_dit_config(args.config)
        src = f"real config: {args.config}"
    else:
        dcfg = dict(REPRESENTATIVE)
        src = "REPRESENTATIVE config (no --config given) — numbers are ballpark"
    print(f"[config] {src}")
    print(f"[config] {dcfg}\n")

    torch.manual_seed(0)
    model = DiffusionTransformer(**dcfg).to(args.device).eval()
    for p in model.parameters():
        p.requires_grad_(True)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"[model] DiffusionTransformer: {n_params*1e-6:.1f}M params on {args.device}\n")

    io_ch = dcfg.get("io_channels", 64)
    cond_dim = dcfg.get("cond_token_dim", 0)
    B, T = args.batch, args.seq_len
    x = torch.randn(B, io_ch, T, device=args.device)
    t = torch.rand(B, device=args.device)
    fwd_kwargs = {}
    if cond_dim and cond_dim > 0:
        fwd_kwargs["cross_attn_cond"] = torch.randn(B, args.cond_len, cond_dim, device=args.device)
    print(f"[input] x={tuple(x.shape)}  t={tuple(t.shape)}"
          + (f"  cross_attn_cond={tuple(fwd_kwargs['cross_attn_cond'].shape)}" if fwd_kwargs else ""))

    probe = GradientProbe(model)
    named = dict(model.named_modules())
    probe.clear(); probe.enable()
    torch.cuda.reset_peak_memory_stats(args.device) if args.device == "cuda" else None
    with torch.enable_grad():
        out = model(x, t, **fwd_kwargs)
        loss = out.float().pow(2).mean()   # flow-matching-style scalar
        loss.backward()
    probe.disable()
    print(f"[forward] output={tuple(out.shape)}  loss={loss.item():.4f}\n")

    fg = probe.get_factorized_gradients()
    TT = GradientProbe.TARGET_TYPES
    rows, snap_floats, kfac_floats = [], 0, 0
    kinds = {}
    for name, (a, g) in fg.items():
        if a is None or g is None or not a.is_floating_point():
            continue
        mod = named.get(name)
        tname = type(mod).__name__
        kinds[tname] = kinds.get(tname, 0) + 1
        snap_floats += a.numel() + g.numel()
        # KFAC factor sizes (per the prenorm-rel accumulators)
        if isinstance(mod, torch.nn.Linear):
            din = mod.in_features + (1 if mod.bias is not None else 0)
            kfac_floats += din * din + mod.out_features**2
        elif isinstance(mod, torch.nn.LayerNorm):
            D = mod.normalized_shape[0] * (2 if mod.bias is not None else 1)
            kfac_floats += D * D
        rows.append((name, tname, tuple(a.shape), tuple(g.shape)))

    print(f"[trackable] {len(rows)} layers match GradientProbe.TARGET_TYPES")
    print(f"[trackable] by type: {kinds}\n")
    print("first/last few captured layers (a=input, g=grad_out):")
    for name, tname, ashape, gshape in rows[:6] + [("...", "", "", "")] + rows[-4:]:
        if name == "...":
            print("   ..."); continue
        print(f"   {tname:12s} {name[:48]:48s} a={ashape} g={gshape}")

    # ---- coverage audit: which parameterized modules can our hooks NOT track? ----
    captured_names = {name for name, *_ in rows}
    tracked, no_grad, untracked_params, by_type = audit_coverage(model, captured_names)
    total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    covered = tracked["params"]
    print(f"\n[coverage] trackable params   = {covered/1e6:7.2f}M  "
          f"({100*covered/total_params:5.1f}%) over {tracked['modules']} fired layers")
    print(f"[coverage] UNTRACKED params   = {untracked_params/1e6:7.2f}M  "
          f"({100*untracked_params/total_params:5.1f}%)")
    if no_grad["modules"]:
        print(f"[coverage] hooked-but-silent  = {no_grad['params']/1e6:7.2f}M  "
              f"over {no_grad['modules']} TARGET_TYPE layers that never fired "
              f"(e.g. {no_grad['names'][:2]})")

    if by_type:
        print(f"\n[untracked] module types our hooks miss (have trainable params, "
              f"not in GradientProbe.TARGET_TYPES):")
        for tname in sorted(by_type, key=lambda k: -by_type[k]["params"]):
            b = by_type[tname]
            ex_name, ex_params = b["examples"][0]
            print(f"   {tname:20s} x{b['modules']:<4d} {b['params']/1e6:7.3f}M params  "
                  f"| e.g. {ex_name[:40]} -> {ex_params}")
    else:
        print("\n[untracked] none — every parameterized module is a TARGET_TYPE")

    print(f"\n[snapshot] retained (a,g) floats = {snap_floats/1e6:.1f}M  "
          f"=> {format_byte_size(snap_floats*4)} (fp32) at batch={B}, seq_len={T}")
    print(f"[snapshot] per-sample = {format_byte_size(snap_floats*4/B)}")
    print(f"[kfac]     accumulator (A+G/F) = {kfac_floats/1e6:.1f}M floats => {format_byte_size(kfac_floats*4)}")
    if args.device == "cuda":
        print(f"[gpu]      peak fwd+bwd memory = {format_byte_size(torch.cuda.max_memory_allocated(args.device))}")


if __name__ == "__main__":
    main()
