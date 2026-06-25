"""
Post-hoc rtattrib: trains the attribution MLP from scratch at the attribution
stage (--attrib=rtattrib_posthoc) using the frozen diffusion backbone, then
attributes using the trained embeddings.

Unlike rtattrib_method.py this requires no jointly-trained MLP in --pre, so it
can share a --pre dir with random/clip/dino as long as the config has conf.attrib.

Config keys under conf.attrib (overridable via pipeline pipe: args):
  attrib.posthoc_epochs   (int,   default 100)        MLP training epochs
  attrib.posthoc_lr       (float, default 1e-4)       AdamW learning rate
  attrib.posthoc_ckpt_dir (str,   default conf.path.logs = --pre dir)

Gradient-based counterfactual regularization (in parallel with the contrastive
loss; trained against within-batch pairwise gradient similarities computed in
the same forward-backward pass that collects the residual features):
  attrib.grad_reg_weight  (float, default 0.0)        loss weight; 0 disables —
                                                      contrastive results are
                                                      then bit-identical to before
  attrib.grad_reg_style   (str,   default "tracin")   sim on the gradient side:
                                                      "tracin" (cosine) or "dot"
                                                      ("das" planned)
  attrib.grad_reg_loss    (str,   default "l2")       loss format:
                                                      "l2"       = (sim_e - sim_g)^2
                                                                   over off-diag pairs
                                                      "rank_bce" = pointwise Rank-BCE
                                                                   (Wang et al. 2025,
                                                                   arXiv:2511.10721);
                                                                   scale-invariant,
                                                                   supervises row-wise
                                                                   teacher ordering only
  attrib.grad_reg_rank_bce_alpha_init (float, default 1.0)  init scale for rank_bce
  attrib.grad_reg_rank_bce_beta_init  (float, default 0.0)  init shift for rank_bce

Checkpoints saved to posthoc_ckpt_dir:
  attrib_model_posthoc.pt       — last epoch (used for resume)
  attrib_model_posthoc_best.pt  — best l_attr epoch

If attrib_model_posthoc.pt already exists and epoch >= posthoc_epochs, training is skipped.
If it exists with epoch < posthoc_epochs (partial run / preemption), training resumes from that epoch.
"""

import os
import torch

from attribution.rtattrib.attrib_utils import (
    build_embed_model, build_attn_pool, build_probe, extract_features,
    extract_features_and_grads, attribute,
)
from attribution.rtattrib.hooks import GradientProbe
from attribution.rtattrib.losses import multi_view_info_nce, gradient_regularization_loss
from attribution.rtattrib.models import build_sim_head, head_is_learnable


class Attributor:
    def __init__(self, conf, fabric, model, method_path, device="cpu", seed=45):
        self.conf = conf
        self.fabric = fabric
        self.model = model
        self.method_path = method_path
        self.device = device
        self.fabric.seed_everything(seed, workers=True)

        attrib_conf = getattr(conf, "attrib", None)
        if attrib_conf is None or not attrib_conf.enabled:
            raise ValueError("conf.attrib.enabled must be true for rtattrib_posthoc")

        # Optionally reload diffusion backbone from a different checkpoint dir.
        posthoc_ckpt_dir = getattr(attrib_conf, "posthoc_ckpt_dir", None)
        if posthoc_ckpt_dir is None:
            posthoc_ckpt_dir = conf.path.logs
        if os.path.realpath(str(posthoc_ckpt_dir)) != os.path.realpath(str(conf.path.logs)):
            ckpt_file = os.path.join(posthoc_ckpt_dir, "checkpoint_best.ckpt")
            self.fabric.print(f"[rtattrib_posthoc] Loading backbone from {ckpt_file}")
            self.fabric.load(ckpt_file, {"ema": self.model})
            self.model.eval()

        self.kind              = attrib_conf.kind
        self.temperature       = attrib_conf.temperature
        self.loss_weight       = attrib_conf.loss_weight
        self.num_views         = max(1, int(getattr(attrib_conf, "num_views", 2)))
        self.similarity_metric = getattr(attrib_conf, "similarity_metric", "cosine")
        self.residual_combine  = getattr(attrib_conf, "residual_combine", "cat")
        self.num_aug           = int(getattr(attrib_conf, "num_aug", 1))
        self.align_noise       = bool(getattr(attrib_conf, "align_noise", False))
        self.use_schedule_aug  = bool(getattr(attrib_conf, "use_schedule_aug", False))

        self.posthoc_epochs = int(getattr(attrib_conf, "posthoc_epochs", 100))
        self.posthoc_lr     = float(getattr(attrib_conf, "posthoc_lr", 1e-4))

        # Gradient-based counterfactual regularization (off when weight == 0)
        self.grad_reg_weight = float(getattr(attrib_conf, "grad_reg_weight", 0.0))
        self.grad_reg_style  = getattr(attrib_conf, "grad_reg_style", "tracin")
        self.grad_reg_loss   = getattr(attrib_conf, "grad_reg_loss", "l2")

        # KFAC-preconditioned styles: grad from L2/MSE (kfac_trak) or sum-output
        # (kfac_das) loss, KFAC-whitened exactly like kfac_*_prenorm_rel.
        self._KFAC_GRAD_LOSS = {"kfac_trak": "l2", "kfac_das": "sum"}
        self.grad_reg_is_kfac = self.grad_reg_style in self._KFAC_GRAD_LOSS
        self.grad_loss = self._KFAC_GRAD_LOSS.get(self.grad_reg_style, "edm")
        self.grad_reg_kfac_mode      = getattr(attrib_conf, "grad_reg_kfac_mode", "preprocessed")
        self.grad_reg_kfac_alpha     = float(getattr(attrib_conf, "grad_reg_kfac_alpha", 0.1))
        self.grad_reg_kfac_rebuild   = int(getattr(attrib_conf, "grad_reg_kfac_rebuild_every", 50))
        self.grad_reg_kfac_normalize = bool(getattr(attrib_conf, "grad_reg_kfac_normalize", False))
        self.grad_reg_kfac_preprocess_bs = int(getattr(attrib_conf, "grad_reg_kfac_preprocess_bs", 32))
        # Aligned teacher: within each grad-reg batch, share ONE sigma + ONE noise
        # pattern across all samples (resampled per step), so the within-batch
        # grad_sim is a clean, low-variance comparison (the t1-style regime) rather
        # than the noisy per-sample random-sigma default. Incompatible with the
        # contrastive loss (shared noise collapses the views) — use greg-only.
        self.grad_reg_align = bool(getattr(attrib_conf, "grad_reg_align", False))
        # When aligning, optionally pin sigma to the FIXED Karras-schedule midpoint
        # (the exact t1-teacher regime) instead of a fresh lognormal draw per step.
        # This removes batch-to-batch sigma variation entirely, so every grad-reg
        # batch is compared at the same representative mid-noise level.
        self.grad_reg_align_fixed_sigma = bool(
            getattr(attrib_conf, "grad_reg_align_fixed_sigma", False))
        # Average the teacher grad_sim over K independent (sigma,noise) draws per
        # batch to denoise the regularization target — the student analogue of the
        # multi-draw d4/d8 teacher (4/8 sigmas beat 1). Each draw resamples sigma
        # (unless fixed), so K>1 integrates the target over multiple noise levels.
        self.grad_reg_num_draws = max(1, int(getattr(attrib_conf, "grad_reg_num_draws", 1)))

        # Rank-BCE (grad_reg_loss="rank_bce") learnable affine sigmoid params
        # sigma_{alpha,beta}(x) = 1 / (1 + exp(-(alpha*x + beta))). Optimized
        # jointly with the MLP; initialised to identity-ish (alpha=1, beta=0).
        self.rank_bce_alpha = None
        self.rank_bce_beta = None
        if self.grad_reg_weight > 0 and self.grad_reg_loss == "rank_bce":
            a0 = float(getattr(attrib_conf, "grad_reg_rank_bce_alpha_init", 1.0))
            b0 = float(getattr(attrib_conf, "grad_reg_rank_bce_beta_init", 0.0))
            self.rank_bce_alpha = torch.nn.Parameter(torch.tensor(a0, device=self.device))
            self.rank_bce_beta = torch.nn.Parameter(torch.tensor(b0, device=self.device))

        # Build MLP and attention pool (fresh weights — no pre-training checkpoint)
        self.embed_model = self.fabric.setup(build_embed_model(attrib_conf, self.similarity_metric))
        attn_pool = build_attn_pool(conf, attrib_conf)
        self.attn_pool = self.fabric.setup(attn_pool) if attn_pool is not None else None
        self.probe = build_probe(self.model, attrib_conf)

        # Learned similarity head (relaxes the cosine function class). None/
        # "cosine"/"dot" stay parameter-free and route through similarity_metric
        # (existing behaviour byte-identical); only bilinear/lowrank/mlp build a
        # learnable head used in BOTH the greg loss and inference scoring.
        self.sim_head_name = getattr(attrib_conf, "sim_head", None)
        self.listnet_temp = float(getattr(attrib_conf, "listnet_temp", 0.05))
        if head_is_learnable(self.sim_head_name):
            self.sim_head = self.fabric.setup(build_sim_head(
                self.sim_head_name, int(attrib_conf.out_dim),
                rank=getattr(attrib_conf, "sim_head_rank", 32),
                hidden=getattr(attrib_conf, "sim_head_hidden", 256),
                symmetric=getattr(attrib_conf, "sim_head_symmetric", False),
            ))
        else:
            self.sim_head = None

        if self.grad_reg_weight > 0:
            self.grad_probe = GradientProbe(self.model)
            self.named_mods = dict(self.model.named_modules())
            for p in self.model.parameters():
                p.requires_grad_(True)
            self.kfac_estimator = None
            if self.grad_reg_is_kfac:
                from attribution.rtattrib.kfac_reg import KFACEstimator
                self.kfac_estimator = KFACEstimator(
                    mode=self.grad_reg_kfac_mode,
                    alpha=self.grad_reg_kfac_alpha,
                    rebuild_every=self.grad_reg_kfac_rebuild,
                    device=self.device,
                    normalize=self.grad_reg_kfac_normalize,
                )
        else:
            self.grad_probe = None
            self.kfac_estimator = None

    # ------------------------------------------------------------------

    def run(self, dl_train, xgen, ygen, extra, top_k_attrib):
        self._train_mlp(dl_train)
        return self._attribute(dl_train, xgen, ygen, top_k_attrib)

    # ------------------------------------------------------------------

    def _fn_last(self):
        return os.path.join(self.method_path, "attrib_model_posthoc.pt")

    def _fn_best(self):
        return os.path.join(self.method_path, "attrib_model_posthoc_best.pt")

    def _save(self, epoch, cost_best, is_best, optim=None):
        state = {
            "model": self.embed_model.state_dict(),
            "epoch": epoch,
            "cost_best": cost_best,
        }
        if self.attn_pool is not None:
            state["attn_pool"] = self.attn_pool.state_dict()
        if self.sim_head is not None:
            sh = self.sim_head
            state["sim_head"] = (sh.module if hasattr(sh, "module") else sh).state_dict()
        if self.rank_bce_alpha is not None:
            state["rank_bce_alpha"] = self.rank_bce_alpha.detach().cpu()
            state["rank_bce_beta"] = self.rank_bce_beta.detach().cpu()
        if optim is not None:
            state["optim"] = optim.state_dict()
        self.fabric.save(self._fn_last(), state)
        if is_best:
            self.fabric.save(self._fn_best(), state)

    def _load(self, path, optim=None):
        state = torch.load(path, map_location="cpu", weights_only=False)
        m = self.embed_model
        (m.module if hasattr(m, "module") else m).load_state_dict(state["model"])
        if self.attn_pool is not None and "attn_pool" in state:
            p = self.attn_pool
            (p.module if hasattr(p, "module") else p).load_state_dict(state["attn_pool"])
        if self.sim_head is not None and "sim_head" in state:
            sh = self.sim_head
            (sh.module if hasattr(sh, "module") else sh).load_state_dict(state["sim_head"])
        if self.rank_bce_alpha is not None and "rank_bce_alpha" in state:
            with torch.no_grad():
                self.rank_bce_alpha.copy_(state["rank_bce_alpha"].to(self.device))
                self.rank_bce_beta.copy_(state["rank_bce_beta"].to(self.device))
        if optim is not None and "optim" in state:
            optim.load_state_dict(state["optim"])
        return state.get("epoch", 0), state.get("cost_best", float("inf"))

    def _karras_sigma_mid(self):
        """Midpoint of the Karras sigma schedule — the representative mid-noise
        level used by the t1 teacher. Fixed (not sampled)."""
        s = self.conf.model.sampler
        return (
            s.sigma_max ** (1 / s.rho)
            + 0.5 * (s.sigma_min ** (1 / s.rho) - s.sigma_max ** (1 / s.rho))
        ) ** s.rho

    def _aligned_aug(self, x):
        """One shared (sigma, noise) for the whole batch — the aligned-teacher
        regime. noise is a single (1,C,H,W) pattern shared across the batch. sigma
        is either a single lognormal draw (resampled each call, covering the EDM
        prior) or, when grad_reg_align_fixed_sigma, pinned to the FIXED Karras
        midpoint (exact t1-teacher regime). Returned as (sigma, epsilon) for
        extract_features_and_grads' aug path, which makes x_noisy = x +
        sigma*epsilon identical in noise level/direction across the batch.
        Returns None when alignment is off (default random per-sample)."""
        if not self.grad_reg_align:
            return None
        mb = self.model.module if hasattr(self.model, "module") else self.model
        if self.grad_reg_align_fixed_sigma:
            sigma = torch.full((1, 1, 1, 1), self._karras_sigma_mid(),
                               device=self.device)               # (1,1,1,1), fixed
        else:
            s = torch.randn(1, 1, 1, 1, device=self.device)
            sigma = (mb.sigma_P_std * s + mb.sigma_P_mean).exp()  # (1,1,1,1), shared
        eps = torch.randn(1, *x.shape[1:], device=self.device)    # (1,C,H,W), shared
        return (sigma, eps)

    def _preprocess_kfac(self, dl_train):
        """Estimate KFAC factors in one pass (micro-batched) and build the frozen
        inverse target. Cached to the post dir so resumes skip this pass."""
        from attribution.rtattrib.attrib_utils import sample_sigma_and_noise
        from attribution.rtattrib.hooks import run_with_probes
        from attribution.rtattrib.kfac_reg import pool_and_prenorm

        cache = os.path.join(self.method_path, "kfac_reg_inv.pt")
        cache_meta = {"style": self.grad_reg_style}
        if os.path.exists(cache) and self.kfac_estimator.load_inverse(cache, meta=cache_meta):
            self.fabric.print(f"[rtattrib_posthoc] Loaded cached KFAC inverse ({cache}); skip preprocessing.")
            return

        self.fabric.print(f"[rtattrib_posthoc] Preprocessing KFAC factors "
                          f"(style={self.grad_reg_style}, alpha={self.grad_reg_kfac_alpha:g}) — 1 pass...")
        was_training = self.model.training
        self.model.eval()
        pbs = self.grad_reg_kfac_preprocess_bs
        for batch in dl_train:
            _, x, y = batch[:3]
            x, y = x.to(self.device), y.to(self.device)
            for i in range(0, x.shape[0], pbs):
                xb, yb = x[i:i + pbs], y[i:i + pbs]
                aug = self._aligned_aug(xb)
                if aug is None:
                    sigma, x_noisy = sample_sigma_and_noise(self.model, xb)
                else:
                    sig, eps = aug
                    sigma = sig.expand(xb.shape[0], 1, 1, 1)
                    x_noisy = xb + sigma * eps
                outputs = run_with_probes(self.model, x_noisy, sigma.view(-1), xb, y=yb, a=None,
                                          residual_probe=None, grad_probe=self.grad_probe,
                                          grad_loss=self.grad_loss)
                self.kfac_estimator.accumulate(pool_and_prenorm(outputs["factorized_grads"], self.named_mods))
                del outputs
        torch.cuda.empty_cache()
        self.kfac_estimator.build_inverse()
        if was_training:
            self.model.train()
        if self.fabric.is_global_zero:
            self.kfac_estimator.save_inverse(cache, meta=cache_meta)
        self.fabric.print(f"[rtattrib_posthoc]   KFAC inverse built over {len(self.kfac_estimator._inv)} layers.")

    def _train_mlp(self, dl_train):
        fn_last = self._fn_last()
        start_epoch = 0
        cost_best = float("inf")

        # Build optimizer first — required before restoring its state
        params = list(self.embed_model.parameters())
        if self.attn_pool is not None:
            params += list(self.attn_pool.parameters())
        if self.sim_head is not None:
            params += list(self.sim_head.parameters())
        if self.rank_bce_alpha is not None:
            # No weight decay on the affine scale/shift.
            optim = torch.optim.AdamW([
                {"params": params, "weight_decay": 0.01},
                {"params": [self.rank_bce_alpha, self.rank_bce_beta], "weight_decay": 0.0},
            ], lr=self.posthoc_lr)
        else:
            optim = torch.optim.AdamW(params, lr=self.posthoc_lr, weight_decay=0.01)
        optim = self.fabric.setup_optimizers(optim)

        if os.path.exists(fn_last):
            saved = torch.load(fn_last, map_location="cpu", weights_only=False)
            saved_epoch = saved.get("epoch", 0)

            if saved_epoch >= self.posthoc_epochs:
                # Training complete — restore model weights and return
                self._load(fn_last)
                self.fabric.print(
                    f"[rtattrib_posthoc] Loaded {fn_last} (epoch={saved_epoch}), skipping training."
                )
                self.embed_model.eval()
                if self.attn_pool is not None:
                    self.attn_pool.eval()
                return

            if "optim" not in saved:
                # Partial checkpoint without optimizer state — cannot resume safely
                self.fabric.print(
                    f"[rtattrib_posthoc] Checkpoint (epoch={saved_epoch}) has no optimizer state "
                    f"— retraining from scratch."
                )
                # start_epoch stays 0; model and optimizer remain freshly initialised
            else:
                # Valid partial checkpoint — resume from saved epoch
                start_epoch, cost_best = self._load(fn_last, optim=optim)
                self.fabric.print(
                    f"[rtattrib_posthoc] Resuming MLP from epoch {start_epoch}/{self.posthoc_epochs}, "
                    f"cost_best={cost_best:.4f}"
                )

        if start_epoch == 0:
            greg_str = (
                f", greg={self.grad_reg_weight}({self.grad_reg_style}/{self.grad_reg_loss})"
                if self.grad_reg_weight > 0 else ""
            )
            self.fabric.print(
                f"[rtattrib_posthoc] Training MLP: {self.posthoc_epochs} epochs, "
                f"lr={self.posthoc_lr}, lw={self.loss_weight}, views={self.num_views}"
                f"{greg_str}"
            )

        if (self.kfac_estimator is not None
                and self.grad_reg_kfac_mode == "preprocessed"):
            self._preprocess_kfac(dl_train)

        self.embed_model.train()
        if self.attn_pool is not None:
            self.attn_pool.train()

        import time
        for epoch in range(start_epoch, self.posthoc_epochs):
            t0 = time.time()
            epoch_loss, epoch_con, epoch_greg, n_batches = 0.0, 0.0, 0.0, 0
            for batch in dl_train:
                _, x, y = batch[:3]
                x, y = x.to(self.device), y.to(self.device)
                view_embs = []
                grad_sim = None
                if self.grad_reg_weight > 0:
                    # View 0 doubles as the grad-reg pass: residuals and
                    # factorized gradients from a forward-backward. With
                    # grad_reg_num_draws>1, average the (detached) teacher
                    # grad_sim over K independent (sigma,noise) draws to denoise
                    # the target; the student embedding uses the first draw.
                    feat0, grad_sim = None, None
                    for _ in range(self.grad_reg_num_draws):
                        feat_d, gs_d = extract_features_and_grads(
                            self.model, x, y, self.kind, self.probe,
                            self.attn_pool, self.residual_combine,
                            self.grad_probe, self.named_mods,
                            grad_reg_style=self.grad_reg_style,
                            grad_loss=self.grad_loss,
                            kfac_estimator=self.kfac_estimator,
                            aug=self._aligned_aug(x),
                        )
                        if feat0 is None:
                            feat0 = feat_d
                        grad_sim = gs_d if grad_sim is None else grad_sim + gs_d
                    grad_sim = grad_sim / self.grad_reg_num_draws
                    view_embs.append(self.embed_model(feat0))
                while len(view_embs) < self.num_views:
                    feat = extract_features(
                        self.model, x, y, self.kind, self.probe,
                        self.attn_pool, self.residual_combine,
                    )
                    view_embs.append(self.embed_model(feat))
                l_con = multi_view_info_nce(
                    torch.stack(view_embs, dim=1),
                    temperature=self.temperature,
                    weight=self.loss_weight,
                )
                loss = l_con
                if grad_sim is not None:
                    l_greg = gradient_regularization_loss(
                        view_embs[0], grad_sim,
                        similarity_metric=self.similarity_metric,
                        loss_format=self.grad_reg_loss,
                        weight=self.grad_reg_weight,
                        rank_bce_alpha=self.rank_bce_alpha,
                        rank_bce_beta=self.rank_bce_beta,
                        sim_head=self.sim_head,
                        listnet_temp=self.listnet_temp,
                    )
                    loss = loss + l_greg
                    epoch_greg += l_greg.item()
                optim.zero_grad()
                self.fabric.backward(loss)
                optim.step()
                epoch_loss += loss.item()
                epoch_con += l_con.item()
                n_batches += 1

            avg = epoch_loss / max(n_batches, 1)
            is_best = avg < cost_best
            if is_best:
                cost_best = avg
            self._save(epoch + 1, cost_best, is_best, optim=optim)

            elapsed = time.time() - t0
            step = epoch + 1
            self.fabric.log("hpar/epoch", step, step=step)
            self.fabric.log("hpar/lr", self.posthoc_lr, step=step)
            logdict = {
                "train/l_attr": avg,
                "train/l_attr_best": cost_best,
                "train/epoch_time": elapsed,
            }
            greg_str = ""
            if self.grad_reg_weight > 0:
                avg_con  = epoch_con  / max(n_batches, 1)
                avg_greg = epoch_greg / max(n_batches, 1)
                logdict["train/l_con"]  = avg_con
                logdict["train/l_greg"] = avg_greg
                greg_str = f"  l_con={avg_con:.4f}  l_greg={avg_greg:.4f}"
            self.fabric.log_dict(logdict, step=step)

            if self.fabric.is_global_zero:
                self.fabric.print(
                    f"  ep {step:>4}/{self.posthoc_epochs}  "
                    f"l_attr={avg:.4f}{greg_str}  t={elapsed:.1f}s"
                    f"{'  *best*' if is_best else ''}"
                )

        self.embed_model.eval()
        if self.attn_pool is not None:
            self.attn_pool.eval()
        self.fabric.print("[rtattrib_posthoc] MLP training done.")

    # ------------------------------------------------------------------

    def _attribute(self, dl_train, xgen, ygen, top_k_attrib):
        def extract_fn(x, y, aug=None):
            return extract_features(
                self.model, x, y, self.kind, self.probe,
                self.attn_pool, self.residual_combine, aug=aug,
            )

        return attribute(
            self.embed_model, dl_train, xgen, ygen,
            self.device, self.fabric, extract_fn,
            self.similarity_metric, top_k_attrib,
            symmetric=True,
            num_aug=self.num_aug,
            align_noise=self.align_noise,
            use_schedule_aug=self.use_schedule_aug,
            model=self.model,
            sim_head=self.sim_head,
        )


# ---------------------------------------------------------------------------
# Standalone entry point (called by pipeline.py for posthoc methods)
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import argparse, time, importlib
    import lightning
    from omegaconf import OmegaConf
    from lib import flexdataset
    from utils import pytorch_utils, print_utils

    parser = argparse.ArgumentParser()
    parser.add_argument("--conf",          type=str, required=True)
    parser.add_argument("--fn_out",        type=str, required=True)
    parser.add_argument("--fn_samples",    type=str, default=None)
    parser.add_argument("--model",         type=str, default="ema")
    parser.add_argument("--num_attrib",    type=int, default=100)
    parser.add_argument("--top_k_attrib", type=int, default=100)
    parser.add_argument("--batch_size",    type=int, default=128)
    parser.add_argument("--num_workers",   type=int, default=8)
    args, args_extra = parser.parse_known_args()

    method_path, _ = os.path.split(args.fn_out)

    # Load posthoc config; merge pipeline-injected args (seed=, slurm.*, etc.)
    conf = OmegaConf.load(args.conf)
    conf = OmegaConf.merge(conf, OmegaConf.from_dotlist(args_extra))

    # Resolve posthoc_ckpt_dir (may contain ${seed} interpolation)
    posthoc_ckpt_dir = str(conf.attrib.posthoc_ckpt_dir)
    ckpt_file = os.path.join(posthoc_ckpt_dir, "checkpoint_best.ckpt")
    fn_samples = args.fn_samples or os.path.join(posthoc_ckpt_dir, "samples.pt")

    # Fill in placeholders that train.py normally resolves before saving.
    conf.path.logs = posthoc_ckpt_dir  # no-op guard in Attributor.__init__
    conf.data.path = conf.path.data

    # PyTorch / Fabric
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = True
    torch.backends.cudnn.deterministic = True
    torch.set_float32_matmul_precision("medium")
    torch.autograd.set_detect_anomaly(False)

    fabric = lightning.Fabric(
        accelerator="cuda",
        devices=conf.slurm.ngpus,
        num_nodes=conf.slurm.nnodes,
        strategy=lightning.fabric.strategies.DDPStrategy(broadcast_buffers=False),
        precision=conf.slurm.precision,
        loggers=pytorch_utils.get_logger(method_path),
    )
    fabric.launch()

    fabric.print(print_utils.config_string(args))
    fabric.barrier()

    # Data
    fabric.print("Load generated data...")
    idx, x, y, xgen, extra = torch.load(fn_samples, weights_only=True, map_location=fabric.device)
    fabric.print(f"  {xgen.size()}")

    fabric.print("Load training data...")
    ds_train = flexdataset.Dataset(
        conf.data, conf.data.partition_train,
        seed=conf.seed, augment=False, return_extra=False,
        verbose=fabric.is_global_zero,
    )
    dl_train = torch.utils.data.DataLoader(
        ds_train, batch_size=args.batch_size, shuffle=False,
        num_workers=args.num_workers, drop_last=False,
        persistent_workers=False, pin_memory=True,
    )
    dl_train = fabric.setup_dataloaders(dl_train)

    # Model
    fabric.print("Init model...")
    model_module = importlib.import_module("models." + conf.model.name)
    with fabric.init_module():
        model = model_module.Model(conf.model, ds_train.meta)
    model = fabric.setup(model)
    fabric.print(f"  [{pytorch_utils.count_model_parameters(model)*1e-6:.1f}M parameters]")

    ema = pytorch_utils.copy_model(model) if (conf.training.ema or 0) > 0 else None

    fabric.print(f"Load checkpoint from {ckpt_file} ...")
    state = pytorch_utils.create_state(model=model, ema=ema)
    fabric.load(ckpt_file, state)
    model, epoch, best = pytorch_utils.retrieve_state(state, [args.model, "epoch", "cost"])
    fabric.print(f"  [epoch={epoch}, cost_best={best:.3f}]")
    model.eval()

    # Attribution
    fabric.print("Init Attributor...")
    attrib = Attributor(conf, fabric, model, method_path, device=fabric.device)

    tstart = time.time()
    fabric.print("Run attribution...")
    x_attrib = xgen[: args.num_attrib]
    y_attrib = y[: args.num_attrib]
    e_attrib = {k: extra[k][: args.num_attrib] for k in extra.keys()}
    top_idx, all_idx, all_scores = attrib.run(dl_train, x_attrib, y_attrib, e_attrib, args.top_k_attrib)

    assert (
        top_idx.ndim == 2
        and top_idx.size(0) == len(x_attrib)
        and top_idx.size(1) == args.top_k_attrib
    )
    totaltime = (time.time() - tstart) / args.num_attrib

    # Save
    fabric.print("Save...")
    torch.save(top_idx.cpu().long(), args.fn_out)
    torch.save([top_idx.cpu().long(), all_idx.cpu().long(), all_scores.cpu().float()],
               os.path.splitext(args.fn_out)[0] + "_all.pt")
    fabric.print(f"Done!  Time = {totaltime:.1f} s/sample")
    with open(os.path.splitext(args.fn_out)[0] + "_log.txt", "w") as fh:
        fh.write("Total time (in seconds) = " + str(totaltime) + "\n")
