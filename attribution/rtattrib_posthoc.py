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
        # Optional per-epoch LR schedule ("cosine" | None). Decoupled from the
        # diffusion LR; mainly for short training budgets (<=50 epochs).
        self.posthoc_lr_sched = getattr(attrib_conf, "posthoc_lr_sched", None)

        # Gradient-based counterfactual regularization (off when weight == 0)
        self.grad_reg_weight = float(getattr(attrib_conf, "grad_reg_weight", 0.0))
        self.grad_reg_style  = getattr(attrib_conf, "grad_reg_style", "tracin")
        self.grad_reg_loss   = getattr(attrib_conf, "grad_reg_loss", "l2")

        # KFAC-preconditioned styles: grad from L2/MSE (kfac_trak) or sum-output
        # (kfac_das) loss, KFAC-whitened exactly like kfac_*_prenorm_rel.
        self._KFAC_GRAD_LOSS = {"kfac_trak": "l2", "kfac_l2": "l2", "kfac_das": "sum"}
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
        # Also pin the noise pattern to a single DETERMINISTIC (seeded) epsilon,
        # reused every step — exactly the t1 teacher regime (which seeds eps by the
        # timestep index). With fixed_sigma+fixed_noise the teacher target is fully
        # deterministic per sample (no batch-to-batch noise variation at all).
        self.grad_reg_align_fixed_noise = bool(
            getattr(attrib_conf, "grad_reg_align_fixed_noise", False))
        # Average the teacher grad_sim over K independent (sigma,noise) draws per
        # batch to denoise the regularization target — the student analogue of the
        # multi-draw d4/d8 teacher (4/8 sigmas beat 1). Each draw resamples sigma
        # (unless fixed), so K>1 integrates the target over multiple noise levels.
        self.grad_reg_num_draws = max(1, int(getattr(attrib_conf, "grad_reg_num_draws", 1)))
        # ATTRIBUTION-time sigma/noise regime (independent of the training regime
        # above). Controls how query/train embeddings are produced at inference:
        #   "random"             per-sample random sigma + independent noise (default,
        #                        the legacy behaviour)
        #   "aligned"            ONE sampled sigma + ONE noise, shared across ALL
        #                        query/train samples (compared at the same noise)
        #   "fixed_random_noise" fixed Karras sigma_mid + independent per-sample noise
        #                        (matches fixsig training)
        #   "fixed_fixed_noise"  fixed sigma_mid + ONE deterministic seeded noise
        #                        (matches fixnoise training)
        self.attrib_sigma_regime = getattr(attrib_conf, "attrib_sigma_regime", "random")
        # ATTRIBUTION-time multi-draw averaging: embed each sample as the mean over
        # K independent (sigma,noise) draws before ranking. Each draw shares its
        # (sigma,eps) between query and train (aligned regime), so within-draw
        # common-mode cancels and averaging over K denoises the residual — the
        # inference analogue of the multi-sigma teacher. Default 1 = single draw.
        self.attrib_num_draws = max(1, int(getattr(attrib_conf, "attrib_num_draws", 1)))

        # Rank-BCE (grad_reg_loss="rank_bce") learnable affine sigmoid params
        # sigma_{alpha,beta}(x) = 1 / (1 + exp(-(alpha*x + beta))). Optimized
        # jointly with the MLP; initialised to identity-ish (alpha=1, beta=0).
        self.rank_bce_alpha = None
        self.rank_bce_beta = None
        if self.grad_reg_weight > 0 and self.grad_reg_loss in ("rank_bce", "ranknet_soft", "lambda_rank"):
            a0 = float(getattr(attrib_conf, "grad_reg_rank_bce_alpha_init", 1.0))
            b0 = float(getattr(attrib_conf, "grad_reg_rank_bce_beta_init", 0.0))
            self.alpha_log = bool(getattr(attrib_conf, "grad_reg_alpha_log", False))
            self.alpha_lr = float(getattr(attrib_conf, "grad_reg_alpha_lr", 0.0))  # 0 = use base lr
            if self.alpha_log:
                # CLIP-style log-temperature: multiplicative (scale-free) dynamics;
                # with a dedicated lr the scale equilibrates within ~1 epoch from
                # ANY init — no per-dataset alpha tuning needed.
                import math
                a0 = math.log(max(a0, 1e-4))
            self.rank_bce_alpha = torch.nn.Parameter(torch.tensor(a0, device=self.device))
            self.rank_bce_beta = torch.nn.Parameter(torch.tensor(b0, device=self.device))
            if bool(getattr(attrib_conf, "grad_reg_rank_bce_alpha_fixed", False)):
                # NormFace-style FIXED scale: learned temperatures equilibrate
                # too low on normalized scores; fix s (e.g. 32) instead.
                self.rank_bce_alpha.requires_grad_(False)
                self.rank_bce_beta.requires_grad_(False)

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
            _head = build_sim_head(
                self.sim_head_name, int(attrib_conf.out_dim),
                rank=getattr(attrib_conf, "sim_head_rank", 32),
                hidden=getattr(attrib_conf, "sim_head_hidden", 256),
                symmetric=getattr(attrib_conf, "sim_head_symmetric", False),
                groups=getattr(attrib_conf, "sim_head_groups", 4),
            )
            # DDP (fabric.setup) rejects parameter-free modules (e.g. opcos);
            # those need no gradient sync — just move them to the device.
            if any(p.requires_grad for p in _head.parameters()):
                self.sim_head = self.fabric.setup(_head)
            else:
                self.sim_head = _head.to(self.device)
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
        import time
        from utils.runtime_utils import update_runtime, runtime_test_epochs, save_test
        self._train_mlp(dl_train)          # MLP training + KFAC preprocess timed inside
        _t0 = time.time()
        result = self._attribute(dl_train, xgen, ygen, top_k_attrib)  # full rerun (fast)
        _rec = save_test if runtime_test_epochs() else update_runtime
        _rec(self.method_path, "attribution",
             total_s=time.time() - _t0,
             extra={"regime": self.attrib_sigma_regime,
                    "num_draws": self.attrib_num_draws},
             is_global_zero=self.fabric.is_global_zero)
        return result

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
            # Record the sigma/noise regime so it is recoverable from the ckpt.
            "regime_meta": {
                "grad_reg_align": self.grad_reg_align,
                "grad_reg_align_fixed_sigma": self.grad_reg_align_fixed_sigma,
                "grad_reg_align_fixed_noise": self.grad_reg_align_fixed_noise,
                "grad_reg_num_draws": self.grad_reg_num_draws,
                "attrib_sigma_regime": self.attrib_sigma_regime,
                "sigma_mid": float(self._karras_sigma_mid()),
                "fixed_noise_seed": 0,   # seed used by fixnoise / fixed_fixed_noise
            },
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
            try:
                optim.load_state_dict(state["optim"])
            except (ValueError, KeyError) as e:
                # Cross-head fine-tune: checkpoint's optimizer groups don't match
                # (e.g. mlp-trained ckpt resumed into a cosine-head model).
                # Continue with a FRESH optimizer; model weights are already loaded.
                self.fabric.print(f"[rtattrib_posthoc] optimizer state incompatible "
                                  f"({e}); continuing with fresh optimizer")
        return state.get("epoch", 0), state.get("cost_best", float("inf"))

    def _karras_sigma_mid(self):
        """Midpoint of the Karras sigma schedule — the representative mid-noise
        level used by the t1 teacher. Fixed (not sampled)."""
        s = self.conf.model.sampler
        return (
            s.sigma_max ** (1 / s.rho)
            + 0.5 * (s.sigma_min ** (1 / s.rho) - s.sigma_max ** (1 / s.rho))
        ) ** s.rho

    def _sched_sigmas(self, n):
        """The n-step Karras generation schedule (same formula whose midpoint is
        _karras_sigma_mid). These are the sigmas at which the sampler ACTUALLY
        evaluates the model during generation — the free-activation levels."""
        s = self.conf.model.sampler
        hi, lo = s.sigma_max ** (1 / s.rho), s.sigma_min ** (1 / s.rho)
        return [(hi + i / max(1, n - 1) * (lo - hi)) ** s.rho for i in range(n)]

    def _embagg_emb(self, x, y, sigmas, return_list=False, draws=1):
        """Draw-UNALIGNED aggregated student embedding: mean of post-MLP
        embeddings over the generation-schedule sigmas, FRESH per-sample noise
        at every sigma. Deployment regime: the query side reuses the sampler's
        free activations (whose noise we don't control) and the train side is
        swept independently — no query/train noise alignment, so train
        embeddings stay cacheable. avg(emb) first, score once — vs the d32
        score aggregation avg(score(train_t, test_t)) on aligned draws."""
        embs = []
        for s in sigmas:
            sig = torch.full((1, 1, 1, 1), float(s), device=self.device)
            e_acc = None
            for _ in range(max(1, draws)):
                eps = torch.randn(x.shape[0], *x.shape[1:], device=self.device)
                feat = extract_features(self.model, x, y, self.kind, self.probe,
                                        self.attn_pool, self.residual_combine,
                                        aug=(sig, eps))
                e = self.embed_model(feat).detach()
                e_acc = e if e_acc is None else e_acc + e
            embs.append(e_acc / max(1, draws))            # noise-marginalized at this sigma
        if return_list:
            return embs                                   # per-sigma embeddings
        return torch.stack(embs, 0).mean(0)

    def _traj_emb(self, traj, tsteps, y, return_list=False, renoise=False):
        """MOST-REALISTIC query embedding: replay the sampler's RECORDED
        denoising trajectory. traj[:, k] is extra['noised1'][:, k] — the exact
        tensor the sampler fed the network at sigma t_steps[k] (S_churn=0, so
        t_hat == t_cur) — and we average the post-MLP embeddings over the K
        recorded steps. Nothing is simulated: these are the free activations
        of the actual generation pass, correlated across steps exactly as in
        deployment. No noise is drawn on the query side at all."""
        from attribution.rtattrib.hooks import run_with_residual_probe
        from attribution.rtattrib.features import outputs_to_features
        embs = []
        for k in range(traj.shape[1]):
            x_noisy = traj[:, k].to(self.device)
            sigma = tsteps[:, k].to(self.device).view(-1)
            if renoise:
                # traj holds the sampler's DENOISED predictions x0_hat(k); rebuild
                # the query as x0_hat + sigma_k * fresh eps — the training-form
                # construction, using the trajectory's own clean-image estimate.
                x_noisy = x_noisy + sigma.view(-1, 1, 1, 1) * torch.randn_like(x_noisy)
            with torch.no_grad():
                outputs = run_with_residual_probe(self.model, x_noisy, sigma,
                                                  y=y, a=None, probe=self.probe)
            feat = outputs_to_features(outputs, self.kind, attn_pool=self.attn_pool,
                                       combine=self.residual_combine)
            embs.append(self.embed_model(feat).detach())
        if return_list:
            return embs                                   # per-step embeddings
        return torch.stack(embs, 0).mean(0)

    def _head_score(self, q, t):
        """(Q, D) x (B, D) -> (Q, B) with the trained head (or cosine)."""
        import torch.nn.functional as F
        if self.sim_head is not None:
            return self.sim_head(q, t)
        return F.normalize(q, dim=1) @ F.normalize(t, dim=1).t()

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
        if self.grad_reg_align_fixed_noise:
            gen = torch.Generator(device=self.device)
            gen.manual_seed(0)                                    # deterministic, like t1
            eps = torch.randn(1, *x.shape[1:], device=self.device, generator=gen)
        else:
            eps = torch.randn(1, *x.shape[1:], device=self.device)  # (1,C,H,W), shared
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
            self.kfac_estimator.to(self.device)   # frozen inverses -> GPU once (see KFACRegularizer.to)
            return False   # loaded from cache (did NOT compute)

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
        from utils.runtime_utils import runtime_test_epochs
        if self.fabric.is_global_zero and not runtime_test_epochs():
            self.kfac_estimator.save_inverse(cache, meta=cache_meta)   # skip cache write in runtime-test
        self.kfac_estimator.to(self.device)   # keep frozen inverses resident on GPU
        self.fabric.print(f"[rtattrib_posthoc]   KFAC inverse built over {len(self.kfac_estimator._inv)} layers.")
        return True   # actually computed the KFAC factors + inverse

    def _train_mlp(self, dl_train):
        from utils.runtime_utils import runtime_test_epochs, save_test
        _test_n = runtime_test_epochs()      # >0 => force-measure a few epochs, no saves
        _test_times = []
        fn_last = self._fn_last()
        start_epoch = 0
        cost_best = float("inf")

        # Build optimizer first — required before restoring its state
        params = list(self.embed_model.parameters())
        if self.attn_pool is not None:
            params += list(self.attn_pool.parameters())
        if self.sim_head is not None:
            params += list(self.sim_head.parameters())
        _wd = float(getattr(self.conf.attrib, "posthoc_wd", 0.01))
        if self.rank_bce_alpha is not None:
            # No weight decay on the affine scale/shift; optional dedicated lr so
            # the scale equilibrates fast (fixes the Adam-speed-limit alpha ramp).
            _alr = getattr(self, "alpha_lr", 0.0) or self.posthoc_lr
            optim = torch.optim.AdamW([
                {"params": params, "weight_decay": _wd},
                {"params": [self.rank_bce_alpha, self.rank_bce_beta],
                 "weight_decay": 0.0, "lr": _alr},
            ], lr=self.posthoc_lr)
        else:
            optim = torch.optim.AdamW(params, lr=self.posthoc_lr, weight_decay=_wd)
        optim = self.fabric.setup_optimizers(optim)

        if not _test_n and os.path.exists(fn_last):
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

        # Optional LR schedule over the epoch budget; fast-forward on resume.
        # "cosine": plain cosine to 0. "warmcos": 3-epoch linear warmup, then
        # cosine to a 5% floor (short-budget recipe: no early-noise damage, no
        # wasted near-zero tail epochs).
        sched = None
        _sched_name = (self.posthoc_lr_sched or "").lower()
        if _sched_name == "cosine":
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(
                optim, T_max=self.posthoc_epochs)
        elif _sched_name == "warmcos":
            _warm = min(3, max(1, self.posthoc_epochs // 10))
            sched = torch.optim.lr_scheduler.SequentialLR(
                optim,
                [torch.optim.lr_scheduler.LinearLR(
                     optim, start_factor=0.1, end_factor=1.0, total_iters=_warm),
                 torch.optim.lr_scheduler.CosineAnnealingLR(
                     optim, T_max=self.posthoc_epochs - _warm,
                     eta_min=0.05 * self.posthoc_lr)],
                milestones=[_warm])
        if sched is not None:
            for _ in range(start_epoch):
                sched.step()
            self.fabric.print(f"[rtattrib_posthoc] {_sched_name} LR schedule over "
                              f"{self.posthoc_epochs} epochs (base {self.posthoc_lr:g})")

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
            import time as _t
            from utils.runtime_utils import update_runtime, runtime_test_epochs, save_test
            _kt0 = _t.time()
            _computed = self._preprocess_kfac(dl_train)
            _rec = save_test if runtime_test_epochs() else update_runtime
            # Record the true compute time under kfac_preprocess ONLY when actually
            # computed; a cache-load (resume / cache present) goes to a separate
            # kfac_cache_load field so it never overwrites the real preprocess time.
            _rec(self.method_path,
                 "kfac_preprocess" if _computed else "kfac_cache_load",
                 total_s=_t.time() - _kt0,
                 is_global_zero=self.fabric.is_global_zero)

        self.embed_model.train()
        if self.attn_pool is not None:
            self.attn_pool.train()

        import time
        # One-time per-batch cost breakdown (DiT fwd-bwd vs KFAC whitening/grad_sim
        # vs contrastive views vs opt), CUDA-synced on the first epoch's early
        # batches only -> runtime.json. Negligible overhead (few synced batches).
        _prof_active = True          # profile the first epoch of THIS run (incl. resumes)
        _PROF_WARM, _PROF_N = 3, 20
        _prof = {"grad_extract_s": 0.0, "kfac_gradsim_s": 0.0, "views_s": 0.0,
                 "opt_s": 0.0, "n": 0}
        for epoch in range(start_epoch, self.posthoc_epochs):
            t0 = time.time()
            epoch_loss, epoch_con, epoch_greg, n_batches = 0.0, 0.0, 0.0, 0
            for batch in dl_train:
                _, x, y = batch[:3]
                x, y = x.to(self.device), y.to(self.device)
                view_embs = []
                grad_sim = None
                _do_prof = _prof_active and n_batches < (_PROF_WARM + _PROF_N)
                _kfac_b = 0.0
                if _do_prof:
                    self.kfac_estimator.profile = True
                    torch.cuda.synchronize(); _b0 = time.time()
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
                        if _do_prof:
                            _kfac_b += getattr(self.kfac_estimator, "last_sim_s", 0.0)
                        if feat0 is None:
                            feat0 = feat_d
                        grad_sim = gs_d if grad_sim is None else grad_sim + gs_d
                    grad_sim = grad_sim / self.grad_reg_num_draws
                    view_embs.append(self.embed_model(feat0))
                if _do_prof:
                    torch.cuda.synchronize(); _b1 = time.time()
                # Extra contrastive views require one extra DiT forward EACH; they
                # only feed l_con, so skip them entirely when the contrastive loss
                # is off (loss_weight==0, greg-only). Bit-identical (l_con was 0),
                # ~1 of ~3 DiT passes/batch saved -> ~15-25% faster MLP training.
                if self.loss_weight > 0:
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
                else:
                    l_con = torch.zeros((), device=self.device)
                if _do_prof:
                    torch.cuda.synchronize(); _b2 = time.time()
                loss = l_con
                if grad_sim is not None:
                    l_greg = gradient_regularization_loss(
                        view_embs[0], grad_sim,
                        similarity_metric=self.similarity_metric,
                        loss_format=self.grad_reg_loss,
                        weight=self.grad_reg_weight,
                        rank_bce_alpha=(torch.exp(self.rank_bce_alpha)
                                        if getattr(self, "alpha_log", False)
                                        else self.rank_bce_alpha),
                        rank_bce_beta=self.rank_bce_beta,
                        sim_head=self.sim_head,
                        listnet_temp=self.listnet_temp,
                    )
                    loss = loss + l_greg
                    epoch_greg += l_greg.item()
                optim.zero_grad()
                self.fabric.backward(loss)
                optim.step()
                if _do_prof:
                    torch.cuda.synchronize(); _b3 = time.time()
                    if n_batches >= _PROF_WARM:
                        _prof["grad_extract_s"] += (_b1 - _b0) - _kfac_b   # DiT fwd-bwd + pool + embed
                        _prof["kfac_gradsim_s"]  += _kfac_b                # KFAC whiten + grad_dot_prod
                        _prof["views_s"]         += _b2 - _b1              # extra contrastive views (0 when off)
                        _prof["opt_s"]           += _b3 - _b2              # loss + backward + optim
                        _prof["n"] += 1
                epoch_loss += loss.item()
                epoch_con += l_con.item()
                n_batches += 1
                if _prof_active and n_batches >= (_PROF_WARM + _PROF_N):
                    self.kfac_estimator.profile = False
                    _prof_active = False
                    nb = max(_prof["n"], 1)
                    ms = {k: round(v / nb * 1000, 1) for k, v in _prof.items() if k != "n"}
                    tot = max(sum(ms.values()), 1e-9)
                    from utils.runtime_utils import update_runtime
                    update_runtime(self.method_path, "mlp_training",
                        extra={"per_batch_ms": ms, "per_batch_total_ms": round(tot, 1),
                               "profile_batch_size": int(x.shape[0]),
                               "profile_n_batches": nb,
                               "kfac_layers": len(self.kfac_estimator._inv)},
                        is_global_zero=self.fabric.is_global_zero)
                    self.fabric.print("[mlp-profile] per-batch ms: " + "  ".join(
                        f"{k.replace('_s','')}={ms[k]:.0f}({ms[k]/tot*100:.0f}%)" for k in ms)
                        + f"  TOTAL={tot:.0f}")

            avg = epoch_loss / max(n_batches, 1)
            is_best = avg < cost_best
            if is_best:
                cost_best = avg
            elapsed = time.time() - t0

            # Runtime-test: measure a few epochs, save NOTHING (no MLP ckpt, no
            # TB), extrapolate to posthoc_epochs, and stop.
            if _test_n:
                _test_times.append(elapsed)
                if self.fabric.is_global_zero:
                    self.fabric.print(f"  [runtime-test] mlp ep {epoch+1} t={elapsed:.1f}s")
                if len(_test_times) >= _test_n:
                    save_test(self.method_path, "mlp_training",
                              epoch_times_s=_test_times, num_epochs=self.posthoc_epochs,
                              extra={"regime": self.attrib_sigma_regime},
                              is_global_zero=self.fabric.is_global_zero)
                    self.fabric.print("[runtime-test] mlp done; wrote runtime_test.json")
                    self.embed_model.eval()
                    if self.attn_pool is not None:
                        self.attn_pool.eval()
                    return
                continue

            self._save(epoch + 1, cost_best, is_best, optim=optim)
            if sched is not None:
                sched.step()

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
            from utils.runtime_utils import update_runtime, log_epoch_scalars
            update_runtime(self.method_path, "mlp_training",
                           epoch=step, epoch_time_s=elapsed,
                           extra={"posthoc_epochs": self.posthoc_epochs},
                           is_global_zero=self.fabric.is_global_zero)
            _scalars = {"l_attr": avg}
            if self.grad_reg_weight > 0:
                _scalars["l_con"] = avg_con
                _scalars["l_greg"] = avg_greg
            if self.rank_bce_alpha is not None:
                # effective logit scale (alpha vs epoch is a paper figure)
                import math as _math
                _a = float(self.rank_bce_alpha)
                _scalars["alpha_eff"] = round(
                    _math.exp(_a) if getattr(self, "alpha_log", False) else _a, 4)
            log_epoch_scalars(self.method_path, step, _scalars,
                              stage="mlp_training",
                              is_global_zero=self.fabric.is_global_zero)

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

    def _make_attrib_aug(self):
        """Return aug_fn(x) -> (sigma, epsilon) or None, per self.attrib_sigma_regime.
        For 'aligned'/'fixed_fixed_noise' the shared (sigma,eps) is sampled ONCE and
        cached so every query/train batch is compared at the SAME noise. 'random' and
        'fixed_random_noise' resample noise each call (per-sample independent)."""
        r = self.attrib_sigma_regime
        dev = self.device
        mb = self.model.module if hasattr(self.model, "module") else self.model
        state = {}
        def aug(x):
            if r == "random":
                return None                                    # extract_features: per-sample random
            if r == "aligned":
                if "sig" not in state:
                    s = torch.randn(1, 1, 1, 1, device=dev)
                    state["sig"] = (mb.sigma_P_std * s + mb.sigma_P_mean).exp()  # one shared sigma
                    state["eps"] = torch.randn(1, *x.shape[1:], device=dev)       # one shared noise
                return (state["sig"], state["eps"])
            sigma_mid = torch.full((1, 1, 1, 1), self._karras_sigma_mid(), device=dev)
            if r == "fixed_random_noise":
                return (sigma_mid, torch.randn(x.shape[0], *x.shape[1:], device=dev))  # per-sample noise
            if r == "fixed_fixed_noise":
                if "eps" not in state:
                    gen = torch.Generator(device=dev); gen.manual_seed(0)
                    state["eps"] = torch.randn(1, *x.shape[1:], device=dev, generator=gen)
                return (sigma_mid, state["eps"])
            raise ValueError(f"unknown attrib_sigma_regime: {r}")
        return aug

    def _attribute(self, dl_train, xgen, ygen, top_k_attrib):
        K = self.attrib_num_draws
        self.fabric.print(f"[rtattrib_posthoc] Attribution sigma regime: "
                          f"{self.attrib_sigma_regime}, num_draws={K}")
        # K independent draw generators, SHARED between query and train (built once
        # here and reused across the whole pass), so for the aligned regime each
        # draw compares query/train at the same (sigma,eps) and averaging over the
        # K draws denoises. K=1 reproduces the single-draw behaviour exactly.
        if self.attrib_sigma_regime == "sched_aligned":
            # Student t-K: the TEACHER's regime mirrored — K scheduled Karras
            # sigmas, each with ONE deterministic shared eps (seeded by the
            # draw index, exactly like the t100 teacher's manual_seed(index_t)),
            # applied identically to query and train sides. Only sigma
            # selection + determinism differ from d32 (aggregation unchanged).
            def _sched_al(k, s):
                sig = torch.full((1, 1, 1, 1), float(s), device=self.device)
                def aug(x):
                    gen = torch.Generator(device=self.device)
                    gen.manual_seed(k)
                    eps = torch.randn(1, *x.shape[1:], device=self.device,
                                      generator=gen)
                    return (sig, eps)
                return aug
            augs = [_sched_al(k, s) for k, s in enumerate(self._sched_sigmas(K))]
        elif self.attrib_sigma_regime == "sched_embagg":
            # generation-schedule embedding aggregation: one aug per scheduled
            # sigma, FRESH per-sample noise every call — query and train sides
            # are therefore unaligned and train embeddings are cacheable.
            def _sched_aug(s):
                sig = torch.full((1, 1, 1, 1), float(s), device=self.device)
                return lambda x: (sig, torch.randn(x.shape[0], *x.shape[1:],
                                                   device=self.device))
            augs = [_sched_aug(s) for s in self._sched_sigmas(K)]
        else:
            augs = [self._make_attrib_aug() for _ in range(K)]

        def embed_extract(x, y, aug=None):
            # returns the K-draw AVERAGED embedding (post-MLP)
            embs = [self.embed_model(extract_features(
                        self.model, x, y, self.kind, self.probe,
                        self.attn_pool, self.residual_combine, aug=af(x)))
                    for af in augs]
            return torch.stack(embs, dim=0).mean(dim=0) if K > 1 else embs[0]

        identity = lambda feat: feat   # embed already applied inside embed_extract
        return attribute(
            identity, dl_train, xgen, ygen,
            self.device, self.fabric, embed_extract,
            self.similarity_metric, top_k_attrib,
            symmetric=True,
            num_aug=1, align_noise=False, use_schedule_aug=False,
            model=self.model,
            sim_head=self.sim_head,
        )

    # ------------------------------------------------------------------
    # Full-train fit eval 
    # ------------------------------------------------------------------
    def _repr_batch(self, x, y, sigma_mid, regime="fixed", fixed_noise=False):
        """Return (emb, feat, pools) for one batch. feat = pre-MLP residual features;
        pools = list over layers of (a_raw, g_raw, a_w, g_w) ghost-product tensors.
        regime: "fixed" → all samples at sigma_mid (t1-style); "random" → per-sample
        random sigma from the EDM prior + independent noise (randsig-style).
        fixed_noise (fixed regime only): use ONE deterministic seeded eps broadcast
        across the batch (the t1 fixnoise regime) → fully deterministic teacher."""
        from attribution.rtattrib.features import outputs_to_features, sample_sigma_and_noise
        from attribution.rtattrib.hooks import run_with_probes
        from attribution.rtattrib.kfac_reg import pool_and_prenorm, _whiten_pools_full
        B = x.shape[0]
        if regime == "random":
            sigma, x_noisy = sample_sigma_and_noise(self.model, x)
        else:
            sigma = torch.full((B, 1, 1, 1), sigma_mid, device=self.device)
            if fixed_noise:
                gen = torch.Generator(device=self.device); gen.manual_seed(0)
                eps = torch.randn(1, *x.shape[1:], device=self.device, generator=gen)
                x_noisy = x + sigma * eps
            else:
                x_noisy = x + sigma * torch.randn_like(x)
        outputs = run_with_probes(
            self.model, x_noisy, sigma.view(-1), x, y=y, a=None,
            residual_probe=self.probe, grad_probe=self.grad_probe,
            grad_loss=self.grad_loss,
        )
        feat = outputs_to_features(outputs, self.kind, attn_pool=self.attn_pool,
                                   combine=self.residual_combine)
        emb = self.embed_model(feat).detach()
        pooled = pool_and_prenorm(outputs["factorized_grads"], self.named_mods)
        if getattr(self, "_fit_layers", None) is None:
            self._fit_layers = [ln for ln in pooled
                                if ln in self.kfac_estimator._inv]
        pools = []
        for ln in self._fit_layers:
            _, a_pool, g_pool = pooled[ln]
            a_w, g_w = _whiten_pools_full(a_pool, g_pool, self.kfac_estimator._inv[ln])
            pools.append((a_pool.detach(), g_pool.detach(), a_w.detach(), g_w.detach()))
        self.model.zero_grad(set_to_none=True)
        return emb, feat.detach(), pools

    @staticmethod
    def _cross_sim(pools_q, pools_z):
        """Σ_layer grad_dot_prod(whiten(q), raw(z)) -> (n_q, n_z) (all on GPU).
        materialized matches training's grad_similarity arithmetic; only used on
        the small query set (Q≈20) — the full-train stream goes through
        _stream_batch_scores, which never retains per-layer pools."""
        from attribution.rtattrib.attrib_utils import grad_dot_prod
        S = None
        for (_, _, aw_q, gw_q), (a_z, g_z, _, _) in zip(pools_q, pools_z):
            layer = grad_dot_prod(aw_q, gw_q, a_z, g_z, materialized=True)
            S = layer if S is None else S + layer
        return S

    def _stream_batch_scores(self, x, y, sigma_mid, q_w):
        """Per-layer accumulate-and-discard scoring for the fit train stream.

        ROOT CAUSE of the batch-128 OOM: _repr_batch retained raw+whitened pools
        for ALL ~110 teacher layers per batch (plus probe outputs) before any
        cross-sim, whereas real MLP training (KFACRegularizer.grad_similarity)
        whitens ONE layer, folds it into the (B,B) accumulator, and frees it.
        This method mirrors the training pattern exactly: whiten layer -> add its
        contribution to the (B,B) self and (Q,B) query score matrices -> discard.
        Same arithmetic and layer order as the retained version, but with the
        training-time memory footprint, so the fit runs at the training batch."""
        from attribution.rtattrib.features import outputs_to_features
        from attribution.rtattrib.hooks import run_with_probes
        from attribution.rtattrib.kfac_reg import pool_and_prenorm, _whiten_pools_full
        from attribution.rtattrib.attrib_utils import grad_dot_prod
        B = x.shape[0]
        sigma = torch.full((B, 1, 1, 1), sigma_mid, device=self.device)
        # v2 fit protocol: ONE shared seeded eps for the ENTIRE fit pass
        # (matches atfix / t1 conditioning; structurally = ataln with the draw
        # pinned). The old per-sample torch.randn_like made the reference the
        # noisy UNALIGNED teacher (self-consistency ov@10 ~0.045).
        _gen = torch.Generator(device=self.device); _gen.manual_seed(0)
        _eps = torch.randn(1, *x.shape[1:], device=self.device, generator=_gen)
        x_noisy = x + sigma * _eps
        outputs = run_with_probes(
            self.model, x_noisy, sigma.view(-1), x, y=y, a=None,
            residual_probe=self.probe, grad_probe=self.grad_probe,
            grad_loss=self.grad_loss,
        )
        feat = outputs_to_features(outputs, self.kind, attn_pool=self.attn_pool,
                                   combine=self.residual_combine)
        emb = self.embed_model(feat).detach()
        pooled = pool_and_prenorm(outputs["factorized_grads"], self.named_mods)
        del outputs, feat
        if getattr(self, "_fit_layers", None) is None:
            self._fit_layers = [ln for ln in pooled if ln in self.kfac_estimator._inv]
        S_self, S_q = None, None
        for li, ln in enumerate(self._fit_layers):
            _, a_pool, g_pool = pooled.pop(ln)
            a_w, g_w = _whiten_pools_full(a_pool, g_pool, self.kfac_estimator._inv[ln])
            layer_self = grad_dot_prod(a_w, g_w, a_pool, g_pool, materialized=True)
            aw_q, gw_q = q_w[li]
            layer_q = grad_dot_prod(aw_q, gw_q, a_pool, g_pool, materialized=True)
            S_self = layer_self if S_self is None else S_self + layer_self
            S_q    = layer_q    if S_q    is None else S_q + layer_q
            del a_w, g_w, a_pool, g_pool
        self.model.zero_grad(set_to_none=True)
        return emb, S_self, S_q

    def fit_fulltrain(self, dl_train, query_x, query_y, out_path,
                      topks=(10, 100, 1000), tr_chunk=1024, max_train=0,
                      emb_agg_draws=0, query_traj=None, agg_score=False,
                      force_cosine=False, train_draws=1, traj_renoise=False):
        """emb_agg_draws>0: STUDENT scores come from generation-schedule
        embedding aggregation (_embagg_emb, draw-unaligned, avg-emb-then-score)
        instead of the single aligned v2 draw. The TEACHER reference stays the
        golden aligned v2 protocol either way — the test measures whether the
        alignment-free aggregated embeddings still agree with it.

        query_traj=(traj, tsteps): MOST-REALISTIC variant — the QUERY-side
        student embedding replays the recorded sampler trajectory (_traj_emb;
        query_x must then be the GENERATED images the trajectory produced,
        so the teacher reference is computed on the same queries). The train
        side still uses _embagg_emb (requires emb_agg_draws>0): fresh-noise
        schedule sweep = the cacheable train bank of deployment.

        agg_score=True (needs emb_agg_draws>0): SCORE aggregation instead of
        embedding aggregation — sigma-ALIGNED (both sides use the same
        schedule grid), noise-independent: per sigma_k score head(q_k, t_k)
        and average the K scores. This is the deployable per-sigma-bank
        algorithm, and isolates aggregation ORDER from noise alignment."""
        import json, time
        import torch.nn.functional as F
        self._preprocess_kfac(dl_train)                 # load cached KFAC inverse
        ep, _ = self._load(self._fn_last())              # LAST MLP checkpoint
        self.fabric.print(f"[fit_fulltrain] loaded LAST MLP (epoch {ep})")
        self.embed_model.eval()
        if self.attn_pool is not None: self.attn_pool.eval()
        if self.sim_head is not None: self.sim_head.eval()
        self._fit_layers = None
        sigma_mid = self._karras_sigma_mid()
        dev = self.device
        t0 = time.time()
        if force_cosine:
            self.sim_head = None      # fit-local: score everything with plain cosine
            self.fabric.print("[fit_fulltrain] FORCE-COSINE: sim_head dropped for scoring")
        agg_sigmas = self._sched_sigmas(emb_agg_draws) if emb_agg_draws > 0 else None
        if agg_sigmas:
            self.fabric.print(f"[fit_fulltrain] EMB-AGG mode: {emb_agg_draws} scheduled "
                              f"sigmas [{agg_sigmas[0]:.3f} .. {agg_sigmas[-1]:.4f}], "
                              f"fresh per-sample noise, unaligned")
        if query_traj is not None:
            assert agg_sigmas, "query_traj needs emb_agg_draws>0 for the train side"
            self.fabric.print(f"[fit_fulltrain] TRAJ mode: query side replays the "
                              f"recorded {query_traj[0].shape[1]}-step sampler trajectory")
        if agg_score:
            assert agg_sigmas, "agg_score needs emb_agg_draws>0"
            self.fabric.print("[fit_fulltrain] SCORE-AGG mode: sigma-aligned per-step "
                              "scores head(q_k, t_k), averaged over the schedule")

        # --- QUERY pass: small query set (Q≈20) — keep emb + pools on GPU ---
        q_emb, q_pools_batches = [], []
        with torch.no_grad():
            for i in range(0, len(query_x), 64):
                # v2 fit protocol: same shared seeded eps as the train stream
                emb, _, pools = self._repr_batch(query_x[i:i+64].to(dev),
                                                 query_y[i:i+64].to(dev), sigma_mid,
                                                 fixed_noise=True)
                if query_traj is not None:
                    qe = self._traj_emb(query_traj[0][i:i+64],
                                        query_traj[1][i:i+64],
                                        query_y[i:i+64].to(dev),
                                        return_list=agg_score,
                                        renoise=traj_renoise)
                elif agg_sigmas:
                    qe = self._embagg_emb(query_x[i:i+64].to(dev),
                                          query_y[i:i+64].to(dev), agg_sigmas,
                                          return_list=agg_score)
                else:
                    qe = emb
                emb = qe                                  # list (score mode) or tensor
                q_emb.append(emb); q_pools_batches.append(pools)
        L = len(self._fit_layers)
        # concat query pools per layer, keep on GPU (small Q)
        q_pools = [tuple(torch.cat([b[li][k] for b in q_pools_batches])
                         for k in range(4)) for li in range(L)]
        q_self = self._cross_sim(q_pools, q_pools).diagonal().clamp(min=1e-12)
        # The train stream needs only the WHITENED query side (cross-sim is
        # whiten(q)·raw(z)); drop raw query pools + per-batch lists to free GPU.
        q_w = [(p[2], p[3]) for p in q_pools]
        del q_pools, q_pools_batches, pools
        if agg_score:
            K = len(q_emb[0])
            # q_emb: per query-chunk list of per-sigma lists -> K tensors (Q, D), GPU
            q_embs_k = [torch.cat([chunk[k] for chunk in q_emb]) for k in range(K)]
            Q = q_embs_k[0].shape[0]
            q_emb = q_embs_k[0]                          # placeholder for shape prints
        else:
            q_emb = torch.cat(q_emb)
            Q = q_emb.shape[0]
        self.fabric.print(f"[fit_fulltrain] {L} teacher layers, {Q} queries cached "
                          f"({time.time()-t0:.0f}s)")

        # --- TRAIN pass (streaming): per-layer accumulate-and-discard
        # (_stream_batch_scores = training memory footprint, training batch) ---
        S_cols, tr_emb, tr_self, tr_idx = [], [], [], []
        S_stu_cols = []                                   # score-agg mode only
        with torch.no_grad():
            for bi, batch in enumerate(dl_train):
                idx, x, y = batch[:3]
                emb, selfb, S_qb = self._stream_batch_scores(
                    x.to(dev), y.to(dev), sigma_mid, q_w)
                if agg_score:
                    t_embs = self._embagg_emb(x.to(dev), y.to(dev), agg_sigmas,
                                              return_list=True, draws=train_draws)
                    S_b = None
                    for k in range(len(t_embs)):
                        sk = self._head_score(q_embs_k[k], t_embs[k])
                        S_b = sk if S_b is None else S_b + sk
                    S_stu_cols.append((S_b / len(t_embs)).cpu())
                    emb = t_embs[0]                       # placeholder (unused for S_stu)
                elif agg_sigmas:
                    emb = self._embagg_emb(x.to(dev), y.to(dev), agg_sigmas,
                                           draws=train_draws)
                if bi == 0:
                    d = selfb.diagonal().clamp(min=1e-12).sqrt()
                    diag = (selfb / (d[:, None] * d[None, :])).diagonal().mean().item()
                    self.fabric.print(f"[fit_fulltrain] norm-diag={diag:.3f} (expect 1.0)")
                S_cols.append(S_qb.cpu())                              # (Q, B)
                tr_self.append(selfb.diagonal().cpu())
                tr_emb.append(emb.cpu()); tr_idx.append(idx.cpu())
                if self.fabric.is_global_zero and (bi % 25 == 0):
                    n = sum(t.shape[0] for t in tr_idx)
                    print(f"[fit_fulltrain] train batch {bi} ({n} samples, "
                          f"{time.time()-t0:.0f}s)", flush=True)
                if max_train and sum(t.shape[0] for t in tr_idx) >= max_train:
                    break
        S_tea = torch.cat(S_cols, dim=1)                       # (Q, N)
        tr_emb = torch.cat(tr_emb); tr_self = torch.cat(tr_self).clamp(min=1e-12)
        tr_idx = torch.cat(tr_idx); N = tr_emb.shape[0]
        S_tea = S_tea / (q_self.cpu().sqrt()[:, None] * tr_self.sqrt()[None, :])
        self.fabric.print(f"[fit_fulltrain] streamed {N} train samples "
                          f"({time.time()-t0:.0f}s)")

        # --- student cross-sim (Q, N) ---
        if agg_score:
            S_stu = torch.cat(S_stu_cols, dim=1)          # accumulated in-stream
        else:
            q_emb = q_emb.cpu()
            if self.sim_head is not None and not force_cosine:
                S_stu = self.sim_head(q_emb.to(dev), tr_emb.to(dev)).cpu()
            else:
                # force_cosine: score the (head-trained) embeddings with PLAIN
                # cosine — tests mlp-head-as-training-scaffold, cosine-at-deploy.
                S_stu = (F.normalize(q_emb, dim=1) @ F.normalize(tr_emb, dim=1).t())

        # --- per-query ranking metrics over the full train set ---
        def pearson(a, b):
            a = a - a.mean(); b = b - b.mean()
            return (a @ b / (a.norm() * b.norm() + 1e-12)).item()
        rows = []
        for q in range(Q):
            st, st_t = S_stu[q], S_tea[q]
            rs = st.argsort().argsort().float()
            rt = st_t.argsort().argsort().float()
            row = {"spearman": pearson(rs, rt)}
            tea_top = {k: set(st_t.topk(k).indices.tolist()) for k in topks}
            stu_top = {k: set(st.topk(k).indices.tolist()) for k in topks}
            for k in topks:
                row[f"overlap@{k}"] = len(tea_top[k] & stu_top[k]) / k
            rows.append(row)
        import statistics
        keys = list(rows[0].keys())
        summary = {k: {"mean": statistics.mean([r[k] for r in rows]),
                       "std": statistics.pstdev([r[k] for r in rows])} for k in keys}
        result = {"n_queries": Q, "n_train": N, "epoch": ep,
                  "n_teacher_layers": len(self._fit_layers),
                  "emb_agg_draws": emb_agg_draws,
                  "query_traj": query_traj is not None,
                  "agg_score": bool(agg_score),
                  "train_draws": int(train_draws),
                  "summary": summary, "per_query": rows}
        with open(out_path, "w") as fh:
            json.dump(result, fh, indent=2)
        self.fabric.print(f"[fit_fulltrain] DONE Q={Q} N={N}  "
                          + "  ".join(f"{k}={summary[k]['mean']:.3f}±{summary[k]['std']:.3f}"
                                      for k in keys)
                          + f"  -> {out_path}  ({time.time()-t0:.0f}s)")
        return result

    def cache_for_sweep(self, dl_train, query_x, query_y, out_path, max_train=0,
                        regime="fixed", fixed_noise=False):
        """One production pass → cache everything a fresh-MLP full-train sweep needs:
        per-batch pre-MLP features + within-batch whitened teacher targets (for TRAINING
        fresh headxobj MLPs), and the gold full-train teacher ranking S_tea (Q x N) for
        EVAL. regime/fixed_noise pick the teacher noise regime (fixed-sigma / fixnoise)."""
        import time
        self._preprocess_kfac(dl_train)
        self.embed_model.eval()
        if self.attn_pool is not None: self.attn_pool.eval()
        self._fit_layers = None
        sigma_mid = self._karras_sigma_mid()
        dev = self.device; t0 = time.time()
        rb = lambda x, y: self._repr_batch(x, y, sigma_mid, regime, fixed_noise)

        # query pools (GPU, small Q) + features
        q_feat, q_pools_batches = [], []
        with torch.no_grad():
            for i in range(0, len(query_x), 64):
                _, feat, pools = rb(query_x[i:i+64].to(dev), query_y[i:i+64].to(dev))
                q_feat.append(feat.cpu()); q_pools_batches.append(pools)
        L = len(self._fit_layers)
        q_pools = [tuple(torch.cat([b[li][k] for b in q_pools_batches])
                         for k in range(4)) for li in range(L)]
        q_self = self._cross_sim(q_pools, q_pools).diagonal().clamp(min=1e-12)
        q_feat = torch.cat(q_feat); Q = q_feat.shape[0]
        self.fabric.print(f"[cache_for_sweep] {L} layers, {Q} queries ({time.time()-t0:.0f}s)")

        # train pass: per-batch (feat, within-batch whitened gsim), + gold S_tea cols
        tr_feat, tr_gsim, tr_idx, S_cols, tr_self = [], [], [], [], []
        with torch.no_grad():
            for bi, batch in enumerate(dl_train):
                idx, x, y = batch[:3]
                _, feat, pools = rb(x.to(dev), y.to(dev))
                selfb = self._cross_sim(pools, pools)
                d = selfb.diagonal().clamp(min=1e-12).sqrt()
                tr_feat.append(feat.cpu())
                tr_gsim.append((selfb / (d[:, None] * d[None, :])).cpu())   # within-batch target
                tr_idx.append(idx.cpu())
                S_cols.append(self._cross_sim(q_pools, pools).cpu())        # (Q, B) gold
                tr_self.append(selfb.diagonal().cpu())
                if self.fabric.is_global_zero and (bi % 50 == 0):
                    n = sum(t.shape[0] for t in tr_idx)
                    print(f"[cache_for_sweep] batch {bi} ({n} samples, "
                          f"{time.time()-t0:.0f}s)", flush=True)
                if max_train and sum(t.shape[0] for t in tr_idx) >= max_train:
                    break
        S_tea = torch.cat(S_cols, dim=1)
        tr_self = torch.cat(tr_self).clamp(min=1e-12)
        S_tea = S_tea / (q_self.cpu().sqrt()[:, None] * tr_self.sqrt()[None, :])
        torch.save({"train_feat": tr_feat, "train_gsim": tr_gsim,
                    "train_idx": torch.cat(tr_idx), "q_feat": q_feat,
                    "S_tea": S_tea, "n_layers": L, "in_dim": int(q_feat.shape[1])},
                   out_path)
        self.fabric.print(f"[cache_for_sweep] saved {S_tea.shape[1]} train, Q={Q} "
                          f"-> {out_path}  ({time.time()-t0:.0f}s)")

    def teacher_selfconsistency(self, dl_train, query_x, query_y, out_path,
                                topks=(10, 100), max_train=0, regime="fixed"):
        """Problem-0 diagnostic: how reproducible is the TEACHER's own full-train
        ranking across two independent draws? Computes two gold rankings S_A, S_B
        (independent sigma/noise per `regime`), then per-query top-k overlap and
        Spearman between them — the CEILING for any student under this teacher.
        regime: "fixed" (sigma_mid, noise varies) or "random" (per-sample random sigma)."""
        import json, time, statistics
        self._preprocess_kfac(dl_train)
        self.embed_model.eval()
        if self.attn_pool is not None: self.attn_pool.eval()
        self._fit_layers = None
        sigma_mid = self._karras_sigma_mid()
        dev = self.device; t0 = time.time()

        def query_draw():
            qpb = []
            with torch.no_grad():
                for i in range(0, len(query_x), 64):
                    _, _, pools = self._repr_batch(query_x[i:i+64].to(dev),
                                                   query_y[i:i+64].to(dev), sigma_mid, regime)
                    qpb.append(pools)
            Ln = len(self._fit_layers)
            qp = [tuple(torch.cat([b[li][k] for b in qpb]) for k in range(4))
                  for li in range(Ln)]
            qself = self._cross_sim(qp, qp).diagonal().clamp(min=1e-12)
            return qp, qself
        qpA, qselfA = query_draw()
        qpB, qselfB = query_draw()
        L = len(self._fit_layers)
        self.fabric.print(f"[selfconsistency] {L} layers, Q={qselfA.shape[0]} ({time.time()-t0:.0f}s)")

        SA, SB, selfA, selfB = [], [], [], []
        with torch.no_grad():
            for bi, batch in enumerate(dl_train):
                idx, x, y = batch[:3]; x = x.to(dev); y = y.to(dev)
                _, _, pA = self._repr_batch(x, y, sigma_mid, regime)        # draw A
                SA.append(self._cross_sim(qpA, pA).cpu())
                selfA.append(self._cross_sim(pA, pA).diagonal().cpu())
                _, _, pB = self._repr_batch(x, y, sigma_mid, regime)        # draw B (fresh)
                SB.append(self._cross_sim(qpB, pB).cpu())
                selfB.append(self._cross_sim(pB, pB).diagonal().cpu())
                if self.fabric.is_global_zero and (bi % 50 == 0):
                    n = sum(t.shape[1] for t in SA)
                    print(f"[selfconsistency] batch {bi} ({n} samples, {time.time()-t0:.0f}s)", flush=True)
                if max_train and sum(t.shape[1] for t in SA) >= max_train:
                    break
        SA = torch.cat(SA, 1); SB = torch.cat(SB, 1)
        selfA = torch.cat(selfA).clamp(min=1e-12); selfB = torch.cat(selfB).clamp(min=1e-12)
        SA = SA / (qselfA.cpu().sqrt()[:, None] * selfA.sqrt()[None, :])
        SB = SB / (qselfB.cpu().sqrt()[:, None] * selfB.sqrt()[None, :])
        Q, N = SA.shape

        def pearson(a, b):
            a = a - a.mean(); b = b - b.mean()
            return (a @ b / (a.norm() * b.norm() + 1e-12)).item()
        rows = []
        for q in range(Q):
            a, b = SA[q], SB[q]
            row = {"spearman": pearson(a.argsort().argsort().float(),
                                       b.argsort().argsort().float())}
            for k in topks:
                ta = set(a.topk(k).indices.tolist()); tb = set(b.topk(k).indices.tolist())
                row[f"overlap@{k}"] = len(ta & tb) / k
            rows.append(row)
        keys = list(rows[0].keys())
        summary = {k: {"mean": statistics.mean([r[k] for r in rows]),
                       "std": statistics.pstdev([r[k] for r in rows])} for k in keys}
        result = {"n_queries": Q, "n_train": N, "topks": list(topks),
                  "regime": "fixed_sigma_mid, two independent noise draws",
                  "summary": summary, "per_query": rows}
        with open(out_path, "w") as fh:
            json.dump(result, fh, indent=2)
        self.fabric.print("[selfconsistency] TEACHER vs TEACHER (ceiling): "
                          + "  ".join(f"{k}={summary[k]['mean']:.3f}±{summary[k]['std']:.3f}"
                                      for k in keys)
                          + f"  -> {out_path}  ({time.time()-t0:.0f}s)")
        return result

    def attribution_selfconsistency(self, dl_train, query_x, query_y, out_path,
                                    n_runs=8, num_draws=1, topks=(10, 20, 100, 1000), max_train=0):
        """Exp 3 — ATTRIBUTION noise. Fix the trained MLP; run K independent
        attribution passes (self.attrib_sigma_regime, default random per-sample
        sigma/noise); measure the avg PAIRWISE top-k overlap of the returned
        top-k training indices across the K runs, over the fixed query set.
        High overlap = attribution is reproducible; low = sampling induces noise.

        num_draws>1 does MULTI-TIMESTEP AVERAGING at attribution time: each
        embedding is the mean over `num_draws` fresh sigma/noise draws (the draw
        generators are shared between query and train within a run, so aligned
        draws stay query-train consistent). Averaging denoises the per-draw
        sampling, so self-overlap should rise with num_draws."""
        import json, time, statistics, itertools
        import torch.nn.functional as F
        ep, _ = self._load(self._fn_last())
        self.embed_model.eval()
        if self.attn_pool is not None: self.attn_pool.eval()
        if self.sim_head is not None: self.sim_head.eval()
        dev = self.device; t0 = time.time()
        Q = len(query_x); maxk = max(topks)
        self.fabric.print(f"[attrib_sc] MLP ep{ep}, regime={self.attrib_sigma_regime}, "
                          f"Q={Q}, {n_runs} runs, {num_draws} draw(s)/embed")

        def embed(x, y, aug):
            feat = extract_features(self.model, x, y, self.kind, self.probe,
                                    self.attn_pool, self.residual_combine, aug=aug)
            return self.embed_model(feat)

        def embed_avg(x, y, aug_fns):
            # mean embedding over the num_draws draw generators (shared q/train)
            return torch.stack([embed(x, y, af(x)) for af in aug_fns]).mean(0)

        runs_top = []                                    # list of (Q, maxk) train-index tensors
        with torch.no_grad():
            for run in range(n_runs):
                # fresh set of num_draws draw generators per run (each caches its
                # own shared sigma/noise for aligned/fixed_noise regimes)
                aug_fns = [self._make_attrib_aug() for _ in range(num_draws)]
                q_emb = torch.cat([embed_avg(query_x[i:i+64].to(dev), query_y[i:i+64].to(dev),
                                             aug_fns) for i in range(0, Q, 64)])
                tr_emb, tr_idx = [], []
                for batch in dl_train:
                    idx, x, y = batch[:3]; x = x.to(dev); y = y.to(dev)
                    tr_emb.append(embed_avg(x, y, aug_fns).cpu()); tr_idx.append(idx.cpu())
                    if max_train and sum(t.shape[0] for t in tr_idx) >= max_train: break
                tr_emb = torch.cat(tr_emb); tr_idx = torch.cat(tr_idx)
                if self.sim_head is not None:
                    S = self.sim_head(q_emb, tr_emb.to(dev)).cpu()
                else:
                    S = (F.normalize(q_emb, dim=1) @ F.normalize(tr_emb.to(dev), dim=1).t()).cpu()
                runs_top.append(tr_idx[S.topk(maxk, dim=1).indices])   # (Q, maxk) actual indices
                if self.fabric.is_global_zero:
                    print(f"[attrib_sc] run {run+1}/{n_runs} ({time.time()-t0:.0f}s)", flush=True)

        # avg pairwise top-k overlap across runs, per query then averaged
        summary = {}
        for k in topks:
            per_q = []
            for q in range(Q):
                sets = [set(runs_top[r][q, :k].tolist()) for r in range(n_runs)]
                ov = [len(a & b) / k for a, b in itertools.combinations(sets, 2)]
                per_q.append(statistics.mean(ov) if ov else 1.0)
            summary[f"overlap@{k}"] = {"mean": statistics.mean(per_q),
                                       "std": statistics.pstdev(per_q)}
        result = {"experiment": "attribution_selfconsistency", "regime": self.attrib_sigma_regime,
                  "n_runs": n_runs, "num_draws": num_draws, "n_queries": Q, "epoch": ep,
                  "summary": summary}
        with open(out_path, "w") as fh:
            json.dump(result, fh, indent=2)
        self.fabric.print("[attrib_sc] ATTRIBUTION self-overlap ("
                          f"{self.attrib_sigma_regime}, {n_runs} runs): "
                          + "  ".join(f"{k}={summary[k]['mean']:.3f}±{summary[k]['std']:.3f}"
                                      for k in summary)
                          + f"  -> {out_path}  ({time.time()-t0:.0f}s)")
        return result


# ---------------------------------------------------------------------------
# Standalone entry point (called by pipeline.py for posthoc methods)
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import argparse, time, importlib, sys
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
    parser.add_argument("--fit_fulltrain", action="store_true",
                        help="Skip attribution; run the full-train fit eval on the LAST MLP "
                             "checkpoint (rank ALL train samples for sampled test queries).")
    parser.add_argument("--fit_n_queries", type=int, default=20)
    parser.add_argument("--fit_n_train",   type=int, default=0,
                        help="Cap candidate train samples (0 = full train set).")
    parser.add_argument("--fit_cache", action="store_true",
                        help="With --fit_fulltrain: dump features + within-batch teacher "
                             "targets + gold full-train ranking for the fresh-MLP sweep.")
    parser.add_argument("--fit_selfconsistency", action="store_true",
                        help="With --fit_fulltrain: measure TEACHER top-k self-consistency "
                             "across two independent noise draws (the attribution ceiling).")
    parser.add_argument("--fit_attrib_sc", action="store_true",
                        help="Exp 3: measure ATTRIBUTION top-k self-overlap of one trained MLP "
                             "across N independent attribution runs (attrib_sigma_regime).")
    parser.add_argument("--fit_n_runs", type=int, default=8)
    parser.add_argument("--fit_n_draws", type=int, default=1,
                        help="Exp 3 multi-timestep averaging: mean each attribution embedding "
                             "over this many sigma/noise draws before ranking.")
    parser.add_argument("--fit_regime", type=str, default="fixed", choices=["fixed", "random"],
                        help="Teacher sigma regime for selfconsistency/cache: fixed sigma_mid "
                             "or per-sample random sigma (randsig).")
    parser.add_argument("--fit_fixed_noise", action="store_true",
                        help="Fixed regime only: use ONE deterministic seeded eps (t1 fixnoise "
                             "regime) → fully deterministic teacher.")
    parser.add_argument("--fit_emb_agg", type=int, default=0,
                        help="With --fit_fulltrain: >0 scores the STUDENT via generation-"
                             "schedule embedding aggregation (N scheduled sigmas, fresh "
                             "per-sample noise, unaligned, avg-emb-then-score) while the "
                             "teacher reference stays the golden aligned v2 draw.")
    parser.add_argument("--fit_traj_renoise", action="store_true",
                        help="With --fit_traj: use the sampler's DENOISED predictions "
                             "(extra['expect1']) re-noised with fresh eps at each sigma "
                             "as the query states — re-standardizes the trajectory to "
                             "the training-form x+sigma*eps construction.")
    parser.add_argument("--fit_train_draws", type=int, default=1,
                        help="With --fit_emb_agg: average the TRAIN-side embedding over "
                             "this many fresh noise draws PER SIGMA (noise-marginalized "
                             "per-sigma banks; still one cached vector per sample+sigma "
                             "at deployment). Query side unchanged.")
    parser.add_argument("--fit_force_cosine", action="store_true",
                        help="With --fit_fulltrain: ignore the trained sim_head and score "
                             "the embeddings with PLAIN cosine — measures the deployable "
                             "cosine fit of head-trained embeddings (head = training "
                             "scaffold only).")
    parser.add_argument("--fit_score_agg", action="store_true",
                        help="With --fit_emb_agg: sigma-aligned SCORE aggregation — "
                             "per scheduled sigma, score head(q_k, t_k) with independent "
                             "noise and average the K scores (the per-sigma-bank "
                             "deployment algorithm). Combines with --fit_traj / "
                             "--fit_gen_queries.")
    parser.add_argument("--fit_gen_queries", action="store_true",
                        help="With --fit_fulltrain: use the GENERATED samples as queries "
                             "(like --fit_traj) but WITHOUT trajectory replay — query-side "
                             "student embedding uses the i.i.d. schedule sweep (emb-agg). "
                             "Control that isolates query identity from state construction.")
    parser.add_argument("--fit_traj", action="store_true",
                        help="With --fit_fulltrain + --fit_emb_agg: queries become the "
                             "GENERATED samples and the query-side student embedding "
                             "replays the sampler trajectory recorded in samples.pt "
                             "(extra['noised1']/t_steps) — the most realistic deployment "
                             "regime. Train side stays the fresh-noise schedule sweep.")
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

    # ------------------------------------------------------------------
    # Full-train fit eval mode: rank ALL train samples for sampled test
    # queries (held-out partition), compare student vs KFAC-teacher ranking.
    # ------------------------------------------------------------------
    if args.fit_fulltrain:
        query_traj = None
        if args.fit_traj:
            # Most-realistic mode: queries = the GENERATED samples; the
            # query-side embedding replays their recorded sampler trajectory.
            nq = args.fit_n_queries
            qx = xgen[:nq].cpu()
            qy = y[:nq].cpu()
            traj = (extra["expect1"] if args.fit_traj_renoise
                    else extra["noised1"])[:nq].cpu()
            tst = extra["t_steps"][:nq, :-1].cpu()     # last entry is t_N=0
            assert traj.ndim == 5 and traj.shape[1] == tst.shape[1], \
                "samples.pt extra lacks the recorded trajectory (noised1/t_steps)"
            query_traj = (traj, tst)
            fabric.print(f"  {qx.shape[0]} GENERATED queries with recorded "
                         f"{traj.shape[1]}-step trajectories vs full train set")
        elif args.fit_gen_queries:
            # Control: same GENERATED queries as --fit_traj, but query-side
            # embeddings from the i.i.d. schedule sweep (emb-agg) instead of
            # trajectory replay — isolates state construction from query identity.
            nq = args.fit_n_queries
            qx = xgen[:nq].cpu()
            qy = y[:nq].cpu()
            fabric.print(f"  {qx.shape[0]} GENERATED queries (i.i.d. emb-agg states) "
                         f"vs full train set")
        else:
            fabric.print("Load query (test) data...")
            ds_q = flexdataset.Dataset(
                conf.data, conf.data.partition_valid,
                seed=conf.seed, augment=False, return_extra=False,
                verbose=fabric.is_global_zero,
            )
            dl_q = torch.utils.data.DataLoader(
                ds_q, batch_size=args.batch_size, shuffle=False,
                num_workers=args.num_workers, drop_last=False,
            )
            qx, qy = [], []
            for batch in dl_q:
                _, xb, yb = batch[:3]
                qx.append(xb); qy.append(yb)
                if sum(t.shape[0] for t in qx) >= args.fit_n_queries:
                    break
            qx = torch.cat(qx)[: args.fit_n_queries]
            qy = torch.cat(qy)[: args.fit_n_queries]
            fabric.print(f"  {qx.shape[0]} test queries vs full train set")
        if args.fit_attrib_sc:
            attrib.attribution_selfconsistency(dl_train, qx, qy, args.fn_out,
                                               n_runs=args.fit_n_runs, num_draws=args.fit_n_draws,
                                               max_train=args.fit_n_train)
            fabric.print("attribution_selfconsistency done; exiting.")
        elif args.fit_selfconsistency:
            attrib.teacher_selfconsistency(dl_train, qx, qy, args.fn_out,
                                           max_train=args.fit_n_train, regime=args.fit_regime)
            fabric.print("teacher_selfconsistency done; exiting.")
        elif args.fit_cache:
            attrib.cache_for_sweep(dl_train, qx, qy, args.fn_out, max_train=args.fit_n_train,
                                   regime=args.fit_regime, fixed_noise=args.fit_fixed_noise)
            fabric.print("cache_for_sweep done; exiting.")
        else:
            attrib.fit_fulltrain(dl_train, qx, qy, args.fn_out, max_train=args.fit_n_train,
                                 emb_agg_draws=args.fit_emb_agg, query_traj=query_traj,
                                 agg_score=args.fit_score_agg,
                                 force_cosine=args.fit_force_cosine,
                                 train_draws=args.fit_train_draws,
                                 traj_renoise=args.fit_traj_renoise)
            fabric.print("fit_fulltrain done; exiting.")
        sys.exit(0)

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

    # Save (skipped entirely in runtime-test mode — no attrib-ids written)
    from utils.runtime_utils import runtime_test_epochs
    if runtime_test_epochs():
        fabric.print(f"[runtime-test] attribution done, NOT saving attrib-ids "
                     f"(runtime_test.json only).  Time = {totaltime:.1f} s/sample")
    else:
        fabric.print("Save...")
        torch.save(top_idx.cpu().long(), args.fn_out)
        torch.save([top_idx.cpu().long(), all_idx.cpu().long(), all_scores.cpu().float()],
                   os.path.splitext(args.fn_out)[0] + "_all.pt")
        fabric.print(f"Done!  Time = {totaltime:.1f} s/sample")
        with open(os.path.splitext(args.fn_out)[0] + "_log.txt", "w") as fh:
            fh.write("Total time (in seconds) = " + str(totaltime) + "\n")
