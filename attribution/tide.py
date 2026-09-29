"""TIDE: trains an attribution embedding (attention pool + MLP) on the frozen
diffusion backbone, then attributes by embedding similarity.

Features are residual-stream activations of the backbone at a noised input.
The embedding is trained against within-batch teacher scores computed from
the per-sample gradients of the same forward-backward pass (optionally
K-FAC-preconditioned), optionally together with a contrastive loss.

Main config keys under conf.attrib:
  posthoc_epochs      (int,   default 100)     MLP training epochs
  posthoc_lr          (float, default 1e-4)    AdamW learning rate
  posthoc_ckpt_dir    (str,   default conf.path.logs)
  grad_reg_weight     (float, default 0.0)     teacher-score loss weight; 0 disables
  grad_reg_style      (str,   default "tracin") teacher score: "tracin", "dot",
                                               "kfac_das", "kfac_trak", "kfac_l2"
  grad_reg_loss       (str,   default "l2")    "l2", "rank_bce", "ranknet_soft",
                                               "lambda_rank" or "listnet"
  attrib_sigma_regime (str,   default "random") noise regime at attribution time
  attrib_num_draws    (int,   default 1)       draws averaged per embedding

Checkpoints in posthoc_ckpt_dir:
  attrib_model_posthoc.pt       last epoch
  attrib_model_posthoc_best.pt  best epoch

Training is skipped if the last checkpoint has reached posthoc_epochs and
resumed from it otherwise.
"""

import os
import numpy as np
import torch

from attribution.tide_utils.attrib_utils import (
    build_embed_model, build_attn_pool, build_probe, extract_features,
    extract_features_and_grads, attribute,
)
from attribution.tide_utils.hooks import GradientProbe
from attribution.tide_utils.losses import multi_view_info_nce, gradient_regularization_loss
from attribution.tide_utils.models import build_sim_head, head_is_learnable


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
            raise ValueError("conf.attrib.enabled must be true for tide")

        # optionally reload the backbone from another checkpoint dir
        posthoc_ckpt_dir = getattr(attrib_conf, "posthoc_ckpt_dir", None)
        if posthoc_ckpt_dir is None:
            posthoc_ckpt_dir = conf.path.logs
        if os.path.realpath(str(posthoc_ckpt_dir)) != os.path.realpath(str(conf.path.logs)):
            ckpt_file = os.path.join(posthoc_ckpt_dir, "checkpoint_best.ckpt")
            self.fabric.print(f"[tide] Loading backbone from {ckpt_file}")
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
        # per-epoch LR schedule for the MLP (None, "cosine", "warmcos")
        self.posthoc_lr_sched = getattr(attrib_conf, "posthoc_lr_sched", None)

        # teacher-score regularization (off when weight == 0)
        self.grad_reg_weight = float(getattr(attrib_conf, "grad_reg_weight", 0.0))
        self.grad_reg_style  = getattr(attrib_conf, "grad_reg_style", "tracin")
        self.grad_reg_loss   = getattr(attrib_conf, "grad_reg_loss", "l2")

        # K-FAC styles: gradient of the MSE (kfac_trak/kfac_l2) or output-sum (kfac_das) loss
        self._KFAC_GRAD_LOSS = {"kfac_trak": "l2", "kfac_l2": "l2", "kfac_das": "sum"}
        self.grad_reg_is_kfac = self.grad_reg_style in self._KFAC_GRAD_LOSS
        self.grad_loss = self._KFAC_GRAD_LOSS.get(self.grad_reg_style, "edm")
        self.grad_reg_kfac_mode      = getattr(attrib_conf, "grad_reg_kfac_mode", "preprocessed")
        self.grad_reg_kfac_alpha     = float(getattr(attrib_conf, "grad_reg_kfac_alpha", 0.1))
        self.grad_reg_kfac_rebuild   = int(getattr(attrib_conf, "grad_reg_kfac_rebuild_every", 50))
        self.grad_reg_kfac_normalize = bool(getattr(attrib_conf, "grad_reg_kfac_normalize", False))
        self.grad_reg_kfac_preprocess_bs = int(getattr(attrib_conf, "grad_reg_kfac_preprocess_bs", 32))
        # share one sigma and one noise across each teacher batch
        self.grad_reg_align = bool(getattr(attrib_conf, "grad_reg_align", False))
        # pin sigma to the Karras midpoint
        self.grad_reg_align_fixed_sigma = bool(
            getattr(attrib_conf, "grad_reg_align_fixed_sigma", False))
        # pin the shared noise to one seeded epsilon
        self.grad_reg_align_fixed_noise = bool(
            getattr(attrib_conf, "grad_reg_align_fixed_noise", False))
        # average the teacher scores over K (sigma, noise) draws
        self.grad_reg_num_draws = max(1, int(getattr(attrib_conf, "grad_reg_num_draws", 1)))
        # attribution-time noise regime:
        #   random             per-sample lognormal sigma and noise
        #   aligned            one sampled sigma and noise shared by all samples
        #   fixed_random_noise Karras midpoint sigma, per-sample noise
        #   fixed_fixed_noise  Karras midpoint sigma, one seeded noise
        #   sched_aligned      K Karras-grid sigmas, one seeded noise per draw
        #   sched_embagg       K Karras-grid sigmas, per-sample noise
        self.attrib_sigma_regime = getattr(attrib_conf, "attrib_sigma_regime", "random")
        # number of draws averaged per embedding
        self.attrib_num_draws = max(1, int(getattr(attrib_conf, "attrib_num_draws", 1)))
        # batch composition: seq (dataset order), shuffle, alt (even epochs shuffled,
        # odd epochs k-means clusters), augment (shuffled plus extra clustered batches)
        self.batch_sampler_mode = str(
            getattr(attrib_conf, "batch_sampler", "shuffle") or "shuffle").lower()
        self.cluster_extra_frac = float(
            getattr(attrib_conf, "cluster_extra_frac", 0.1))
        self._emb_cache = None  # (N, d) student embeddings, refreshed each epoch
        self._emb_seen = None

        # learnable affine scale/shift of the ranking losses
        self.rank_bce_alpha = None
        self.rank_bce_beta = None
        if self.grad_reg_weight > 0 and self.grad_reg_loss in ("rank_bce", "ranknet_soft", "lambda_rank"):
            a0 = float(getattr(attrib_conf, "grad_reg_rank_bce_alpha_init", 1.0))
            b0 = float(getattr(attrib_conf, "grad_reg_rank_bce_beta_init", 0.0))
            self.alpha_log = bool(getattr(attrib_conf, "grad_reg_alpha_log", False))
            self.alpha_lr = float(getattr(attrib_conf, "grad_reg_alpha_lr", 0.0))  # 0 = use base lr
            if self.alpha_log:
                # learn log(alpha)
                import math
                a0 = math.log(max(a0, 1e-4))
            self.rank_bce_alpha = torch.nn.Parameter(torch.tensor(a0, device=self.device))
            self.rank_bce_beta = torch.nn.Parameter(torch.tensor(b0, device=self.device))
            if bool(getattr(attrib_conf, "grad_reg_rank_bce_alpha_fixed", False)):
                # fixed scale
                self.rank_bce_alpha.requires_grad_(False)
                self.rank_bce_beta.requires_grad_(False)

        # attention pool and MLP (fresh weights)
        self.embed_model = self.fabric.setup(build_embed_model(attrib_conf, self.similarity_metric))
        attn_pool = build_attn_pool(conf, attrib_conf)
        self.attn_pool = self.fabric.setup(attn_pool) if attn_pool is not None else None
        self.probe = build_probe(self.model, attrib_conf)

        # optional learned similarity head; None/cosine/dot are parameter-free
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
            # parameter-free heads are moved to the device without DDP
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
                from attribution.tide_utils.kfac_reg import KFACEstimator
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


    def run(self, dl_train, xgen, ygen, extra, top_k_attrib):
        import time
        from utils.runtime_utils import update_runtime, runtime_test_epochs, save_test
        self._train_mlp(dl_train)
        _t0 = time.time()
        result = self._attribute(dl_train, xgen, ygen, top_k_attrib)
        _rec = save_test if runtime_test_epochs() else update_runtime
        _rec(self.method_path, "attribution",
             total_s=time.time() - _t0,
             extra={"regime": self.attrib_sigma_regime,
                    "num_draws": self.attrib_num_draws},
             is_global_zero=self.fabric.is_global_zero)
        return result


    def _fn_last(self):
        return os.path.join(self.method_path, "attrib_model_posthoc.pt")

    def _fn_best(self):
        return os.path.join(self.method_path, "attrib_model_posthoc_best.pt")

    def _save(self, epoch, cost_best, is_best, optim=None):
        state = {
            "model": self.embed_model.state_dict(),
            "epoch": epoch,
            "cost_best": cost_best,
            # record the sigma/noise regime in the checkpoint
            "regime_meta": {
                "grad_reg_align": self.grad_reg_align,
                "grad_reg_align_fixed_sigma": self.grad_reg_align_fixed_sigma,
                "grad_reg_align_fixed_noise": self.grad_reg_align_fixed_noise,
                "grad_reg_num_draws": self.grad_reg_num_draws,
                "attrib_sigma_regime": self.attrib_sigma_regime,
                "sigma_mid": float(self._karras_sigma_mid()),
                "fixed_noise_seed": 0,  # seed of the fixed noise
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
                # optimizer groups differ from the checkpoint: keep a fresh optimizer
                self.fabric.print(f"[tide] optimizer state incompatible "
                                  f"({e}); continuing with fresh optimizer")
        return state.get("epoch", 0), state.get("cost_best", float("inf"))

    def _sched_sigmas(self, n):
        s = self.conf.model.sampler
        hi, lo = s.sigma_max ** (1 / s.rho), s.sigma_min ** (1 / s.rho)
        return [(hi + i / max(1, n - 1) * (lo - hi)) ** s.rho for i in range(n)]

    def _karras_sigma_mid(self):
        """Midpoint of the Karras sigma schedule."""
        s = self.conf.model.sampler
        return (
            s.sigma_max ** (1 / s.rho)
            + 0.5 * (s.sigma_min ** (1 / s.rho) - s.sigma_max ** (1 / s.rho))
        ) ** s.rho

    def _aligned_aug(self, x):
        """Shared (sigma, epsilon) for a teacher batch, or None when alignment is off.
        epsilon is one (1, C, H, W) noise shared across the batch; sigma is a
        lognormal draw, or the Karras midpoint when grad_reg_align_fixed_sigma.
        """
        if not self.grad_reg_align:
            return None
        mb = self.model.module if hasattr(self.model, "module") else self.model
        if self.grad_reg_align_fixed_sigma:
            sigma = torch.full((1, 1, 1, 1), self._karras_sigma_mid(),
                               device=self.device)  # (1,1,1,1), fixed
        else:
            s = torch.randn(1, 1, 1, 1, device=self.device)
            sigma = (mb.sigma_P_std * s + mb.sigma_P_mean).exp()  # (1,1,1,1), shared
        if self.grad_reg_align_fixed_noise:
            gen = torch.Generator(device=self.device)
            gen.manual_seed(0)  # seeded
            eps = torch.randn(1, *x.shape[1:], device=self.device, generator=gen)
        else:
            eps = torch.randn(1, *x.shape[1:], device=self.device)  # (1,C,H,W), shared
        return (sigma, eps)

    def _preprocess_kfac(self, dl_train):
        """Estimate the K-FAC factors in one pass and build the frozen inverses.
        Cached to the post dir.
        """
        from attribution.tide_utils.attrib_utils import sample_sigma_and_noise
        from attribution.tide_utils.hooks import run_with_probes
        from attribution.tide_utils.kfac_reg import pool_and_prenorm

        cache = os.path.join(self.method_path, "kfac_reg_inv.pt")
        cache_meta = {"style": self.grad_reg_style}
        if os.path.exists(cache) and self.kfac_estimator.load_inverse(cache, meta=cache_meta):
            self.fabric.print(f"[tide] Loaded cached KFAC inverse ({cache}); skip preprocessing.")
            self.kfac_estimator.to(self.device)  # move frozen inverses to the GPU
            return False  # loaded from cache

        self.fabric.print(f"[tide] Preprocessing KFAC factors "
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
            self.kfac_estimator.save_inverse(cache, meta=cache_meta)  # no cache write in runtime-test mode
        self.kfac_estimator.to(self.device)
        self.fabric.print(f"[tide]   KFAC inverse built over {len(self.kfac_estimator._inv)} layers.")
        return True  # computed


    def _epoch_batches(self, epoch, n, B):
        """Dataset positions of each batch for this epoch, per sampler mode."""
        rs = np.random.RandomState(10_000 + epoch)
        perm = rs.permutation(n)
        rnd = [perm[i:i + B] for i in range(0, n, B)]
        mode = self.batch_sampler_mode
        if mode == "seq":
            return [np.arange(i, min(i + B, n)) for i in range(0, n, B)]
        if mode == "shuffle":
            return rnd
        raise ValueError(f"unknown batch_sampler: {mode}")


    def _make_epoch_loader(self, dl_train, epoch):
        """DataLoader following this epoch's batch plan, plus each batch's positions."""
        ds = dl_train.dataset
        B = int(getattr(dl_train, "batch_size", None) or 128)
        nw = int(getattr(dl_train, "num_workers", 0) or 0)
        n = len(ds)
        if self._emb_seen is None:
            self._emb_seen = torch.zeros(n, dtype=torch.bool)
        batches = self._epoch_batches(epoch, n, B)
        self._emb_seen.zero_()  # refreshed every epoch
        dl = torch.utils.data.DataLoader(
            ds, batch_sampler=[b.tolist() for b in batches],
            num_workers=nw, pin_memory=True)
        if epoch == 0 or self.batch_sampler_mode != "seq":
            self.fabric.print(f"  [sampler] epoch {epoch}: mode={self.batch_sampler_mode} "
                              f"batches={len(batches)}")
        return dl, batches

    def _train_mlp(self, dl_train):
        from utils.runtime_utils import runtime_test_epochs, save_test
        _test_n = runtime_test_epochs()  # >0: runtime test, no saves
        _test_times = []
        fn_last = self._fn_last()
        start_epoch = 0
        cost_best = float("inf")

        # optimizer must exist before restoring its state
        params = list(self.embed_model.parameters())
        if self.attn_pool is not None:
            params += list(self.attn_pool.parameters())
        if self.sim_head is not None:
            params += list(self.sim_head.parameters())
        _wd = float(getattr(self.conf.attrib, "posthoc_wd", 0.01))
        if self.rank_bce_alpha is not None:
            # no weight decay on the affine scale/shift; optional dedicated lr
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
                # training complete: restore weights and return
                self._load(fn_last)
                self.fabric.print(
                    f"[tide] Loaded {fn_last} (epoch={saved_epoch}), skipping training."
                )
                self.embed_model.eval()
                if self.attn_pool is not None:
                    self.attn_pool.eval()
                return

            if "optim" not in saved:
                # checkpoint without optimizer state: train from scratch
                self.fabric.print(
                    f"[tide] Checkpoint (epoch={saved_epoch}) has no optimizer state "
                    f"— retraining from scratch."
                )
            else:
                # resume from the saved epoch
                start_epoch, cost_best = self._load(fn_last, optim=optim)
                self.fabric.print(
                    f"[tide] Resuming MLP from epoch {start_epoch}/{self.posthoc_epochs}, "
                    f"cost_best={cost_best:.4f}"
                )

        # cosine: cosine to 0; warmcos: 3-epoch warmup, cosine to 5%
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
            self.fabric.print(f"[tide] {_sched_name} LR schedule over "
                              f"{self.posthoc_epochs} epochs (base {self.posthoc_lr:g})")

        if start_epoch == 0:
            greg_str = (
                f", greg={self.grad_reg_weight}({self.grad_reg_style}/{self.grad_reg_loss})"
                if self.grad_reg_weight > 0 else ""
            )
            self.fabric.print(
                f"[tide] Training MLP: {self.posthoc_epochs} epochs, "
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
            # record compute time and cache-load time separately
            _rec(self.method_path,
                 "kfac_preprocess" if _computed else "kfac_cache_load",
                 total_s=_t.time() - _kt0,
                 is_global_zero=self.fabric.is_global_zero)

        self.embed_model.train()
        if self.attn_pool is not None:
            self.attn_pool.train()

        import time
        # per-batch cost breakdown over a few early batches -> runtime.json
        _prof_active = True
        _PROF_WARM, _PROF_N = 3, 20
        _prof = {"grad_extract_s": 0.0, "kfac_gradsim_s": 0.0, "views_s": 0.0,
                 "opt_s": 0.0, "n": 0}
        for epoch in range(start_epoch, self.posthoc_epochs):
            t0 = time.time()
            epoch_loss, epoch_con, epoch_greg, n_batches = 0.0, 0.0, 0.0, 0
            _ep_dl, _ep_pos = self._make_epoch_loader(dl_train, epoch)
            for _bpos, batch in zip(_ep_pos, _ep_dl):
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
                    # view 0: residual features and per-sample gradients from one forward-backward;
                    # teacher scores averaged over grad_reg_num_draws draws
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
                # extra contrastive views, only when the contrastive loss is on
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
                if view_embs:
                    # update the embedding bank used for clustering
                    with torch.no_grad():
                        _e = view_embs[0].detach().float().cpu()
                        if self._emb_cache is None:
                            self._emb_cache = torch.zeros(len(_ep_dl.dataset),
                                                          _e.shape[1])
                        _pi = torch.as_tensor(np.asarray(_bpos), dtype=torch.long)
                        self._emb_cache[_pi] = _e
                        self._emb_seen[_pi] = True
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
                        _prof["grad_extract_s"] += (_b1 - _b0) - _kfac_b  # DiT fwd-bwd + pool + embed
                        _prof["kfac_gradsim_s"]  += _kfac_b  # K-FAC whitening + teacher scores
                        _prof["views_s"]         += _b2 - _b1  # extra contrastive views
                        _prof["opt_s"]           += _b3 - _b2  # loss + backward + optim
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

            # runtime test: time a few epochs, extrapolate, save nothing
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
                # effective logit scale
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
        self.fabric.print("[tide] MLP training done.")


    def _make_attrib_aug(self):
        """Return aug_fn(x) -> (sigma, epsilon) or None, per attrib_sigma_regime.
        'aligned' and 'fixed_fixed_noise' sample one shared (sigma, epsilon) and
        reuse it; 'random' and 'fixed_random_noise' draw per-sample noise each call.
        """
        r = self.attrib_sigma_regime
        dev = self.device
        mb = self.model.module if hasattr(self.model, "module") else self.model
        state = {}
        def aug(x):
            if r == "random":
                return None  # per-sample random sigma and noise
            if r == "aligned":
                if "sig" not in state:
                    s = torch.randn(1, 1, 1, 1, device=dev)
                    state["sig"] = (mb.sigma_P_std * s + mb.sigma_P_mean).exp()  # one shared sigma
                    state["eps"] = torch.randn(1, *x.shape[1:], device=dev)  # one shared noise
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
        self.fabric.print(f"[tide] Attribution sigma regime: "
                          f"{self.attrib_sigma_regime}, num_draws={K}")
        # K draws shared by query and training samples; embeddings are averaged
        if self.attrib_sigma_regime == "sched_aligned":
            def _sched_al(k, sg):
                sig = torch.full((1, 1, 1, 1), float(sg), device=self.device)
                def aug(x):
                    gen = torch.Generator(device=self.device)
                    gen.manual_seed(k)
                    eps = torch.randn(1, *x.shape[1:], device=self.device,
                                      generator=gen)
                    return (sig, eps)
                return aug
            augs = [_sched_al(k, sg) for k, sg in enumerate(self._sched_sigmas(K))]
        elif self.attrib_sigma_regime == "sched_embagg":
            def _sched_aug(sg):
                sig = torch.full((1, 1, 1, 1), float(sg), device=self.device)
                return lambda x: (sig, torch.randn(x.shape[0], *x.shape[1:],
                                                   device=self.device))
            augs = [_sched_aug(sg) for sg in self._sched_sigmas(K)]
        else:
            augs = [self._make_attrib_aug() for _ in range(K)]

        def embed_extract(x, y, aug=None):
            # embedding averaged over the K draws
            embs = [self.embed_model(extract_features(
                        self.model, x, y, self.kind, self.probe,
                        self.attn_pool, self.residual_combine, aug=af(x)))
                    for af in augs]
            return torch.stack(embs, dim=0).mean(dim=0) if K > 1 else embs[0]

        identity = lambda feat: feat  # embedding applied inside embed_extract
        return attribute(
            identity, dl_train, xgen, ygen,
            self.device, self.fabric, embed_extract,
            self.similarity_metric, top_k_attrib,
            symmetric=True,
            num_aug=1, align_noise=False, use_schedule_aug=False,
            model=self.model,
            sim_head=self.sim_head,
        )

    # Full-train fit eval
# Standalone entry point (called by pipeline.py)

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
    args, args_extra = parser.parse_known_args()

    method_path, _ = os.path.split(args.fn_out)

    # load config and merge pipeline arguments
    conf = OmegaConf.load(args.conf)
    conf = OmegaConf.merge(conf, OmegaConf.from_dotlist(args_extra))

    # resolve posthoc_ckpt_dir
    posthoc_ckpt_dir = str(conf.attrib.posthoc_ckpt_dir)
    ckpt_file = os.path.join(posthoc_ckpt_dir, "checkpoint_best.ckpt")
    fn_samples = args.fn_samples or os.path.join(posthoc_ckpt_dir, "samples.pt")

    # fill in placeholders normally resolved by train.py
    conf.path.logs = posthoc_ckpt_dir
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

    # fit eval: rank all training samples for held-out queries and compare
    # student and teacher rankings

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

    # Save (skipped in runtime-test mode)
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
