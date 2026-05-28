"""rtattrib_gen: Attribution via learned embeddings with multi-sample/multi-step averaging.

Extends rtattrib_method with two key improvements:
  1. Training embeddings: average over k random noise samples per training image
     (k=1 reduces to the original rtattrib_method behaviour).
  2. Test embeddings: average embeddings across the full denoising trajectory stored
     in extra['noised1'] and extra['t_steps'], rather than a single random noise step.

Debug: on the first run the final trajectory step (expect1[:, -1]) is compared to
xgen and saved to <method_path>/debug_gen_comparison.pt.
"""

import os
import torch
import torch.nn.functional as F

from attribution.rtattrib import ActivationProbe, ProbeConfig
from attribution.rtattrib import PoolingMLP, TwoTower, AttentionPool
from attribution.rtattrib.hooks import run_with_probe
from attribution.rtattrib.models import spatial_average_pool


# ---------------------------------------------------------------------------
# Helpers shared with rtattrib_method (copied here to avoid cross-dependency)
# ---------------------------------------------------------------------------

def _sample_sigma_and_noise(model, x):
    model_base = model.module if hasattr(model, "module") else model
    if hasattr(model_base, "sigma_P_mean") and hasattr(model_base, "sigma_P_std"):
        s = torch.randn([len(x), 1, 1, 1], device=x.device)
        sigma = (model_base.sigma_P_std * s + model_base.sigma_P_mean).exp()
    elif hasattr(model_base, "sigma") and hasattr(model_base, "epsilon_t"):
        s = torch.rand([len(x), 1, 1, 1], device=x.device)
        sigma = model_base.sigma(1 + s * (model_base.epsilon_t - 1))
    else:
        raise NotImplementedError("Unknown noise schedule for model")
    noise = sigma * torch.randn_like(x)
    return sigma, x + noise


def _combine_residuals(residual_dict, attn_pool=None):
    """Pool residual activations using attention pooling or spatial averaging."""
    if not residual_dict:
        raise ValueError("Residual activations are empty; check hook patterns")
    pooled = []
    for val in residual_dict.values():
        if val.ndim == 3 and attn_pool is not None:
            pooled.append(attn_pool(val))
        else:
            pooled.append(spatial_average_pool(val))
    if len(pooled) == 1:
        return pooled[0]
    return torch.cat(pooled, dim=1)


def _embed(embed_model, feat, role="query"):
    """Compute embedding from a feature vector.

    For TwoTower we use query_mlp for the test role and train_mlp for training.
    For PoolingMLP there is only one tower.
    """
    if isinstance(embed_model, TwoTower):
        if role == "query":
            return embed_model.query_mlp(feat)
        else:
            return embed_model.train_mlp(feat)
    else:
        return embed_model(feat)


# ---------------------------------------------------------------------------
# Attributor
# ---------------------------------------------------------------------------

class Attributor(object):

    def __init__(
        self,
        conf,
        fabric,
        model,
        method_path,
        device="cpu",
        seed=45,
    ):
        self.conf = conf
        self.fabric = fabric
        self.model = model
        self.method_path = method_path
        self.device = device
        self.fabric.seed_everything(seed, workers=True)

        attrib_conf = getattr(conf, "attrib", None)
        if attrib_conf is None or not attrib_conf.enabled:
            raise ValueError("conf.attrib.enabled must be true for rtattrib_gen")

        self.kind = attrib_conf.kind
        self.temperature = attrib_conf.temperature
        self.similarity_metric = getattr(attrib_conf, "similarity_metric", "cosine")

        # Number of noise samples to average for training embeddings (k >= 1).
        # k=1 reproduces the original rtattrib_method behaviour.
        self.num_noise_samples = int(getattr(attrib_conf, "num_noise_samples", 4))

        # ------------------------------------------------------------------
        # Build embedding model
        # ------------------------------------------------------------------
        if attrib_conf.arch == "two_tower":
            self.embed_model = TwoTower(
                in_dim=getattr(attrib_conf, "in_dim", None),
                hidden_dim=attrib_conf.hidden_dim,
                out_dim=attrib_conf.out_dim,
                dropout=attrib_conf.dropout,
                interaction=self.similarity_metric,
            )
        else:
            self.embed_model = PoolingMLP(
                in_dim=getattr(attrib_conf, "in_dim", None),
                hidden_dim=attrib_conf.hidden_dim,
                out_dim=attrib_conf.out_dim,
                dropout=attrib_conf.dropout,
            )

        # Load embedding weights if present
        log_path = conf.path.logs
        fn_embed = os.path.join(log_path, "attrib_model.pt")
        if os.path.exists(fn_embed):
            state = torch.load(fn_embed, map_location="cpu", weights_only=False)
            if isinstance(state, dict) and "model" in state:
                self.embed_model.load_state_dict(state["model"])
            else:
                self.embed_model.load_state_dict(state)

        self.embed_model = self.embed_model.to(self.device)
        self.embed_model.eval()

        # ------------------------------------------------------------------
        # Attention pooling (only for kind=="residual" and use_attn_pool==True)
        # ------------------------------------------------------------------
        self.attn_pool = None
        use_attn_pool = getattr(attrib_conf, 'use_attn_pool', True)
        if self.kind == "residual" and use_attn_pool:
            assert os.path.exists(fn_embed), "Attention pooling enabled but no checkpoint found with attn_pool weights"
            state = torch.load(fn_embed, map_location="cpu", weights_only=False)
            if isinstance(state, dict) and "attn_pool" in state:
                attn_pool_dim = (
                    conf.model.arch.dit.num_channels
                    if hasattr(conf, "model") and hasattr(conf.model, "arch")
                    else 768
                )
                self.attn_pool = AttentionPool(attn_pool_dim, num_heads=4)
                self.attn_pool.load_state_dict(state["attn_pool"])
                self.attn_pool = self.attn_pool.to(self.device)
                self.attn_pool.eval()

        # ------------------------------------------------------------------
        # Activation probe (only for kind=="residual")
        # ------------------------------------------------------------------
        probe_cfg = ProbeConfig(
            kind=self.kind,
            module_name_contains=getattr(attrib_conf, "residual_patterns", None),
            detach=True,
        )
        self.probe = (
            ActivationProbe(self.model, probe_cfg)
            if self.kind == "residual"
            else None
        )

    # ------------------------------------------------------------------
    # Main entry point
    # ------------------------------------------------------------------

    @torch.inference_mode()
    def run(
        self,
        dl_train,
        xgen,
        ygen,
        extra,
        top_k_attrib,
    ):
        # Retrieve trajectory tensors from extra
        t_steps = extra.get("t_steps", None)   # (N, T+1) sigma schedule
        noised1 = extra.get("noised1", None)    # (N, T, C, H, W)
        expect1 = extra.get("expect1", None)    # (N, T, C, H, W)

        # Determine whether the trajectory is actually populated.
        # generate.py fills missing keys with zeros of shape (N, 1), so treat
        # noised1 with a singleton second dimension as "not available".
        trajectory_available = (
            noised1 is not None
            and t_steps is not None
            and noised1.ndim == 5
            and noised1.shape[1] > 1
        )

        if trajectory_available:
            noised1 = noised1.to(self.device)   # (N, T, C, H, W)
            t_steps = t_steps.to(self.device)   # (N, T+1)
        else:
            self.fabric.print(
                "  [rtattrib_gen] noised1/t_steps not available; "
                "falling back to single random-noise step for test embeddings."
            )

        # Debug: compare final trajectory step to xgen (rank-0 only, once)
        if expect1 is not None and expect1.ndim == 5 and expect1.shape[1] > 1:
            if self.fabric.is_global_zero:
                self._save_debug_comparison(xgen, expect1)
        else:
            if self.fabric.is_global_zero:
                self.fabric.print(
                    "  [rtattrib_gen] expect1 not available; skipping debug comparison."
                )

        # ------------------------------------------------------------------
        # Test embeddings: average over full denoising trajectory
        # ------------------------------------------------------------------
        test_embs = []
        ygen_dev = ygen.to(self.device)
        xgen_dev = xgen.to(self.device)

        for i in range(len(xgen)):
            yi = ygen_dev[i : i + 1]

            if trajectory_available:
                emb_q = self._trajectory_embedding(
                    noised1[i],      # (T, C, H, W)
                    t_steps[i],      # (T+1,)
                    yi,              # (1, num_classes)
                )
            else:
                # Fall back: single random-noise step
                xi = xgen_dev[i : i + 1]
                feat = self._extract_features(xi, yi)
                emb_q = _embed(self.embed_model, feat, role="query")

            test_embs.append(emb_q)  # (1, out_dim)

        test_embs = torch.cat(test_embs, dim=0)  # (N_test, out_dim)

        # ------------------------------------------------------------------
        # Training embeddings: average over k random noise samples
        # ------------------------------------------------------------------
        train_embs = []
        train_idx = []

        for batch in dl_train:
            idx, x, y = batch[:3]
            x = x.to(self.device)
            y = y.to(self.device)
            emb_k = self._multisample_embedding(x, y, self.num_noise_samples)
            train_embs.append(emb_k)
            train_idx.append(idx)

        train_embs = torch.cat(train_embs, dim=0)  # (N_train_local, out_dim)
        train_idx = torch.cat(train_idx, dim=0)    # (N_train_local,)

        # ------------------------------------------------------------------
        # All-gather train embeddings across DDP ranks
        # ------------------------------------------------------------------
        local_n = train_idx.shape[0]
        local_n_t = torch.tensor([local_n], device=self.device, dtype=torch.long)
        all_n = self.fabric.all_gather(local_n_t).flatten()
        max_n = int(all_n.max().item()) if all_n.numel() > 0 else 0

        if local_n < max_n:
            pad_n = max_n - local_n
            pad_idx = torch.full(
                (pad_n,), -1, device=self.device, dtype=train_idx.dtype
            )
            pad_embs = torch.zeros(
                (pad_n, train_embs.shape[1]),
                device=self.device,
                dtype=train_embs.dtype,
            )
            train_idx = torch.cat([train_idx, pad_idx], dim=0)
            train_embs = torch.cat([train_embs, pad_embs], dim=0)

        gathered_idx = self.fabric.all_gather(train_idx)
        gathered_embs = self.fabric.all_gather(train_embs)

        idx_parts, emb_parts = [], []
        for i in range(gathered_idx.shape[0]):
            n_i = int(all_n[i].item())
            if n_i == 0:
                continue
            idx_parts.append(gathered_idx[i][:n_i])
            emb_parts.append(gathered_embs[i][:n_i])

        train_idx = torch.cat(idx_parts, dim=0) if idx_parts else train_idx[:0]
        train_embs = torch.cat(emb_parts, dim=0) if emb_parts else train_embs[:0]

        # ------------------------------------------------------------------
        # Similarity scores (N_test × N_train)
        # ------------------------------------------------------------------
        if self.similarity_metric == "cosine":
            test_embs_norm = F.normalize(test_embs, dim=-1)
            train_embs_norm = F.normalize(train_embs, dim=-1)
            scores = test_embs_norm @ train_embs_norm.t()
        elif self.similarity_metric == "dot":
            scores = test_embs @ train_embs.t()
        else:
            raise ValueError(f"Unknown similarity_metric: {self.similarity_metric}")

        # ------------------------------------------------------------------
        # Top-k attributions
        # ------------------------------------------------------------------
        ret_idx = []
        for i in range(len(xgen)):
            isort = scores[i].argsort(descending=True)
            if len(isort) > top_k_attrib:
                isort = isort[:top_k_attrib]
            ret_idx.append(train_idx[isort])

        ret_idx = torch.stack(ret_idx, dim=0)
        return ret_idx.cpu(), train_idx.cpu(), scores.cpu()

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _trajectory_embedding(self, noised_traj, sigma_traj, y):
        """Average embedding over T denoising trajectory steps.

        Args:
            noised_traj: (T, C, H, W) noisy inputs at each step
            sigma_traj:  (T+1,) sigma schedule; first T values are used
            y:           (1, num_classes) label

        Returns:
            emb: (1, out_dim)
        """
        num_steps = noised_traj.shape[0]
        # t_steps has T+1 entries; sigma for step s is t_steps[s]
        sigmas = sigma_traj[:num_steps]  # (T,)

        embs = []
        for s in range(num_steps):
            x_s = noised_traj[s].unsqueeze(0)   # (1, C, H, W)
            sigma_s = sigmas[s].view(1)          # (1,)

            outputs = run_with_probe(
                self.model, x_s, sigma_s, y=y, a=None, probe=self.probe
            )

            feat = self._outputs_to_features(outputs)
            emb = _embed(self.embed_model, feat, role="query")  # (1, out_dim)
            embs.append(emb)

        # Average across all steps → (1, out_dim)
        return torch.stack(embs, dim=0).mean(dim=0)

    def _multisample_embedding(self, x, y, k):
        """Average embedding over k independent random noise samples.

        Args:
            x: (B, C, H, W) clean training images
            y: (B, num_classes) labels
            k: number of noise samples

        Returns:
            emb: (B, out_dim)
        """
        embs = []
        for _ in range(k):
            feat = self._extract_features(x, y)
            emb = _embed(self.embed_model, feat, role="train")
            embs.append(emb)
        # (k, B, out_dim) → mean over k → (B, out_dim)
        return torch.stack(embs, dim=0).mean(dim=0)

    def _extract_features(self, x, y):
        """Single forward pass with random noise (same as rtattrib_method)."""
        sigma, x_noisy = _sample_sigma_and_noise(self.model, x)
        outputs = run_with_probe(
            self.model, x_noisy, sigma.view(-1), y=y, a=None, probe=self.probe
        )
        return self._outputs_to_features(outputs)

    def _outputs_to_features(self, outputs):
        if self.kind == "denoised":
            return outputs["denoised"]
        elif self.kind == "pred_noise":
            return outputs["pred_noise"]
        elif self.kind == "residual":
            return _combine_residuals(
                outputs.get("residual", {}), attn_pool=self.attn_pool
            )
        else:
            raise ValueError(f"Unknown kind: {self.kind}")

    def _save_debug_comparison(self, xgen, expect1):
        """Compare expect1[:, -1] with xgen and save diagnostics.

        If the seeds are consistent, the final denoising step should reproduce
        the generated images very closely.

        Args:
            xgen:    (N, C, H, W) generated images saved in samples.pt
            expect1: (N, T, C, H, W) intermediate denoised predictions
        """
        os.makedirs(self.method_path, exist_ok=True)
        final_step = expect1[:, -1]                # (N, C, H, W)
        diff = (final_step - xgen).abs()

        max_diff  = diff.max().item()
        mean_diff = diff.mean().item()

        fn = os.path.join(self.method_path, "debug_gen_comparison.pt")
        torch.save(
            {
                "xgen": xgen,
                "expect1_final": final_step,
                "diff": diff,
                "diff_max": max_diff,
                "diff_mean": mean_diff,
            },
            fn,
        )
        self.fabric.print(
            f"  [rtattrib_gen debug] expect1[:,-1] vs xgen: "
            f"max_diff={max_diff:.6f}, mean_diff={mean_diff:.6f}"
        )
        self.fabric.print(f"  [rtattrib_gen debug] Saved comparison to {fn}")
