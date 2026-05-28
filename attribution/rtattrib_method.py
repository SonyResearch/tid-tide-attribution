import os
import torch
import torch.nn.functional as F

from attribution.rtattrib import ActivationProbe, ProbeConfig
from attribution.rtattrib import PoolingMLP, TwoTower, AttentionPool
from attribution.rtattrib.hooks import run_with_probe
from attribution.rtattrib.models import spatial_average_pool
from utils import pytorch_utils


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
            raise ValueError("conf.attrib.enabled must be true for rtattrib_method")

        self.kind = attrib_conf.kind
        self.temperature = attrib_conf.temperature
        self.similarity_metric = getattr(attrib_conf, "similarity_metric", "cosine")

        # Build embedding model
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
                # New format with model and attn_pool
                self.embed_model.load_state_dict(state["model"])
            else:
                # Old format with just model state dict
                self.embed_model.load_state_dict(state)

        self.embed_model = self.embed_model.to(self.device)
        self.embed_model.eval()

        # Load attention pooling model if enabled in config and present in checkpoint
        self.attn_pool = None
        use_attn_pool = getattr(attrib_conf, 'use_attn_pool', True)
        if self.kind == "residual" and use_attn_pool:
            assert os.path.exists(fn_embed), "Attention pooling enabled but no checkpoint found with attn_pool weights"
            state = torch.load(fn_embed, map_location="cpu", weights_only=False)
            if isinstance(state, dict) and "attn_pool" in state:
                attn_pool_dim = conf.model.arch.dit.num_channels if hasattr(conf, 'model') and hasattr(conf.model, 'arch') else 768
                self.attn_pool = AttentionPool(attn_pool_dim, num_heads=4)
                self.attn_pool.load_state_dict(state["attn_pool"])
                self.attn_pool = self.attn_pool.to(self.device)
                self.attn_pool.eval()

        # Probe
        probe_cfg = ProbeConfig(
            kind=self.kind,
            module_name_contains=getattr(attrib_conf, "residual_patterns", None),
            detach=True,
        )
        self.probe = ActivationProbe(self.model, probe_cfg) if self.kind == "residual" else None

    @torch.inference_mode()
    def run(
        self,
        dl_train,
        xgen,
        ygen,
        extra,
        top_k_attrib,
    ):
        # Compute embeddings for all test samples
        test_embs = []
        for i in range(len(xgen)):
            xq = xgen[i].unsqueeze(0).to(self.device)
            yq = ygen[i].unsqueeze(0).to(self.device)
            feat_q = self._extract_features(xq, yq)
            if isinstance(self.embed_model, TwoTower):
                emb_q = self.embed_model.query(feat_q)
            else:
                emb_q = self.embed_model(feat_q)
            test_embs.append(emb_q)
        test_embs = torch.cat(test_embs, dim=0)

        # Compute embeddings for all training samples
        train_embs = []
        train_idx = []
        for batch in dl_train:
            idx, x, y = batch[:3]
            x = x.to(self.device)
            y = y.to(self.device)
            feat_k = self._extract_features(x, y)
            if isinstance(self.embed_model, TwoTower):
                emb_k = self.embed_model.train(feat_k)
            else:
                emb_k = self.embed_model(feat_k)
            train_embs.append(emb_k)
            train_idx.append(idx)

        train_embs = torch.cat(train_embs, dim=0)
        train_idx = torch.cat(train_idx, dim=0)

        # Gather across ranks so similarity is computed over the full training set.
        local_n = train_idx.shape[0]
        local_n_t = torch.tensor([local_n], device=self.device, dtype=torch.long)
        all_n = self.fabric.all_gather(local_n_t).flatten()
        max_n = int(all_n.max().item()) if all_n.numel() > 0 else 0

        if local_n < max_n:
            pad_n = max_n - local_n
            pad_idx = torch.full((pad_n,), -1, device=self.device, dtype=train_idx.dtype)
            pad_embs = torch.zeros(
                (pad_n, train_embs.shape[1]),
                device=self.device,
                dtype=train_embs.dtype,
            )
            train_idx = torch.cat([train_idx, pad_idx], dim=0)
            train_embs = torch.cat([train_embs, pad_embs], dim=0)

        gathered_idx = self.fabric.all_gather(train_idx)
        gathered_embs = self.fabric.all_gather(train_embs)

        idx_parts = []
        emb_parts = []
        for i in range(gathered_idx.shape[0]):
            n_i = int(all_n[i].item())
            if n_i == 0:
                continue
            idx_parts.append(gathered_idx[i][:n_i])
            emb_parts.append(gathered_embs[i][:n_i])

        train_idx = torch.cat(idx_parts, dim=0) if idx_parts else train_idx[:0]
        train_embs = torch.cat(emb_parts, dim=0) if emb_parts else train_embs[:0]

        # Compute similarity scores for all test-train pairs at once
        if self.similarity_metric == "cosine":
            test_embs_norm = F.normalize(test_embs, dim=-1)
            train_embs_norm = F.normalize(train_embs, dim=-1)
            scores = test_embs_norm @ train_embs_norm.t()
        elif self.similarity_metric == "dot":
            scores = test_embs @ train_embs.t()
        else:
            raise ValueError(f"Unknown similarity_metric: {self.similarity_metric}")

        # Get top-k attributions for each test sample
        ret_idx = []
        for i in range(len(xgen)):
            isort = scores[i].argsort(descending=True)
            if len(isort) > top_k_attrib:
                isort = isort[:top_k_attrib]
            ret_idx.append(train_idx[isort])

        ret_idx = torch.stack(ret_idx, dim=0)
        return ret_idx.cpu(), train_idx.cpu(), scores.cpu()

    def _extract_features(self, x, y):
        sigma, x_noisy = _sample_sigma_and_noise(self.model, x)
        outputs = run_with_probe(self.model, x_noisy, sigma.view(-1), y=y, a=None, probe=self.probe)
        if self.kind == "denoised":
            feat = outputs["denoised"]
        elif self.kind == "pred_noise":
            feat = outputs["pred_noise"]
        elif self.kind == "residual":
            feat = _combine_residuals(outputs.get("residual", {}), attn_pool=self.attn_pool)
        else:
            raise ValueError(f"Unknown kind: {self.kind}")
        return feat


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
    """Pool residual activations using attention pooling or spatial averaging.

    For 3D tensors (sequence features), prefers learned attention pooling.
    Falls back to spatial averaging for other tensor shapes.
    """
    if not residual_dict:
        raise ValueError("Residual activations are empty; check hook patterns")
    pooled = []
    for val in residual_dict.values():
        if val.ndim == 3 and attn_pool is not None:
            # Use learned attention pooling for sequence features (B, N, C)
            pooled.append(attn_pool(val))
        else:
            # Fall back to spatial averaging for other shapes
            pooled.append(spatial_average_pool(val))
    if len(pooled) == 1:
        return pooled[0]
    return torch.cat(pooled, dim=1)
