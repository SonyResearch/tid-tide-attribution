import os
import torch

from attribution.rtattrib.attrib_utils import (
    build_embed_model, build_attn_pool, build_probe, extract_features, attribute,
)
from attribution.rtattrib import PoolingMLP, TwoTower, AttentionPool, ActivationProbe, ProbeConfig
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

        self.kind              = attrib_conf.kind
        self.temperature       = attrib_conf.temperature
        self.similarity_metric = getattr(attrib_conf, "similarity_metric", "cosine")
        self.residual_combine  = getattr(attrib_conf, "residual_combine", "cat")
        self.num_aug           = int(getattr(attrib_conf, "num_aug", 1))
        self.align_noise       = bool(getattr(attrib_conf, "align_noise", False))

        self.embed_model = build_embed_model(attrib_conf, self.similarity_metric)

        # Load embedding weights if present
        log_path = conf.path.logs
        fn_embed = os.path.join(log_path, "attrib_model.pt")
        if os.path.exists(fn_embed):
            state = torch.load(fn_embed, map_location="cpu", weights_only=False)
            weights = state["model"] if isinstance(state, dict) and "model" in state else state
            self.embed_model.load_state_dict(weights)

        self.embed_model = self.embed_model.to(self.device).eval()

        self.attn_pool = build_attn_pool(conf, attrib_conf)
        if self.attn_pool is not None:
            assert os.path.exists(fn_embed), "use_attn_pool=True but no checkpoint found"
            state = torch.load(fn_embed, map_location="cpu", weights_only=False)
            if isinstance(state, dict) and "attn_pool" in state:
                self.attn_pool.load_state_dict(state["attn_pool"])
            self.attn_pool = self.attn_pool.to(self.device).eval()

        self.probe = build_probe(self.model, attrib_conf)

    @torch.inference_mode()
    def run(self, dl_train, xgen, ygen, extra, top_k_attrib):
        def extract_fn(x, y, aug=None):
            return extract_features(
                self.model, x, y, self.kind, self.probe,
                self.attn_pool, self.residual_combine, aug=aug,
            )

        return attribute(
            self.embed_model, dl_train, xgen, ygen,
            self.device, self.fabric, extract_fn,
            self.similarity_metric, top_k_attrib,
            symmetric=False,
            num_aug=self.num_aug,
            align_noise=self.align_noise,
            model=self.model,
        )
