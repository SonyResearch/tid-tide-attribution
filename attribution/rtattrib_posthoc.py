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

Checkpoints saved to posthoc_ckpt_dir:
  attrib_model_posthoc.pt       — last epoch (used for resume)
  attrib_model_posthoc_best.pt  — best l_attr epoch

If attrib_model_posthoc.pt already exists, MLP training is skipped.
"""

import os
import torch
import torch.nn.functional as F

from attribution.rtattrib import ActivationProbe, ProbeConfig
from attribution.rtattrib import PoolingMLP, TwoTower, AttentionPool
from attribution.rtattrib.features import sample_sigma_and_noise, outputs_to_features
from attribution.rtattrib.hooks import run_with_probe
from attribution.rtattrib.losses import multi_view_info_nce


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

        self.kind             = attrib_conf.kind
        self.temperature      = attrib_conf.temperature
        self.loss_weight      = attrib_conf.loss_weight
        self.num_views        = max(1, int(getattr(attrib_conf, "num_views", 2)))
        self.similarity_metric = getattr(attrib_conf, "similarity_metric", "cosine")
        self.residual_combine = getattr(attrib_conf, "residual_combine", "cat")

        self.posthoc_epochs = int(getattr(attrib_conf, "posthoc_epochs", 100))
        self.posthoc_lr     = float(getattr(attrib_conf, "posthoc_lr", 1e-4))

        # Build MLP (fresh weights — no pre-training checkpoint loaded)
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
        self.embed_model = self.fabric.setup(self.embed_model)

        # Attention pooling (fresh weights)
        self.attn_pool = None
        if self.kind == "residual" and getattr(attrib_conf, "use_attn_pool", True):
            attn_pool_dim = (
                conf.model.arch.dit.num_channels
                if hasattr(conf, "model") and hasattr(conf.model, "arch")
                else 768
            )
            self.attn_pool = AttentionPool(attn_pool_dim, num_heads=4)
            self.attn_pool = self.fabric.setup(self.attn_pool)

        # Activation probe
        probe_cfg = ProbeConfig(
            kind=self.kind,
            module_name_contains=getattr(attrib_conf, "residual_patterns", None),
            detach=True,
        )
        self.probe = ActivationProbe(self.model, probe_cfg) if self.kind == "residual" else None

    # ------------------------------------------------------------------

    def run(self, dl_train, xgen, ygen, extra, top_k_attrib):
        self._train_mlp(dl_train)
        return self._attribute(dl_train, xgen, ygen, top_k_attrib)

    # ------------------------------------------------------------------

    def _fn_last(self):
        return os.path.join(self.method_path, "attrib_model_posthoc.pt")

    def _fn_best(self):
        return os.path.join(self.method_path, "attrib_model_posthoc_best.pt")

    def _save(self, epoch, cost_best, is_best):
        state = {
            "model": self.embed_model.state_dict(),
            "epoch": epoch,
            "cost_best": cost_best,
        }
        if self.attn_pool is not None:
            state["attn_pool"] = self.attn_pool.state_dict()
        self.fabric.save(self._fn_last(), state)
        if is_best:
            self.fabric.save(self._fn_best(), state)

    def _load(self, path):
        state = torch.load(path, map_location="cpu", weights_only=False)
        m = self.embed_model
        (m.module if hasattr(m, "module") else m).load_state_dict(state["model"])
        if self.attn_pool is not None and "attn_pool" in state:
            p = self.attn_pool
            (p.module if hasattr(p, "module") else p).load_state_dict(state["attn_pool"])
        return state.get("epoch", 0), state.get("cost_best", float("inf"))

    def _train_mlp(self, dl_train):
        fn_last = self._fn_last()

        # Skip if already fully trained
        if os.path.exists(fn_last):
            ep, _ = self._load(fn_last)
            if ep >= self.posthoc_epochs:
                self.fabric.print(f"[rtattrib_posthoc] Loaded {fn_last} (epoch={ep}), skipping training.")
                self.embed_model.eval()
                if self.attn_pool is not None:
                    self.attn_pool.eval()
                return
            self.fabric.print(f"[rtattrib_posthoc] Found checkpoint at epoch={ep} < {self.posthoc_epochs}, retraining from scratch.")

        self.fabric.print(
            f"[rtattrib_posthoc] Training MLP: {self.posthoc_epochs} epochs, "
            f"lr={self.posthoc_lr}, lw={self.loss_weight}, views={self.num_views}"
        )
        params = list(self.embed_model.parameters())
        if self.attn_pool is not None:
            params += list(self.attn_pool.parameters())
        optim = torch.optim.AdamW(params, lr=self.posthoc_lr, weight_decay=0.01)
        optim = self.fabric.setup_optimizers(optim)

        self.embed_model.train()
        if self.attn_pool is not None:
            self.attn_pool.train()

        import time
        cost_best = float("inf")
        for epoch in range(self.posthoc_epochs):
            t0 = time.time()
            epoch_loss, n_batches = 0.0, 0
            for batch in dl_train:
                _, x, y = batch[:3]
                x, y = x.to(self.device), y.to(self.device)
                view_embs = []
                for _ in range(self.num_views):
                    sigma, x_noisy = sample_sigma_and_noise(self.model, x)
                    with torch.inference_mode():
                        out = run_with_probe(
                            self.model, x_noisy, sigma.view(-1),
                            y=y, a=None, probe=self.probe,
                        )
                    feat = outputs_to_features(
                        out, self.kind, attn_pool=self.attn_pool,
                        combine=self.residual_combine,
                    )
                    view_embs.append(self.embed_model(feat))
                loss = multi_view_info_nce(
                    torch.stack(view_embs, dim=1),
                    temperature=self.temperature,
                    weight=self.loss_weight,
                )
                optim.zero_grad()
                self.fabric.backward(loss)
                optim.step()
                epoch_loss += loss.item()
                n_batches += 1

            avg = epoch_loss / max(n_batches, 1)
            is_best = avg < cost_best
            if is_best:
                cost_best = avg
            self._save(epoch + 1, cost_best, is_best)

            elapsed = time.time() - t0
            step = epoch + 1
            self.fabric.log("hpar/epoch", step, step=step)
            self.fabric.log("hpar/lr", self.posthoc_lr, step=step)
            self.fabric.log_dict({
                "train/l_attr": avg,
                "train/l_attr_best": cost_best,
                "train/epoch_time": elapsed,
            }, step=step)

            if self.fabric.is_global_zero:
                self.fabric.print(
                    f"  ep {step:>4}/{self.posthoc_epochs}  "
                    f"l_attr={avg:.4f}  t={elapsed:.1f}s"
                    f"{'  *best*' if is_best else ''}"
                )

        self.embed_model.eval()
        if self.attn_pool is not None:
            self.attn_pool.eval()
        self.fabric.print("[rtattrib_posthoc] MLP training done.")

    # ------------------------------------------------------------------

    @torch.inference_mode()
    def _attribute(self, dl_train, xgen, ygen, top_k_attrib):
        test_embs = []
        for i in range(len(xgen)):
            xq = xgen[i].unsqueeze(0).to(self.device)
            yq = ygen[i].unsqueeze(0).to(self.device)
            test_embs.append(self.embed_model(self._extract_features(xq, yq)))
        test_embs = torch.cat(test_embs, dim=0)

        train_embs, train_idx = [], []
        for batch in dl_train:
            idx, x, y = batch[:3]
            x, y = x.to(self.device), y.to(self.device)
            train_embs.append(self.embed_model(self._extract_features(x, y)))
            train_idx.append(idx)
        train_embs = torch.cat(train_embs, dim=0)
        train_idx  = torch.cat(train_idx,  dim=0)

        # All-gather across DDP ranks
        all_n = self.fabric.all_gather(
            torch.tensor([train_idx.shape[0]], device=self.device, dtype=torch.long)
        ).flatten()
        max_n, local_n = int(all_n.max().item()), train_idx.shape[0]
        if local_n < max_n:
            pad = max_n - local_n
            train_idx  = torch.cat([train_idx,  torch.full((pad,), -1, device=self.device, dtype=train_idx.dtype)])
            train_embs = torch.cat([train_embs, torch.zeros((pad, train_embs.shape[1]), device=self.device, dtype=train_embs.dtype)])

        gathered_idx  = self.fabric.all_gather(train_idx)
        gathered_embs = self.fabric.all_gather(train_embs)
        idx_parts, emb_parts = [], []
        for i in range(gathered_idx.shape[0]):
            n_i = int(all_n[i].item())
            if n_i > 0:
                idx_parts.append(gathered_idx[i][:n_i])
                emb_parts.append(gathered_embs[i][:n_i])
        train_idx  = torch.cat(idx_parts)  if idx_parts else train_idx[:0]
        train_embs = torch.cat(emb_parts)  if emb_parts else train_embs[:0]

        if self.similarity_metric == "cosine":
            scores = F.normalize(test_embs, dim=-1) @ F.normalize(train_embs, dim=-1).t()
        elif self.similarity_metric == "dot":
            scores = test_embs @ train_embs.t()
        else:
            raise ValueError(f"Unknown similarity_metric: {self.similarity_metric}")

        ret_idx = torch.stack([
            train_idx[scores[i].argsort(descending=True)[:top_k_attrib]]
            for i in range(len(xgen))
        ])
        return ret_idx.cpu(), train_idx.cpu(), scores.cpu()

    def _extract_features(self, x, y):
        sigma, x_noisy = sample_sigma_and_noise(self.model, x)
        outputs = run_with_probe(
            self.model, x_noisy, sigma.view(-1), y=y, a=None, probe=self.probe
        )
        return outputs_to_features(
            outputs, self.kind, attn_pool=self.attn_pool, combine=self.residual_combine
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
