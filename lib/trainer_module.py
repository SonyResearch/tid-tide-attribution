import sys, os
import torch, math
import time
import numpy as np

from utils import pytorch_utils, print_utils
from attribution.tide_utils.features import sample_sigma_and_noise, outputs_to_features


###############################################################################


def _grad_norm(parameters):
    """L2 norm of gradients across all parameters (skips params with no grad)."""
    grads = [p.grad for p in parameters if p.grad is not None]
    if not grads:
        return torch.tensor(0.0)
    return torch.stack([g.detach().norm() for g in grads]).norm()


def get_checkpoint_names(path, prefix="checkpoint"):
    fn_last = os.path.join(path, prefix + "_last.ckpt")
    fn_best = os.path.join(path, prefix + "_best.ckpt")
    fn_epoch = os.path.join(path, prefix + "_$epoch$.ckpt")
    return fn_last, fn_best, fn_epoch


###############################################################################


class Trainer(object):

    def __init__(
        self,
        conf,
        fabric,
        model,
        ema,
        optim,
        sched,
        attrib_helper=None,
        augment=None,
        limit_batches=None,
        seed_valid=45,
    ):
        # Global stuff
        self.conf = conf.training
        self.all_conf = conf  # for saving checkpoints
        self.fabric = fabric
        self.model = model
        self.model.mark_forward_method("loss")
        self.ema = ema
        if self.ema is not None:
            self.ema.mark_forward_method("loss")
        self.optim = optim
        self.sched = sched
        self.attrib_helper = attrib_helper
        # Local stuff
        self.augment = augment
        self.limit_batches = limit_batches
        self.seed_valid = seed_valid
        self.current_epoch = None
        self._batch_idx = None
        self.heatmap_every = None
        self.heatmap_dir = None
        self.last_heatmap_epoch = None
        self.heatmap_counter = 0
        if hasattr(self.all_conf, "attrib") and self.all_conf.attrib is not None:
            self.heatmap_every = getattr(self.all_conf.attrib, "heatmap_every", None)
            self.heatmap_dir = getattr(self.all_conf.attrib, "heatmap_dir", "heatmaps")
        # Utils
        self.progbar = lambda it, desc=None: print_utils.myprogbar(
            it, desc=desc, leave=False, doit=self.fabric.is_global_zero
        )
        self.timer = print_utils.Timer()
        self.current_time = print_utils.get_time_base()  # for printing every xxx

    ###########################################################################

    def run(
        self,
        dl_train,
        dl_valid=None,
        start_epoch=0,
        end_epoch=None,
        cost_best=None,
    ):
        # Prepare
        if dl_valid is None:
            dl_valid = dl_train
        if end_epoch is None:
            end_epoch = self.conf.num_epochs
        if cost_best is None:
            cost_best = torch.inf if self.conf.monitor.mode == "min" else -torch.inf
            if self.conf.optim.sched.startswith("plateau"):
                self.sched.step(cost_best)
        epoch_best = start_epoch
        lr = self.sched.get_last_lr()[0]

        # Epoch loop
        import time as _time
        from utils.runtime_utils import update_runtime, runtime_test_epochs, save_test
        _test_n = runtime_test_epochs()   # >0 => runtime-test mode (no saves)
        _test_times = []
        if _test_n:
            self.fabric.print(f"[runtime-test] diffusion: timing {_test_n} epochs "
                              f"(no checkpoints), extrapolating to {end_epoch}")
        for epoch in range(start_epoch, end_epoch):
            self.current_epoch = epoch
            desc = f"{epoch+1:{len(str(end_epoch))}d}/{end_epoch}"
            _ep_t0 = _time.time()

            # Basic logging
            self.fabric.log("hpar/epoch", epoch + 1, step=epoch + 1)
            self.fabric.log("hpar/lr", lr, step=epoch + 1)

            # Train
            logdict_train = self._loop_batches(dl_train, training=True, desc=desc)
            logdict_train.sync_and_mean(self.fabric)
            self.fabric.log_dict(logdict_train.get(prefix="train/"), step=epoch + 1)

            # Valid
            with torch.inference_mode():
                logdict_valid = self._loop_batches(dl_valid, training=False, desc=desc)
                logdict_valid.sync_and_mean(self.fabric)
                self.fabric.log_dict(logdict_valid.get(prefix="valid/"), step=epoch + 1)

            # Get report & check NaN/inf
            tmp = logdict_valid.get(keys=["l_main"])
            tmp["l_main_t"] = logdict_train.get("l_main")
            train_keys = logdict_train.get()
            if "l_attr" in train_keys:
                attr = logdict_train.get("l_attr")
                if torch.is_tensor(attr):
                    tmp["l_attr_t"] = attr[-1].item()
                    tmp["l_attr_tm"] = attr.mean().item()
                else:
                    tmp["l_attr_t"] = float(attr)
                    tmp["l_attr_tm"] = float(attr)
            report = print_utils.report(tmp, desc=f"[{self.timer.time()}] Epoch {desc}")
            for aux in tmp.values():
                if math.isnan(aux) or math.isinf(aux):
                    self.fabric.print(flush=True)
                    return "NaN or inf detected!", cost_best

            # Optimizer schedule
            if self.conf.optim.sched.startswith("plateau"):
                self.sched.step(cost_current)
            else:
                self.sched.step()
            new_lr = self.sched.get_last_lr()[0]
            if new_lr != lr:
                if self.conf.optim.sched.startswith("plateau"):
                    report += f"  (lr={new_lr:.1e})"
                lr = new_lr

            # Best cost
            cost_current = logdict_valid.get(self.conf.monitor.quantity)
            is_best = False
            if (self.conf.monitor.mode == "max" and cost_current > cost_best) or (
                self.conf.monitor.mode == "min" and cost_current < cost_best
            ):
                is_best = True
                cost_best = cost_current
                epoch_best = epoch
                report += "  *"

            _ep_time = _time.time() - _ep_t0

            # Runtime-test mode: measure a few epochs, save NOTHING but the test
            # log, extrapolate, and stop (no checkpoint, no TB writes below).
            if _test_n:
                _test_times.append(_ep_time)
                self.fabric.print(report + f"  [t={_ep_time:.1f}s]")
                if len(_test_times) >= _test_n:
                    save_test(getattr(self.all_conf.path, "logs", None),
                              "diffusion_training", epoch_times_s=_test_times,
                              num_epochs=end_epoch,
                              is_global_zero=self.fabric.is_global_zero)
                    self.fabric.print("[runtime-test] diffusion done; wrote runtime_test.json")
                    return "runtime-test", cost_best
                continue

            # Checkpointing
            self.fabric.print("Checkpointing... ", end="", flush=True)
            self._checkpointing(epoch, cost_current, is_best=is_best)

            # Per-epoch runtime -> TensorBoard + runtime.json (diffusion tpre/tpost)
            self.fabric.log("train/epoch_time", _ep_time, step=epoch + 1)
            update_runtime(
                getattr(self.all_conf.path, "logs", None), "diffusion_training",
                epoch=epoch + 1, epoch_time_s=_ep_time,
                extra={"num_epochs": end_epoch},
                is_global_zero=self.fabric.is_global_zero,
            )

            # Done
            self.fabric.print(report)
            if self.conf.optim.min_lr is not None and lr < self.conf.optim.min_lr:
                return "Minimum lr reached.", cost_best
            if (
                "num_epochs_no_improv" in self.conf
                and self.conf.num_epochs_no_improv is not None
                and epoch - epoch_best >= self.conf.num_epochs_no_improv
            ):
                return "No improvement.", cost_best

        return None, cost_best

    ###########################################################################

    def _loop_batches(self, dataloader, training=False, desc=None):
        # Init
        if training:
            num_updates = self.conf.num_updates_train
            desc = "Train " + desc if desc is not None else None
            model = self.model
            model.train()
        else:
            num_updates = self.conf.num_updates_valid
            desc = "Valid " + desc if desc is not None else None
            model = self.ema if self.ema is not None else self.model
            model.eval()

        # Control num_updates across different GPU counts (if given)
        if num_updates is not None:
            world_size = getattr(self.fabric, "world_size", 1)
            if world_size > 1:
                # Keep total updates constant across different GPU counts.
                num_updates = max(1, num_updates // world_size)

        logdict = pytorch_utils.LogDict()
        # Loop
        i = 0
        while True:
            if num_updates is not None:
                newdesc = desc + "-" + str(i).zfill(len(str(num_updates - 1)))
            else:
                newdesc = desc
            self.fabric.barrier()
            for batch in self.progbar(dataloader, desc=newdesc):
                # Update model
                self._batch_idx = i
                logdict = self._batch_update(model, batch, logdict, training=training)
                # EMA
                if training and self.ema is not None:
                    pytorch_utils.ema_update(model, self.ema, decay=self.conf.ema)
                # Print
                self._print_losses(logdict)
                # Exit?
                i += 1
                if num_updates is not None and i >= num_updates:
                    return logdict
                if self.limit_batches is not None and i >= self.limit_batches:
                    return logdict
            # self._print_losses(logdict, force=True)
            if num_updates is None:
                return logdict

    ###########################################################################

    def _batch_update(self, model, batch, logdict, training=False):
        # Prepare data
        if len(batch) >= 3:
            idx, x, y = batch[:3]
        else:
            raise NotImplementedError
        a = None
        if training:
            rng = None
        else:
            rng = pytorch_utils.StackedRandomGenerator(
                seeds=self.seed_valid + idx, device=x.device
            )
            idx = None
        # Augmentations
        if training:
            if self.augment is not None and self.augment.prob > 0:
                with torch.inference_mode():
                    x, a = self.augment(x)
                x, a = x.clone(), a.clone()
        # Loss
        loss, logdict_iter = model.loss(x, y=y, a=a, idx=idx, rng=rng)
        logdict_iter["l_diff"] = loss.detach()
        # Optional attribution loss (embedding training)
        if training and self.attrib_helper is not None:
            loss_attr = self._attrib_loss(x, y, a)
            if loss_attr is not None:
                logdict_iter["l_attr"] = loss_attr.detach()
                loss = loss + loss_attr
                logdict_iter["l_total"] = loss.detach()
        # Backward
        if training:
            self.optim.zero_grad(set_to_none=True)
            self.fabric.backward(loss)
            """
            # Fix nan gradient if needed
            # (from https://github.com/NVlabs/edm/blob/main/training/training_loop.py)
            for param in model.parameters():
                if param.grad is not None:
                    torch.nan_to_num(
                        param.grad, nan=0, posinf=1e5, neginf=-1e5, out=param.grad
                    )
            #"""
            # Log gradient norms for attribution MLP and attn_pool
            if self.attrib_helper is not None:
                if self.attrib_helper.get("model") is not None:
                    logdict_iter["grad_norm_mlp"] = _grad_norm(
                        self.attrib_helper["model"].parameters()
                    )
                if self.attrib_helper.get("attn_pool") is not None:
                    logdict_iter["grad_norm_attn_pool"] = _grad_norm(
                        self.attrib_helper["attn_pool"].parameters()
                    )
            self.optim.step()
        # Log more info
        with torch.inference_mode():
            logdict_iter["l_wmag"] = pytorch_utils.compute_weights_average(model)
        logdict.append(logdict_iter)
        return logdict

    def _attrib_loss(self, x, y, a):
        helper = self.attrib_helper
        if helper["loss_weight"] == 0:
            return None

        from attribution.tide_utils.hooks import run_with_probe
        from attribution.tide_utils.losses import multi_view_info_nce, compute_embedding_stats

        num_views = max(1, int(helper["num_views"]))
        view_embs_q = []
        view_embs_k = []

        for view_idx in range(num_views):
            sigma, x_noisy = sample_sigma_and_noise(self.model, x)
            with torch.inference_mode():
                out = run_with_probe(
                    self.model,
                    x_noisy,
                    sigma.view(-1),
                    y=y,
                    a=a,
                    probe=helper["probe"],
                )
            feat = self._select_features(out, helper["kind"])

            attrib_model = helper["model"]
            if helper["two_tower"]:
                emb_q = attrib_model.query_mlp(feat)
                emb_k = attrib_model.train_mlp(feat)
            else:
                emb_q = attrib_model(feat)
                emb_k = emb_q
            view_embs_q.append(emb_q)
            view_embs_k.append(emb_k)

        emb_q = torch.stack(view_embs_q, dim=1)
        emb_k = torch.stack(view_embs_k, dim=1)

        # Compute embedding statistics for diagnostics
        if self.fabric.is_global_zero:
            emb_stats = compute_embedding_stats(emb_q, emb_k, temperature=helper["temperature"])
            self.fabric.print(f"Epoch {self.current_epoch} Embedding Stats:")
            self.fabric.print(f"  Norm: mean={emb_stats['emb_norm_mean']:.4f} std={emb_stats['emb_norm_std']:.4f} "
                           f"min={emb_stats['emb_norm_min']:.4f} max={emb_stats['emb_norm_max']:.4f}")
            self.fabric.print(f"  Feature Variance: {emb_stats['emb_var_mean']:.4f}")
            self.fabric.print(f"  Pos Sim: mean={emb_stats['pos_sim_mean']:.4f} std={emb_stats['pos_sim_std']:.4f}")
            self.fabric.print(f"  Neg Sim: mean={emb_stats['neg_sim_mean']:.4f} std={emb_stats['neg_sim_std']:.4f}")
            self.fabric.print(f"  Separation: {emb_stats['separation']:.4f}")

        do_heatmap = (
            self.heatmap_every is not None
            and self.fabric.is_global_zero
            and self.current_epoch is not None
            and self.current_epoch % self.heatmap_every == 0
            and self.last_heatmap_epoch != self.current_epoch
        )
        if do_heatmap:
            loss_attr, logits = multi_view_info_nce(
                emb_q,
                emb_k,
                temperature=helper["temperature"],
                weight=helper["loss_weight"],
                return_logits=True,
            )
            if logits is not None:
                self._save_logit_heatmap(logits)
                self.last_heatmap_epoch = self.current_epoch
        else:
            loss_attr = multi_view_info_nce(
                emb_q,
                emb_k,
                temperature=helper["temperature"],
                weight=helper["loss_weight"],
            )
        return loss_attr

    def _save_logit_heatmap(self, logits):
        import matplotlib
        import torch.nn.functional as F

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        out_dir = self.heatmap_dir or "heatmaps"
        if not os.path.isabs(out_dir):
            out_dir = os.path.join(self.all_conf.path.logs, out_dir)
        os.makedirs(out_dir, exist_ok=True)

        step = int(self._batch_idx or 0)
        self.heatmap_counter += 1

        # Compute logits statistics for diagnostics
        logits_cpu = logits.detach().float().cpu().numpy()
        b = getattr(self.all_conf.training, "batch_size", 128)
        v = getattr(self.all_conf.attrib, "num_views", 2)
        bv = b * v

        # Identify positive and negative positions (same pattern as loss.py)
        sample_ids = torch.arange(b).repeat_interleave(v)
        view_ids = torch.arange(v).repeat(b)
        same_sample = sample_ids.unsqueeze(1) == sample_ids.unsqueeze(0)
        same_view = view_ids.unsqueeze(1) == view_ids.unsqueeze(0)
        pos_mask = (same_sample & ~same_view).numpy()

        pos_logits = logits_cpu[pos_mask] if pos_mask.any() else np.array([])
        neg_logits = logits_cpu[~pos_mask & ~(same_sample & same_view).numpy()] if (~pos_mask).any() else np.array([])

        # Log statistics
        self.fabric.print(f"Epoch {self.current_epoch} Logits Stats:")
        self.fabric.print(f"  All: min={logits_cpu.min():.4f} max={logits_cpu.max():.4f} mean={logits_cpu.mean():.4f} std={logits_cpu.std():.4f}")
        if len(pos_logits) > 0:
            self.fabric.print(f"  Pos: min={pos_logits.min():.4f} max={pos_logits.max():.4f} mean={pos_logits.mean():.4f} (count={len(pos_logits)})")
        if len(neg_logits) > 0:
            self.fabric.print(f"  Neg: min={neg_logits.min():.4f} max={neg_logits.max():.4f} mean={neg_logits.mean():.4f} (count={len(neg_logits)})")
        if len(pos_logits) > 0 and len(neg_logits) > 0:
            sep = pos_logits.mean() - neg_logits.mean()
            self.fabric.print(f"  Separation: pos_mean - neg_mean = {sep:.4f}")

        # Visualize with both raw and normalized versions
        fn_base = os.path.join(
            out_dir,
            f"logits_epoch{self.current_epoch:04d}_step{step:06d}_{self.heatmap_counter:04d}",
        )

        fig, axes = plt.subplots(1, 2, figsize=(12, 5))

        # Raw logits
        im1 = axes[0].imshow(logits_cpu, aspect="auto", interpolation="nearest", cmap="RdBu_r")
        axes[0].set_title(f"Raw logits (e{self.current_epoch})")
        fig.colorbar(im1, ax=axes[0], fraction=0.046, pad=0.04)

        # Normalized logits (z-score)
        logits_norm = (logits_cpu - logits_cpu.mean()) / (logits_cpu.std() + 1e-6)
        im2 = axes[1].imshow(logits_norm, aspect="auto", interpolation="nearest", cmap="RdBu_r", vmin=-3, vmax=3)
        axes[1].set_title(f"Normalized logits (e{self.current_epoch})")
        fig.colorbar(im2, ax=axes[1], fraction=0.046, pad=0.04)

        fig.tight_layout()
        fig.savefig(fn_base + ".png", dpi=150)
        plt.close(fig)

    def _select_features(self, outputs, kind):
        attn_pool = self.attrib_helper.get("attn_pool") if self.attrib_helper else None
        combine = getattr(self.attrib_helper.get("conf_attrib"), 'residual_combine', 'cat') if self.attrib_helper else 'cat'
        return outputs_to_features(outputs, kind, attn_pool=attn_pool, combine=combine)

    ###########################################################################

    def _print_losses(self, logdict, frequency=0.65, force=False):
        if self.fabric.is_global_zero:
            new_time = print_utils.get_time_base(frequency)
            if force or new_time != self.current_time:
                losses = logdict.get("l_main")
                extra = ""
                keys = logdict.get()
                if "l_attr" in keys:
                    attr = logdict.get("l_attr")
                    extra = f", A*={attr[-1]:.3f}, A={attr.mean():.3f}"
                self.fabric.print(
                    f" [L*={losses[-1]:.3f}, L={losses.mean():.3f}{extra}] ", end="\r"
                )
                self.current_time = new_time

    @torch.inference_mode()
    def _checkpointing(self, epoch, cost, is_best=False):
        state = pytorch_utils.create_state(
            model=self.model,
            ema=self.ema,
            optim=self.optim,
            sched=self.sched,
            conf=self.all_conf,
            epoch=epoch + 1,
            cost=cost,
        )
        fn_last, fn_best, fn_epoch = get_checkpoint_names(self.all_conf.path.logs)
        self.fabric.save(fn_last, state)
        if is_best:
            self.fabric.save(fn_best, state)
        if self.attrib_helper is not None and self.attrib_helper["model"] is not None:
            fn_attr = os.path.join(self.all_conf.path.logs, "attrib_model.pt")
            fn_attr_best = os.path.join(self.all_conf.path.logs, "attrib_model_best.pt")
            attr_state = {
                "model": self.attrib_helper["model"].state_dict(),
                "epoch": epoch + 1,
            }
            if self.attrib_helper.get("attn_pool") is not None:
                attr_state["attn_pool"] = self.attrib_helper["attn_pool"].state_dict()
            self.fabric.save(fn_attr, attr_state)
            if is_best:
                self.fabric.save(fn_attr_best, attr_state)
        if (
            self.conf.checkpoint_mult_epoch is not None
            and (epoch + 1) % self.conf.checkpoint_mult_epoch == 0
        ):
            sepoch = str(epoch + 1).zfill(len(str(self.conf.num_epochs)))
            fn = fn_epoch.replace("$epoch$", "epoch-" + sepoch)
            self.fabric.save(fn, state)  # periodic


###############################################################################
