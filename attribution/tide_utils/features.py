import torch

from attribution.tide_utils.models import spatial_average_pool


def sample_sigma_and_noise(model, x):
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


def combine_residuals(residual_dict, attn_pool=None, combine="cat"):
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
    if combine == "add":
        return torch.stack(pooled, dim=0).sum(dim=0)
    return torch.cat(pooled, dim=1)


def outputs_to_features(outputs, kind, attn_pool=None, combine="cat"):
    if kind == "denoised":
        return outputs["denoised"]
    if kind == "pred_noise":
        return outputs["pred_noise"]
    if kind == "residual":
        return combine_residuals(outputs.get("residual", {}), attn_pool=attn_pool, combine=combine)
    raise ValueError(f"Unknown feature kind: {kind}")
