import sys, os, argparse
import numpy as np
from tqdm import tqdm
import torch
import torch.nn.functional as F

sys.path.append(os.getcwd())
from attribution.attrib_utils import (
    print_param_info,
    GenDataset,
    count_parameters,
)
from trak.projectors import ProjectionType, CudaProjector, BasicProjector
from torch.func import vmap, grad

os.environ["CUDA_LAUNCH_BLOCKING"] = "1"

FORCE_ALL_CALCS = True

import trak
trak.test_install(use_fast_jl=True)

# Checking fast-jl installation to make sure CudaProjector gives non-zero outputs
# print(torch.__version__, torch.version.cuda)

print(
    "Testing if fast-jl installation is correct, we expect non-zero outputs from CudaProjector"
)
x = torch.randn(2, 1024, device="cuda", dtype=torch.float32)
print("Input to projector: ", x)
p = CudaProjector(
    grad_dim=1024,
    proj_dim=512,
    device="cuda",
    seed=0,
    proj_type=ProjectionType.normal,
    max_batch_size=8,
)
print("Output from projector: ", p.project(x, model_id=0))
del p, x

class Attributor(object):

    def __init__(
        self,
        conf,
        fabric,
        model,
        method_path,
        device="cuda",
        batch_size=32,  # 8 for COCO
        num_workers=8,
        proj_dim=32768,  # faster when using 4096 dims for COCO
    ):
        self.conf = conf
        self.fabric = fabric
        self.model = model
        self.method_path = method_path
        self.device = device
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.proj_dim = proj_dim
        if conf.data.name == "cifar2":  # not sure
            self.loss_time_samples = 10
            self.lamb = 100
        elif conf.data.name == "cifar10":  # tuned
            self.loss_time_samples = 100
            self.lamb = 100
        elif conf.data.name == "celeba":  # tuning this now
            self.loss_time_samples = 100
            self.lamb = 5000
            self.batch_size = 16
        elif conf.data.name == "coco":
            self.loss_time_samples = 100
            self.lamb = 5000
            self.batch_size = 8
        else:
            self.loss_time_samples = 10
            self.lamb = 100

    def run(
        self,
        dl_train,
        samp_gen_attrib_x,
        samp_gen_attrib_y,
        extra,
        top_k_attrib,
    ):

        self.model.to(self.device)
        self.model.eval()
        print(f"DAS started on {self.device}")

        ds_train = dl_train.dataset
        dl_train = torch.utils.data.DataLoader(
            ds_train,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers,
            drop_last=False,
            persistent_workers=False,
            pin_memory=True,
        )
        dl_train = self.fabric.setup_dataloaders(dl_train)

        ds_gen = GenDataset(
            samp_gen_attrib_x, samp_gen_attrib_y
        )  # Note now images are normalized as after the data loader
        dl_gen = torch.utils.data.DataLoader(
            ds_gen, batch_size=self.batch_size, shuffle=False
        )

        print("Model parameters: ", count_parameters(self.model))

        projector = CudaProjector(
            grad_dim=count_parameters(self.model),
            proj_dim=self.proj_dim,
            seed=42,
            proj_type=ProjectionType.normal,  # ProjectionType.rademacher,
            # block_size=20,  # useful for BasicProjector
            device=self.device,
            # use_half_precision=False,
            max_batch_size=32,
        )  # should be 8 or 16 or 32
        step_indices = torch.arange(self.loss_time_samples, device=self.device)
        sigma_max = self.conf.model.sampler.sigma_max
        sigma_min = self.conf.model.sampler.sigma_min
        rho = self.conf.model.sampler.rho

        timesteps = torch.tensor(
            (
                sigma_max ** (1 / rho)
                + step_indices
                / (self.loss_time_samples - 1)
                * (sigma_min ** (1 / rho) - sigma_max ** (1 / rho))
            )
            ** rho
        )
        print("Sigma values for computing loss: ", timesteps.tolist())

        # Computing loss for training set
        error_train = self.get_train_loss(dl_train, timesteps)
        error_train = self.load_error(error_train)
        
        # for training set
        train_grad_path = os.path.join(self.method_path, "das_train_grads.npy")
        if FORCE_ALL_CALCS or not os.path.exists(train_grad_path):
            self.fabric.print("Computing gradients for training set")
            train_dstore_keys = np.memmap(
                train_grad_path,
                dtype=np.float32,
                mode="w+",
                shape=(len(ds_train), self.proj_dim),
            )
            self.train_idx = self.get_grads(
                dl_train, timesteps, projector, train_dstore_keys, return_idx=True
            )
        else:
            self.fabric.print("Loading gradients previously computed for training set")
            train_dstore_keys = np.memmap(
                train_grad_path,
                dtype=np.float32,
                mode="r",
                shape=(len(ds_train), self.proj_dim),
            )
            self.train_idx = self.get_all_idx(dl_train)

        # for generation attrib set
        gen_grad_path = os.path.join(self.method_path, "das_gen_grads.npy")
        self.fabric.print("Computing gradients for attrib set")
        gen_dstore_keys = np.memmap(
            gen_grad_path,
            dtype=np.float32,
            mode="w+",
            shape=(len(ds_gen), self.proj_dim),
        )
        self.get_grads(dl_gen, timesteps, projector, gen_dstore_keys)

        train_dstore_keys = torch.from_numpy(train_dstore_keys).to(self.device)
        gen_dstore_keys = torch.from_numpy(gen_dstore_keys).to(self.device)

        del projector
        torch.cuda.empty_cache()

        with torch.no_grad():
            kernel = get_A_B(train_dstore_keys.T, train_dstore_keys)
            kernel = move_to_cpu_and_free_gpu(kernel)
            print("Kernel shape: ",kernel.shape)

            kernel_ = get_A_inv(kernel, self.lamb)
            kernel_ = move_to_cpu_and_free_gpu(kernel_)

            features = get_A_B(train_dstore_keys, kernel_)
            features = move_to_cpu_and_free_gpu(features)

            scores = get_A_B(gen_dstore_keys, features.T)
            scores = move_to_cpu_and_free_gpu(scores)

            scores = scores * error_train  # DAS1 implementation
        
        scores = torch.tensor(scores)
        print("Scores: ", scores.shape)  # torch.Size([100, 50000])

        ids = torch.argsort(scores, dim=-1, descending=True)
        ids = ids[:, :top_k_attrib]
        ret_idx = []
        for i in range(len(ids)):
            ret_idx.append(self.train_idx[ids[i]])
        ret_idx = torch.stack(ret_idx, dim=0)
        return ret_idx


    def get_train_loss(self, dataloader, timesteps):

        with torch.no_grad():
            batch_loss_list = [] 
            for step, batch in tqdm(enumerate(dataloader), total=len(dataloader), desc="Computing loss on training set"):

                torch.cuda.empty_cache()
                if len(batch) == 2:
                    idx, x = batch
                    y = None
                elif len(batch) >= 3:
                    idx, x, y = batch[:3]
                else:
                    raise NotImplementedError
                
                bsz = x.shape[0]

                # Compute losses across for selected timesteps
                time_loss_list = []

                for index_t, t in enumerate(timesteps):
                    tsteps = torch.tensor([t]*bsz, device=self.device)
                    tsteps = tsteps.long()

                    noise_seed = 0 + index_t
                    generator = torch.Generator(device='cuda')
                    generator.manual_seed(noise_seed)

                    # Sample a random sigma for each image
                    tsteps = tsteps.view(-1, 1, 1, 1)
                    noise = tsteps * torch.randn(x.shape, device=x.device, dtype=x.dtype, generator=generator)
                    noisy_x = x+noise

                    # Compute loss
                    model_pred = self.model(noisy_x, tsteps.view(-1), y)
                    loss = F.mse_loss(model_pred.float(), x.float(), reduction="none")
                    # Average over spatial dimensions, keep batch dimension
                    loss = loss.mean(dim=list(range(1, len(loss.shape))))
                    time_loss_list.append(loss.detach().cpu().numpy())

                batch_loss_list.append(time_loss_list)

        return batch_loss_list



    def get_grads(self, dataloader, timesteps, projector, dstore_keys, return_idx=False):

        params = {k: v.detach() for k, v in self.model.named_parameters()}  # if v.requires_grad==True}
        buffers = {k: v.detach() for k, v in self.model.named_buffers()}  # if v.requires_grad==True}

        # delattr(F, "scaled_dot_product_attention") # 很重要！！！！  
        # print(hasattr(F, "scaled_dot_product_attention"))

        def compute_f(
                params, 
                buffers, 
                sigma,
                noisy_x, 
                y
            ):
            y = y.unsqueeze(0)
            noisy_x = noisy_x.unsqueeze(0)
            # sigma = sigma.unsqueeze(0)
            predictions = torch.func.functional_call(
                self.model, (params, buffers), args=(noisy_x, sigma.view(-1), y)
            )
            
            f = predictions.float().reshape(1, -1).mean()
            return f

        ft_compute_grad = grad(compute_f)
        ft_compute_sample_grad = vmap(
            ft_compute_grad,
            in_dims=(None, None, 0, 0, 0),
            randomness="different",  # not working with default value 'error' which the original code uses
        )
        
        with torch.no_grad():
            all_idx = []
            for step, batch in tqdm(
                enumerate(dataloader),
                total=len(dataloader),
                desc="Computing projected gradients",
            ):

                torch.cuda.empty_cache()
                if len(batch) == 2:
                    idx, x = batch
                    y = None
                elif len(batch) >= 3:
                    idx, x, y = batch[:3]
                else:
                    raise NotImplementedError
                
                bsz = x.shape[0]
                all_idx.append(idx)

                for index_t, t in enumerate(timesteps):
                    tsteps = torch.tensor([t] * bsz, device=self.device)
                    tsteps = tsteps.long()

                    noise_seed = 0 + index_t
                    generator = torch.Generator(device='cuda')
                    generator.manual_seed(noise_seed)

                    # Sample a random sigma for each image
                    tsteps = tsteps.view(-1, 1, 1, 1)
                    noise = tsteps * torch.randn(
                        x.shape, device=x.device, dtype=x.dtype, generator=generator
                    )
                    noisy_x = x + noise

                    ft_per_sample_grads = ft_compute_sample_grad(
                        params, buffers, tsteps, noisy_x, y
                    )
                    ft_per_sample_grads = vectorize_and_ignore_buffers(
                        list(ft_per_sample_grads.values())
                    )

                    grad_norms = torch.norm(ft_per_sample_grads, dim=-1, keepdim=True)
                    normalized_ft_per_sample_grads = ft_per_sample_grads / (grad_norms + 1e-8)

                    if index_t==0:
                        emb = normalized_ft_per_sample_grads
                    else:
                        emb += normalized_ft_per_sample_grads

                emb = emb / self.loss_time_samples
                # print(emb.shape)

                emb = projector.project(emb, model_id=0)
                # print(emb)

                dstore_keys[step * self.batch_size : step * self.batch_size + bsz] = emb.detach().cpu().numpy()
                
                # Ensures data is on disk now
                dstore_keys.flush()

                del emb
                del ft_per_sample_grads


        if return_idx:
            all_idx = torch.cat(all_idx, dim=0)
            print(all_idx.shape)
            return all_idx


    def get_all_idx(self, dataloader):

        with torch.no_grad():
            all_idx = []
            for step, batch in tqdm(
                enumerate(dataloader), total=len(dataloader), desc="Obtaining indexes"
            ):

                torch.cuda.empty_cache()
                if len(batch) == 2:
                    idx, x = batch
                    y = None
                elif len(batch) >= 3:
                    idx, x, y = batch[:3]
                else:
                    raise NotImplementedError
                
                all_idx.append(idx)

            all_idx = torch.cat(all_idx, dim=0)
            print(all_idx.shape)
            return all_idx


    def load_error(self, error_train):
    
        error_train = np.concatenate(error_train, axis=-1)
        error_train = np.swapaxes(error_train, 0, 1)
        error_train = np.sqrt(error_train)
        
        # mean
        error_train_norm = np.linalg.norm(error_train, axis=-1, keepdims=True)
        error_train = error_train / (error_train_norm + 1e-8)
        error_train = error_train.mean(axis=-1)
        error_train = torch.from_numpy(error_train)

        self.fabric.print(f"Successfully loaded train error of shape {error_train.shape}")
        return error_train


def move_to_cpu_and_free_gpu(tensor):
    """Move tensor to CPU and free GPU memory"""
    if tensor.is_cuda:
        cpu_tensor = tensor.cpu()
        del tensor
        torch.cuda.empty_cache()
        return cpu_tensor
    return tensor


def get_A_B(A, B, batch_size=5000):
    """ Compute the matrix product of A and B in a batched manner. """
    A_gpu = A.cuda()
    B_gpu = B.cuda()

    blocks = torch.split(A_gpu, split_size_or_sections=batch_size, dim=0)
    result = torch.empty(
        (A_gpu.shape[0], B_gpu.shape[1]), dtype=A_gpu.dtype, device=A_gpu.device
    )

    for i, block in enumerate(blocks):
        start = i * batch_size
        end = min(A_gpu.shape[0], (i + 1) * batch_size)
        result[start:end] = block @ B_gpu

    del A_gpu, B_gpu
    torch.cuda.empty_cache()
    
    return result


def get_A_inv(A, lambda_reg):
    """ Compute the inverse of A. """
    A_gpu = A.cuda()
    A_reg = A_gpu + lambda_reg * torch.eye(
        A_gpu.size(0), dtype=A_gpu.dtype, device=A_gpu.device
    )
    A_inv = torch.linalg.inv(A_reg)

    A_inv /= A_inv.abs().mean()

    del A_gpu, A_reg
    torch.cuda.empty_cache()

    return A_inv


###########################################################


def vectorize_and_ignore_buffers(g):
    """
    gradients are given as a tuple :code:`(grad_w0, grad_w1, ... grad_wp)` where
    :code:`p` is the number of weight matrices. each :code:`grad_wi` has shape
    :code:`[batch_size, ...]` this function flattens :code:`g` to have shape
    :code:`[batch_size, num_params]`.
    """
    # print(g)
    batch_size = len(g[0])
    # print("batch size ", batch_size)
    out = []
    
    for b in range(batch_size):
        out.append(torch.cat([x[b].flatten() for x in g]))
    return torch.stack(out)
