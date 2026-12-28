import math

import torch
import torch.nn as nn

from gemq.quantizers.hessian import inverse_hessian_factor


def _search_factors(x, mcmoe_rules):
    """Select only the search range; retain each solver's arithmetic precision."""
    if mcmoe_rules:
        return torch.cat((
            torch.ones(1, device=x.device, dtype=x.dtype),
            torch.linspace(1.0, 1.1, 51, device=x.device, dtype=x.dtype)[1:],
            torch.linspace(1.0, 0.9, 51, device=x.device, dtype=x.dtype)[1:],
        ))
    return [1 - index / 100 for index in range(80)]


class MCMoeGPTQWeightQuantizer(nn.Module):
    """GPTQ with the configured grid precision and MC-MoE rules."""

    def __init__(
        self, x, name="", nbits=4, blocksize=128, percdamp=0.01,
        groupsize=-1, actorder=False, static_groups=False, mse=True, mcmoe_rules=False, grid_dtype=torch.float32,
    ):
        super().__init__()

        if actorder or static_groups:
            raise ValueError("GEMQ does not implement actorder or static_groups")
        if blocksize < 1 or groupsize == 0 or groupsize < -1:
            raise ValueError("GPTQ blocksize must be positive and groupsize must be positive or -1")
        if not isinstance(mse, bool):
            raise ValueError("GPTQ mse must be boolean")
        self.grid_dtype = grid_dtype
        self.name = name
        self.nbits = nbits
        self.groupsize = groupsize
        if self.groupsize <= 0:
            raise ValueError("MC-MoE parameter precision requires groupsize > 0")

        self.blocksize = blocksize
        self.percdamp = percdamp
        self.actorder = actorder
        self.static_groups = static_groups
        if not isinstance(mcmoe_rules, bool):
            raise ValueError("mcmoe_rules must be boolean")
        self.mcmoe_rules = mcmoe_rules
        self.mse = mse

        # init
        self.rows = x.shape[0]     # N_filters
        self.columns = x.shape[1]  # N_feat_dim
        self.W = x.clone()
        self.H = torch.zeros((self.columns, self.columns), device=x.device, dtype=torch.float32)
        self.nsamples = 0

        if self.groupsize <= 0 or self.columns % self.groupsize:
            raise ValueError(f"Groupsize ({self.groupsize}) must divide feature dimension ({self.columns})")

    def add_batch(self, inp, *, window_count=None):
        """
        Update Hessian matrix with the input tensor (a batch of sequences).
        """
        # inp (attn): (bsz, num_seq, num_dim)
        # inp (fc):   (bsz*num_seq, num_dim)
        if len(inp.shape) == 2:
            inp = inp.unsqueeze(0)
        # Routed inputs flatten the token axis and may skip whole windows.
        bsz = inp.shape[0] if window_count is None else window_count

        inp = inp.reshape(-1, inp.shape[-1])  # (bsz*num_seq, num_dim)
        inp = inp.t()  # (num_dim, bsz*num_seq)

        self.H *= self.nsamples / (self.nsamples + bsz)
        self.nsamples += bsz
        
        inp = math.sqrt(2. / self.nsamples) * inp.float()
        self.H += inp.matmul(inp.t())  # (num_dim, num_dim)

    def find_params(self, x, *, batched=False):
        """
        Find quantization parameters (scales zero-points, and max_int) for a tensor.
        """
        x = x.to(self.grid_dtype)

        max_int = 2 ** self.nbits - 1
        if max_int == 1:
            scales = torch.mean(torch.abs(x), dim=1, keepdim=True) * 2
            zeros = 0.5 * torch.ones_like(scales)
            return scales, zeros, max_int

        tmp = torch.zeros(x.shape[0], 1, dtype=x.dtype, device=x.device)  # (N_filter,1)
        min_val = torch.minimum(x.amin(dim=1, keepdim=True), tmp)  # (N_filter,1)
        max_val = torch.maximum(x.amax(dim=1, keepdim=True), tmp)  # (N_filter,1)
        
        empty = (min_val == 0) & (max_val == 0)
        min_val[empty] = -1
        max_val[empty] = +1

        scales = (max_val - min_val) / max_int  # (N_filter,1)
        zeros = -min_val / scales  # (N_filter,1)

        if self.mse:
            norm = 2.4

            best = torch.full([x.shape[0]], float("inf"), device=x.device, dtype=x.dtype)
            factors = _search_factors(x, self.mcmoe_rules)
            if batched:
                from gemq.quantizers.accelerated import batched_grid
                scales, zeros, max_int = batched_grid(
                    x, min_val, max_val, max_int, factors, scales, zeros
                )
                scales[empty] = 1
                zeros[empty] = 0
                return scales, zeros, max_int
            for p in factors:
                minv = p * min_val
                maxv = p * max_val

                tmp_scales = (maxv - minv) / max_int
                tmp_zeros = -minv / tmp_scales

                q = self.quantize_vector(x, tmp_scales, tmp_zeros, max_int)
                q = tmp_scales * (q - tmp_zeros)

                q -= x
                q.abs_()
                q.pow_(norm)
                err = torch.sum(q, 1)

                tmp = err < best
                best = torch.where(tmp, err, best)
                scales = torch.where(tmp.unsqueeze(1), tmp_scales, scales)
                zeros = torch.where(tmp.unsqueeze(1), tmp_zeros, zeros)

        empty = (x == 0).all(dim=1)
        scales[empty] = 1
        zeros[empty] = 0
        return scales, zeros, max_int

    @staticmethod
    def quantize_vector(x, scales, zeros, max_int):
        """
        Quantize a tensor using the given quantization parameteres.
        """
        # quantize
        if max_int == 1:
            x = torch.where(x >= 0, 1, -1)
            x = x / 2 + 0.5
        else:
            x = torch.clamp(torch.round(x / scales + zeros), 0, max_int)

        return x

    def quantize(self):
        """
        Perform GPTQ quantization for the weight tensor.
        """
        device = self.W.device

        if self.nbits == 0:
            num_groups = self.W.numel() // self.groupsize if self.groupsize > 0 else self.W.shape[0]
            Q = torch.zeros_like(self.W).reshape(num_groups, -1)
            scales = torch.ones(num_groups, 1, dtype=self.grid_dtype, device=device)
            zeros = torch.zeros(num_groups, 1, dtype=self.grid_dtype, device=device)
            return Q, scales, zeros
        

        W = self.W.float()  # (n_fltd, n_dim)
        H = self.H          # (n_dim, n_dim)

        Losses = torch.zeros_like(W)
        Q = torch.zeros_like(W)

        Hinv = inverse_hessian_factor(H, self.percdamp)

        # initialize quantization params (assuming groupsize < 0)
        if self.groupsize <= 0:
            scales, zeros, max_int = self.find_params(W)
        scales_list = []
        zeros_list = []

        for i1 in range(0, self.columns, self.blocksize):
            i2 = min(i1 + self.blocksize, self.columns)
            count = i2 - i1

            W1 = W[:, i1:i2].clone()
            Q1 = torch.zeros_like(W1)
            Err1 = torch.zeros_like(W1)
            Losses1 = torch.zeros_like(W1)
            Hinv1 = Hinv[i1:i2, i1:i2]

            for i in range(count):
                w = W1[:, i]
                d = Hinv1[i, i]

                if self.groupsize > 0:
                    # update quantization params for a new group
                    if (i1 + i) % self.groupsize == 0:
                        scales, zeros, max_int = self.find_params(W[:, (i1 + i):(i1 + i + self.groupsize)])
                        scales_list.append(scales)
                        zeros_list.append(zeros)

                q = self.quantize_vector(w.unsqueeze(1), scales, zeros, max_int)
                qr = (q.float() - zeros) * scales  # Keep GPTQ feedback in the working precision.

                q = q.flatten()
                qr = qr.flatten()

                Q1[:, i] = q
                Losses1[:, i] = (w - qr) ** 2 / d ** 2
                err1 = (w - qr) / d
                
                if not self.mcmoe_rules or self.nbits > 3:
                    W1[:, i:] -= err1.unsqueeze(1).matmul(Hinv1[i, i:].unsqueeze(0))

                Err1[:, i] = err1
            
            Q[:, i1:i2] = Q1
            Losses[:, i1:i2] = Losses1 / 2

            W[:, i2:] -= Err1.matmul(Hinv[i1:i2, i2:])

        Q = Q.to(self.W.dtype)
        scales = torch.cat(scales_list, dim=1)  # (N_filter, N_group)
        zeros = torch.cat(zeros_list, dim=1)  # (N_filter, N_group)

        # reformat
        Q = Q.reshape(-1, self.groupsize) # (N_group, groupsize)
        scales = scales.reshape(-1, 1)    # (N_group, 1)
        zeros = zeros.reshape(-1, 1)      # (N_group, 1)

        return Q, scales, zeros

    def dequantize(self, Q, scales, zeros):
        """
        Dequantize a quantized tensor using the given quantization parameters.
        """
        return ((Q.float() - zeros.float()) * scales.float()).to(self.W.dtype)


class GPTQWeightQuantizer(nn.Module):
    """Aligned floating-zero GPTQ with model-specific grid precision."""

    def __init__(
        self, x, name="", nbits=4, blocksize=128, percdamp=0.01,
        groupsize=-1, actorder=False, static_groups=False, mse=True, mcmoe_rules=False, grid_dtype=torch.float32,
    ):
        super().__init__()

        if actorder or static_groups:
            raise ValueError("GEMQ does not implement actorder or static_groups")
        if blocksize < 1 or groupsize == 0 or groupsize < -1:
            raise ValueError("GPTQ blocksize must be positive and groupsize must be positive or -1")
        if not isinstance(mse, bool):
            raise ValueError("GPTQ mse must be boolean")
        self.grid_dtype = grid_dtype
        self.name = name
        self.nbits = nbits
        self.groupsize = groupsize

        self.blocksize = blocksize
        self.percdamp = percdamp
        self.actorder = actorder
        self.static_groups = static_groups
        if not isinstance(mcmoe_rules, bool):
            raise ValueError("mcmoe_rules must be boolean")
        self.mcmoe_rules = mcmoe_rules
        self.mse = mse

        # init
        self.rows = x.shape[0]     # N_filters
        self.columns = x.shape[1]  # N_feat_dim
        self.W = x.clone()
        self.H = torch.zeros((self.columns, self.columns), device=x.device, dtype=torch.float32)
        self.nsamples = 0

    def add_batch(self, inp, *, window_count=None):
        """
        Update Hessian matrix with the input tensor (a batch of sequences).
        """
        # inp (attn): (bsz, num_seq, num_dim)
        # inp (fc):   (bsz*num_seq, num_dim)
        if len(inp.shape) == 2:
            inp = inp.unsqueeze(0)
        # Routed inputs flatten the token axis and may skip whole windows.
        bsz = inp.shape[0] if window_count is None else window_count

        inp = inp.reshape(-1, inp.shape[-1])  # (bsz*num_seq, num_dim)
        inp = inp.t()  # (num_dim, bsz*num_seq)

        if torch.isnan(inp).any():
            raise ValueError(self.nsamples, "NaN detected in inp.")

        self.H *= self.nsamples / (self.nsamples + bsz)
        self.nsamples += bsz

        inp = math.sqrt(2. / self.nsamples) * inp.float()
        self.H += inp.matmul(inp.t())  # (num_dim, num_dim)

    def find_params(self, x, *, batched=False):
        """
        Find quantization parameters (scales zero-points, and max_int) for a tensor.
        """
        x = x.to(self.grid_dtype)
        max_int = 2 ** self.nbits - 1
        if max_int == 1:
            scales = torch.mean(torch.abs(x), dim=1, keepdim=True) * 2
            zeros = 0.5 * torch.ones_like(scales)
            return scales, zeros, max_int

        tmp = torch.zeros(x.shape[0], 1, device=x.device, dtype=x.dtype)  # (N_filter,1)
        min_val = torch.minimum(x.amin(dim=1, keepdim=True), tmp)  # (N_filter,1)
        max_val = torch.maximum(x.amax(dim=1, keepdim=True), tmp)  # (N_filter,1)
        
        empty = (min_val == 0) & (max_val == 0)
        min_val[empty] = -1
        max_val[empty] =  1

        scales = (max_val - min_val).clamp(min=1e-5) / max_int  # (N_filter,1)
        zeros = -min_val / scales  # (N_filter,1)

        if self.mse:
            grid = 100
            maxshrink = 0.8
            norm = 2.4

            best = torch.full([x.shape[0]], float("inf"), device=x.device, dtype=x.dtype)
            factors = _search_factors(x, self.mcmoe_rules)
            if batched:
                from gemq.quantizers.accelerated import batched_grid
                scales, zeros, max_int = batched_grid(
                    x, min_val, max_val, max_int, factors, scales, zeros
                )
                scales[empty] = 1
                zeros[empty] = 0
                return scales, zeros, max_int
            for p in factors:
                minv = p * min_val
                maxv = p * max_val

                tmp_scales = (maxv - minv) / max_int
                tmp_zeros = -minv / tmp_scales

                q = self.quantize_vector(x, tmp_scales, tmp_zeros, max_int)
                q = (q - tmp_zeros) * tmp_scales # dequantize

                q -= x
                q.abs_()
                q.pow_(norm)
                err = torch.sum(q, 1)

                tmp = err < best
                best = torch.where(tmp, err, best)
                scales = torch.where(tmp.unsqueeze(1), tmp_scales, scales)
                zeros = torch.where(tmp.unsqueeze(1), tmp_zeros, zeros)

        empty = (x == 0).all(dim=1)
        scales[empty] = 1
        zeros[empty] = 0
        return scales, zeros, max_int

    @staticmethod
    def quantize_vector(x, scales, zeros, max_int):
        """
        Quantize a tensor using the given quantization parameteres.
        """
        # quantize
        if max_int == 1:
            x = torch.where(x >= 0, 1, 0)
        else:
            x = torch.clamp(torch.round(x / scales + zeros), 0, max_int)

        return x

    def quantize(self):
        """
        Perform GPTQ quantization for the weight tensor.
        """
        device = self.W.device

        if self.nbits == 0:
            num_groups = self.W.numel() // self.groupsize if self.groupsize > 0 else self.W.shape[0]
            Q = torch.zeros_like(self.W).reshape(num_groups, -1)
            scales = torch.ones(num_groups, 1, dtype=self.grid_dtype, device=device)
            zeros = torch.zeros(num_groups, 1, dtype=self.grid_dtype, device=device)
            return Q, scales, zeros
        
        
        W = self.W.float()  # (n_fltd, n_dim)
        H = self.H          # (n_dim, n_dim)
        Losses = torch.zeros_like(W)
        Q = torch.zeros_like(W)

        Hinv = inverse_hessian_factor(H, self.percdamp)

        # initialize quantization params (assuming groupsize < 0)
        if self.groupsize <= 0:
            scales, zeros, max_int = self.find_params(W)
        scales_list = []
        zeros_list = []

        for i1 in range(0, self.columns, self.blocksize):
            i2 = min(i1 + self.blocksize, self.columns)
            count = i2 - i1

            W1 = W[:, i1:i2].clone()
            Q1 = torch.zeros_like(W1)
            Err1 = torch.zeros_like(W1)
            Losses1 = torch.zeros_like(W1)
            Hinv1 = Hinv[i1:i2, i1:i2]

            for i in range(count):
                w = W1[:, i]
                d = Hinv1[i, i]

                if self.groupsize > 0:
                    # update quantization params for a new group
                    if (i1 + i) % self.groupsize == 0:
                        scales, zeros, max_int = self.find_params(W[:, (i1 + i):(i1 + i + self.groupsize)])
                        scales_list.append(scales)
                        zeros_list.append(zeros)

                q = self.quantize_vector(w.unsqueeze(1), scales, zeros, max_int)
                qr = (q.float() - zeros) * scales  # Keep GPTQ feedback in the working precision.

                q = q.flatten()
                qr = qr.flatten()

                Q1[:, i] = q
                Losses1[:, i] = (w - qr) ** 2 / d ** 2
                err1 = (w - qr) / d
                if not self.mcmoe_rules or self.nbits > 3:
                    W1[:, i:] -= err1.unsqueeze(1).matmul(Hinv1[i, i:].unsqueeze(0))
                Err1[:, i] = err1

            Q[:, i1:i2] = Q1
            Losses[:, i1:i2] = Losses1 / 2

            W[:, i2:] -= Err1.matmul(Hinv[i1:i2, i2:])

        if self.groupsize != -1:
            scales = torch.cat(scales_list, dim=1)  # (N_filter, N_group)
            zeros = torch.cat(zeros_list, dim=1)  # (N_filter, N_group)

            # reformat
            Q = Q.reshape(-1, self.groupsize) # (N_group, groupsize)
            scales = scales.reshape(-1, 1)    # (N_group, 1)
            zeros = zeros.reshape(-1, 1)      # (N_group, 1)

        Q = Q.to(self.W.dtype)

        return Q, scales, zeros

    def dequantize(self, Q, scales, zeros):
        """
        Dequantize a quantized tensor using the given quantization parameters.
        """
        return ((Q.float() - zeros.float()) * scales.float()).to(self.W.dtype)
