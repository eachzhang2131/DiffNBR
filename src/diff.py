
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import math

from step_sample import LossSecondMomentResampler

def betas_for_alpha_bar(num_diffusion_timesteps, alpha_bar, max_beta=0.999):
    """
    Create a beta schedule that discretizes the given alpha_t_bar function, which defines the cumulative product of (1-beta) over time from t = [0,1].
    :param num_diffusion_timesteps: the number of betas to produce.
    :param alpha_bar: a lambda that takes an argument t from 0 to 1 and produces the cumulative product of (1-beta) up to that part of the diffusion process.
    :param max_beta: the maximum beta to use; use values lower than 1 to prevent singularities.
    """
    betas = []
    for i in range(num_diffusion_timesteps):  ## 2000
        t1 = i / num_diffusion_timesteps
        t2 = (i + 1) / num_diffusion_timesteps
        betas.append(min(1 - alpha_bar(t2) / alpha_bar(t1), max_beta))
    return np.array(betas)


def betas_for_alpha_bar_left(num_diffusion_timesteps, alpha_bar, max_beta=0.999):
    """
    Create a beta schedule that discretizes the given alpha_t_bar function, but shifts towards left interval starting from 0
    which defines the cumulative product of (1-beta) over time from t = [0,1].

    :param num_diffusion_timesteps: the number of betas to produce.
    :param alpha_bar: a lambda that takes an argument t from 0 to 1 and
                      produces the cumulative product of (1-beta) up to that
                      part of the diffusion process.
    :param max_beta: the maximum beta to use; use values lower than 1 to
                     prevent singularities.
    """
    betas = []
    betas.append(min(1-alpha_bar(0), max_beta))
    for i in range(num_diffusion_timesteps-1):
        t1 = i / num_diffusion_timesteps
        t2 = (i + 1) / num_diffusion_timesteps
        betas.append(min(1 - alpha_bar(t2) / alpha_bar(t1), max_beta))
    return np.array(betas)

def loss_diffu_ce(x_0_predict, target_items):
    '''
    args:
        x_0_predict: torch.Tensor, [batch, hidden_size]
        target_items: torch.Tensor, [batch, num_items]
    return:
        loss: torch.Tensor, [batch]
    '''

class SlidingWindowFusion(nn.Module):
    def __init__(self, embed_dim, ctx):
        """
        :param embed_dim: hidden_size
        :param ctx: default=3
        """
        super(SlidingWindowFusion, self).__init__()
        self.ctx = ctx
        self.conv = nn.Conv1d(in_channels=embed_dim, out_channels=embed_dim, kernel_size=ctx, padding=ctx//2, groups=embed_dim)
        self.activation = nn.ReLU()

    def forward(self, basket_embs, mask):
        """
        :param basket_embs: [batch, L, hidden_size]
        :param mask: [batch, L], 0 for padding, 1 for real value
        """
        batch, L, hidden_size = basket_embs.size()
        basket_embs = basket_embs.transpose(1, 2)  # [batch, hidden_size, L]
        
        fused = self.conv(basket_embs)  # [batch, hidden_size, L]
        fused = self.activation(fused)
        
        fused = fused.transpose(1, 2)  # [batch, L, hidden_size]
        
        mask = mask.unsqueeze(-1)  # [batch, L, 1]
        fused = fused * mask
        
        return fused


class LayerNorm(nn.Module):
    def __init__(self, hidden_size, eps=1e-12):
        """Construct a layernorm module in the TF style (epsilon inside the square root).
        """
        super(LayerNorm, self).__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.bias = nn.Parameter(torch.zeros(hidden_size))
        self.variance_epsilon = eps

    def forward(self, x):
        u = x.mean(-1, keepdim=True)
        s = (x - u).pow(2).mean(-1, keepdim=True)
        x = (x - u) / torch.sqrt(s + self.variance_epsilon)
        return self.weight * x + self.bias 

class SiLU(nn.Module):
    def forward(self, x):
        return x * torch.sigmoid(x)

class LayerNorm_2(nn.Module):
    def __init__(self, hidden_size, eps=1e-12):
        """Construct a layernorm module in the TF style (epsilon inside the square root).
        """
        super(LayerNorm_2, self).__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.bias = nn.Parameter(torch.zeros(hidden_size))
        self.variance_epsilon = eps

    def forward(self, x):
        u = x.mean(-1, keepdim=True)
        s = (x - u).pow(2).mean(-1, keepdim=True)
        x = (x - u) / torch.sqrt(s + self.variance_epsilon)
        return self.weight * x + self.bias
    
class SublayerConnection(nn.Module):
    """
    A residual connection followed by a layer norm.
    Note for code simplicity the norm is first as opposed to last.
    """

    def __init__(self, hidden_size, dropout):
        super(SublayerConnection, self).__init__()
        self.norm = LayerNorm(hidden_size)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, sublayer):
        "Apply residual connection to any sublayer with the same size."
        return x + self.dropout(sublayer(self.norm(x)))


class PositionwiseFeedForward(nn.Module):
    "Implements FFN equation."

    def __init__(self, hidden_size, dropout=0.1):
        super(PositionwiseFeedForward, self).__init__()
        self.w_1 = nn.Linear(hidden_size, hidden_size*4)
        self.batch_norm1 = nn.BatchNorm1d(hidden_size*4)
        self.activation = nn.PReLU()
        self.w_2 = nn.Linear(hidden_size*4, hidden_size)
        self.batch_norm2 = nn.BatchNorm1d(hidden_size)
        self.dropout = nn.Dropout(dropout)
        self.init_weights()

    def init_weights(self):
        nn.init.xavier_normal_(self.w_1.weight)
        nn.init.xavier_normal_(self.w_2.weight)

    def forward(self, hidden):
        # PReLU
        hidden = self.activation(self.w_1(hidden))
        return self.w_2(self.dropout(hidden))


class MultiHeadedAttention(nn.Module):
    def __init__(self, heads, hidden_size, dropout):
        super().__init__()
        assert hidden_size % heads == 0
        self.size_head = hidden_size // heads
        self.num_heads = heads
        self.linear_layers = nn.ModuleList([nn.Linear(hidden_size, hidden_size) for _ in range(3)])
        self.w_layer = nn.Linear(hidden_size, hidden_size)
        self.dropout = nn.Dropout(p=dropout)
        self.init_weights()

    def init_weights(self):
        nn.init.xavier_normal_(self.w_layer.weight)

    def forward(self, q, k, v, mask=None):
        batch_size = q.shape[0]
        q, k, v = [l(x).view(batch_size, -1, self.num_heads, self.size_head).transpose(1, 2) for l, x in zip(self.linear_layers, (q, k, v))]
        corr = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(q.size(-1))
        
        if mask is not None: # [batch_size, seq_len]
            mask = mask.unsqueeze(1).repeat([1, corr.shape[1], 1]).unsqueeze(-1).repeat([1,1,1,corr.shape[-1]]) # [batch_size, num_heads, seq_len, seq_len]
            corr = corr.masked_fill(mask == 0, -1e4) 
        prob_attn = F.softmax(corr, dim=-1) # [batch_size, num_heads, seq_len, seq_len]
        if self.dropout is not None:
            prob_attn = self.dropout(prob_attn)
        hidden = torch.matmul(prob_attn, v) # [batch_size, num_heads, seq_len, size_head]
        hidden = self.w_layer(hidden.transpose(1, 2).contiguous().view(batch_size, -1, self.num_heads * self.size_head)) # [batch_size, seq_len, hidden_size]
        return hidden


class TransformerBlock(nn.Module):
    def __init__(self, hidden_size, attn_heads, dropout):
        super(TransformerBlock, self).__init__()
        self.attention = MultiHeadedAttention(heads=attn_heads, hidden_size=hidden_size, dropout=dropout)
        self.feed_forward = PositionwiseFeedForward(hidden_size=hidden_size, dropout=dropout)
        self.input_sublayer = SublayerConnection(hidden_size=hidden_size, dropout=dropout)
        self.output_sublayer = SublayerConnection(hidden_size=hidden_size, dropout=dropout)
        self.dropout = nn.Dropout(p=dropout)

    def forward(self, hidden, mask):
        hidden = self.input_sublayer(hidden, lambda _hidden: self.attention.forward(_hidden, _hidden, _hidden, mask=mask))
        hidden = self.output_sublayer(hidden, self.feed_forward)
        return self.dropout(hidden)


class TransformerEncoder(nn.Module):
    def __init__(self, hidden_size, config):
        super(TransformerEncoder, self).__init__()
        self.config = config
        self.hidden_size = hidden_size
        self.heads = config.num_heads
        self.dropout_diff = config.dropout_diff
        self.n_blocks = config.num_blocks
        self.transformer_blocks = nn.ModuleList([TransformerBlock(self.hidden_size, self.heads, self.dropout_diff) for _ in range(self.n_blocks)])

    def forward(self, hidden, mask): # hidden: [batch, L, hidden_size], mask: [batch, L]
        for block in self.transformer_blocks:
            hidden = block(hidden, mask)
        return hidden

class Diffu_xstart(nn.Module):
    def __init__(self, hidden_size, config, if_time_emb):
        super(Diffu_xstart, self).__init__()
        self.hidden_size = hidden_size
        self.config = config
        self.if_time_emb = if_time_emb

        time_embed_dim = self.hidden_size * 4
        self.time_embed = nn.Sequential(nn.Linear(self.hidden_size, time_embed_dim), SiLU(), nn.Linear(time_embed_dim, self.hidden_size))
        self.transformer_encoder = TransformerEncoder(hidden_size, config)
        self.norm_diffu_rep = LayerNorm_2(self.hidden_size)
        self.dropout = nn.Dropout(config.dropout_diff)

        self.sliding_window = SlidingWindowFusion(embed_dim=self.hidden_size, ctx=config.ctx_basket)

    def timestep_embedding(self, timesteps, dim, max_period=10000):
        half = dim // 2
        freqs = torch.exp(-math.log(max_period) * torch.arange(start=0, end=half, dtype=torch.float32) / half).to(device=timesteps.device) # 这一步是为了控制嵌入的最小频率
        args = timesteps[:, None].float() * freqs[None]
        embedding = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
        if dim % 2:
            embedding = torch.cat([embedding, torch.zeros_like(embedding[:, :1])], dim=-1)
        return embedding

    def forward(self, baskets_embs, x_t, t, mask):
        '''
        args:
            basket_embs: torch.Tensor, [batch, L, hidden_size]
            x_t: torch.Tensor, [batch, hidden_size]
            t: torch.Tensor, [batch]
            mask: np.array, [batch, L], 0 for padding, 1 for real value
        return:
            x_0_predict: torch.Tensor, [batch, hidden_size]
            diff_rep_all_t: torch.Tensor, [batch, L, hidden_size]
        '''
        if self.if_time_emb:
            self.time_embed.to(x_t.device)
            emb_t = self.time_embed(self.timestep_embedding(t, self.hidden_size))
            x_t = x_t + emb_t

        lambda_uncertainty = torch.normal(
            mean=torch.full(baskets_embs.shape, self.config.lambda_uncertainty), 
            std=torch.full(baskets_embs.shape, self.config.lambda_uncertainty)
        ).to(x_t.device) # [batch, L, hidden_size]
       

        baskets_embs = self.sliding_window(baskets_embs, mask) # [batch, L, hidden_size]
        
        # Transformer encoder: h_t = Transformer(x_t, mask)
        diff_rep_all_t = self.transformer_encoder(baskets_embs + lambda_uncertainty * x_t.unsqueeze(1), mask) # [batch, L, hidden_size], [batch, L]
        # normalization & dropout
        diff_rep_all_t = self.norm_diffu_rep(self.dropout(diff_rep_all_t)) # [batch, L, hidden_size]
        x_0_predict = diff_rep_all_t[:, -1, :] # [batch, hidden_size]

        return x_0_predict, diff_rep_all_t


class BasketDiffusionLayer(nn.Module):
    def __init__(self, config):
        super(BasketDiffusionLayer, self).__init__()
        self.config = config

        self.diffusion_steps = self.config.diffusion_steps_basket # default 32
        self.noise_schedule = self.config.noise_schedule_basket # default 'trunc_lin'
        betas = self._get_betas(self.noise_schedule, self.diffusion_steps)
        betas = np.array(betas, dtype=np.float32)
        self.betas = betas # [diffusion_steps]
        self.xstart_model = Diffu_xstart(config.h2, config, 1)
        self.loss_ce = nn.CrossEntropyLoss()
        self.num_timesteps = int(self.betas.shape[0])

        assert len(betas.shape) == 1, "betas must be 1-D"
        assert (betas > 0).all() and (betas <= 1).all()
        alphas = 1.0 - self.betas
        self.alphas_cumprod = np.cumprod(alphas, axis=0)
        self.alphas_cumprod_prev = np.append(1.0, self.alphas_cumprod[:-1])
        self.sqrt_alphas_cumprod = np.sqrt(self.alphas_cumprod)
        self.sqrt_one_minus_alphas_cumprod = np.sqrt(1.0 - self.alphas_cumprod)

        # calculations for diffusion q(x_t | x_{t-1}) and others
        self.sqrt_alphas_cumprod = np.sqrt(self.alphas_cumprod)
        self.sqrt_one_minus_alphas_cumprod = np.sqrt(1.0 - self.alphas_cumprod)
        self.log_one_minus_alphas_cumprod = np.log(1.0 - self.alphas_cumprod)
        self.sqrt_recip_alphas_cumprod = np.sqrt(1.0 / self.alphas_cumprod)
        self.sqrt_recipm1_alphas_cumprod = np.sqrt(1.0 / self.alphas_cumprod - 1)

        self.posterior_mean_coef1 = (betas * np.sqrt(self.alphas_cumprod_prev) / (1.0 - self.alphas_cumprod))
        self.posterior_mean_coef2 = ((1.0 - self.alphas_cumprod_prev) * np.sqrt(alphas) / (1.0 - self.alphas_cumprod))
        self.posterior_variance = (betas * (1.0 - self.alphas_cumprod_prev) / (1.0 - self.alphas_cumprod))

        self.rescale_timesteps = self.config.rescale_timesteps # if True, scale timesteps to be in [0, 1000] for compatibility with DDIM.


    def _get_betas(self, schedule_name, num_diffusion_timesteps):
        """
        Get a pre-defined beta schedule for the given name.
        The beta schedule library consists of beta schedules which remain similar in the limit of num_diffusion_timesteps. Beta schedules may be added, but should not be removed or changed once they are committed to maintain backwards compatibility.
        """
        if schedule_name == "linear":
            # Linear schedule from Ho et al, extended to work for any number of
            # diffusion steps.
            scale = 1000 / num_diffusion_timesteps
            beta_start = scale * 0.0001
            beta_end = scale * 0.02
            return np.linspace(beta_start, beta_end, num_diffusion_timesteps, dtype=np.float64)
        elif schedule_name == "cosine":
            return betas_for_alpha_bar(num_diffusion_timesteps, lambda t: math.cos((t + 0.008) / 1.008 * math.pi / 2) ** 2,)
        elif schedule_name == 'sqrt':
            return betas_for_alpha_bar(num_diffusion_timesteps,lambda t: 1-np.sqrt(t + 0.0001),  )
        elif schedule_name == "trunc_cos":
            return betas_for_alpha_bar_left(num_diffusion_timesteps, lambda t: np.cos((t + 0.1) / 1.1 * np.pi / 2) ** 2,)
        elif schedule_name == 'trunc_lin': 
            scale = 1000 / num_diffusion_timesteps 
            beta_start = scale * 0.0001 + 0.01
            beta_end = scale * 0.02 + 0.01
            if beta_end > 1:
                beta_end = scale * 0.001 + 0.01
            return np.linspace(beta_start, beta_end, num_diffusion_timesteps, dtype=np.float64)
        elif schedule_name == 'pw_lin':
            scale = 1000 / num_diffusion_timesteps
            beta_start = scale * 0.0001 + 0.01
            beta_mid = scale * 0.0001  #scale * 0.02
            beta_end = scale * 0.02
            first_part = np.linspace(beta_start, beta_mid, 10, dtype=np.float64)
            second_part = np.linspace(beta_mid, beta_end, num_diffusion_timesteps - 10 , dtype=np.float64)
            return np.concatenate([first_part, second_part])
        else:
            raise NotImplementedError(f"unknown beta schedule: {schedule_name}")

    def _schedule_sampler(self):
        schedule_sampler_name = self.config.schedule_sampler_name
        num_timesteps = int(self.betas.shape[0])

        if schedule_sampler_name == "lossaware":
            return LossSecondMomentResampler(num_timesteps)  
        else:
            raise NotImplementedError(f"unknown schedule sampler: {schedule_sampler_name}")

    def _extract_into_tensor(self, arr, timesteps, broadcast_shape):
        res = torch.from_numpy(arr).to(device=timesteps.device)[timesteps].float()
        while len(res.shape) < len(broadcast_shape):
            res = res[..., None]
        return res.expand(broadcast_shape)

    def _q_sample(self, x_0, t, noise, mask=None):

        assert x_0.shape == noise.shape
        x_t = (
            self._extract_into_tensor(self.sqrt_alphas_cumprod, t, x_0.shape) * x_0
            + self._extract_into_tensor(self.sqrt_one_minus_alphas_cumprod, t, x_0.shape)
            * noise  ## reparameter trick
        )
        
        if mask == None:
            return x_t
        else:
            mask = torch.broadcast_to(mask.unsqueeze(-1), x_0.shape) # [batch, hidden_size]
            return torch.where(mask==0, x_0, x_t) # mask=0, x_t=x_0, mask=1, x_t=x_t
        
    def _scale_timesteps(self, t):
        if self.rescale_timesteps: 
            return t.float() * (1000.0 / self.num_timesteps)
        return t

    def _q_posterior_mean_variance(self, x_start, x_t, t):

        assert x_start.shape == x_t.shape
        posterior_mean = (
            self._extract_into_tensor(self.posterior_mean_coef1, t, x_t.shape) * x_start
            + self._extract_into_tensor(self.posterior_mean_coef2, t, x_t.shape) * x_t
        )  ## \mu_t
        assert (posterior_mean.shape[0] == x_start.shape[0])
        return posterior_mean

    def _p_mean_variance(self, rep_item, x_t, t, mask_seq):
        model_output, _ = self.xstart_model(rep_item, x_t, self._scale_timesteps(t), mask_seq)
        
        x_0 = model_output  ##output predict
        
        model_log_variance = np.log(np.append(self.posterior_variance[1], self.betas[1:]))
        model_log_variance = self._extract_into_tensor(model_log_variance, t, x_t.shape)
        
        model_mean = self._q_posterior_mean_variance(x_start=x_0, x_t=x_t, t=t)  ## x_start: candidante item embedding, x_t: inputseq_embedding + outseq_noise, output x_(t-1) distribution
        return model_mean, model_log_variance

    def _p_sample(self, item_rep, noise_x_t, t, mask_seq):
        model_mean, model_log_variance = self._p_mean_variance(item_rep, noise_x_t, t, mask_seq)
        noise = torch.randn_like(noise_x_t)

        nonzero_mask = ((t != 0).float().view(-1, *([1] * (len(noise_x_t.shape) - 1))))  # no noise when t == 0
        sample_xt = model_mean + nonzero_mask * torch.exp(0.5 * model_log_variance) * noise  ## sample x_{t-1} from the \mu(x_{t-1}) distribution based on the reparameter trick
        return sample_xt

    def _reverse(self, baskets_embs, noise_x_t, mask):
        device = next(self.xstart_model.parameters()).device 
        indices = list(range(self.num_timesteps))[::-1] 
        for i in indices:
            t = torch.tensor([i] * noise_x_t.shape[0], device=device) # [batch]
            with torch.no_grad():
                noise_x_t = self._p_sample(baskets_embs, noise_x_t, t, mask)
        return noise_x_t


    def forward(self, baskets_embs, mask_item, mask_basket, target_emb, isEval=0):
        batch = mask_item.shape[0]
        L = mask_item.shape[1]
        B = mask_item.shape[2]
        h2 = baskets_embs.shape[2]
        # 1. Diffusion
        if not isEval: 
        # 1.1 Noise injection q(x_t | x_0): x_t = sqrt(alpha_t) * x_0 + sqrt(1-alpha_t) * noise
            
            if self.config.if_basket_anisotropic_noise:
                mean = torch.mean(target_emb, dim=1, keepdim=True) # [batch, 1]
                std_dev = torch.std(target_emb, dim=1, keepdim=True) # [batch, 1]
                eps = torch.randn_like(std_dev) # [batch, 1]
                bar_eps = mean + std_dev * eps # [batch, 1]
                noise = torch.sign(mean)*torch.abs(bar_eps) # [batch, 1]
                noise = noise.repeat(1, target_emb.shape[1]) # [batch, hidden_size]
            else:
                std_dev = torch.std(target_emb, dim=1, keepdim=True) # [batch, 1]
                random_eps = torch.rand_like(std_dev)
                noise = torch.multiply(std_dev, random_eps).repeat(1,target_emb.shape[1]) # [batch, h2]
            
            self.schedule_sampler = self._schedule_sampler()
            t, weight = self.schedule_sampler.sample(batch, target_emb.device) # t: [batch], weight: [batch]
            x_t = self._q_sample(target_emb, t, noise) 
            
            x_0_predict, _ = self.xstart_model(baskets_embs, x_t, self._scale_timesteps(t), mask_basket) # x_0_predict: [batch, hidden_size]

        # 2. Reversion
        else: 
            # 2.1 Random gassian noise sample
            noise_x_t = torch.randn_like(target_emb)
            # 2.2 Reverse loop from t to 0
            x_0_predict = self._reverse(baskets_embs, noise_x_t, mask_basket)

        return x_0_predict

class ItemDiffusionLayer(nn.Module):
    def __init__(self, config):
        super(ItemDiffusionLayer, self).__init__()
        self.config = config

        self.diffusion_steps = self.config.diffusion_steps_item # default 32
        self.noise_schedule = self.config.noise_schedule_item # default 'trunc_lin'
        betas = self._get_betas(self.noise_schedule, self.diffusion_steps)
        betas = np.array(betas, dtype=np.float32)
        self.betas = betas # [diffusion_steps]
        self.xstart_model = Diffu_xstart(config.h1, config, 0)
        self.loss_ce = nn.CrossEntropyLoss()
        self.num_timesteps = int(self.betas.shape[0]) 

        assert len(betas.shape) == 1, "betas must be 1-D"
        assert (betas > 0).all() and (betas <= 1).all()
        alphas = 1.0 - self.betas
        self.alphas_cumprod = np.cumprod(alphas, axis=0)
        self.alphas_cumprod_prev = np.append(1.0, self.alphas_cumprod[:-1])
        self.sqrt_alphas_cumprod = np.sqrt(self.alphas_cumprod)
        self.sqrt_one_minus_alphas_cumprod = np.sqrt(1.0 - self.alphas_cumprod)

        # calculations for diffusion q(x_t | x_{t-1}) and others
        self.sqrt_alphas_cumprod = np.sqrt(self.alphas_cumprod)
        self.sqrt_one_minus_alphas_cumprod = np.sqrt(1.0 - self.alphas_cumprod)
        self.log_one_minus_alphas_cumprod = np.log(1.0 - self.alphas_cumprod)
        self.sqrt_recip_alphas_cumprod = np.sqrt(1.0 / self.alphas_cumprod)
        self.sqrt_recipm1_alphas_cumprod = np.sqrt(1.0 / self.alphas_cumprod - 1)

        self.posterior_mean_coef1 = (betas * np.sqrt(self.alphas_cumprod_prev) / (1.0 - self.alphas_cumprod))
        self.posterior_mean_coef2 = ((1.0 - self.alphas_cumprod_prev) * np.sqrt(alphas) / (1.0 - self.alphas_cumprod))
        self.posterior_variance = (betas * (1.0 - self.alphas_cumprod_prev) / (1.0 - self.alphas_cumprod))

        self.rescale_timesteps = self.config.rescale_timesteps # if True, scale timesteps to be in [0, 1000] for compatibility with DDIM.


    def _get_betas(self, schedule_name, num_diffusion_timesteps):
        """
        Get a pre-defined beta schedule for the given name.
        The beta schedule library consists of beta schedules which remain similar in the limit of num_diffusion_timesteps. Beta schedules may be added, but should not be removed or changed once they are committed to maintain backwards compatibility.
        """
        if schedule_name == "linear":
            # Linear schedule from Ho et al, extended to work for any number of
            # diffusion steps.
            scale = 1000 / num_diffusion_timesteps
            beta_start = scale * 0.0001
            beta_end = scale * 0.02
            return np.linspace(beta_start, beta_end, num_diffusion_timesteps, dtype=np.float64)
        elif schedule_name == "cosine":
            return betas_for_alpha_bar(num_diffusion_timesteps, lambda t: math.cos((t + 0.008) / 1.008 * math.pi / 2) ** 2,)
        elif schedule_name == 'sqrt':
            return betas_for_alpha_bar(num_diffusion_timesteps,lambda t: 1-np.sqrt(t + 0.0001),  )
        elif schedule_name == "trunc_cos":
            return betas_for_alpha_bar_left(num_diffusion_timesteps, lambda t: np.cos((t + 0.1) / 1.1 * np.pi / 2) ** 2,)
        elif schedule_name == 'trunc_lin':
            scale = 1000 / num_diffusion_timesteps
            beta_start = scale * 0.0001 + 0.01
            beta_end = scale * 0.02 + 0.01
            if beta_end > 1:
                beta_end = scale * 0.001 + 0.01
            return np.linspace(beta_start, beta_end, num_diffusion_timesteps, dtype=np.float64) 
        elif schedule_name == 'pw_lin': 
            scale = 1000 / num_diffusion_timesteps
            beta_start = scale * 0.0001 + 0.01
            beta_mid = scale * 0.0001  #scale * 0.02
            beta_end = scale * 0.02
            first_part = np.linspace(beta_start, beta_mid, 10, dtype=np.float64)
            second_part = np.linspace(beta_mid, beta_end, num_diffusion_timesteps - 10 , dtype=np.float64)
            return np.concatenate([first_part, second_part])
        else:
            raise NotImplementedError(f"unknown beta schedule: {schedule_name}")

    def _schedule_sampler(self):
        schedule_sampler_name = self.config.schedule_sampler_name
        num_timesteps = int(self.betas.shape[0])

        if schedule_sampler_name == "lossaware":
            return LossSecondMomentResampler(num_timesteps)
        else:
            raise NotImplementedError(f"unknown schedule sampler: {schedule_sampler_name}")

    def _extract_into_tensor(self, arr, timesteps, broadcast_shape):
        res = torch.from_numpy(arr).to(device=timesteps.device)[timesteps].float()
        while len(res.shape) < len(broadcast_shape):
            res = res[..., None]
        return res.expand(broadcast_shape)

    def _q_sample(self, x_0, t, noise, mask=None):
        assert x_0.shape == noise.shape

        x_t = (
            self._extract_into_tensor(self.sqrt_alphas_cumprod, t, x_0.shape) * x_0
            + self._extract_into_tensor(self.sqrt_one_minus_alphas_cumprod, t, x_0.shape)
            * noise  ## reparameter trick
        )
        
        if mask == None:
            return x_t
        else:
            mask = torch.broadcast_to(mask.unsqueeze(1), x_0.shape) 
            return torch.where(mask==0, x_0, x_t) # mask=0, x_t=x_0, mask=1, x_t=x_t
        
    def _scale_timesteps(self, t):
        if self.rescale_timesteps: 
            return t.float() * (1000.0 / self.num_timesteps)
        return t

    def _q_posterior_mean_variance(self, x_start, x_t, t):
        assert x_start.shape == x_t.shape
        posterior_mean = (
            self._extract_into_tensor(self.posterior_mean_coef1, t, x_t.shape) * x_start
            + self._extract_into_tensor(self.posterior_mean_coef2, t, x_t.shape) * x_t
        )  ## \mu_t
        assert (posterior_mean.shape[0] == x_start.shape[0])
        return posterior_mean

    def _p_mean_variance(self, rep_item, x_t, t, mask_seq):
        model_output, _ = self.xstart_model(rep_item, x_t, self._scale_timesteps(t), mask_seq)
        
        x_0 = model_output  ##output predict
        # x_0 = self._predict_xstart_from_eps(x_t, t, model_output)  ## eps predict
        
        model_log_variance = np.log(np.append(self.posterior_variance[1], self.betas[1:]))
        model_log_variance = self._extract_into_tensor(model_log_variance, t, x_t.shape)
        
        model_mean = self._q_posterior_mean_variance(x_start=x_0, x_t=x_t, t=t)  ## x_start: candidante item embedding, x_t: inputseq_embedding + outseq_noise, output x_(t-1) distribution
        return model_mean, model_log_variance

    def _p_sample(self, item_rep, noise_x_t, t, mask_seq):
        model_mean, model_log_variance = self._p_mean_variance(item_rep, noise_x_t, t, mask_seq)
        noise = torch.randn_like(noise_x_t)

        nonzero_mask = ((t != 0).float().view(-1, *([1] * (len(noise_x_t.shape) - 1))))  # no noise when t == 0
        sample_xt = model_mean + nonzero_mask * torch.exp(0.5 * model_log_variance) * noise  ## sample x_{t-1} from the \mu(x_{t-1}) distribution based on the reparameter trick
        return sample_xt

    def _reverse(self, baskets_embs, noise_x_t, mask):
        device = next(self.xstart_model.parameters()).device 
        indices = list(range(self.num_timesteps))[::-1] 
        for i in indices:
            t = torch.tensor([i] * noise_x_t.shape[0], device=device) # [batch]
            with torch.no_grad():
                noise_x_t = self._p_sample(baskets_embs, noise_x_t, t, mask)
        return noise_x_t


    def forward(self, item_embs, mask_item, mask_basket, target_emb, isEval=0):
        batch = mask_item.shape[0]
        L = mask_item.shape[1]
        B = mask_item.shape[2]
        h1 = item_embs.shape[2]
        # 1. Diffusion
        if not isEval:
            
            if self.config.if_item_anisotropic_noise:
                mean = torch.mean(target_emb, dim=1, keepdim=True) # [batch, 1]
                std_dev = torch.std(target_emb, dim=1, keepdim=True) # [batch, 1]
                eps = torch.randn_like(std_dev) # [batch, 1]
                bar_eps = mean + std_dev * eps # [batch, 1]
                noise = torch.sign(mean)*torch.abs(bar_eps) # [batch, 1]
                noise = noise.repeat(1, target_emb.shape[1]) # [batch, h1]
            else: 
                # noise = torch.randn_like(target_emb) # [batch, h1]
                std_dev = torch.std(target_emb, dim=1, keepdim=True) # [batch, 1]
                # std_dev = std_dev.repeat(L, 1) # [batch*L, 1]
                random_eps = torch.rand_like(std_dev) # [batch, 1]
                noise = torch.multiply(std_dev, random_eps).repeat(1,target_emb.shape[1]) # [batch, h1]
            
            mask_item = torch.any(mask_item, dim=1) # [batch, B]

            self.schedule_sampler = self._schedule_sampler()
            t, weight = self.schedule_sampler.sample(batch, target_emb.device) # [batch]
            # reparameter trick
            x_t = self._q_sample(target_emb, t, noise) # [batch, h1]
            
            # Transformer encoder: h_t = Transformer(x_t, mask_basket)
            x_0_predict, _ = self.xstart_model(item_embs, x_t, self._scale_timesteps(t), mask_item) # [batch, h1]
            # x_0_predict = x_0_predict.view(batch, L, h1) # [batch, L, h1]

        # 2. Reversion
        else:

            mask_item = torch.any(mask_item, dim=1) # [batch, B]

            # 2.1 Random gassian noise sample
            noise_x_t = torch.randn_like(target_emb) # [batch, h1]
            # 2.2 Reverse loop from t to 0
            x_0_predict = self._reverse(item_embs, noise_x_t, mask_item) # [batch, h1]

        return x_0_predict
