import torch
import torch.nn as nn
import torch.nn.functional as F


class SinusoidalEmbedding(nn.Module):
    def __init__(self, size: int, scale: float = 1.0):
        super().__init__()
        self.size = size
        self.scale = scale

    def forward(self, x: torch.Tensor):
        device = x.device
        dtype = torch.float32 if not x.is_floating_point() else x.dtype

        x = x.to(device=device, dtype=dtype) * self.scale
        half_size = self.size // 2
        if half_size <= 0:
            raise ValueError(f"Embedding size must be >= 2, but got {self.size}")

        denom = max(half_size - 1, 1)
        emb_scale = torch.log(torch.tensor(10000.0, device=device, dtype=dtype)) / denom
        emb = torch.exp(-emb_scale * torch.arange(half_size, device=device, dtype=dtype))
        emb = x.unsqueeze(-1) * emb.unsqueeze(0)
        emb = torch.cat((torch.sin(emb), torch.cos(emb)), dim=-1)

        if emb.shape[-1] < self.size:
            emb = F.pad(emb, (0, self.size - emb.shape[-1]))
        return emb

    def __len__(self):
        return self.size


class PositionalEmbedding(nn.Module):
    def __init__(self, size: int, type: str, **kwargs):
        super().__init__()
        if type == "sinusoidal":
            self.layer = SinusoidalEmbedding(size, **kwargs)
        else:
            raise ValueError(f"Unknown positional embedding type: {type}")

    def forward(self, x: torch.Tensor):
        return self.layer(x)



class ConditionalDiffusionModel(nn.Module):

    def __init__(
        self,
        emb_size: int = 128,
        time_emb: str = "sinusoidal",
        out_size: int = 128,
        cond_size: int = None,
        hidden_dims=None,
        dropout: float = 0.0,
    ):
        super().__init__()
        self.latent_dim = out_size
        self.cond_size = cond_size if cond_size is not None else out_size
        self.hidden_dims = list(hidden_dims) if hidden_dims is not None else [1024, 512, 512]
        self.dropout = float(dropout)

        self.time_mlp = PositionalEmbedding(emb_size, time_emb)
        self.time_proj = nn.Identity() if emb_size == out_size else nn.Linear(emb_size, out_size)

        self.cond_fc1 = nn.Linear(self.cond_size, out_size)
        self.cond_bn1 = nn.BatchNorm1d(out_size)
        self.cond_fc2 = nn.Linear(out_size, out_size)
        self.cond_bn2 = nn.BatchNorm1d(out_size)

        self.fusion_gate = nn.Sequential(
            nn.Linear(out_size * 2, out_size),
            nn.Sigmoid(),
        )

        in_dim = out_size * 4
        predictor_layers = []
        prev_dim = in_dim
        for hidden_dim in self.hidden_dims:
            predictor_layers.append(nn.Linear(prev_dim, hidden_dim))
            predictor_layers.append(nn.BatchNorm1d(hidden_dim))
            predictor_layers.append(nn.ReLU())
            if self.dropout > 0:
                predictor_layers.append(nn.Dropout(self.dropout))
            prev_dim = hidden_dim
        predictor_layers.append(nn.Linear(prev_dim, out_size))
        self.noise_predictor = nn.ModuleList(predictor_layers)

    @staticmethod
    def _safe_batch_norm(bn_layer: nn.BatchNorm1d, x: torch.Tensor) -> torch.Tensor:
        if x.dim() >= 2 and x.size(0) == 1 and bn_layer.training:
            return F.batch_norm(
                x,
                bn_layer.running_mean,
                bn_layer.running_var,
                bn_layer.weight,
                bn_layer.bias,
                training=False,
                momentum=0.0,
                eps=bn_layer.eps,
            )
        return bn_layer(x)

    def _encode_condition_once(self, condition: torch.Tensor) -> torch.Tensor:
        h = self.cond_fc1(condition)
        h = self._safe_batch_norm(self.cond_bn1, h)
        h = F.relu(h, inplace=False)
        h = self.cond_fc2(h)
        h = self._safe_batch_norm(self.cond_bn2, h)
        h = F.relu(h, inplace=False)
        return h

    def _aggregate_condition(self, condition, ref_tensor: torch.Tensor) -> torch.Tensor:
        if condition is None:
            return torch.zeros(
                ref_tensor.size(0),
                self.latent_dim,
                device=ref_tensor.device,
                dtype=ref_tensor.dtype,
            )

        if isinstance(condition, (list, tuple)):
            cond_list = [c for c in condition if c is not None and c.size(0) > 0]
            if len(cond_list) == 0:
                return torch.zeros(
                    ref_tensor.size(0),
                    self.latent_dim,
                    device=ref_tensor.device,
                    dtype=ref_tensor.dtype,
                )
            encoded = [self._encode_condition_once(c) for c in cond_list]
            return torch.stack(encoded, dim=0).mean(dim=0)

        return self._encode_condition_once(condition)

    def _forward_predictor(self, features: torch.Tensor) -> torch.Tensor:
        out = features
        for layer in self.noise_predictor:
            if isinstance(layer, nn.BatchNorm1d):
                out = self._safe_batch_norm(layer, out)
            else:
                out = layer(out)
        return out

    def forward(self, x, t, condition=None):
        t_emb = self.time_proj(self.time_mlp(t))
        cond_emb = self._aggregate_condition(condition, x)
        gate = self.fusion_gate(torch.cat((x, cond_emb), dim=-1))
        guided_x = gate * x + (1.0 - gate) * cond_emb
        features = torch.cat((x, t_emb, cond_emb, guided_x), dim=-1)
        return self._forward_predictor(features)


class Unet(ConditionalDiffusionModel):

    def __init__(self, emb_size: int = 128, time_emb: str = "sinusoidal", out_size: int = 128, cond_size: int = None):
        super().__init__(emb_size=emb_size, time_emb=time_emb, out_size=out_size, cond_size=cond_size)


class NoiseScheduler:
    def __init__(
        self,
        num_timesteps=1000,
        beta_start=0.0001,
        beta_end=0.02,
        beta_schedule="linear",
    ):
        self.num_timesteps = num_timesteps
        if beta_schedule == "linear":
            self.betas = torch.linspace(beta_start, beta_end, num_timesteps, dtype=torch.float32)
        else:
            raise ValueError(f"Unsupported beta_schedule: {beta_schedule}")

        self.alphas = 1.0 - self.betas
        self.alphas_cumprod = torch.cumprod(self.alphas, axis=0)
        self.alphas_cumprod_prev = F.pad(self.alphas_cumprod[:-1], (1, 0), value=1.0)

        self.sqrt_alphas_cumprod = self.alphas_cumprod ** 0.5
        self.sqrt_one_minus_alphas_cumprod = (1 - self.alphas_cumprod) ** 0.5

        self.sqrt_inv_alphas_cumprod = torch.sqrt(1 / self.alphas_cumprod)
        self.sqrt_inv_alphas_cumprod_minus_one = torch.sqrt(1 / self.alphas_cumprod - 1)
        self.posterior_mean_coef1 = (
            self.betas * torch.sqrt(self.alphas_cumprod_prev) / (1.0 - self.alphas_cumprod)
        )
        self.posterior_mean_coef2 = (
            (1.0 - self.alphas_cumprod_prev) * torch.sqrt(self.alphas) / (1.0 - self.alphas_cumprod)
        )

    @staticmethod
    def _reshape_like(x, ref):
        while x.dim() < ref.dim():
            x = x.unsqueeze(-1)
        return x

    @staticmethod
    def _normalize_timesteps(t, device):
        if torch.is_tensor(t):
            return t.to(device).long()
        return torch.tensor([int(t)], device=device, dtype=torch.long)

    def _extract(self, arr, t, device, ref_tensor):
        t = self._normalize_timesteps(t, device)
        arr = arr.to(device)
        out = arr[t]
        out = self._reshape_like(out, ref_tensor)
        return out

    def reconstruct_x0(self, x_t, t, noise):
        device = x_t.device
        s1 = self._extract(self.sqrt_inv_alphas_cumprod, t, device, x_t)
        s2 = self._extract(self.sqrt_inv_alphas_cumprod_minus_one, t, device, x_t)
        return s1 * x_t - s2 * noise

    def q_posterior(self, x_0, x_t, t):
        device = x_0.device
        s1 = self._extract(self.posterior_mean_coef1, t, device, x_0)
        s2 = self._extract(self.posterior_mean_coef2, t, device, x_t)
        return s1 * x_0 + s2 * x_t

    def get_variance(self, t, device=None):
        if torch.is_tensor(t):
            if t.numel() != 1:
                raise ValueError("get_variance expects a scalar timestep.")
            t_idx = int(t.item())
            target_device = t.device
        else:
            t_idx = int(t)
            target_device = device if device is not None else self.betas.device

        if t_idx == 0:
            return torch.tensor(0.0, device=target_device, dtype=torch.float32)

        variance = self.betas[t_idx] * (1.0 - self.alphas_cumprod_prev[t_idx]) / (1.0 - self.alphas_cumprod[t_idx])
        return variance.to(target_device).clamp(min=1e-20)

    def step(self, model_output, timestep, sample):
        if torch.is_tensor(timestep):
            if timestep.numel() != 1:
                raise ValueError("step expects a scalar timestep.")
            t = int(timestep.item())
        else:
            t = int(timestep)

        device = sample.device
        t_tensor = torch.tensor([t], device=device, dtype=torch.long)

        pred_original_sample = self.reconstruct_x0(sample, t_tensor, model_output)
        pred_prev_sample = self.q_posterior(pred_original_sample, sample, t_tensor)

        if t > 0:
            noise = torch.randn_like(model_output)
            pred_prev_sample = pred_prev_sample + (self.get_variance(t, device=device) ** 0.5) * noise

        return pred_prev_sample

    def add_noise(self, x_start, x_noise, timesteps, device):
        del device
        device = x_start.device
        timesteps = self._normalize_timesteps(timesteps, device)

        sqrt_alphas_cumprod = self.sqrt_alphas_cumprod.to(device)
        sqrt_one_minus_alphas_cumprod = self.sqrt_one_minus_alphas_cumprod.to(device)

        s1 = self._reshape_like(sqrt_alphas_cumprod[timesteps], x_start)
        s2 = self._reshape_like(sqrt_one_minus_alphas_cumprod[timesteps], x_start)
        return s1 * x_start + s2 * x_noise

    def __len__(self):
        return self.num_timesteps


class GraphConvolution(nn.Module):

    def __init__(self, in_features, out_features, bias=True):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(in_features, out_features))
        if bias:
            self.bias = nn.Parameter(torch.empty(out_features))
        else:
            self.register_parameter('bias', None)
        self.reset_parameters()

    def reset_parameters(self):
        nn.init.xavier_uniform_(self.weight)
        if self.bias is not None:
            nn.init.zeros_(self.bias)

    def forward(self, x, adj_norm):
        out = adj_norm @ (x @ self.weight)
        if self.bias is not None:
            out = out + self.bias
        return out


class GCNEncoder(nn.Module):

    def __init__(self, encoder_dim, activation='relu', batchnorm=True, graph_k=10,
                 max_graph_nodes=2048, large_input_chunk_size=None):
        super().__init__()
        if len(encoder_dim) < 2:
            raise ValueError('encoder_dim must contain at least input and latent dimensions.')

        input_dim = encoder_dim[0]
        hidden_dim = encoder_dim[1] if len(encoder_dim) > 2 else encoder_dim[-1]
        latent_dim = encoder_dim[-1]

        self.graph_k = int(graph_k)
        self.max_graph_nodes = int(max_graph_nodes)
        self.large_input_chunk_size = int(large_input_chunk_size or max_graph_nodes)

        self.conv1 = GraphConvolution(input_dim, hidden_dim)
        self.conv2 = GraphConvolution(hidden_dim, latent_dim)
        self.bn1 = nn.BatchNorm1d(hidden_dim) if batchnorm else nn.Identity()
        self.bn2 = nn.BatchNorm1d(latent_dim) if batchnorm else nn.Identity()

        if activation == 'sigmoid':
            self.activation = nn.Sigmoid()
        elif activation == 'leakyrelu':
            self.activation = nn.LeakyReLU(0.2, inplace=True)
        elif activation == 'tanh':
            self.activation = nn.Tanh()
        elif activation == 'relu':
            self.activation = nn.ReLU()
        else:
            raise ValueError('Unknown activation type %s' % activation)

    def _apply_bn(self, bn, x):
        if isinstance(bn, nn.Identity):
            return x
        if x.size(0) <= 1 and self.training:
            return F.batch_norm(
                x,
                bn.running_mean,
                bn.running_var,
                bn.weight,
                bn.bias,
                training=False,
                momentum=0.0,
                eps=bn.eps,
            )
        return bn(x)

    def _build_knn_graph(self, x):
        n = x.size(0)
        if n == 0:
            return torch.zeros(0, 0, device=x.device, dtype=x.dtype)
        if n == 1:
            return torch.zeros(1, 1, device=x.device, dtype=x.dtype)

        k = max(1, min(self.graph_k, n - 1))
        dist = torch.cdist(x, x, p=2)
        dist.fill_diagonal_(float('inf'))
        knn_idx = torch.topk(dist, k=k, largest=False).indices

        adj = torch.zeros(n, n, device=x.device, dtype=x.dtype)
        row_idx = torch.arange(n, device=x.device).unsqueeze(1).expand(-1, k)
        adj[row_idx, knn_idx] = 1.0
        adj = ((adj + adj.t()) > 0).to(x.dtype)
        return adj

    def _normalize_adj(self, adj):
        if adj.numel() == 0:
            return adj
        identity = torch.eye(adj.size(0), device=adj.device, dtype=adj.dtype)
        adj_hat = adj + identity
        degree = adj_hat.sum(dim=1).clamp(min=1.0)
        degree_inv_sqrt = degree.pow(-0.5)
        adj_norm = degree_inv_sqrt.unsqueeze(1) * adj_hat * degree_inv_sqrt.unsqueeze(0)
        return adj_norm

    def _forward_single_graph(self, x, adj=None):
        if x.size(0) == 0:
            return torch.zeros(0, self.conv2.weight.size(1), device=x.device, dtype=x.dtype)
        if adj is None:
            adj = self._build_knn_graph(x)
        adj_norm = self._normalize_adj(adj)
        z = self.activation(self._apply_bn(self.bn1, self.conv1(x, adj_norm)))
        h = self._apply_bn(self.bn2, self.conv2(z, adj_norm))
        return h

    def _forward_chunked(self, x):
        if x.size(0) == 0:
            return torch.zeros(0, self.conv2.weight.size(1), device=x.device, dtype=x.dtype)

        chunk_size = max(2, int(self.large_input_chunk_size))
        outputs = []
        for start in range(0, x.size(0), chunk_size):
            end = min(start + chunk_size, x.size(0))
            x_chunk = x[start:end]
            outputs.append(self._forward_single_graph(x_chunk, adj=None))
        return torch.cat(outputs, dim=0)

    def forward(self, x, adj=None):
        if x.size(0) == 0:
            return torch.zeros(0, self.conv2.weight.size(1), device=x.device, dtype=x.dtype)

        if adj is not None:
            return self._forward_single_graph(x, adj=adj)

        if x.size(0) > self.max_graph_nodes:
            return self._forward_chunked(x)

        return self._forward_single_graph(x, adj=None)


class Autoencoder(nn.Module):

    def __init__(self, encoder_dim, activation='relu', batchnorm=True, use_gcn_reconstructor=True, graph_k=10, max_graph_nodes=2048, large_input_chunk_size=None):
        super(Autoencoder, self).__init__()

        self._dim = len(encoder_dim) - 1
        self._activation = activation
        self._batchnorm = batchnorm
        self._use_gcn_reconstructor = use_gcn_reconstructor

        if self._use_gcn_reconstructor:
            self._encoder = GCNEncoder(
                encoder_dim=encoder_dim,
                activation=activation,
                batchnorm=batchnorm,
                graph_k=graph_k,
                max_graph_nodes=max_graph_nodes,
                large_input_chunk_size=large_input_chunk_size,
            )
        else:
            encoder_layers = []
            for i in range(self._dim):
                encoder_layers.append(nn.Linear(encoder_dim[i], encoder_dim[i + 1]))
                if i < self._dim - 1:
                    if self._batchnorm:
                        encoder_layers.append(nn.BatchNorm1d(encoder_dim[i + 1]))
                    if self._activation == 'sigmoid':
                        encoder_layers.append(nn.Sigmoid())
                    elif self._activation == 'leakyrelu':
                        encoder_layers.append(nn.LeakyReLU(0.2, inplace=True))
                    elif self._activation == 'tanh':
                        encoder_layers.append(nn.Tanh())
                    elif self._activation == 'relu':
                        encoder_layers.append(nn.ReLU())
                    else:
                        raise ValueError('Unknown activation type %s' % self._activation)
            encoder_layers.append(nn.Softmax(dim=1))
            self._encoder = nn.ModuleList(encoder_layers)

        decoder_dim = [i for i in reversed(encoder_dim)]
        decoder_layers = []
        for i in range(self._dim):
            decoder_layers.append(nn.Linear(decoder_dim[i], decoder_dim[i + 1]))
            if i < self._dim - 1:
                if self._batchnorm:
                    decoder_layers.append(nn.BatchNorm1d(decoder_dim[i + 1]))
                if self._activation == 'sigmoid':
                    decoder_layers.append(nn.Sigmoid())
                elif self._activation == 'leakyrelu':
                    decoder_layers.append(nn.LeakyReLU(0.2, inplace=True))
                elif self._activation == 'tanh':
                    decoder_layers.append(nn.Tanh())
                elif self._activation == 'relu':
                    decoder_layers.append(nn.ReLU())
                else:
                    raise ValueError('Unknown activation type %s' % self._activation)
        self._decoder = nn.ModuleList(decoder_layers)

    @staticmethod
    def _safe_batch_norm(bn_layer, x):
        if x.dim() >= 2 and x.size(0) <= 1 and bn_layer.training:
            return F.batch_norm(
                x,
                bn_layer.running_mean,
                bn_layer.running_var,
                bn_layer.weight,
                bn_layer.bias,
                training=False,
                momentum=0.0,
                eps=bn_layer.eps,
            )
        return bn_layer(x)

    def _forward_layers(self, layers, x):
        out = x
        for layer in layers:
            if isinstance(layer, nn.BatchNorm1d):
                out = self._safe_batch_norm(layer, out)
            else:
                out = layer(out)
        return out

    def encoder(self, x, adj=None):
        if self._use_gcn_reconstructor:
            return self._encoder(x, adj)
        return self._forward_layers(self._encoder, x)

    def decoder(self, latent):
        return self._forward_layers(self._decoder, latent)

    def forward(self, x, adj=None):
        latent = self.encoder(x, adj)
        x_hat = self.decoder(latent)
        return x_hat, latent


class ClusterProject(nn.Module):
    def __init__(self, latent_dim, n_clusters):
        super(ClusterProject, self).__init__()
        self._latent_dim = latent_dim
        self._n_clusters = n_clusters
        self.cluster_projector = nn.ModuleList([
            nn.Linear(self._latent_dim, self._latent_dim),
            nn.BatchNorm1d(self._latent_dim),
            nn.ReLU(),
        ])
        self.cluster = nn.Sequential(
            nn.Linear(self._latent_dim, self._n_clusters),
            nn.Softmax(dim=1)
        )

    @staticmethod
    def _safe_batch_norm(bn_layer, x):
        if x.dim() >= 2 and x.size(0) <= 1 and bn_layer.training:
            return F.batch_norm(
                x,
                bn_layer.running_mean,
                bn_layer.running_var,
                bn_layer.weight,
                bn_layer.bias,
                training=False,
                momentum=0.0,
                eps=bn_layer.eps,
            )
        return bn_layer(x)

    def _forward_projector(self, x):
        out = x
        for layer in self.cluster_projector:
            if isinstance(layer, nn.BatchNorm1d):
                out = self._safe_batch_norm(layer, out)
            else:
                out = layer(out)
        return out

    def forward(self, x):
        z = self._forward_projector(x)
        y = self.cluster(z)
        return y, z


class AttentionLayer(nn.Module):

    def __init__(
        self,
        latent_dim,
        lora_rank=8,
        lora_alpha=8.0,
        guidance_init=1.0,
        eps=1.0e-12,
    ):
        super(AttentionLayer, self).__init__()
        self._latent_dim = int(latent_dim)
        self._lora_rank = int(max(1, lora_rank))
        self._eps = float(eps)
        self._scale = float(lora_alpha) / float(self._lora_rank)

        # AMG-LoRA style projections.
        self.q_proj = nn.Linear(self._latent_dim, self._latent_dim, bias=False)
        self.k_proj = nn.Linear(self._latent_dim, self._latent_dim, bias=False)
        self.v_proj = nn.Linear(self._latent_dim, self._latent_dim, bias=False)

        # The paper reports that adapting [Wk, Wv] works better than [Wq, Wv],
        # so only K/V branches use LoRA-style low-rank updates here.
        self.k_lora_A = nn.Linear(self._latent_dim, self._lora_rank, bias=False)
        self.k_lora_B = nn.Linear(self._lora_rank, self._latent_dim, bias=False)
        self.v_lora_A = nn.Linear(self._latent_dim, self._lora_rank, bias=False)
        self.v_lora_B = nn.Linear(self._lora_rank, self._latent_dim, bias=False)

        # Bidirectional learnable guidance factors, initialized to 1 as in AMG.
        self.guidance_h1 = nn.Parameter(torch.tensor(float(guidance_init)))
        self.guidance_h2 = nn.Parameter(torch.tensor(float(guidance_init)))

        fusion_dim = self._latent_dim * 4
        self.mlp = nn.Sequential(
            nn.Linear(fusion_dim, self._latent_dim * 2),
            nn.BatchNorm1d(self._latent_dim * 2),
            nn.ReLU(),
            nn.Linear(self._latent_dim * 2, self._latent_dim),
            nn.BatchNorm1d(self._latent_dim),
            nn.ReLU(),
        )
        self.output_layer = nn.Linear(self._latent_dim, 2, bias=True)

        self.reset_parameters()

    def reset_parameters(self):
        nn.init.xavier_uniform_(self.q_proj.weight)
        nn.init.xavier_uniform_(self.k_proj.weight)
        nn.init.xavier_uniform_(self.v_proj.weight)

        nn.init.xavier_uniform_(self.k_lora_A.weight)
        nn.init.zeros_(self.k_lora_B.weight)
        nn.init.xavier_uniform_(self.v_lora_A.weight)
        nn.init.zeros_(self.v_lora_B.weight)

        for layer in self.mlp:
            if isinstance(layer, nn.Linear):
                nn.init.xavier_uniform_(layer.weight)
                if layer.bias is not None:
                    nn.init.zeros_(layer.bias)
        nn.init.xavier_uniform_(self.output_layer.weight)
        if self.output_layer.bias is not None:
            nn.init.zeros_(self.output_layer.bias)

    @staticmethod
    def _safe_batch_norm(bn_layer, x):
        if x.dim() >= 2 and x.size(0) <= 1 and bn_layer.training:
            return F.batch_norm(
                x,
                bn_layer.running_mean,
                bn_layer.running_var,
                bn_layer.weight,
                bn_layer.bias,
                training=False,
                momentum=0.0,
                eps=bn_layer.eps,
            )
        return bn_layer(x)

    def _forward_mlp(self, x):
        out = x
        for layer in self.mlp:
            if isinstance(layer, nn.BatchNorm1d):
                out = self._safe_batch_norm(layer, out)
            else:
                out = layer(out)
        return out

    def _lora_update(self, x, proj_a, proj_b):
        return proj_b(proj_a(x)) * self._scale

    def _project_k(self, x):
        return self.k_proj(x) + self._lora_update(x, self.k_lora_A, self.k_lora_B)

    def _project_v(self, x):
        return self.v_proj(x) + self._lora_update(x, self.v_lora_A, self.v_lora_B)

    def _match_score(self, q, k):
        return (q * k).sum(dim=1, keepdim=True) / (float(self._latent_dim) ** 0.5)

    def _align_modalities(self, h1, h2, tau):
        q1 = self.q_proj(h1)
        q2 = self.q_proj(h2)
        k1 = self._project_k(h1)
        k2 = self._project_k(h2)
        v1 = self._project_v(h1)
        v2 = self._project_v(h2)

        # Unnormalized matching responses (paper Eq. 2 style, adapted to latent pairs).
        attn_tilde_h1 = self._match_score(q1, k1)
        attn_tilde_h2 = self._match_score(q2, k2)
        attn_cross_12 = self._match_score(q1, k2)
        attn_cross_21 = self._match_score(q2, k1)

        # AMG bidirectional mutual guidance (paper Eq. 3-4 style).
        attn_h1 = attn_tilde_h1 + self.guidance_h2 * (attn_cross_12 - attn_tilde_h1)
        attn_h2 = attn_tilde_h2 + self.guidance_h1 * (attn_cross_21 - attn_tilde_h2)

        alpha_h1 = torch.sigmoid(attn_h1 / tau)
        alpha_h2 = torch.sigmoid(attn_h2 / tau)

        guided_v1 = v1 + alpha_h1 * (v2 - v1)
        guided_v2 = v2 + alpha_h2 * (v1 - v2)

        refined_h1 = (1.0 - alpha_h1) * h1 + alpha_h1 * guided_v1
        refined_h2 = (1.0 - alpha_h2) * h2 + alpha_h2 * guided_v2
        return refined_h1, refined_h2

    def forward(self, h1, h2, tau=1.0, return_weights=False):
        if h1.size(0) == 0:
            fused = torch.zeros_like(h1)
            if return_weights:
                weights = torch.zeros(h1.size(0), 2, device=h1.device, dtype=h1.dtype)
                return fused, weights
            return fused

        tau = float(max(tau, 1e-3))
        refined_h1, refined_h2 = self._align_modalities(h1, h2, tau=tau)

        h1_norm = F.normalize(refined_h1, p=2, dim=1, eps=self._eps)
        h2_norm = F.normalize(refined_h2, p=2, dim=1, eps=self._eps)
        fusion_feat = torch.cat(
            (h1_norm, h2_norm, torch.abs(h1_norm - h2_norm), h1_norm * h2_norm),
            dim=1,
        )
        logits = self.output_layer(self._forward_mlp(fusion_feat))
        weights = F.softmax(logits / tau, dim=1)
        fused = weights[:, 0].unsqueeze(1) * refined_h1 + weights[:, 1].unsqueeze(1) * refined_h2
        if return_weights:
            return fused, weights
        return fused
