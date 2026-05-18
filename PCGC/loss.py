import math
import sys
from typing import Dict, List, Sequence, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F

EPS = sys.float_info.epsilon
TensorOrList = Union[torch.Tensor, Sequence[torch.Tensor]]


def compute_joint(view1, view2):
    """Compute the joint probability matrix P."""

    bn, k = view1.size()
    assert view2.size(0) == bn and view2.size(1) == k

    p_i_j = view1.unsqueeze(2) * view2.unsqueeze(1)
    p_i_j = p_i_j.sum(dim=0)
    p_i_j = (p_i_j + p_i_j.t()) / 2.0
    p_i_j = p_i_j / p_i_j.sum()

    return p_i_j



def MMI(view1, view2, lamb=10.0, EPS=sys.float_info.epsilon):
    """MMI loss."""

    _, k = view1.size()
    p_i_j = compute_joint(view1, view2)
    assert p_i_j.size() == (k, k)

    p_i = p_i_j.sum(dim=1).view(k, 1).expand(k, k).clone()
    p_j = p_i_j.sum(dim=0).view(1, k).expand(k, k).clone()

    p_i_j[(p_i_j < EPS).data] = EPS
    p_j[(p_j < EPS).data] = EPS
    p_i[(p_i < EPS).data] = EPS

    loss = -p_i_j * (
        torch.log(p_i_j) - lamb * torch.log(p_j) - lamb * torch.log(p_i)
    )

    loss = loss.sum()
    return loss


class InstanceLoss(nn.Module):
    """Instance-level contrastive loss."""

    def __init__(self, batch_size, temperature, device):
        super(InstanceLoss, self).__init__()
        self.batch_size = batch_size
        self.temperature = temperature
        self.device = device

        self.mask = self.mask_correlated_samples(batch_size)
        self.criterion = nn.CrossEntropyLoss(reduction="sum")

    def mask_correlated_samples(self, batch_size):
        N = 2 * batch_size
        mask = torch.ones((N, N))
        mask = mask.fill_diagonal_(0)
        for i in range(batch_size):
            mask[i, batch_size + i] = 0
            mask[batch_size + i, i] = 0
        mask = mask.bool()
        return mask

    def forward(self, z_i, z_j):
        N = 2 * self.batch_size
        z = torch.cat((z_i, z_j), dim=0)

        sim = torch.matmul(z, z.T) / self.temperature
        sim_i_j = torch.diag(sim, self.batch_size)
        sim_j_i = torch.diag(sim, -self.batch_size)

        positive_samples = torch.cat((sim_i_j, sim_j_i), dim=0).reshape(N, 1)
        negative_samples = sim[self.mask].reshape(N, -1)

        labels = torch.zeros(N).to(positive_samples.device).long()
        logits = torch.cat((positive_samples, negative_samples), dim=1)
        loss = self.criterion(logits, labels)
        loss /= N

        return loss


class ClusterLoss(nn.Module):
    """Cluster-level contrastive loss."""

    def __init__(self, class_num, temperature, device):
        super(ClusterLoss, self).__init__()
        self.class_num = class_num
        self.temperature = temperature
        self.device = device

        self.mask = self.mask_correlated_clusters(class_num)
        self.criterion = nn.CrossEntropyLoss(reduction="sum")
        self.similarity_f = nn.CosineSimilarity(dim=2)

    def mask_correlated_clusters(self, class_num):
        N = 2 * class_num
        mask = torch.ones((N, N))
        mask = mask.fill_diagonal_(0)
        for i in range(class_num):
            mask[i, class_num + i] = 0
            mask[class_num + i, i] = 0
        mask = mask.bool()
        return mask

    def forward(self, c_i, c_j, alpha=1.0):
        p_i = c_i.sum(0).view(-1)
        p_i /= p_i.sum()
        ne_i = math.log(p_i.size(0)) + (p_i * torch.log(p_i)).sum()
        p_j = c_j.sum(0).view(-1)
        p_j /= p_j.sum()
        ne_j = math.log(p_j.size(0)) + (p_j * torch.log(p_j)).sum()
        ne_loss = ne_i + ne_j

        c_i = c_i.t()
        c_j = c_j.t()
        N = 2 * self.class_num
        c = torch.cat((c_i, c_j), dim=0)

        sim = self.similarity_f(c.unsqueeze(1), c.unsqueeze(0)) / self.temperature
        sim_i_j = torch.diag(sim, self.class_num)
        sim_j_i = torch.diag(sim, -self.class_num)

        positive_clusters = torch.cat((sim_i_j, sim_j_i), dim=0).reshape(N, 1)
        negative_clusters = sim[self.mask].reshape(N, -1)

        labels = torch.zeros(N).to(positive_clusters.device).long()
        logits = torch.cat((positive_clusters, negative_clusters), dim=1)
        loss = self.criterion(logits, labels)
        loss /= N

        return loss + alpha * ne_loss


class NeighborAwareConsistencyLoss(nn.Module):

    def __init__(self, metric: str = "cosine", reduction: str = "mean", eps: float = 1e-12):
        super().__init__()
        if metric not in {"cosine", "l2"}:
            raise ValueError(f"Unsupported metric: {metric}")
        if reduction not in {"mean", "sum"}:
            raise ValueError(f"Unsupported reduction: {reduction}")
        self.metric = metric
        self.reduction = reduction
        self.eps = eps

    @staticmethod
    def _cosine_affinity(x: torch.Tensor, y: torch.Tensor, eps: float) -> torch.Tensor:
        x = F.normalize(x, p=2, dim=1, eps=eps)
        y = F.normalize(y, p=2, dim=1, eps=eps)
        return torch.matmul(x, y.t())

    def forward(
        self,
        recovered_target: torch.Tensor,
        query_observed: torch.Tensor,
        reference_target: torch.Tensor,
        reference_observed: torch.Tensor,
        return_details: bool = False,
    ):
        device = recovered_target.device
        dtype = recovered_target.dtype

        if (
            recovered_target.numel() == 0
            or query_observed.numel() == 0
            or reference_target.numel() == 0
            or reference_observed.numel() == 0
        ):
            zero = torch.tensor(0.0, device=device, dtype=dtype)
            if return_details:
                return zero, {
                    "nearest_indices": torch.empty(0, dtype=torch.long, device=device),
                    "transferred_target": torch.empty_like(recovered_target),
                }
            return zero

        affinity = self._cosine_affinity(query_observed, reference_observed, self.eps)
        nearest_indices = affinity.argmax(dim=1)
        transferred_target = reference_target[nearest_indices]

        if self.metric == "cosine":
            per_sample = 1.0 - F.cosine_similarity(recovered_target, transferred_target, dim=1, eps=self.eps)
        else:
            per_sample = torch.sum((recovered_target - transferred_target) ** 2, dim=1)

        if self.reduction == "mean":
            loss = per_sample.mean()
        else:
            loss = per_sample.sum()

        if not return_details:
            return loss

        details = {
            "nearest_indices": nearest_indices,
            "transferred_target": transferred_target,
        }
        return loss, details


class PrototypicalConsistencyLoss(nn.Module):


    def __init__(
        self,
        temperature: float = 1.0,
        entropy_weight: float = 0.1,
        reduction: str = "mean",
        eps: float = 1e-12,
    ):
        super().__init__()
        if temperature <= 0:
            raise ValueError("temperature must be positive.")
        if reduction not in {"mean", "sum"}:
            raise ValueError(f"Unsupported reduction: {reduction}")
        self.temperature = temperature
        self.entropy_weight = entropy_weight
        self.reduction = reduction
        self.eps = eps

    def _similarity(self, x: torch.Tensor, prototypes: torch.Tensor) -> torch.Tensor:
        x = F.normalize(x, p=2, dim=1, eps=self.eps)
        prototypes = F.normalize(prototypes, p=2, dim=1, eps=self.eps)
        return torch.matmul(x, prototypes.t())

    def _soft_assign(self, x: torch.Tensor, prototypes: torch.Tensor) -> torch.Tensor:
        logits = self._similarity(x, prototypes) / self.temperature
        return F.softmax(logits, dim=1)

    def forward(
        self,
        view_latents: Sequence[torch.Tensor],
        prototypes: torch.Tensor,
        observed_mask: torch.Tensor,
        return_details: bool = False,
    ):
        if len(view_latents) == 0:
            raise ValueError("view_latents cannot be empty.")
        if prototypes.numel() == 0:
            zero = torch.tensor(0.0, device=view_latents[0].device, dtype=view_latents[0].dtype)
            if return_details:
                return zero, {
                    "assignments": [],
                    "pseudo_targets": torch.empty(0, dtype=torch.long, device=view_latents[0].device),
                    "target_onehot": torch.empty(0, 0, device=view_latents[0].device, dtype=view_latents[0].dtype),
                }
            return zero

        device = view_latents[0].device
        dtype = view_latents[0].dtype
        batch_size = view_latents[0].size(0)
        num_views = len(view_latents)
        num_proto = prototypes.size(0)

        for latent in view_latents:
            if latent.size(0) != batch_size:
                raise ValueError("All view_latents must have the same batch size.")

        if observed_mask.shape != (batch_size, num_views):
            raise ValueError(
                f"observed_mask must have shape {(batch_size, num_views)}, got {tuple(observed_mask.shape)}"
            )

        assign_list = [self._soft_assign(latent, prototypes) for latent in view_latents]
        observed_mask = observed_mask.to(device=device, dtype=dtype)
        observed_count = observed_mask.sum(dim=1, keepdim=True)
        valid = observed_count.squeeze(1) > 0

        if not torch.any(valid):
            zero = torch.tensor(0.0, device=device, dtype=dtype)
            if return_details:
                return zero, {
                    "assignments": assign_list,
                    "pseudo_targets": torch.empty(0, dtype=torch.long, device=device),
                    "target_onehot": torch.empty(0, num_proto, device=device, dtype=dtype),
                }
            return zero

        observed_count = observed_count.clamp_min(self.eps)
        observed_fused = torch.zeros(batch_size, num_proto, device=device, dtype=dtype)
        for view_idx, assign in enumerate(assign_list):
            observed_fused = observed_fused + assign * observed_mask[:, view_idx:view_idx + 1]
        observed_fused = observed_fused / observed_count

        pseudo_targets = observed_fused.argmax(dim=1)
        target_onehot = F.one_hot(pseudo_targets, num_classes=num_proto).to(dtype=dtype)

        ce_terms = []
        entropy_terms = []
        for assign in assign_list:
            ce_terms.append(-(target_onehot * torch.log(assign.clamp_min(self.eps))).sum(dim=1))
            entropy_terms.append(-(assign * torch.log(assign.clamp_min(self.eps))).sum(dim=1))

        per_sample_ce = torch.stack(ce_terms, dim=0).sum(dim=0)
        per_sample_entropy = torch.stack(entropy_terms, dim=0).sum(dim=0)
        per_sample_loss = per_sample_ce + self.entropy_weight * per_sample_entropy
        per_sample_loss = per_sample_loss[valid]

        if self.reduction == "mean":
            loss = per_sample_loss.mean()
        else:
            loss = per_sample_loss.sum()

        if not return_details:
            return loss

        details = {
            "assignments": assign_list,
            "pseudo_targets": pseudo_targets,
            "target_onehot": target_onehot,
        }
        return loss, details


class CommonViewSpecificReconstructionLoss(nn.Module):


    def __init__(self, reduction: str = "mean", eps: float = 1e-12):
        super().__init__()
        if reduction not in {"mean", "sum"}:
            raise ValueError(f"Unsupported reduction: {reduction}")
        self.reduction = reduction
        self.eps = eps

    @staticmethod
    def _flatten_per_sample(loss_tensor: torch.Tensor) -> torch.Tensor:
        return loss_tensor.reshape(loss_tensor.size(0), -1).sum(dim=1)

    def _format_masks(
        self,
        view_masks: TensorOrList,
        batch_size: int,
        num_views: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        if isinstance(view_masks, (list, tuple)):
            if len(view_masks) != num_views:
                raise ValueError(
                    f"Expected {num_views} masks, but got {len(view_masks)}."
                )
            mask = torch.stack(
                [m.reshape(batch_size).to(device=device, dtype=dtype) for m in view_masks],
                dim=1,
            )
        elif torch.is_tensor(view_masks):
            mask = view_masks.to(device=device, dtype=dtype)
            if mask.dim() == 1:
                if num_views != 1:
                    raise ValueError(
                        "A 1D mask is only valid for single-view input. "
                        f"Received num_views={num_views}."
                    )
                mask = mask.unsqueeze(1)
            elif mask.dim() != 2:
                raise ValueError(
                    f"view_masks must be 1D or 2D, but got shape {tuple(mask.shape)}."
                )

            if mask.shape == (num_views, batch_size):
                mask = mask.t()
            elif mask.shape != (batch_size, num_views):
                raise ValueError(
                    "view_masks shape mismatch. Expected [batch_size, num_views] "
                    f"or [num_views, batch_size], but got {tuple(mask.shape)}."
                )
        else:
            raise TypeError("view_masks must be a tensor or a list/tuple of tensors.")

        return mask.clamp(min=0.0, max=1.0)

    def forward(
        self,
        autoencoders: Sequence[nn.Module],
        x_views: Sequence[torch.Tensor],
        view_masks: TensorOrList,
        return_details: bool = False,
    ):
        if len(autoencoders) != len(x_views):
            raise ValueError(
                f"Number of autoencoders ({len(autoencoders)}) must match "
                f"number of views ({len(x_views)})."
            )
        if len(x_views) == 0:
            raise ValueError("x_views cannot be empty.")

        num_views = len(x_views)
        batch_size = x_views[0].size(0)
        device = x_views[0].device
        dtype = x_views[0].dtype

        for idx, x in enumerate(x_views):
            if x.size(0) != batch_size:
                raise ValueError(
                    f"All views must share the same batch size. View 0 has {batch_size}, "
                    f"but view {idx} has {x.size(0)}."
                )

        mask = self._format_masks(view_masks, batch_size, num_views, device, dtype)

        view_specific_latents: List[torch.Tensor] = []
        latent_dim = None
        for idx, (ae, x) in enumerate(zip(autoencoders, x_views)):
            z_v = ae.encoder(x)
            if latent_dim is None:
                latent_dim = z_v.size(1)
            elif z_v.size(1) != latent_dim:
                raise ValueError(
                    "All view-specific latent spaces must have the same dimension for "
                    f"common fusion. Got {latent_dim} and {z_v.size(1)} at view {idx}."
                )
            view_specific_latents.append(z_v)

        masked_latents = [
            z_v * mask[:, v].unsqueeze(1)
            for v, z_v in enumerate(view_specific_latents)
        ]

        observed_counts = mask.sum(dim=1, keepdim=True).clamp_min(self.eps)
        common_latent = sum(masked_latents) / observed_counts

        total_loss = torch.tensor(0.0, device=device, dtype=dtype)
        view_specific_recons: List[torch.Tensor] = []
        common_recons: List[torch.Tensor] = []
        per_view_losses: List[torch.Tensor] = []

        for v, (ae, x, z_v) in enumerate(zip(autoencoders, x_views, view_specific_latents)):
            recon_from_specific = ae.decoder(z_v)
            recon_from_common = ae.decoder(common_latent)

            specific_err = self._flatten_per_sample(
                F.mse_loss(recon_from_specific, x, reduction="none")
            )
            common_err = self._flatten_per_sample(
                F.mse_loss(recon_from_common, x, reduction="none")
            )

            weighted_loss = mask[:, v] * (specific_err + common_err)
            total_loss = total_loss + weighted_loss.sum()

            view_specific_recons.append(recon_from_specific)
            common_recons.append(recon_from_common)
            per_view_losses.append(weighted_loss)

        if self.reduction == "mean":
            normalizer = mask.sum().clamp_min(self.eps)
            total_loss = total_loss / normalizer

        if not return_details:
            return total_loss

        details: Dict[str, Union[torch.Tensor, List[torch.Tensor]]] = {
            "mask": mask,
            "view_specific_latents": view_specific_latents,
            "common_latent": common_latent,
            "view_specific_recons": view_specific_recons,
            "common_recons": common_recons,
            "per_view_losses": per_view_losses,
        }
        return total_loss, details



def common_view_specific_reconstruction_loss(
    autoencoders: Sequence[nn.Module],
    x_views: Sequence[torch.Tensor],
    view_masks: TensorOrList,
    reduction: str = "mean",
    return_details: bool = False,
):

    criterion = CommonViewSpecificReconstructionLoss(reduction=reduction)
    return criterion(
        autoencoders=autoencoders,
        x_views=x_views,
        view_masks=view_masks,
        return_details=return_details,
    )
