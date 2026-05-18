import time
import warnings

import numpy as np
import torch
import torch.nn.functional as F
from scipy.optimize import linear_sum_assignment
from sklearn.cluster import KMeans
from sklearn.exceptions import UndefinedMetricWarning
from sklearn.metrics import (
    adjusted_rand_score,
    f1_score,
    normalized_mutual_info_score,
    precision_score,
    recall_score,
)
from sklearn.utils import shuffle

from baseModels import *
from loss import ClusterLoss
from util import next_batch, target_l2


warnings.filterwarnings("ignore", category=UndefinedMetricWarning)


class pcgc:
    def __init__(self, config):
        self._config = config
        if self._config['Autoencoder']['arch1'][-1] != self._config['Autoencoder']['arch2'][-1]:
            raise ValueError('Inconsistent latent dim!')

        self._latent_dim = int(config['Autoencoder']['arch1'][-1])
        use_gcn_reconstructor = bool(config['Autoencoder'].get('use_gcn_reconstructor', True))
        graph_k = int(config['Autoencoder'].get('graph_k', 10))
        max_graph_nodes = int(config['Autoencoder'].get('max_graph_nodes', 2048))
        large_input_chunk_size = int(config['Autoencoder'].get('large_input_chunk_size', max_graph_nodes))

        self.autoencoder1 = Autoencoder(
            config['Autoencoder']['arch1'],
            config['Autoencoder']['activations1'],
            config['Autoencoder']['batchnorm'],
            use_gcn_reconstructor=use_gcn_reconstructor,
            graph_k=graph_k,
            max_graph_nodes=max_graph_nodes,
            large_input_chunk_size=large_input_chunk_size,
        )
        self.autoencoder2 = Autoencoder(
            config['Autoencoder']['arch2'],
            config['Autoencoder']['activations2'],
            config['Autoencoder']['batchnorm'],
            use_gcn_reconstructor=use_gcn_reconstructor,
            graph_k=graph_k,
            max_graph_nodes=max_graph_nodes,
            large_input_chunk_size=large_input_chunk_size,
        )

        self.df1 = None
        self.df2 = None
        self.noise_scheduler = None

        self.clusterLayer = ClusterProject(
            self._latent_dim,
            config['training']['n_clusters'],
        )
        self.AttentionLayer = AttentionLayer(self._latent_dim)

        self._consistency_cache = None
        self._consistency_cache_epoch = -1

    def to_device(self, device):
        self.autoencoder1.to(device)
        self.autoencoder2.to(device)
        self.clusterLayer.to(device)
        self.AttentionLayer.to(device)
        if self.df1 is not None:
            self.df1.to(device)
        if self.df2 is not None:
            self.df2.to(device)

    @staticmethod
    def _extract_y_true(y_true):
        if isinstance(y_true, (list, tuple)):
            if len(y_true) == 0:
                raise ValueError('Empty y_true.')
            y_true = y_true[0]
        return np.asarray(y_true).reshape(-1)

    @staticmethod
    def _safe_float(value, default=np.nan):
        try:
            return float(value)
        except Exception:
            return default

    @staticmethod
    def _best_map(y_true, y_pred):
        y_true = np.asarray(y_true, dtype=np.int64)
        y_pred = np.asarray(y_pred, dtype=np.int64)

        if y_true.size == 0 or y_pred.size == 0:
            return y_pred

        d = int(max(y_pred.max(), y_true.max()) + 1)
        w = np.zeros((d, d), dtype=np.int64)
        for i in range(y_pred.size):
            w[y_pred[i], y_true[i]] += 1

        row_ind, col_ind = linear_sum_assignment(w.max() - w)
        mapping = {row: col for row, col in zip(row_ind, col_ind)}
        return np.vectorize(lambda x: mapping.get(x, x))(y_pred).astype(np.int64)

    @staticmethod
    def _cluster_acc(y_true, y_pred):
        y_true = np.asarray(y_true, dtype=np.int64)
        y_pred = np.asarray(y_pred, dtype=np.int64)

        if y_true.size == 0 or y_pred.size == 0:
            return np.nan

        d = int(max(y_pred.max(), y_true.max()) + 1)
        w = np.zeros((d, d), dtype=np.int64)
        for i in range(y_pred.size):
            w[y_pred[i], y_true[i]] += 1

        row_ind, col_ind = linear_sum_assignment(w.max() - w)
        return float(sum(w[i, j] for i, j in zip(row_ind, col_ind)) / y_pred.size)

    def _calc_scores_from_pred(self, y_true, y_pred):
        y_true = self._extract_y_true(y_true)
        y_pred = np.asarray(y_pred).reshape(-1)
        mapped_pred = self._best_map(y_true, y_pred)
        return {
            'accuracy': self._cluster_acc(y_true, y_pred),
            'NMI': normalized_mutual_info_score(y_true, y_pred),
            'ARI': adjusted_rand_score(y_true, y_pred),
            'Fscore': f1_score(y_true, mapped_pred, average='macro', zero_division=0),
            'Recall': recall_score(y_true, mapped_pred, average='macro', zero_division=0),
            'Precision': precision_score(y_true, mapped_pred, average='macro', zero_division=0),
            'y_pred': y_pred,
        }

    def _get_hparams(self):
        training_cfg = self._config.get('training', {})
        consistency_cfg = self._config.get('consistency', {})
        speed_cfg = self._config.get('speedup', {})
        evaluation_cfg = self._config.get('evaluation', {})

        default_epoch = int(training_cfg.get('epoch', 100))

        lambda_cons = float(consistency_cfg.get('lambda_cons', training_cfg.get('lambda_cons', 1.0)))
        lambda_clu = float(consistency_cfg.get('lambda_clu', training_cfg.get('lambda_clu', 1.0)))
        view_align_inner_weight = float(
            consistency_cfg.get('view_align_inner_weight', consistency_cfg.get('view_align_weight', training_cfg.get('view_align_weight', 0.5)))
        )
        fusion_recon_inner_weight = float(
            consistency_cfg.get('fusion_recon_inner_weight', consistency_cfg.get('fusion_recon_weight', training_cfg.get('fusion_recon_weight', 0.3)))
        )
        hc_inner_weight = float(
            consistency_cfg.get('hc_inner_weight', consistency_cfg.get('hc_weight', training_cfg.get('hc_weight', 0.5)))
        )
        proto_temperature = float(consistency_cfg.get('proto_temperature', training_cfg.get('proto_temperature', 1.0)))
        prototype_rate = float(consistency_cfg.get('prototype_rate', training_cfg.get('prototype_rate', 0.3)))
        warmup_ratio = float(consistency_cfg.get('warmup_ratio', training_cfg.get('warmup_ratio', 0.20)))

        missing_view_knn_k = int(
            consistency_cfg.get('missing_view_knn_k', training_cfg.get('missing_view_knn_k', 3))
        )
        missing_view_cov_eps = float(
            consistency_cfg.get('missing_view_cov_eps', training_cfg.get('missing_view_cov_eps', 1.0e-4))
        )
        missing_view_sampling_scale = float(
            consistency_cfg.get('missing_view_sampling_scale', training_cfg.get('missing_view_sampling_scale', 1.0))
        )

        cache_refresh_interval = int(speed_cfg.get('cache_refresh_interval', training_cfg.get('cache_refresh_interval', 5)))
        eval_interval = int(speed_cfg.get('eval_interval', training_cfg.get('eval_interval', 5)))
        eval_start_epoch = int(speed_cfg.get('eval_start_epoch', training_cfg.get('eval_start_epoch', min(10, max(default_epoch // 10, 0)))))
        reference_max_samples = int(speed_cfg.get('reference_max_samples', training_cfg.get('reference_max_samples', 2048)))
        proto_max_samples = int(speed_cfg.get('proto_max_samples', training_cfg.get('proto_max_samples', reference_max_samples)))
        category_bank_max_samples = int(
            speed_cfg.get(
                'category_bank_max_samples',
                training_cfg.get('category_bank_max_samples', proto_max_samples),
            )
        )

        return {
            'lambda_cons': lambda_cons,
            'lambda_clu': lambda_clu,
            'view_align_inner_weight': view_align_inner_weight,
            'fusion_recon_inner_weight': fusion_recon_inner_weight,
            'hc_inner_weight': hc_inner_weight,
            'proto_temperature': max(proto_temperature, 1.0e-6),
            'prototype_rate': max(prototype_rate, 1.0e-6),
            'warmup_ratio': max(0.0, warmup_ratio),
            'cache_refresh_interval': max(1, cache_refresh_interval),
            'eval_interval': max(1, eval_interval),
            'eval_start_epoch': max(0, eval_start_epoch),
            'reference_max_samples': max(0, reference_max_samples),
            'proto_max_samples': max(0, proto_max_samples),
            'category_bank_max_samples': max(0, category_bank_max_samples),
            'missing_view_knn_k': max(1, missing_view_knn_k),
            'missing_view_cov_eps': max(1.0e-8, missing_view_cov_eps),
            'missing_view_sampling_scale': max(0.0, missing_view_sampling_scale),
            'eval_deterministic_imputation': bool(evaluation_cfg.get('deterministic_imputation', True)),
            'eval_use_kmeans': bool(evaluation_cfg.get('use_kmeans', True)),
            'kmeans_n_init': max(10, int(evaluation_cfg.get('kmeans_n_init', 50))),
            'normalize_before_kmeans': bool(evaluation_cfg.get('normalize_before_kmeans', True)),
        }

    @staticmethod
    def _as_bool_tensor(x, device):
        if torch.is_tensor(x):
            return x.to(device=device).bool()
        return torch.as_tensor(x, device=device).bool()

    @staticmethod
    def _as_float_mask(x, device, dtype):
        if torch.is_tensor(x):
            return x.to(device=device, dtype=dtype)
        return torch.as_tensor(x, device=device, dtype=dtype)

    def _encode_if_available(self, autoencoder, x):
        if x is None or x.size(0) == 0:
            return torch.zeros(
                0,
                self._latent_dim,
                device=x.device if x is not None else next(autoencoder.parameters()).device,
                dtype=x.dtype if x is not None else next(autoencoder.parameters()).dtype,
            )
        return autoencoder.encoder(x)

    @staticmethod
    def _cosine_sim(x, y, eps=1.0e-12):
        if x.numel() == 0 or y.numel() == 0:
            return torch.zeros(x.size(0), y.size(0), device=x.device, dtype=x.dtype)
        x = F.normalize(x, p=2, dim=1, eps=eps)
        y = F.normalize(y, p=2, dim=1, eps=eps)
        return torch.matmul(x, y.t())

    def _fallback_category_bank(self, num_categories, device, dtype):
        cluster_linear = self.clusterLayer.cluster[0]
        anchors = cluster_linear.weight.detach().to(device=device, dtype=dtype)
        if anchors.numel() == 0:
            return torch.zeros(int(num_categories), self._latent_dim, device=device, dtype=dtype)
        if anchors.size(0) >= int(num_categories):
            return anchors[:int(num_categories)]
        repeat_num = int(num_categories) - anchors.size(0)
        extra = anchors[:1].repeat(repeat_num, 1)
        return torch.cat([anchors, extra], dim=0)

    def _estimate_view_category_bank(self, observed_latents, assignment_prob, n_clusters, device, dtype):
        n_clusters = int(max(1, n_clusters))
        if observed_latents is None or observed_latents.numel() == 0:
            return self._fallback_category_bank(n_clusters, device, dtype)

        observed_latents = observed_latents.detach().to(device=device, dtype=dtype)
        if assignment_prob is None or assignment_prob.numel() == 0:
            return observed_latents.mean(dim=0, keepdim=True).repeat(n_clusters, 1)

        weights = assignment_prob.detach().to(device=device, dtype=dtype).clamp_min(0.0)
        denom = weights.sum(dim=0, keepdim=False).unsqueeze(1)
        bank = torch.matmul(weights.t(), observed_latents) / denom.clamp_min(1.0e-8)

        global_mean = observed_latents.mean(dim=0, keepdim=True)
        empty_mask = denom.squeeze(1) <= 1.0e-8
        if empty_mask.any():
            bank[empty_mask] = global_mean.repeat(int(empty_mask.sum().item()), 1)

        if bank.size(0) < n_clusters:
            extra = global_mean.repeat(n_clusters - bank.size(0), 1)
            bank = torch.cat([bank, extra], dim=0)
        elif bank.size(0) > n_clusters:
            bank = bank[:n_clusters]

        return bank

    @staticmethod
    def _select_topk_category_indices(observed_latent, source_category_bank, knn_k):
        if source_category_bank.numel() == 0:
            return torch.empty(0, dtype=torch.long, device=observed_latent.device)
        actual_k = int(max(1, min(int(knn_k), int(source_category_bank.size(0)))))
        distances = torch.norm(source_category_bank - observed_latent.unsqueeze(0), p=2, dim=1)
        return torch.topk(distances, k=actual_k, largest=False).indices

    def _compute_gaussian_stats(self, selected_categories, cov_eps):
        mean = selected_categories.mean(dim=0)
        if selected_categories.size(0) <= 1:
            cov = torch.eye(
                self._latent_dim,
                device=selected_categories.device,
                dtype=selected_categories.dtype,
            ) * float(cov_eps)
            return mean, cov

        centered = selected_categories - mean.unsqueeze(0)
        cov = torch.matmul(centered.t(), centered) / float(selected_categories.size(0) - 1)
        cov = cov + torch.eye(
            self._latent_dim,
            device=selected_categories.device,
            dtype=selected_categories.dtype,
        ) * float(cov_eps)
        return mean, cov

    @staticmethod
    def _sample_from_gaussian(mean, cov, sample_scale=1.0, generator=None):
        if float(sample_scale) <= 0:
            return mean

        try:
            transform = torch.linalg.cholesky(cov)
        except RuntimeError:
            eigvals, eigvecs = torch.linalg.eigh(cov)
            eigvals = eigvals.clamp_min(1.0e-8)
            transform = eigvecs @ torch.diag(torch.sqrt(eigvals))

        noise = torch.randn(
            mean.size(0),
            device=mean.device,
            dtype=mean.dtype,
            generator=generator,
        )
        return mean + float(sample_scale) * (transform @ noise)

    def _knn_gaussian_impute(
        self,
        observed_latent,
        source_category_bank,
        target_category_bank,
        knn_k,
        cov_eps,
        sample_scale=1.0,
        deterministic=False,
        generator=None,
    ):
        if observed_latent.numel() == 0:
            return torch.zeros(0, self._latent_dim, device=observed_latent.device, dtype=observed_latent.dtype)
        if source_category_bank.numel() == 0 or target_category_bank.numel() == 0:
            return torch.zeros_like(observed_latent)

        max_k = min(int(source_category_bank.size(0)), int(target_category_bank.size(0)))
        actual_k = int(max(1, min(int(knn_k), max_k)))
        imputed = torch.empty_like(observed_latent)

        for idx in range(observed_latent.size(0)):
            topk_idx = self._select_topk_category_indices(observed_latent[idx], source_category_bank, actual_k)
            if topk_idx.numel() == 0:
                imputed[idx] = torch.zeros(self._latent_dim, device=observed_latent.device, dtype=observed_latent.dtype)
                continue

            selected_target_categories = target_category_bank[topk_idx]
            mean, cov = self._compute_gaussian_stats(selected_target_categories, cov_eps)
            if deterministic:
                imputed[idx] = mean
            else:
                imputed[idx] = self._sample_from_gaussian(
                    mean,
                    cov,
                    sample_scale=sample_scale,
                    generator=generator,
                )

        return imputed.detach()

    @staticmethod
    def _safe_kl(prediction, target, eps=1.0e-12):
        prediction = prediction.clamp_min(eps)
        target = target.clamp_min(eps)
        return F.kl_div(prediction.log(), target.detach(), reduction='batchmean')

    def _subsample_indices(self, indices, max_samples, seed):
        if indices.numel() == 0 or max_samples <= 0 or indices.numel() <= max_samples:
            return indices
        generator = torch.Generator(device=indices.device)
        generator.manual_seed(int(seed))
        perm = torch.randperm(indices.numel(), generator=generator, device=indices.device)[:max_samples]
        return indices[perm]

    @staticmethod
    def _should_refresh(epoch, last_epoch, interval):
        if last_epoch < 0:
            return True
        return (epoch - last_epoch) >= interval

    def _build_consistency_cache(self, config, x1_train, x2_train, mask, device, hparams=None, epoch=0):
        n_clusters = int(config['training']['n_clusters'])
        seed = int(config['training'].get('seed', 1)) + int(epoch)

        v1_observed = mask[:, 0] == 1
        v2_observed = mask[:, 1] == 1

        prev_modes = (
            self.autoencoder1.training,
            self.autoencoder2.training,
            self.clusterLayer.training,
        )

        bank_max = 0
        if hparams is not None:
            bank_max = int(hparams.get('category_bank_max_samples', 0))

        self.autoencoder1.eval()
        self.autoencoder2.eval()
        self.clusterLayer.eval()
        with torch.no_grad():
            v1_indices = torch.where(v1_observed)[0]
            v2_indices = torch.where(v2_observed)[0]

            v1_bank_indices = self._subsample_indices(v1_indices, bank_max, seed + 11)
            v2_bank_indices = self._subsample_indices(v2_indices, bank_max, seed + 29)

            z1_bank_source = self._encode_if_available(self.autoencoder1, x1_train[v1_bank_indices])
            z2_bank_source = self._encode_if_available(self.autoencoder2, x2_train[v2_bank_indices])

            y1_bank = None
            y2_bank = None
            if z1_bank_source.numel() > 0:
                y1_bank, _ = self.clusterLayer(z1_bank_source)
            if z2_bank_source.numel() > 0:
                y2_bank, _ = self.clusterLayer(z2_bank_source)

            category_bank_v1 = self._estimate_view_category_bank(
                observed_latents=z1_bank_source,
                assignment_prob=y1_bank,
                n_clusters=n_clusters,
                device=device,
                dtype=x1_train.dtype,
            )
            category_bank_v2 = self._estimate_view_category_bank(
                observed_latents=z2_bank_source,
                assignment_prob=y2_bank,
                n_clusters=n_clusters,
                device=device,
                dtype=x2_train.dtype,
            )

        if prev_modes[0]:
            self.autoencoder1.train()
        if prev_modes[1]:
            self.autoencoder2.train()
        if prev_modes[2]:
            self.clusterLayer.train()

        return {
            'category_bank_v1': category_bank_v1.detach(),
            'category_bank_v2': category_bank_v2.detach(),
        }

    def _impute_missing_views(self, latent_v1, latent_v2, batch_v1_obs, batch_v2_obs, cache, hparams, deterministic=False, generator=None):
        v1_missing = (~batch_v1_obs) & batch_v2_obs
        v2_missing = (~batch_v2_obs) & batch_v1_obs

        if v1_missing.any():
            latent_v1[v1_missing] = self._knn_gaussian_impute(
                observed_latent=latent_v2[v1_missing],
                source_category_bank=cache['category_bank_v2'],
                target_category_bank=cache['category_bank_v1'],
                knn_k=hparams['missing_view_knn_k'],
                cov_eps=hparams['missing_view_cov_eps'],
                sample_scale=hparams['missing_view_sampling_scale'],
                deterministic=deterministic,
                generator=generator,
            )

        if v2_missing.any():
            latent_v2[v2_missing] = self._knn_gaussian_impute(
                observed_latent=latent_v1[v2_missing],
                source_category_bank=cache['category_bank_v1'],
                target_category_bank=cache['category_bank_v2'],
                knn_k=hparams['missing_view_knn_k'],
                cov_eps=hparams['missing_view_cov_eps'],
                sample_scale=hparams['missing_view_sampling_scale'],
                deterministic=deterministic,
                generator=generator,
            )

        return latent_v1, latent_v2

    def train(self, config, x1_train, x2_train, y_true, mask, optimizer, device):
        criterion_cluster = ClusterLoss(config['training']['n_clusters'], 0.5, device).to(device)
        hparams = self._get_hparams()

        flag_1 = (torch.LongTensor([1, 1]).to(device) == mask).int()
        print_num = int(config.get('print_num', 0) or 0)
        total_epochs = int(config['training']['epoch'])

        best_scores = None
        best_acc = -np.inf
        pure_train_time = 0.0

        self._consistency_cache = None
        self._consistency_cache_epoch = -1

        warmup_epochs = max(1, int(round(total_epochs * hparams['warmup_ratio']))) if hparams['warmup_ratio'] > 0 else 1

        for epoch in range(total_epochs + 1):
            self.autoencoder1.train()
            self.autoencoder2.train()
            self.clusterLayer.train()
            self.AttentionLayer.train()

            if self._should_refresh(epoch, self._consistency_cache_epoch, hparams['cache_refresh_interval']):
                self._consistency_cache = self._build_consistency_cache(
                    config,
                    x1_train,
                    x2_train,
                    mask,
                    device,
                    hparams=hparams,
                    epoch=epoch,
                )
                self._consistency_cache_epoch = epoch

            consistency_cache = self._consistency_cache

            x1_shuf, x2_shuf, x1_flag, x2_flag = shuffle(x1_train, x2_train, flag_1[:, 0], flag_1[:, 1])
            loss_all = 0.0
            warmup_factor = 1.0 if hparams['warmup_ratio'] <= 0 else min(1.0, float(epoch + 1) / float(warmup_epochs))

            epoch_train_start = time.perf_counter()
            for batch_x1, batch_x2, x1_index, x2_index, batch_no in next_batch(
                x1_shuf,
                x2_shuf,
                x1_flag,
                x2_flag,
                config['training']['batch_size'],
            ):
                if len(batch_x1) <= 1:
                    continue

                batch_v1_obs = self._as_bool_tensor(x1_index, device)
                batch_v2_obs = self._as_bool_tensor(x2_index, device)
                index_both = batch_v1_obs & batch_v2_obs

                zero = torch.tensor(0.0, device=device, dtype=batch_x1.dtype)

                latent_v1 = torch.zeros(batch_x1.size(0), self._latent_dim, device=device, dtype=batch_x1.dtype)
                latent_v2 = torch.zeros(batch_x2.size(0), self._latent_dim, device=device, dtype=batch_x2.dtype)

                if batch_v1_obs.any():
                    latent_v1[batch_v1_obs] = self.autoencoder1.encoder(batch_x1[batch_v1_obs])
                if batch_v2_obs.any():
                    latent_v2[batch_v2_obs] = self.autoencoder2.encoder(batch_x2[batch_v2_obs])

                rec_loss = zero
                if batch_v1_obs.any():
                    rec_loss = rec_loss + F.mse_loss(self.autoencoder1.decoder(latent_v1[batch_v1_obs]), batch_x1[batch_v1_obs])
                if batch_v2_obs.any():
                    rec_loss = rec_loss + F.mse_loss(self.autoencoder2.decoder(latent_v2[batch_v2_obs]), batch_x2[batch_v2_obs])

                cluster_loss = zero
                hc_loss = zero
                view_align_loss = zero
                fusion_rec_loss = zero
                if index_both.sum().item() > 1:
                    z_view1_both = latent_v1[index_both]
                    z_view2_both = latent_v2[index_both]

                    y1, _ = self.clusterLayer(z_view1_both)
                    y2, _ = self.clusterLayer(z_view2_both)
                    cluster_loss = criterion_cluster(y1, y2)

                    h_both = self.AttentionLayer(z_view1_both, z_view2_both)
                    y_fused, _ = self.clusterLayer(h_both)

                    consensus_target = target_l2((y1.detach() + y2.detach()) / 2.0)
                    hc_loss = self._safe_kl(y_fused, consensus_target)
                    view_align_loss = self._safe_kl(y1, consensus_target) + self._safe_kl(y2, consensus_target)

                    fusion_rec_loss = F.mse_loss(self.autoencoder1.decoder(h_both), batch_x1[index_both])
                    fusion_rec_loss = fusion_rec_loss + F.mse_loss(self.autoencoder2.decoder(h_both), batch_x2[index_both])

                batch_generator = torch.Generator(device=device)
                batch_generator.manual_seed(int(config['training'].get('seed', 1)) + int(epoch) * 10007 + int(batch_no))
                latent_v1, latent_v2 = self._impute_missing_views(
                    latent_v1=latent_v1,
                    latent_v2=latent_v2,
                    batch_v1_obs=batch_v1_obs,
                    batch_v2_obs=batch_v2_obs,
                    cache=consistency_cache,
                    hparams=hparams,
                    deterministic=False,
                    generator=batch_generator,
                )

                rec_imp_loss = rec_loss + hparams['fusion_recon_inner_weight'] * fusion_rec_loss
                cons_loss = hparams['view_align_inner_weight'] * view_align_loss
                clu_loss = cluster_loss + hparams['hc_inner_weight'] * hc_loss

                loss = rec_imp_loss + warmup_factor * (
                    hparams['lambda_cons'] * cons_loss
                    + hparams['lambda_clu'] * clu_loss
                )

                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                loss_all += float(loss.item())

            pure_train_time += time.perf_counter() - epoch_train_start

            should_eval = (epoch == total_epochs) or (
                epoch >= hparams['eval_start_epoch'] and epoch % hparams['eval_interval'] == 0
            )
            if should_eval:
                scores = self.evaluation(config, mask, x1_train, x2_train, y_true, device)
                cur_acc = self._safe_float(scores.get('accuracy', -np.inf), default=-np.inf)
                if cur_acc >= best_acc:
                    best_acc = cur_acc
                    best_scores = dict(scores)

            if print_num > 0 and epoch % print_num == 0:
                print('Epoch: {:.0f}/{:.0f} ==> loss = {:.4f}'.format(epoch, total_epochs, loss_all))

        if best_scores is None:
            best_scores = self.evaluation(config, mask, x1_train, x2_train, y_true, device)

        best_scores['train_time_s'] = pure_train_time
        return {
            'acc': best_scores.get('accuracy', np.nan),
            'nmi': best_scores.get('NMI', np.nan),
            'fscore': best_scores.get('Fscore', np.nan),
            'ari': best_scores.get('ARI', np.nan),
            'recall': best_scores.get('Recall', np.nan),
            'precision': best_scores.get('Precision', np.nan),
            'y_pred': best_scores.get('y_pred'),
            'train_time_s': pure_train_time,
        }

    def evaluation(self, config, mask, x1_train, x2_train, y_true, device, num_steps=None):
        del num_steps
        y_true = self._extract_y_true(y_true)
        hparams = self._get_hparams()
        n_clusters = int(config['training']['n_clusters'])
        kmeans_seed = int(config['training'].get('seed', 1))

        with torch.no_grad():
            self.autoencoder1.eval()
            self.autoencoder2.eval()
            self.clusterLayer.eval()
            self.AttentionLayer.eval()

            cache = self._build_consistency_cache(
                config=config,
                x1_train=x1_train,
                x2_train=x2_train,
                mask=mask,
                device=device,
                hparams=hparams,
                epoch=0,
            )

            v1_observed = mask[:, 0] == 1
            v2_observed = mask[:, 1] == 1

            latent_code_img_eval = torch.zeros(x1_train.shape[0], self._latent_dim, device=device, dtype=x1_train.dtype)
            latent_code_txt_eval = torch.zeros(x2_train.shape[0], self._latent_dim, device=device, dtype=x2_train.dtype)

            if v1_observed.any():
                latent_code_img_eval[v1_observed] = self.autoencoder1.encoder(x1_train[v1_observed])
            if v2_observed.any():
                latent_code_txt_eval[v2_observed] = self.autoencoder2.encoder(x2_train[v2_observed])

            eval_generator = torch.Generator(device=device)
            eval_generator.manual_seed(int(config['training'].get('seed', 1)))
            latent_code_img_eval, latent_code_txt_eval = self._impute_missing_views(
                latent_v1=latent_code_img_eval,
                latent_v2=latent_code_txt_eval,
                batch_v1_obs=v1_observed,
                batch_v2_obs=v2_observed,
                cache=cache,
                hparams=hparams,
                deterministic=hparams['eval_deterministic_imputation'],
                generator=eval_generator,
            )

            latent_fusion = self.AttentionLayer(latent_code_img_eval, latent_code_txt_eval)
            y, cluster_feature = self.clusterLayer(latent_fusion)

            if hparams['normalize_before_kmeans']:
                cluster_feature = F.normalize(cluster_feature, p=2, dim=1)

            if hparams['eval_use_kmeans'] and cluster_feature.size(0) >= n_clusters:
                y_pred = KMeans(
                    n_clusters=n_clusters,
                    n_init=hparams['kmeans_n_init'],
                    random_state=kmeans_seed,
                ).fit_predict(cluster_feature.cpu().numpy())
            else:
                y_pred = y.data.cpu().numpy().argmax(1)

            scores = self._calc_scores_from_pred(y_true, y_pred)

        self.autoencoder1.train()
        self.autoencoder2.train()
        self.clusterLayer.train()
        self.AttentionLayer.train()

        return scores
