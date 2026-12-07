"""Configuration for the DBLP experiment."""

from types import SimpleNamespace

import torch


def demo_arguments():
    """Return the model, optimization, and communication settings."""

    return SimpleNamespace(
        device=torch.device("cuda:0" if torch.cuda.is_available() else "cpu"),
        local_loop=10,
        global_loop=20,
        local_lr=2e-4,
        max_grad_norm=5.0,
        n_enc1=500,
        n_enc2=250,
        n_enc3=100,
        n_z=16,
        n_dec1=100,
        n_dec2=250,
        n_dec3=500,
        rl_lr=1e-3,
        rl_hidden_dim=128,
        rl_buffer_size=512,
        rl_batch_size=8,
        rl_gamma=0.95,
        rl_target_update=20,
        rl_epsilon_start=0.3,
        rl_epsilon_end=0.02,
        rl_epsilon_decay=0.9,
        cluster_loss_weight=0.03,
        prototype_top_ratio=0.1,
        prototype_distance_tau=1.0,
        mmd_kernel_sigma=1.0,
        mmd_temperature=1.0,
        auxiliary_samples=10,
        auxiliary_noise_sigma=0.05,
        alignment_threshold=0.5,
        external_support_threshold=1e-8,
        reliability_beta=1.0,
        reward_improvement_weight=1.0,
        reward_upload_penalty=0.05,
        improvement_temperature=1.0,
        center_momentum=0.1,
        kmeans_n_init=20,
        client_weights="0.25,0.50,0.25",
        client_weight_warmup_rounds=10,
    )
