import os
from typing import Dict, List, Optional

import torch
import torch.nn.functional as F
from sklearn.cluster import KMeans

from models.sdcn import GCN, target_distribution

from .clustering import evaluate_embedding
from .rl_selector import RLPrototypeSelector

os.environ.setdefault("LOKY_MAX_CPU_COUNT", "1")


class Client:
    """Train one graph view and select prototypes for cross-view alignment."""

    def __init__(self, args, cid, X, A, Y):
        self.args = args
        self.cid = int(cid)
        self.local_loop = int(args.local_loop)
        self.num_classes = int(args.num_classes)
        self.device = args.device

        self.X = X.to(self.device)
        self.A = A.to(self.device)
        self.Y = Y.to(self.device)

        self.model = GCN(
            args.n_enc1,
            args.n_enc2,
            args.n_enc3,
            args.n_dec1,
            args.n_dec2,
            args.n_dec3,
            n_input=self.X.shape[1],
            n_z=args.n_z,
            n_clusters=args.num_classes,
            device=self.device,
        ).to(self.device)
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=args.local_lr)
        self.W = {name: parameter for name, parameter in self.model.named_parameters()}

        # Preserve the Torch RNG state used to initialize later graph models.
        cpu_rng_state = torch.get_rng_state()
        cuda_rng_state = (
            torch.cuda.get_rng_state(self.device)
            if self.device.type == "cuda"
            else None
        )
        self.proto_selector = RLPrototypeSelector(args, device=self.device)
        torch.set_rng_state(cpu_rng_state)
        if cuda_rng_state is not None:
            torch.cuda.set_rng_state(cuda_rng_state, self.device)
        self.rl_epsilon = float(args.rl_epsilon_start)

        self.cross_view_sets: List[Optional[torch.Tensor]] = [
            None for _ in range(self.num_classes)
        ]
        self.last_server_rewards = torch.zeros(self.num_classes, dtype=torch.float32)
        self.feedback_ready = False
        self.pending_candidates: Optional[List[Dict]] = None

    def initialize_from_server(self, weights: Dict[str, torch.Tensor]):
        """Copy the starting weights and initialize this view's cluster centers."""

        for name, value in weights.items():
            if name in self.W:
                self.W[name].data.copy_(value.data.to(self.device))
        self.model.eval()
        with torch.no_grad():
            _, _, embedding = self.model(self.X, self.A)
        kmeans = KMeans(
            n_clusters=self.num_classes,
            n_init=int(getattr(self.args, "kmeans_n_init", 20)),
        )
        kmeans.fit(embedding.detach().cpu().numpy())
        initialized_centers = torch.from_numpy(kmeans.cluster_centers_).to(
            self.device, dtype=self.model.cluster_layer.dtype
        )
        self.model.cluster_layer.data.copy_(initialized_centers)

    def receive_server_feedback(
        self,
        shared_weights: Dict[str, torch.Tensor],
        consensus: torch.Tensor,
        rewards: torch.Tensor,
        cross_view_sets: List[Optional[torch.Tensor]],
    ):
        """Apply shared weights, update local centers, and cache policy feedback."""

        for name, value in shared_weights.items():
            if name in self.W and name != "cluster_layer":
                self.W[name].data.copy_(value.data.to(self.device))

        mu = float(self.args.center_momentum)
        consensus = consensus.to(
            self.device, dtype=self.model.cluster_layer.dtype
        )
        updated = (1.0 - mu) * self.model.cluster_layer.data + mu * consensus
        self.model.cluster_layer.data.copy_(updated)

        self.last_server_rewards = rewards.detach().float().cpu()
        self.feedback_ready = True
        self.cross_view_sets = [
            None if value is None else value.detach().float().cpu()
            for value in cross_view_sets
        ]

    def probe_auxiliary_samples(self, latent_samples: torch.Tensor):
        """Assign auxiliary samples to this view's centers with a Student-t kernel."""

        samples = latent_samples.to(
            self.device, dtype=self.model.cluster_layer.dtype
        )
        with torch.no_grad():
            squared_distance = torch.sum(
                (
                    samples.unsqueeze(1)
                    - self.model.cluster_layer.detach().unsqueeze(0)
                )
                ** 2,
                dim=2,
            )
            soft = 1.0 / (1.0 + squared_distance)
            soft = soft / soft.sum(dim=1, keepdim=True).clamp_min(1e-12)
            hard = soft.argmax(dim=1)
        return soft.detach().cpu(), hard.detach().cpu()

    def _train_local_model(self):
        """Run this round's local autoencoder updates."""

        for local_step in range(self.local_loop):
            self.model.train()
            q, x_reconstructed, z = self.model(self.X, self.A)
            if not (
                torch.isfinite(q).all()
                and torch.isfinite(x_reconstructed).all()
                and torch.isfinite(z).all()
            ):
                raise FloatingPointError(
                    f"Client {self.cid} produced non-finite local representations "
                    f"at local step {local_step + 1}/{self.local_loop}."
                )

            target = target_distribution(q.detach())
            reconstruction = F.mse_loss(x_reconstructed, self.X)
            clustering = F.kl_div(
                q.clamp_min(1e-12).log(),
                target.clamp_min(1e-12),
                reduction="batchmean",
            )
            loss = reconstruction + float(self.args.cluster_loss_weight) * clustering
            if not torch.isfinite(loss):
                raise FloatingPointError(
                    f"Client {self.cid} produced non-finite loss at local step "
                    f"{local_step + 1}/{self.local_loop}: "
                    f"reconstruction={float(reconstruction.detach().cpu())}, "
                    f"clustering={float(clustering.detach().cpu())}."
                )

            self.optimizer.zero_grad()
            loss.backward()
            bad_gradients = [
                name
                for name, parameter in self.model.named_parameters()
                if parameter.grad is not None
                and not torch.isfinite(parameter.grad).all()
            ]
            if bad_gradients:
                raise FloatingPointError(
                    f"Client {self.cid} produced non-finite gradients at local "
                    f"step {local_step + 1}/{self.local_loop}: "
                    + ", ".join(bad_gradients)
                )
            max_grad_norm = getattr(self.args, "max_grad_norm", None)
            if max_grad_norm is not None and float(max_grad_norm) > 0:
                torch.nn.utils.clip_grad_norm_(
                    self.model.parameters(), float(max_grad_norm)
                )
            self.optimizer.step()

    def _build_upload_packet(self, z: torch.Tensor, q: torch.Tensor):
        """Update the upload policy and package the selected prototypes."""

        centers = self.model.cluster_layer.detach()
        candidates = self.proto_selector.build_candidates(
            z=z,
            q=q,
            centers=centers,
            cross_view_sets=self.cross_view_sets,
            previous_rewards=self.last_server_rewards,
        )

        # Current candidates provide next states for the previous round's actions.
        if self.pending_candidates is not None and self.feedback_ready:
            self.proto_selector.add_feedback(
                previous_candidates=self.pending_candidates,
                rewards=self.last_server_rewards,
                next_candidates=candidates,
                done=False,
            )
            self.proto_selector.train_step()
            self.pending_candidates = None
            self.feedback_ready = False

        selected = self.proto_selector.select_actions(
            candidates, epsilon=self.rl_epsilon
        )
        self.rl_epsilon = max(
            float(self.args.rl_epsilon_end),
            self.rl_epsilon * float(self.args.rl_epsilon_decay),
        )

        beta = float(self.args.reliability_beta)
        for item in candidates:
            item["reliability"] = (
                item["s_in"] + item["s_sep"] + beta * item["s_cv"]
            ) / (2.0 + beta)

        # Cache each action and state until the server returns its reward.
        self.pending_candidates = [
            {
                "cluster_id": int(item["cluster_id"]),
                "state": item["state"].detach().cpu(),
                "action": int(item["action"]),
            }
            for item in candidates
        ]

        uploads = [
            {
                "cluster_id": int(item["cluster_id"]),
                "prototype": item["prototype"].detach().cpu(),
                "reliability": float(item["reliability"]),
            }
            for item in selected
        ]
        return {
            "uploads": uploads,
            "local_centers": centers.detach().cpu(),
        }

    def local_train(self):
        """Evaluate the final local embeddings and build the prototype packet."""

        self._train_local_model()
        self.model.eval()
        with torch.no_grad():
            q, _, z = self.model(self.X, self.A)

        metrics = (0.0, 0.0, 0.0, 0.0)
        if self.local_loop > 0:
            metrics = evaluate_embedding(
                self.args,
                self.Y.detach().cpu().numpy(),
                z.detach().cpu().numpy(),
            )[:4]
        packet = self._build_upload_packet(z, q)
        return metrics, packet

    def finalize_reinforcement(self):
        """Record the terminal transition and apply the final policy update."""

        if self.pending_candidates is not None and self.feedback_ready:
            self.proto_selector.add_feedback(
                previous_candidates=self.pending_candidates,
                rewards=self.last_server_rewards,
                next_candidates=None,
                done=True,
            )
            self.proto_selector.train_step()
            self.pending_candidates = None
            self.feedback_ready = False
