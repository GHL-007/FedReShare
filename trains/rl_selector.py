import math
import random
from dataclasses import dataclass
from typing import Dict, List, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from utils.mmd import mmd_consistency


class ProtoQNet(nn.Module):
    """Estimate the action values for skipping or uploading a prototype."""

    def __init__(self, state_dim: int = 5, hidden_dim: int = 128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 2),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


@dataclass
class Transition:
    state: torch.Tensor
    action: int
    reward: float
    next_state: torch.Tensor
    done: bool


class ReplayBuffer:
    def __init__(self, capacity: int = 512):
        self.capacity = int(capacity)
        self.buffer: List[Transition] = []
        self.ptr = 0

    def push(self, item: Transition):
        if len(self.buffer) < self.capacity:
            self.buffer.append(item)
        else:
            self.buffer[self.ptr] = item
        self.ptr = (self.ptr + 1) % self.capacity

    def sample(self, batch_size: int) -> List[Transition]:
        return random.sample(self.buffer, min(int(batch_size), len(self.buffer)))

    def __len__(self):
        return len(self.buffer)


def _minmax(values: torch.Tensor) -> torch.Tensor:
    values = torch.nan_to_num(values)
    lo = values.min()
    hi = values.max()
    if float((hi - lo).abs().item()) < 1e-12:
        return torch.full_like(values, 0.5)
    return (values - lo) / (hi - lo + 1e-12)


class RLPrototypeSelector:
    def __init__(self, args, device: torch.device):
        self.args = args
        self.device = device
        self.state_dim = 5
        self.q_net = ProtoQNet(self.state_dim, hidden_dim=args.rl_hidden_dim).to(device)
        self.target_q_net = ProtoQNet(self.state_dim, hidden_dim=args.rl_hidden_dim).to(device)
        self.target_q_net.load_state_dict(self.q_net.state_dict())
        self.optim = torch.optim.Adam(self.q_net.parameters(), lr=args.rl_lr)
        self.buffer = ReplayBuffer(capacity=args.rl_buffer_size)
        self.steps = 0

    def build_candidates(
        self,
        z: torch.Tensor,
        q: torch.Tensor,
        centers: torch.Tensor,
        cross_view_sets: Optional[List[Optional[torch.Tensor]]],
        previous_rewards: torch.Tensor,
    ) -> List[Dict]:
        """Build a reliability-weighted prototype and policy state for each cluster."""

        z = torch.nan_to_num(z.detach())
        q = torch.nan_to_num(q.detach())
        centers = torch.nan_to_num(centers.detach()).to(z.device, dtype=z.dtype)
        assignments = q.argmax(dim=1)
        raw_candidates: List[Dict] = []

        for cluster_id in range(centers.size(0)):
            member_idx = torch.nonzero(assignments == cluster_id, as_tuple=False).squeeze(1)
            if member_idx.numel() == 0:
                # Use the closest embedding when the cluster has no assigned nodes.
                nearest = torch.argmin(torch.sum((z - centers[cluster_id]) ** 2, dim=1))
                member_idx = nearest.reshape(1)

            center = centers[cluster_id]
            squared_dist = torch.sum((z[member_idx] - center.unsqueeze(0)) ** 2, dim=1)
            confidence = q[member_idx, cluster_id]
            local_reliability = confidence * torch.exp(
                -squared_dist / float(self.args.prototype_distance_tau)
            )

            keep = max(
                1,
                int(math.ceil(float(self.args.prototype_top_ratio) * member_idx.numel())),
            )
            order = torch.argsort(local_reliability, descending=True)
            representative_idx = member_idx[order[:keep]]
            representative_reliability = local_reliability[order[:keep]]
            representatives = z[representative_idx]
            prototype = (
                representative_reliability.unsqueeze(1) * representatives
            ).sum(dim=0) / representative_reliability.sum().clamp_min(1e-12)

            other_mask = torch.ones(centers.size(0), device=z.device, dtype=torch.bool)
            other_mask[cluster_id] = False
            if other_mask.any():
                separation = torch.sum(
                    (prototype.unsqueeze(0) - centers[other_mask]) ** 2,
                    dim=1,
                ).min()
            else:
                separation = torch.ones((), device=z.device, dtype=z.dtype)

            historical = None
            if cross_view_sets is not None and cluster_id < len(cross_view_sets):
                historical = cross_view_sets[cluster_id]
                if historical is not None:
                    historical = historical.to(z.device, dtype=z.dtype)

            consistency = mmd_consistency(
                representatives,
                historical,
                sigma=float(self.args.mmd_kernel_sigma),
                temperature=float(self.args.mmd_temperature),
            )

            raw_candidates.append(
                {
                    "cluster_id": cluster_id,
                    "prototype": prototype.detach(),
                    "representatives": representatives.detach(),
                    "mean_confidence": confidence.mean().detach(),
                    "mean_distance": squared_dist.mean().detach(),
                    "separation": separation.detach(),
                    "local_reliability_raw": representative_reliability.mean().detach(),
                    "consistency_raw": None if consistency is None else consistency.detach(),
                }
            )

        if not raw_candidates:
            return []

        local_rel = _minmax(
            torch.stack([item["local_reliability_raw"] for item in raw_candidates])
        )
        separation = _minmax(torch.stack([item["separation"] for item in raw_candidates]))

        for idx, item in enumerate(raw_candidates):
            item["s_in"] = float(local_rel[idx].item())
            item["s_sep"] = float(separation[idx].item())
            if item["consistency_raw"] is None:
                # Use local reliability when cross-view prototypes are unavailable.
                item["s_cv"] = item["s_in"]
            else:
                item["s_cv"] = float(item["consistency_raw"].clamp(0.0, 1.0).item())

        raw_state = torch.stack(
            [
                torch.stack(
                    [
                        item["mean_confidence"],
                        item["mean_distance"],
                        item["separation"],
                        torch.as_tensor(item["s_cv"], device=z.device, dtype=z.dtype),
                        previous_rewards[item["cluster_id"]].to(z.device, dtype=z.dtype),
                    ]
                )
                for item in raw_candidates
            ],
            dim=0,
        )
        normalized_state = torch.stack(
            [_minmax(raw_state[:, column]) for column in range(raw_state.size(1))],
            dim=1,
        )

        for idx, item in enumerate(raw_candidates):
            item["state"] = normalized_state[idx].detach()
        return raw_candidates

    def select_actions(self, candidates: List[Dict], epsilon: float) -> List[Dict]:
        if not candidates:
            return []

        for item in candidates:
            state = item["state"].to(self.device)
            with torch.no_grad():
                q_values = self.q_net(state.unsqueeze(0)).squeeze(0)
            item["upload_q_value"] = float(q_values[1].item())
            if random.random() < float(epsilon):
                action = random.randint(0, 1)
            else:
                action = int(q_values.argmax().item())
            item["action"] = action

        selected = [item for item in candidates if item["action"] == 1]
        if not selected:
            # Ensure at least one upload when the client has candidates.
            best = max(candidates, key=lambda item: item["upload_q_value"])
            best["action"] = 1
            selected = [best]
        return selected

    def add_feedback(
        self,
        previous_candidates: List[Dict],
        rewards: torch.Tensor,
        next_candidates: Optional[List[Dict]],
        done: bool,
    ):
        next_by_cluster = {
            item["cluster_id"]: item["state"].detach().cpu()
            for item in (next_candidates or [])
        }
        for item in previous_candidates:
            state = item["state"].detach().cpu()
            next_state = next_by_cluster.get(item["cluster_id"], torch.zeros_like(state))
            cluster_id = int(item["cluster_id"])
            reward = float(rewards[cluster_id].item())
            self.buffer.push(
                Transition(
                    state=state,
                    action=int(item.get("action", 0)),
                    reward=reward,
                    next_state=next_state,
                    done=bool(done),
                )
            )

    def train_step(self):
        """Apply one DQN update when the replay buffer holds a full batch."""

        if len(self.buffer) < int(self.args.rl_batch_size):
            return None

        batch = self.buffer.sample(self.args.rl_batch_size)
        states = torch.stack([item.state for item in batch]).to(self.device)
        actions = torch.tensor(
            [item.action for item in batch], device=self.device, dtype=torch.long
        )
        rewards = torch.tensor(
            [item.reward for item in batch], device=self.device, dtype=torch.float32
        )
        next_states = torch.stack([item.next_state for item in batch]).to(self.device)
        done = torch.tensor(
            [item.done for item in batch], device=self.device, dtype=torch.float32
        )

        predicted = self.q_net(states).gather(1, actions.unsqueeze(1)).squeeze(1)
        with torch.no_grad():
            target_next = self.target_q_net(next_states).max(dim=1).values
            target = rewards + self.args.rl_gamma * (1.0 - done) * target_next

        loss = F.mse_loss(predicted, target)
        self.optim.zero_grad()
        loss.backward()
        self.optim.step()

        self.steps += 1
        if self.steps % int(self.args.rl_target_update) == 0:
            self.target_q_net.load_state_dict(self.q_net.state_dict())
        return float(loss.detach().item())
