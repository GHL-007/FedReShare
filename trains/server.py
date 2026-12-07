from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from scipy.optimize import linear_sum_assignment

from models.sdcn import GCN


class Server:
    """Coordinate shared model updates and cross-view prototype alignment."""

    def __init__(self, args, clis):
        self.args = args
        self.clis = clis
        self.num_classes = int(clis[0].num_classes)
        self.device = args.device

        self.global_model = GCN(
            args.n_enc1,
            args.n_enc2,
            args.n_enc3,
            args.n_dec1,
            args.n_dec2,
            args.n_dec3,
            n_input=clis[0].X.shape[1],
            n_z=args.n_z,
            n_clusters=args.num_classes,
            device=args.device,
        ).to(args.device)
        self.W = {
            name: parameter for name, parameter in self.global_model.named_parameters()
        }
        # Keep the cluster centers specific to each view.
        self.shared_keys = [name for name in self.W if name != "cluster_layer"]
        self.previous_consensus: Optional[List[torch.Tensor]] = None
        self.current_round = 0

    def _client_weights(self) -> np.ndarray:
        """Interpolate from uniform to configured client weights during warmup."""

        configured = getattr(self.args, "client_weights", None)
        if configured is None:
            return np.full(len(self.clis), 1.0 / len(self.clis), dtype=np.float64)
        if isinstance(configured, str):
            configured = [float(value) for value in configured.split(",")]
        weights = np.asarray(configured, dtype=np.float64)
        if weights.shape != (len(self.clis),):
            raise ValueError(
                f"Expected {len(self.clis)} client weights, got {weights.tolist()}."
            )
        if np.any(weights < 0) or float(weights.sum()) <= 0:
            raise ValueError("Client weights must be non-negative with a positive sum.")
        target = weights / weights.sum()
        warmup_rounds = int(getattr(self.args, "client_weight_warmup_rounds", 0))
        if warmup_rounds <= 1:
            return target
        progress = min(
            1.0,
            max(0.0, float(self.current_round) / float(warmup_rounds - 1)),
        )
        uniform = np.full(len(self.clis), 1.0 / len(self.clis), dtype=np.float64)
        return (1.0 - progress) * uniform + progress * target

    def _initialize_clients(self):
        for client in self.clis:
            client.initialize_from_server(self.W)

    def _fedavg_shared_parameters(self):
        client_weights = self._client_weights()
        for name in self.shared_keys:
            values = [
                torch.nan_to_num(client.W[name].detach()).to(self.device)
                for client in self.clis
            ]
            average = sum(
                float(weight) * value
                for weight, value in zip(client_weights, values)
            )
            self.W[name].data.copy_(average)

    def _alignment_for_pair(self, source_uploads: List[Dict], receiver) -> torch.Tensor:
        """Match source prototypes to receiver clusters using auxiliary probes (Eqs. 9–12).

        Matrix rows index source uploads. Columns index receiver clusters.
        """

        p_count = len(source_uploads)
        if p_count == 0:
            return torch.zeros((0, self.num_classes), dtype=torch.float32)

        repeat = int(self.args.auxiliary_samples)
        noise_sigma = float(self.args.auxiliary_noise_sigma)
        batches = []
        for upload in source_uploads:
            prototype = upload["prototype"].to(self.device, dtype=torch.float32)
            noise = torch.randn(
                (repeat, prototype.numel()),
                device=self.device,
                dtype=prototype.dtype,
            ) * noise_sigma
            batches.append(prototype.unsqueeze(0) + noise)

        auxiliary = torch.cat(batches, dim=0)
        _, hard_labels = receiver.probe_auxiliary_samples(auxiliary)
        hard_labels = hard_labels.reshape(p_count, repeat)

        counts = torch.zeros((p_count, self.num_classes), dtype=torch.float32)
        for proto_idx in range(p_count):
            counts[proto_idx] = torch.bincount(
                hard_labels[proto_idx], minlength=self.num_classes
            ).float()
        preliminary = counts / float(repeat)

        row_ind, col_ind = linear_sum_assignment(-preliminary.numpy())
        matching = torch.zeros_like(preliminary)
        matching[row_ind, col_ind] = 1.0
        effective = matching * preliminary
        effective[effective < float(self.args.alignment_threshold)] = 0.0
        return effective

    def _align_all(
        self, packets: List[Dict]
    ) -> Dict[Tuple[int, int], torch.Tensor]:
        alignments: Dict[Tuple[int, int], torch.Tensor] = {}
        for receiver_idx, receiver in enumerate(self.clis):
            for source_idx, packet in enumerate(packets):
                if receiver_idx == source_idx:
                    continue
                alignments[(receiver_idx, source_idx)] = self._alignment_for_pair(
                    packet["uploads"], receiver
                )
        return alignments

    def _fuse_consensus(
        self,
        packets: List[Dict],
        alignments: Dict[Tuple[int, int], torch.Tensor],
    ):
        """Fuse aligned uploads by reliability for each receiver cluster (Eqs. 13–14)."""

        n_clients = len(self.clis)
        consensus: List[torch.Tensor] = []
        cross_view_sets: List[List[Optional[torch.Tensor]]] = []
        support = torch.zeros(
            (n_clients, self.num_classes), device=self.device, dtype=torch.float32
        )

        for receiver_idx, packet in enumerate(packets):
            local_centers = packet["local_centers"].to(
                self.device, dtype=torch.float32
            )
            receiver_consensus = []
            receiver_cross_sets: List[Optional[torch.Tensor]] = []

            for cluster_id in range(self.num_classes):
                numerator = torch.zeros_like(local_centers[cluster_id])
                aligned_prototypes = []

                for source_idx, source_packet in enumerate(packets):
                    if source_idx == receiver_idx:
                        continue
                    effective = alignments[(receiver_idx, source_idx)]
                    for proto_idx, upload in enumerate(source_packet["uploads"]):
                        weight = float(effective[proto_idx, cluster_id].item())
                        if weight <= 0:
                            continue
                        reliability = float(upload["reliability"])
                        coefficient = reliability * weight
                        prototype = upload["prototype"].to(
                            self.device, dtype=local_centers.dtype
                        )
                        numerator += coefficient * prototype
                        support[receiver_idx, cluster_id] += coefficient
                        aligned_prototypes.append(prototype)

                # With weak external support, reuse the last consensus if available.
                current_support = float(support[receiver_idx, cluster_id].item())
                if current_support > float(self.args.external_support_threshold):
                    fused = numerator / support[receiver_idx, cluster_id].clamp_min(1e-12)
                elif self.previous_consensus is not None:
                    fused = self.previous_consensus[receiver_idx][cluster_id].to(
                        self.device, dtype=local_centers.dtype
                    )
                else:
                    fused = local_centers[cluster_id]

                receiver_consensus.append(fused)
                receiver_cross_sets.append(
                    torch.stack(aligned_prototypes, dim=0).detach().cpu()
                    if aligned_prototypes
                    else None
                )

            consensus.append(torch.stack(receiver_consensus, dim=0))
            cross_view_sets.append(receiver_cross_sets)

        self.previous_consensus = [value.detach().cpu() for value in consensus]
        return consensus, cross_view_sets, support

    def _calculate_rewards(
        self,
        packets: List[Dict],
        alignments: Dict[Tuple[int, int], torch.Tensor],
        consensus: List[torch.Tensor],
        support: torch.Tensor,
    ) -> List[torch.Tensor]:
        """Reward each upload for its contribution and consistency gains (Eqs. 16–17)."""

        n_clients = len(self.clis)
        rewards = [
            torch.zeros(self.num_classes, dtype=torch.float32)
            for _ in range(n_clients)
        ]
        tau = max(float(self.args.improvement_temperature), 1e-8)

        for source_idx, source_packet in enumerate(packets):
            for proto_idx, upload in enumerate(source_packet["uploads"]):
                prototype = upload["prototype"].to(self.device, dtype=torch.float32)
                reliability = float(upload["reliability"])
                contributions = []
                improvements = []

                for receiver_idx, receiver_packet in enumerate(packets):
                    if receiver_idx == source_idx:
                        continue
                    effective = alignments[(receiver_idx, source_idx)]
                    local_centers = receiver_packet["local_centers"].to(
                        self.device, dtype=torch.float32
                    )

                    for cluster_id in range(self.num_classes):
                        weight = float(effective[proto_idx, cluster_id].item())
                        if weight <= 0:
                            continue

                        denominator = support[receiver_idx, cluster_id].clamp_min(1e-12)
                        alpha = reliability * weight / float(denominator.item())
                        contributions.append(alpha)

                        before_distance = torch.sum(
                            (prototype - local_centers[cluster_id]) ** 2
                        )
                        after_distance = torch.sum(
                            (prototype - consensus[receiver_idx][cluster_id]) ** 2
                        )
                        before_consistency = torch.exp(-before_distance / tau)
                        after_consistency = torch.exp(-after_distance / tau)
                        improvements.append(
                            float((after_consistency - before_consistency).item())
                        )

                contribution = max(contributions) if contributions else 0.0
                improvement = max(improvements) if improvements else 0.0
                reward = (
                    contribution
                    + float(self.args.reward_improvement_weight) * improvement
                    - float(self.args.reward_upload_penalty)
                )
                cluster_id = int(upload["cluster_id"])
                rewards[source_idx][cluster_id] = float(reward)
        return rewards

    def _send_feedback(
        self,
        consensus: List[torch.Tensor],
        rewards: List[torch.Tensor],
        cross_view_sets: List[List[Optional[torch.Tensor]]],
    ):
        shared = {name: self.W[name] for name in self.shared_keys}
        for client_idx, client in enumerate(self.clis):
            client.receive_server_feedback(
                shared_weights=shared,
                consensus=consensus[client_idx],
                rewards=rewards[client_idx],
                cross_view_sets=cross_view_sets[client_idx],
            )

    def global_train(self) -> Optional[np.ndarray]:
        """Run the communication rounds and return the last round's metrics."""

        self._initialize_clients()
        final_metrics = None

        for round_idx in range(int(self.args.global_loop)):
            self.current_round = round_idx
            packets = []
            client_metrics = []
            for client in self.clis:
                metrics, packet = client.local_train()
                client_metrics.append(metrics)
                packets.append(packet)

            self._fedavg_shared_parameters()
            alignments = self._align_all(packets)
            consensus, cross_view_sets, support = self._fuse_consensus(
                packets, alignments
            )
            rewards = self._calculate_rewards(
                packets, alignments, consensus, support
            )
            self._send_feedback(
                consensus,
                rewards,
                cross_view_sets,
            )

            final_metrics = np.average(
                np.asarray(client_metrics, dtype=np.float64),
                axis=0,
                weights=self._client_weights(),
            )

        for client in self.clis:
            client.finalize_reinforcement()

        return final_metrics
