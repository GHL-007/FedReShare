"""Graph autoencoder and clustering objective used by the clients."""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.parameter import Parameter


class GNNLayer(nn.Module):
    def __init__(self, in_features, out_features):
        super(GNNLayer, self).__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.weight = Parameter(torch.FloatTensor(in_features, out_features))
        torch.nn.init.xavier_uniform_(self.weight)

    def forward(self, features, adj, active=True):
        support = torch.mm(features, self.weight)
        if getattr(adj, 'is_sparse', False):
            output = torch.spmm(adj, support)
        else:
            output = torch.mm(adj, support)
        if active:
            output = F.relu(output)
        return output


class GCN(nn.Module):
    def __init__(
        self,
        n_enc_1,
        n_enc_2,
        n_enc_3,
        n_dec_1,
        n_dec_2,
        n_dec_3,
        n_input,
        n_z,
        n_clusters,
        device,
    ):
        super().__init__()
        self.device = device
        self.gnn_1 = GNNLayer(n_input, n_enc_1)
        self.gnn_2 = GNNLayer(n_enc_1, n_enc_2)
        self.gnn_3 = GNNLayer(n_enc_2, n_enc_3)
        self.gnn_4 = GNNLayer(n_enc_3, n_z)
        self.gnn_5 = GNNLayer(n_z, n_dec_1)
        self.gnn_6 = GNNLayer(n_dec_1, n_dec_2)
        self.gnn_7 = GNNLayer(n_dec_2, n_dec_3)
        self.gnn_8 = GNNLayer(n_dec_3, n_input)

        self.cluster_layer = Parameter(torch.empty(n_clusters, n_z))
        torch.nn.init.xavier_normal_(self.cluster_layer)

    def forward(self, x, adj):
        x = x.to(self.device)
        adj = adj.to(self.device)
        h = self.gnn_1(x, adj, active=True)
        h = self.gnn_2(h, adj, active=True)
        h = self.gnn_3(h, adj, active=True)
        z = self.gnn_4(h, adj, active=True)
        h = self.gnn_5(z, adj, active=True)
        h = self.gnn_6(h, adj, active=True)
        h = self.gnn_7(h, adj, active=True)
        h = self.gnn_8(h, adj, active=True)

        squared_distance = torch.sum(
            torch.pow(z.unsqueeze(1) - self.cluster_layer, 2), dim=2
        )
        q = 1.0 / (1.0 + squared_distance)
        q = q.pow((1 + 1.0) / 2.0)
        q = (q.t() / torch.sum(q, 1)).t()
        return q, h, z


def target_distribution(q):
    weight = q**2 / q.sum(0)
    return (weight.t() / weight.sum(1)).t()
