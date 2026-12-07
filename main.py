from __future__ import annotations

import argparse
import os
import warnings

from configs.dblp import demo_arguments
from datasets.dblp import load_dblp
from trains.client import Client
from trains.server import Server
from utils.misc import set_random_seed

os.environ.setdefault("LOKY_MAX_CPU_COUNT", "1")
warnings.filterwarnings("ignore")


def build_args():
    """Parse command-line arguments into the DBLP configuration."""
    parser = argparse.ArgumentParser(description="Run FedReShare on DBLP.")
    parser.add_argument("--seed", type=int, default=0, help="Random seed for the experiment.")
    return parser.parse_args(namespace=demo_arguments())


def main(args):
    set_random_seed(args.seed)
    features, adjacencies, labels = load_dblp(args)

    clients = [
        Client(args, index + 1, features[index], adjacencies[index], labels)
        for index in range(args.n_clients)
    ]
    return Server(args, clients).global_train()


if __name__ == "__main__":
    metrics = main(build_args())
    if metrics is not None:
        acc, nmi, ari, f1 = metrics
        print(
            f"Final :acc {acc:.4f} , nmi {nmi:.4f} "
            f", ari {ari:.4f} , f1 {f1:.4f}"
        )
