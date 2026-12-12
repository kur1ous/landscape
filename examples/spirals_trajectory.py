"""Project an SGD training path onto its final-centred PCA loss plane.

    python examples/spirals_trajectory.py --out docs

Runs on CPU; writes spirals_trajectory.png in the output directory.
"""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from torch import nn

import landscape as ls
from spirals import make_spirals


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="outputs", type=Path)
    args = ap.parse_args()

    # Small matrix operations cost less without a large thread pool.
    torch.set_num_threads(1)
    torch.manual_seed(0)
    x, y = make_spirals(seed=0)
    model = nn.Sequential(nn.Linear(2, 32), nn.Tanh(), nn.Linear(32, 32), nn.Tanh(), nn.Linear(32, 2))
    loss_fn = nn.CrossEntropyLoss()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.2, momentum=0.9)
    trajectory = ls.Trajectory()
    trajectory.record(model)
    for step in range(1, 801):
        optimizer.zero_grad()
        loss_fn(model(x), y).backward()
        optimizer.step()
        if step % 5 == 0:
            trajectory.record(model)

    with torch.no_grad():
        loss = loss_fn(model(x), y).item()
        accuracy = (model(x).argmax(1) == y).float().mean().item()
    print(f"seed 0; 800 full-batch SGD steps; train loss {loss:.3f}; accuracy {accuracy:.3f}")

    directions, _, explained = ls.pca_directions(trajectory)
    coords = ls.project(trajectory, directions)
    surface = ls.pca_plane(model, loss_fn, [(x, y)], trajectory, steps=41)
    print(f"final-centred PCA energy: PC1 {explained[0]:.1%}, PC2 {explained[1]:.1%}")

    args.out.mkdir(parents=True, exist_ok=True)
    dest = args.out / "spirals_trajectory.png"
    with ls.style.context():
        fig, ax = plt.subplots(figsize=(6.4, 3.8))
        ls.plot_surface(surface, levels=6, ax=ax)
        ls.plot_trajectory(coords, ax, explained=explained)
        ax.set_title("SGD on two spirals / seed 0 / 800 steps")
        fig.savefig(dest)
        plt.close(fig)
    print(f"wrote {dest}")


if __name__ == "__main__":
    main()
