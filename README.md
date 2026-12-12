# landscape

Loss landscape plots for small PyTorch models, using the filter-normalized
random directions from Li, Xu, Taylor, Studer and Goldstein,
"Visualizing the Loss Landscape of Neural Nets" (NeurIPS 2018,
[arXiv:1712.09913](https://arxiv.org/abs/1712.09913)).

Given a model, a loss and a data loader it computes 1D slices (along a random
direction, or between two checkpoints) and 2D contour slices. Everything is
sized for models you can train on a laptop CPU.

![init to trained interpolation and a 2D slice around the trained weights](docs/spirals.png)

## Use

```
pip install -e .
python examples/spirals.py    # trains a small MLP, writes outputs/spirals.png
```

```python
import landscape as ls

# model is trained; loader yields (x, y); loss_fn returns a batch mean
dx = ls.random_direction(model, seed=1)
dy = ls.random_direction(model, seed=2)

surface = ls.plane_slice(model, loss_fn, loader, dx, dy, xspan=(-0.6, 0.6), yspan=(-0.6, 0.6))
ls.plot_surface(surface).figure.savefig("plane.png")

curve = ls.between_checkpoints(model, loss_fn, loader, init_state, trained_state)
ls.plot_curve(curve).figure.savefig("path.png")
```

For a mean loss line with a min-max band, use
`curves = ls.along_random_directions(model, loss_fn, loader, n=5, seed=0)`
then `ls.plot_curve_band(curves)`. Directions use consecutive seeds and shared data.

For loss increases at relative filter radii, use
`profile = ls.radial_profile(model, loss_fn, loader, [0, 0.1, 0.5], n_directions=8, seed=0)`.
Its `.mean` and `.std` arrays summarize increases over the same sampled directions
at each radius; `.std` is the population standard deviation (zero for one direction).

`python examples/spirals_trajectory.py` records full-batch SGD every 5 steps and writes `outputs/spirals_trajectory.png`.
The hollow marker is initialization; vermilion is step 800. Contours show loss in the PCA plane, not the original path's losses; percentages measure final-centred energy.
![SGD trajectory projected onto a two-spirals PCA loss plane](docs/spirals_trajectory.png)

## Notes

- A direction has, in every filter, the norm of the matching weight filter, so
  alpha = 1 is a step of 100% of the weights' scale in each layer. Biases and
  BatchNorm parameters are not perturbed, as in the paper.
- The loader is read once and held in memory, and the model is evaluated in eval
  mode, so every grid point sees the same data and dropout is off. The model's
  weights and train/eval flags are restored afterwards.
- Use `ls.subsample(loader, n=1000, seed=7)` for a fixed subset in loader order,
  or `ls.Evaluator(model, loss_fn, loader, max_examples=1000, seed=7)` to cap
  evaluation data. Sampling reads the full loader; reproducibility requires
  the same input order. The helper rejects `n` larger than the dataset.
- 2D grids are evaluated with `torch.func.vmap` in chunks; if the model or loss
  cannot be vmapped it falls back to a per-point loop with a warning.
  Use `plane_slice(..., chunk="auto", budget_mb=256)` to estimate a chunk from
  parameter sizes and a forward probe. The MiB budget covers estimated extra
  working memory, not total usage; it is a heuristic, not a memory limit.
- Pass `metric_fn=ls.accuracy` to either curve helper, `plane_slice`, or
  `Evaluator` to also measure top-1 accuracy from `(N, C)` class scores and
  `(N,)` class labels. Slice results store a matching `.metric` array;
  `Evaluator.evaluate(thetas)` returns `(losses, metrics)`. Custom metrics
  must return a scalar tensor with the batch mean; without one, metrics is `None`.
  `plot_curve` draws metrics as dashed lines on a separate right-hand scale.
- Between two checkpoints only parameters are interpolated. BatchNorm running
  statistics stay whatever `model` currently holds.
- Pass `center=state_dict` to `along_direction` or `plane_slice` to slice
  around another checkpoint's parameters. Buffers still come from `model`;
  the model and checkpoint are left unchanged. Directions keep their given scale.
- `ls.direction_between(start, end, model)` normalizes checkpoint differences
  to the model's filter norms. `ls.orthogonalize(dy, dx)` removes the flat
  projection onto `dx`, then restores `dy`'s filter norms; that rescaling can
  change the final dot product. Unchanged or collapsed filters stay zero.

Needs Python 3.11+, torch, numpy and matplotlib 3.9+ (older matplotlib builds
do not import under numpy 2).

MIT licensed.
