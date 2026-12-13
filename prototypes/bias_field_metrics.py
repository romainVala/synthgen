"""Global metrics of the bias field on many draws, TorchIO 1.x (RandomBiasField) or 2.x (BiasField).

The field is applied to an image of ones, so the output is the field itself. Metrics, inside an ellipsoid
"brain" mask:
  log_std      std of log(field)                     (overall strength)
  ratio_p99_p1 field p99 / p1                          (intensity spread, as seen on a tissue)
  corr_mm      distance at which the autocorrelation of log(field) drops to 0.5 (mean of the 3 axes, mm)
               (smoothness: large = slow variation)

    python prototypes/bias_field_metrics.py --out bias_v1.csv            # 1.x defaults of the configs
    python prototypes/bias_field_metrics.py --std 0.1 0.2 --scale 0.025 --out bias_v2.csv
"""
import argparse
import csv

import numpy as np
import torch
import torchio as tio

TIO2 = hasattr(tio, "SubjectsBatch")


def ellipsoid_mask(shape):
    grids = np.meshgrid(*[np.linspace(-1, 1, s) for s in shape], indexing="ij")
    r = sum((g / 0.8) ** 2 for g in grids)
    return torch.from_numpy(r <= 1)


def corr_length(logf, mask, spacing):
    """Half-height autocorrelation length (mm) of the masked, centred log field, mean of the 3 axes."""
    x = torch.where(mask, logf - logf[mask].mean(), torch.zeros_like(logf))
    var = (x * x).sum()
    out = []
    for ax in range(3):
        n = x.shape[ax]
        for lag in range(1, n):
            a = x.narrow(ax, 0, n - lag)
            b = x.narrow(ax, lag, n - lag)
            if (a * b).sum() / var < 0.5:
                out.append(lag * spacing)
                break
        else:
            out.append(n * spacing)
    return float(np.mean(out))


def make(std, scale, coefficients, order):
    if TIO2:
        return tio.BiasField(std=std, scale=scale)
    return tio.RandomBiasField(coefficients=coefficients, order=order)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--shape", type=int, nargs=3, default=[180, 216, 180], help="matrix at --spacing")
    p.add_argument("--spacing", type=float, default=1.0)
    p.add_argument("--std", type=float, nargs="+", default=[0.5], help="2.x: std values to scan")
    p.add_argument("--scale", type=float, nargs="+", default=[0.025], help="2.x: scale values to scan")
    p.add_argument("--coefficients", type=float, nargs="+", default=[0.5], help="1.x: values to scan")
    p.add_argument("--order", type=int, default=3)
    p.add_argument("-n", type=int, default=100)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", required=True)
    a = p.parse_args()

    shape = tuple(a.shape)
    mask = ellipsoid_mask(shape)
    ones = torch.ones((1, *shape))
    affine = np.diag([a.spacing] * 3 + [1.0])
    if TIO2:
        configs = [dict(std=s, scale=sc, coefficients=None) for s in a.std for sc in a.scale]
    else:
        configs = [dict(std=None, scale=None, coefficients=c) for c in a.coefficients]
    rows = []
    torch.manual_seed(a.seed)
    for cfg in configs:
        t = make(cfg["std"], cfg["scale"], cfg["coefficients"], a.order)
        for i in range(a.n):
            img = tio.ScalarImage(ones.clone(), affine=affine) if TIO2 else tio.ScalarImage(tensor=ones.clone(), affine=affine)
            field = t(tio.Subject(img=img))["img"].data[0].float()
            logf = field.log()
            v = field[mask]
            rows.append({
                "torchio": "2" if TIO2 else "1", "std": cfg["std"], "scale": cfg["scale"],
                "coefficients": cfg["coefficients"], "order": a.order if not TIO2 else "",
                "spacing": a.spacing, "draw": i,
                "log_std": float(logf[mask].std()),
                "ratio_p99_p1": float(torch.quantile(v[::7], 0.99) / torch.quantile(v[::7], 0.01)),
                "corr_mm": corr_length(logf, mask, a.spacing),
            })
    with open(a.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main()
