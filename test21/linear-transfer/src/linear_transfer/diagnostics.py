"""Direct least-squares and explicit-gradient checks on a small actual subset."""
from pathlib import Path
import time

import torch

from .common import write_json
from .data import catalog, load_pair, chunks
from .regression import Moments, solve


def solver_check(x, y, alpha=1., rank_rtol=1e-12):
    x, y = x.double(), y.double()
    stats = Moments(x.shape[1], y.shape[1])
    for start in range(0, len(x), 113):
        stats.update(x[start:start + 113], y[start:start + 113])
    xc, yc = x - x.mean(0), y - y.mean(0)
    ols = solve(stats, 0., rank_rtol)
    direct_ols = torch.linalg.lstsq(xc, yc, rcond=rank_rtol ** .5, driver="gelsd").solution
    # Compare fitted outputs: rank-deficient coefficients are not unique without a cutoff.
    torch.testing.assert_close(xc @ ols.weight, xc @ direct_ols, rtol=1e-6, atol=1e-8)
    ridge = solve(stats, alpha, rank_rtol)
    lam = ridge.diagnostics["lambda_value"]
    direct_ridge = torch.linalg.solve(xc.T @ xc / len(x) + lam * torch.eye(x.shape[1], dtype=x.dtype), xc.T @ yc / len(x))
    torch.testing.assert_close(ridge.weight, direct_ridge, rtol=1e-8, atol=1e-9)
    w = torch.zeros(ridge.weight.shape, dtype=torch.float64, requires_grad=True)
    optimizer = torch.optim.LBFGS([w], max_iter=500, tolerance_grad=1e-10,
                                  tolerance_change=1e-14, line_search_fn="strong_wolfe")
    def objective(weight):
        return (xc @ weight - yc).square().sum() / len(x) + lam * weight.square().sum()
    def closure():
        optimizer.zero_grad()
        loss = objective(w)
        loss.backward()
        return loss
    optimizer.step(closure)
    exact, gradient = float(objective(ridge.weight)), float(objective(w).detach())
    if abs(gradient - exact) > max(1e-9, abs(exact) * 1e-8):
        raise ValueError("explicit gradient objective did not converge to ridge optimum")
    return dict(status="passed", observations=len(x), source_dimension=x.shape[1], target_dimension=y.shape[1],
        ols_prediction_max_abs_error=float((xc @ ols.weight - xc @ direct_ols).abs().max()),
        ridge_weight_max_abs_error=float((ridge.weight - direct_ridge).abs().max()),
        closed_form_objective=exact, gradient_objective=gradient, diagnostic_alpha=alpha,
        purpose="solver_diagnostic_only; not exported or used for hyperparameter selection")


def diagnose(cfg, output):
    output = Path(output).resolve()
    if output.exists():
        raise ValueError("diagnostic output already exists")
    torch.set_num_threads(cfg["threads"])
    started = time.perf_counter()
    collection = catalog(cfg)
    rows = [r for r in collection["rows"] if r["split"] == "fit"][:4]
    xs, ys, spatial = [], [], None
    for row in rows:
        source, target, _ = load_pair(row, cfg)
        for head, x, y in chunks(source, target, cfg["chunk_rows"]):
            if head == "pointer":
                xs.append(x); ys.append(y)
            elif spatial is None:
                spatial = (x, y)
    result = dict(dataset=cfg["dataset"], case_sha256=[r["sha256"] for r in rows],
        spatial=solver_check(*spatial), pointer=solver_check(torch.cat(xs), torch.cat(ys)),
        seconds=time.perf_counter() - started)
    write_json(output, result)
    print(f"solver diagnostics passed: {output}", flush=True)
    return result
