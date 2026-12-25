"""Supplemental runs for independent placement rules and adapted optimizers."""

from run import *
from controllers import virtual_force
import run

BASE4 = ["greedy", "weighted_kmeans", "current_match", "kmeans"]
SEARCH = ["pso", "ga", "sca", "mbd", "vtuda"]
FULL = SEARCH + ["dre"]


def row_for(task):
    case, v, life, f, n, bw, r, p, s, k, m = task
    if m not in ("vtuda", "pso", "ga", "dre"):
        return run_one(task)
    configure(v, life)
    assert v == 12 and policy.K == 96

    def extra(args):
        log = []
        cfg = dict(batch=n, fleet=f, radius=float(r))
        with ExitStack() as stack:
            stack.enter_context(df.aligned())
            stack.enter_context(patch.object(df.jobs, "batch", df.light))
            stack.enter_context(patch.object(radio, "B", bw * 1.0e6))
            if m == "vtuda":
                orig = policy.replay

                def inject(*aa, **kw):
                    return orig(*aa, **kw, audit=log, **cfg)

                stack.enter_context(patch.object(policy, "replay", inject))
                assert len(virtual_force.models(virtual_force.OUT)) == 5
                row = virtual_force.run_one(("VTUDA", 1.0, p, s, k, virtual_force.OUT))
                row.pop("arm")
                row.pop("step")
            else:
                code = m
                if m in simple.NEW:

                    stack.enter_context(
                        patch.object(
                            trial.field,
                            "decide",
                            lambda c, draw, arm, actor: simple.layout(c, draw, m),
                        )
                    )
                    code = "greedy"
                row, _ = policy.replay(p, s, k, base=code, audit=log, **cfg)
            assert row["calls"] == row["decisions"] * (
                64 if m in FULL and m not in simple.FIXED else 0
            )
            assert len(log) == row["admitted"] and sum(j[-1] >= 0 for j in log) == row["delivered"]
            rec = Counter(j[2] for j in log if j[-1] >= 0)
            row.update(
                one=len(rec),
                all=sum(vv == n for vv in rec.values()),
                partial_s=sum(j[-2] for j in log if j[-1] < 0),
                panel=p,
                band=bw,
                total_mhz=f * bw,
                edge_mbps=radio.bps(r) * 1e-6,
                method=m,
            )
            return row

    with patch.object(run, "run_item", extra):
        return run_one(task)
