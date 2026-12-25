"""One link per UAV and per vehicle, serial DAGs inside the link. No future input at dispatch."""

from . import jobs, field
from traces import sim
from traces.radio import bps
from system_model.workloads import seedof, T
from system_model.physics import STEP, RESERVE, STATIC, MOVE
from fleet.engine import Context, Case, norms
from collections import Counter
import json, hashlib, time, math
import numpy as np


MAX_AGE = 4  # Job lifetime in slots; all submissions remain counted.


def run(
    part,
    session,
    seed,
    arm="field",
    policy=None,
    *,
    batch=4,
    source="layer",
    fleet=4,
    radius=180.0,
    mb=1.0,
    pack=200.0,
    audit=None,
    log=None,
    legacy=False,
    simulate_timeout=False,
):
    if not legacy:
        from .safety.exact import install

        install()
    assert __debug__ and T == 15 and batch > 0 and mb > 0
    frames = sim.obs(part, session)
    case = Case(
        "test",
        session,
        int(seed),
        "network",
        fleet=fleet,
        slots=60,
        start=0,
        radius=radius,
        cores=16,
    )
    guard = sim.new_guard(fleet, pack)
    age = 0
    stats = Counter()
    minsep = margin = math.inf
    vz = energy = 0.0

    def close():
        nonlocal energy, margin, vz, minsep
        guard.begin_return()
        assert guard.failures == 0 and min(guard.battery) >= RESERVE - 1e-6
        energy += guard.energy
        margin = min(margin, float(min(guard.battery)) - RESERVE)
        vz = max(vz, float(guard.max_vz))
        minsep = min(minsep, float(guard.min_sep))

    queues = {}
    first = {}
    accepted = {}
    rx = Counter()
    rewards = np.zeros(60)
    mode = (
        arm
        if arm in ("blind", "work", "ready", "critical", "fifo", "head", "uniform", "count")
        else "span"
    )
    from . import dispatch

    replan = arm.startswith("live_")
    if replan:
        mode = arm[5:]
        if "__" in mode:
            mode, solver = mode.split("__")
        else:
            solver = "field"
    controller = field
    if arm.startswith("risk_"):
        from . import priority as controller

        mode = arm[5:]
    if arm.startswith("alt_"):
        from . import alternatives as controller

        mode = arm[4:]
    for t, now in enumerate(frames[:60]):
        for v in now:
            if v not in accepted:
                accepted[v] = jobs.batch(part, session, seed, v, batch, source)
                queues[v] = accepted[v][:]
                first[v] = t
        ids = [v for v in now if queues[v] and t-first[v] < MAX_AGE]
        stats["waiting"] += len(ids)
        stats["more_than_fleet"] += int(len(ids)>fleet)
        stats["active"] += int(bool(ids))
        if guard.grounded and age == 8:
            guard = sim.new_guard(fleet, pack)
            age = 0
            stats["swaps"] += 1
            for queue in queues.values():
                for j in queue:
                    if j.last is not None:
                        j.last = -1
        if guard.returning or guard.grounded:
            if guard.grounded:
                age += 1
            else:
                guard.idle_step()
            stats["off"] += 1
            continue
        tick = time.perf_counter()
        pairs = []
        if ids:
            prev = frames[t - 1] if t else {}
            p = np.array([now[v] for v in ids])
            d = np.array([now[v] - prev.get(v, now[v]) for v in ids])
            pred = p + d / np.maximum(1.0, norms(d)[:, None] / 400.0)
            if replan:
                Q = [dispatch.order(queues[v], mode) for v in ids]
                bonus, span = np.asarray([dispatch.profile(q, mode, mb) for q in Q]).T
            else:
                Q = [controller.order(queues[v], mode) for v in ids]
                bonus, span = np.asarray([controller.profile(q, mode, mb) for q in Q]).T
            w = 16 * span
            z = np.zeros_like(w)
            c = Context(guard, case, ids, p, pred, np.column_stack([w, z, span, z, w]))
            stats["inrange"] += int(np.sum(c.eligible.any(axis=0)))
            c.left = 60 - t
            c.bonus = bonus
            c.granted = np.array([rx[v] for v in ids])
            c.fresh = np.array([v not in prev for v in ids])
            c.seen = np.asarray(list(now.values()))
            draw = seedof(seed, session, 0, t, "draw")
            x, n = controller.decide(c, draw, solver if replan else arm, policy)
            assert x.shape == (fleet, 2) and np.isfinite(x).all() and np.max(abs(x)) <= 1.0000001
            stats["calls"] += n
            stats["decisions"] += 1
        else:
            x = np.zeros((fleet, 2))
        checked = guard.check(guard.project((guard.pos + STEP * x)[None])[0])
        if checked is not None and ids:
            end = checked[0]
            pairs = controller.associate(c, end)
            assert len({i for i, k in pairs}) == len(pairs) == len({k for i, k in pairs})
        dt = time.perf_counter() - tick
        if simulate_timeout and t == 7:
            dt = T
        stats["policy_s"] += dt
        stats["max_s"] = max(stats["max_s"], dt)
        if checked is None or dt >= T:
            stats["timeout"] += int(dt >= T)
            close()
            guard.idle_step()
            stats["fallbacks"] += 1
            stats["off"] += 1
            continue
        future = frames[t + 1]
        use = np.zeros(fleet)
        for u, k in pairs:
            v = ids[k]
            stats["booked"] += 1
            assert c.current[u, k] <= radius + 1.0e-7
            if v not in future:
                stats["absent"] += 1
                continue
            if math.dist(end[u], future[v]) > radius + 1.0e-7:
                stats["lost"] += 1
                continue
            b = bps(c.current[u, k])
            time_left = T
            work = 0.0
            nrun = 0
            if replan:
                work, nrun, finished, time_left = dispatch.dispatch(
                    queues[v], u, t, b, mb, mode, stats
                )
                stats["delivered"] += finished
                rewards[t] += finished
            else:
                for j in Q[k]:
                    tx = field.packet(j, u, mb) * 8e6 / b
                    if tx >= time_left - 1e-9:
                        break
                    stats["tx_s"] += tx
                    stats["migrations"] += int(j.last is not None and j.last != u)
                    used, busy = j.serve(time_left - tx, u, t)
                    time_left -= tx + used
                    work += busy
                    nrun += 1
                    if j.finish >= 0:
                        queues[v].remove(j)
                        rewards[t] += 1
                        stats["delivered"] += 1
                    else:
                        break
            if nrun:
                rx[v] += 1
                stats["grants"] += 1
                rewards[t] += 0.02
                stats["attempts"] += nrun
            else:
                stats["blocked"] += 1
            assert -1e-6 <= time_left <= T and -0.000001 <= work <= (T - time_left) * 16 + 1.0e-5
            use[u] = min(1.0, max(0.0, work / (16 * T)))
        if log is not None:
            log.append((t, guard.pos.copy(), checked[0].copy(), pairs))
        guard.commit(checked, use)
        stats["checked"] += 1
        stats["shortened"] += int(checked[3] > 0)
    if not guard.grounded and not guard.returning:
        close()
    while guard.returning:
        guard.idle_step()
    assert (
        guard.grounded
        and stats["off"] + stats["checked"] == 60
        and stats["timeout"] == int(simulate_timeout)
    )
    assert stats["booked"] == sum(stats[k] for k in ("blocked", "absent", "lost", "grants"))
    assert abs(rewards.sum() - (stats["delivered"] + 0.02 * stats["grants"])) < 1e-6
    n = len(accepted) * batch
    count = Counter()
    refs = []
    for v, group in accepted.items():
        refs.append((v, [(j.ref, j.length) for j in group]))
        for i, j in enumerate(group):
            done = j.finish >= 0
            assert not done or 1+j.finish-first[v]<=MAX_AGE
            if done:
                for cut in (1,2,3,4,6,8,12):
                    stats["by"+str(15*cut)] += int(1+j.finish-first[v]<=cut)
            assert done == (abs(j.elapsed - j.length) < 1e-9)
            count["partial"] += int(not done and j.grants > 0)
            count["delay"] += T * (1 + j.finish - first[v]) if done else 0.0
            count["done"] += done
            if audit is not None:
                audit.append(
                    (
                        session,
                        seed,
                        v,
                        i,
                        first[v],
                        j.depth,
                        j.cold,
                        round(j.length, 9),
                        j.grants,
                        round(j.elapsed, 9),
                        j.finish,
                    )
                )
    assert (
        count["done"] == stats["delivered"]
        and sum(map(len, queues.values())) + stats["delivered"] == n
    )
    h = hashlib.sha256(
        json.dumps(
            [part, session, seed, batch, source, fleet, radius, pack, mb, refs], sort_keys=True
        ).encode()
    ).hexdigest()
    row = dict(
        part=part,
        session=session,
        seed=seed,
        method=arm,
        batch=batch,
        fleet=fleet,
        radius=radius,
        mb=mb,
        source=source,
        admitted=n,
        delivered=stats["delivered"],
        rate=stats["delivered"] / n if n else 0.0,
        pair_hash=h,
        partial=count["partial"],
        delay=count["delay"],
        energy_j=energy,
        min_margin=margin,
        max_vz=vz,
        min_sep=minsep,
    )
    row.update(
        {
            k: stats[k]
            for k in "waiting more_than_fleet active inrange by15 by30 by45 by60 by90 by120 by180 switches booked blocked absent lost grants attempts migrations tx_s checked shortened off swaps fallbacks timeout calls decisions policy_s max_s".split()
        }
    )
    return row, rewards
