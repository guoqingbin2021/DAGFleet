"""Reference for review_ppo.py: the shipped frozen actors and DAGFleet on the May validation replays
(42 May windows, workload seed 6061, deployment environment). Prints mean delivery rate per deadline."""
import sys
import review_ppo as rp
from review_ppo import learn, df, trial, sim, execution, patch, np

if __name__ == "__main__":
    for ttl in map(int, sys.argv[1:] or ["2", "4", "8"]):
        out = {}
        for m in ["r+map2", "greedy", *("ppo%d" % s for s in range(731, 736))]:
            execution.MAX_AGE = ttl
            with patch.object(df, "FAST", 180.0):
                if m == "greedy":
                    with df.aligned(), patch.object(df.jobs, "batch", df.light), patch.object(rp.radio, "B", 1.5e6):
                        rows = [rp.policy.replay("train", s, rp.VAL_SEED, base="greedy", fleet=8, batch=2, radius=180.0)[0] for s in sim.sessions("train")]
                else:
                    rows = [trial.one(("train", "train", s, rp.VAL_SEED, True, 2, 8, 1.5, m)) for s in sim.sessions("train")]
            execution.MAX_AGE = 4
            out[m] = 100 * float(np.mean([r["delivered"] / r["admitted"] for r in rows]))
            print(ttl, m, round(out[m], 3), flush=True)
        print(ttl, "frozen PPO-C mean", round(float(np.mean([v for k, v in out.items() if k.startswith("ppo")])), 3), flush=True)
