"""Replay actions only; no new policy rollouts are counted."""

from pathlib import Path
import json
import numpy as np
from held_tasks import make, states, reset, sha


def replay(task, i):
    env = make(task)
    initial = states(task)[i]
    result = {}
    for path in sorted((Path("held_results") / task).glob(f"*_{i:02}.json")):
        row = json.loads(path.read_text())
        assert sha(initial) == row["hashes"]["initial"]
        reset(env, initial)
        joints = [
            j
            for j in env.sim.model.joint_names
            if "wooden_cabinet" in j and "level" in j
        ]
        err, series = [], []
        actions = [a for call in row["calls"] for a in call["actions"]][: row["steps"]]
        for act, expected in zip(actions, row["trace"], strict=True):
            o, _, done, _ = env.step(act)
            err.append(
                float(abs(o["robot0_eef_pos"] - np.array(expected["eef"])).max())
            )
            assert bool(done) == expected["done"]
            if task == "drawer":
                assert len(joints) == 3
                series.append(
                    [
                        env.sim.data.qpos[env.sim.model.get_joint_qpos_addr(j)]
                        for j in joints
                    ]
                )
            else:
                series.append([o["alphabet_soup_1_pos"], o["basket_1_pos"]])
        assert max(err) < 1e-7
        stats = dict(
            steps=row["steps"], success=row["success"], max_replay_error_m=max(err)
        )
        if task == "drawer":
            stats["max_opening_mm"] = dict(
                zip(joints, (-np.min(series, axis=0) * 1000).round(2).tolist())
            )
        else:
            arr = np.asarray(series)
            stats["max_lift_mm"] = round(
                float((arr[:, 0, 2].max() - arr[0, 0, 2]) * 1000), 2
            )
            stats["final_xy_mm"] = round(
                float(np.linalg.norm(arr[-1, 0, :2] - arr[-1, 1, :2]) * 1000), 2
            )
        result[row["arm"]] = stats
        print(task, row["arm"], stats, flush=True)
    env.close()
    assert len(result) == 7
    return result


if __name__ == "__main__":
    data = {"drawer_5": replay("drawer", 5), "soup_7": replay("soup", 7)}
    Path("bench/diagnosis.json").write_text(json.dumps(data, indent=2) + "\n")
