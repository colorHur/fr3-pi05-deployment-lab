import json
from pathlib import Path
import numpy as np, torch, hashlib, os
from libero.libero.envs.env_wrapper import ControlEnv, OffScreenRenderEnv
from robosuite.utils.binding_utils import MjRenderContextOffscreen

ROOT = Path(os.environ["LIBERO_ROOT"]).resolve()
TASKS = {
    "soup": (
        "libero_object",
        "pick_up_the_alphabet_soup_and_place_it_in_the_basket",
        280,
    ),
    "drawer": ("libero_goal", "open_the_middle_drawer_of_the_cabinet", 300),
    "bowl": (
        "libero_spatial",
        "pick_up_the_black_bowl_between_the_plate_and_the_ramekin_and_place_it_on_the_plate",
        220,
    ),
}
TEST = list(range(5, 20))
TRAIN = list(range(30, 36))
VAL = [36, 37]


def sha(x):
    return hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()


def states(task):
    suite, name, _ = TASKS[task]
    path = ROOT / "init_files" / suite / (name + ".pruned_init")
    known = json.loads(Path(__file__).with_name("init-hashes.json").read_text())
    if hashlib.sha256(path.read_bytes()).hexdigest() != known[name]:
        raise ValueError("Unexpected initial state file")
    a = np.asarray(torch.load(path, map_location="cpu", weights_only=False))
    assert len(set(sha(a[i]) for i in TEST + TRAIN + VAL)) == len(TEST + TRAIN + VAL)
    return a


def make(task, ref=False):
    suite, name, _ = TASKS[task]
    args = dict(
        bddl_file_name=str(ROOT / "bddl_files" / suite / (name + ".bddl")),
        camera_heights=256,
        camera_widths=256,
    )
    if ref:
        return OffScreenRenderEnv(**args)
    return ControlEnv(
        **args, has_offscreen_renderer=False, use_camera_obs=False, hard_reset=True
    )


def reset(env, init):
    env.seed(7)
    env.reset()
    env.set_init_state(init)
    for _ in range(10):
        o, r, done, info = env.step([0.0] * 6 + [-1.0])
    assert not done
    return o


class Batch:
    def __init__(self, task, count):
        self.task = task
        self.states = states(task)
        self.envs = [make(task) for _ in range(count)]
        self.ctx = MjRenderContextOffscreen(self.envs[0].sim, device_id=-1)
        self.ctx.vopt.geomgroup[0] = 0
        self.ctx.vopt.geomgroup[1] = 1
        for e in self.envs:
            assert e.sim.model.geom_names == self.envs[0].sim.model.geom_names

    def start(self, j, i):
        return reset(self.envs[j], self.states[i])

    def images(self, j):
        sim = self.envs[j].sim
        ctx = self.ctx
        ctx.model = sim.model
        ctx.data = sim.data
        imgs = []
        for name in ["agentview", "robot0_eye_in_hand"]:
            ctx.render(256, 256, camera_id=sim.model.camera_name2id(name))
            imgs.append(ctx.read_pixels(256, 256)[::-1, ::-1])
        return np.stack(imgs)

    def close(self):
        for env in self.envs:
            env.close()
        del self.ctx
