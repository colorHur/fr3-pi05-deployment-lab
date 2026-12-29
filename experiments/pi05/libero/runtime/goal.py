from pathlib import Path
import numpy as np, json, hashlib

names = {
    "plate": "put_the_bowl_on_the_plate",
    "stove": "put_the_bowl_on_the_stove",
    "cabinet": "put_the_bowl_on_top_of_the_cabinet",
}


def prompt(k):
    return names[k].replace("_", " ")


def save(path, d):
    path = Path(path)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(d, allow_nan=False, indent=1))
    tmp.replace(path)


def sha(a):
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


def demo(k):
    return Path("data/" + names[k] + "_demo.hdf5")


TRAIN = list(range(5))
VAL = [5, 6, 7]
TEST = list(range(10, 25))
SEEDS = [41, 42, 43]
