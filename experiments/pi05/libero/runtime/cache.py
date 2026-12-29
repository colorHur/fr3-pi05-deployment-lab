import time, h5py, sys
from tasks import *
import policy as M
from PIL import Image


@torch.no_grad()
def create(k):
    path = Path("cache") / k
    path.mkdir(parents=True, exist_ok=True)
    if (path / "manifest.json").exists():
        return
    b = Batch(k, 1)
    env = b.envs[0]
    b.start(0, 0)
    tt = time.time()
    M.load(prompt(k))
    q0 = np.array(M.stats["q01"])
    q1 = np.array(M.stats["q99"])
    meta = []
    with h5py.File(demo(k), "r") as f:
        for i in TRAIN + VAL:
            g = f["data/demo_" + str(i)]
            a = g["actions"][:]
            s = g["states"][:]
            assert a.shape == (len(s), 7) and g["rewards"][-1] == 1 and g["dones"][-1]
            a = (a - q0) * 2 / (q1 - q0 + 1e-6) - 1
            assert np.isfinite(a).all()
            print(k, i, len(a), "max normalized", np.abs(a).max(), flush=True)
            idx = (
                np.linspace(0, len(a) - 10, 24 if i in TRAIN else 16)
                .round()
                .astype(int)
            )
            assert len(set(idx)) == len(idx)
            # Match the online 256px camera by rendering the recorded pre-action simulator states.
            for j in range(0, len(idx), 8):
                imgs = []
                acts = []
                for t in idx[j : j + 8]:
                    env.set_init_state(s[t])
                    im = b.images(0)
                    imgs.append(im)
                    acts.append(a[t : t + 10])
                    if t == 0:
                        raw = np.stack(
                            [
                                g["obs/" + v][t]
                                for v in ["agentview_rgb", "eye_in_hand_rgb"]
                            ]
                        )
                        small = np.stack(
                            [
                                np.asarray(Image.fromarray(x).resize((128, 128)))
                                for x in im
                            ]
                        )
                        err = [
                            abs(small.astype(float) - raw[:, ::v, ::h]).mean()
                            for v, h in [(1, 1), (-1, -1), (-1, 1), (1, -1)]
                        ]
                        print("compare rotation", np.round(err, 3))
                        Image.fromarray(
                            np.concatenate(
                                (
                                    np.concatenate(small, 1),
                                    np.concatenate(raw[:, ::-1, ::-1], 1),
                                ),
                                0,
                            )
                        ).save(path / f"obs-{i}.png")
                        np.save(path / f"obs-{i}.npy", im)
                        meta.append(
                            dict(
                                demo=i,
                                split="train" if i in TRAIN else "val",
                                frames=idx.tolist(),
                                state=sha(s[t]),
                                mae=err,
                                steps=len(a),
                            )
                        )
                kv, z = M.prefix(imgs, True)
                y = torch.zeros(8, 10, 32)
                y[:, :, :7] = torch.tensor(np.stack(acts)).float()
                assert np.allclose(
                    M.decode(y),
                    np.stack([g["actions"][t : t + 10] for t in idx[j : j + 8]]),
                    atol=2e-6,
                )
                assert torch.isfinite(kv).all() and torch.isfinite(z).all()
                torch.save((kv.cpu(), z.cpu(), y), path / f"{i}-{j // 8}.pt")
                del kv, z
            print(
                "processed",
                i,
                round(time.time() - tt, 1),
                torch.cuda.max_memory_allocated() // 2**20,
                flush=True,
            )
    b.close()
    save(path / "manifest.json", meta)


if __name__ == "__main__":
    create(sys.argv[1])
