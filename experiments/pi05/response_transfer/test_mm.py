"""Check split isolation, multivariate ridge solution and raw held-out predictions."""

import hashlib
import unittest
from pathlib import Path

import torch

from distill import SEEDS, SOURCES, SPECS, TRAIN, indices, jsonread, noise, read, solve
from evaluate import REPS, TARGETS, TEST_SEED
from metrics import contrast, patterns
from prompts import ids


class DesignTests(unittest.TestCase):
    def test_input_lineage(self):
        bank = jsonread("outputs/bank.json")
        self.assertEqual(bank["valid_prefix_tokens"], 401)
        for name in TARGETS:
            self.assertEqual(
                hashlib.sha256(Path(name + ".mp4").read_bytes()).hexdigest(),
                bank["hash"][name],
            )
        tokens = ids()
        self.assertEqual(tokens, jsonread("results2/conditions.json")["tokens"])
        self.assertEqual({len(x) for x in tokens.values()}, {145})
        for a, b in [("open", "close"), ("put", "place"), ("close", "shut")]:
            self.assertEqual(
                sum(x != y for x, y in zip(tokens[a], tokens[b], strict=True)), 1
            )

    def test_splits(self):
        record = jsonread("outputs/train.json")
        train = jsonread("results2/conditions.json")
        test = jsonread("outputs/bank.json")["sources"]
        plan = jsonread("design.json")
        self.assertEqual(record["specs"], plan["methods"])
        self.assertEqual(record["seed"], plan["seeds"])
        self.assertEqual(record["conditions"], TRAIN)
        self.assertTrue(set(indices("quest")).isdisjoint(indices("pen")))
        for name in SOURCES:
            self.assertEqual(record["indices"][name], indices(name))
            allowed = {r["frame"] for r in train["frames"] if r["source"] == name}
            self.assertEqual(len(allowed), 8)
            self.assertTrue(allowed.isdisjoint(test[name]["frames"]))
            for label in TRAIN:
                for i, key in enumerate(train["condition_index"][label]):
                    self.assertEqual(
                        key in indices(name), train["frames"][i]["source"] == name
                    )
        self.assertEqual(
            sorted(
                x for s in test.values() for ids0 in s["idx"].values() for x in ids0
            ),
            list(range(288)),
        )
        self.assertNotIn(TEST_SEED, SEEDS)
        self.assertEqual(TEST_SEED, plan["test_seed"])
        self.assertEqual(
            len(set(noise(TEST_SEED, REPS)[:, :, 0, 0].flatten().tolist())), 24
        )

    def test_solver_stationary(self):
        g = torch.Generator().manual_seed(81)
        h = torch.randn(24, 5, 7, generator=g, dtype=torch.double)
        r = torch.randn(24, 5, 3, generator=g, dtype=torch.double)
        reg = 0.01 * (h - h.mean((0, 1))).square().sum() / 7
        for spec in SPECS.values():
            a, b, c = spec
            w, bias = solve(h, r, spec)
            w.requires_grad_()
            bias.requires_grad_()
            e = (h @ w.T + bias - r).view(6, 4, 5, 3)
            loss = e.square().sum() + reg * w.square().sum()
            loss += (
                3 * a * ((e[1] - e[2]).square().sum() + (e[4] - e[5]).square().sum())
            )
            loss += 2 * b * (e[0:3] - e[3:6]).square().sum()
            loss += 6 * c * (e[1] - e[2] - e[4] + e[5]).square().sum()
            for grad in torch.autograd.grad(loss, (w, bias)):
                self.assertLess(float(grad.abs().max()), 1e-8)

    def test_interaction_null(self):
        for sim in (True, False):
            keys = patterns(sim)["interaction"]
            a, b, c, d = keys
            rows = {a: 8, b: 4, c: 5, d: 1}
            self.assertEqual(contrast(rows, keys), 0)
            rows[a] += 1
            self.assertEqual(contrast(rows, keys), 1)

    def test_readouts(self):
        for src in SOURCES:
            for seed in SEEDS:
                d = read(f"models/{src}-{seed}.pt")
                self.assertEqual(set(d), set(SPECS))
                for parts in d.values():
                    self.assertEqual(len(parts), 2)
                    for w, b in parts:
                        self.assertEqual(tuple(w.shape), (32, 1024))
                        self.assertEqual(tuple(b.shape), (32,))
                        self.assertTrue(
                            torch.isfinite(w).all() and torch.isfinite(b).all()
                        )
                self.assertFalse(torch.equal(d["point"][0][0], d["joint"][0][0]))


class OutputTests(unittest.TestCase):
    def test_predictions(self):
        log = jsonread("outputs/eval.json")
        self.assertEqual(log["direct_checks"], 108)
        for t in TARGETS:
            raw = read(f"outputs/{t}-pred.pt")
            self.assertEqual(list(raw), log["sources"][t])
            self.assertEqual(len(raw), 12)
            for d in raw.values():
                self.assertEqual(len(d), 39)
                for y in d.values():
                    self.assertEqual(tuple(y.shape), (REPS, 8, 50, 32))
                    self.assertTrue(torch.isfinite(y).all())

    def test_independent_metric_check(self):
        for t in TARGETS:
            raw = read(f"outputs/{t}-pred.pt")
            report = jsonread(f"outputs/{t}-metrics.json")
            for src in SOURCES:
                for tag in ("point", "joint", "strong"):
                    for key, items in patterns(t == "sim").items():

                        def delta(k, items=items, raw=raw):
                            return sum(
                                (
                                    w * raw[cond][k].double()
                                    for w, cond in zip(
                                        (1, -1, -1, 1)[: len(items)], items, strict=True
                                    )
                                )
                            )

                        teacher = delta("teacher")
                        ratio = (
                            sum(
                                float(
                                    (delta(f"{src}/{tag}/{s}") - teacher).norm()
                                    / teacher.norm()
                                )
                                for s in SEEDS
                            )
                            / 3
                        )
                        self.assertAlmostEqual(
                            ratio, report[src]["all"][key][tag]["value"], places=10
                        )
                    names = (
                        ["pick", "put", "place"]
                        if t == "sim"
                        else ["put", "open", "close"]
                    )
                    total = 0.0
                    for v in ["clean", "roi"]:
                        for n in names:
                            d = raw[v + "_" + n]
                            for s in SEEDS:
                                total += float(
                                    (
                                        d["teacher"].double()
                                        - d[f"{src}/{tag}/{s}"].double()
                                    )
                                    .square()
                                    .mean()
                                )
                    self.assertAlmostEqual(
                        total / 18, report[src]["all"]["core"][tag]["value"], places=12
                    )


class ExtendedTests(unittest.TestCase):
    def test_counterfactual_control(self):
        from distill import response_rows

        z = torch.arange(6 * 2 * 8 * 50).view(6, -1, 1)
        x = response_rows(z, "mismatch")
        self.assertTrue(torch.equal(z[:3], x[:3]))
        self.assertTrue(torch.equal(x[3:, 0], z[3:, 350]))
        self.assertTrue(torch.equal(x[3:, 400], z[3:, 750]))
        self.assertTrue(torch.equal(x.flatten().sort().values, z.flatten()))
        self.assertTrue(torch.equal(response_rows(z, "joint"), z))

    def test_control_replay(self):
        record = jsonread("outputs/controls.json")
        self.assertEqual(record["exact_joint_heads"], 6)
        for t in TARGETS:
            rows = read(f"outputs/{t}-controls.pt")
            self.assertEqual(len(rows), 12)
            d = jsonread(f"outputs/{t}-controls.json")
            original = jsonread(f"outputs/{t}-metrics.json")
            for src in SOURCES:
                for key in ("vision", "core", "language", "interaction"):
                    for m in ("joint", "point"):
                        self.assertEqual(
                            d[src]["all"][key][m], original[src]["all"][key][m]
                        )
                for m in record["weights"]:
                    ref = read(f"outputs/{t}-pred.pt")
                    contrast_keys = patterns(t == "sim")["language"]
                    a, b = contrast_keys
                    teacher = ref[a]["teacher"].double() - ref[b]["teacher"].double()
                    vals = []
                    for seed in SEEDS:
                        k = f"{src}/{m}/{seed}"
                        v = rows[a][k].double() - rows[b][k].double()
                        vals.append(float((v - teacher).norm() / teacher.norm()))
                    self.assertAlmostEqual(
                        sum(vals) / 3, d[src]["all"]["language"][m]["value"], places=10
                    )

    def test_ten_seeds(self):
        from stability import NAMES, NEW, SELECT

        doc = jsonread("outputs/stability.json")
        self.assertEqual(doc["seeds"], list(range(81001, 81011)))
        for t in SOURCES:
            base = read(f"outputs/{t}-pred.pt")
            follow = read(f"outputs/{t}-seeds.pt")
            self.assertEqual(set(follow), set(NAMES))
            self.assertTrue(all(len(row) == 42 for row in follow.values()))
            for src in SOURCES:
                for m in SELECT:
                    vals = []
                    for seed in doc["seeds"]:
                        samples = follow if seed in NEW else base
                        key = f"{src}/{m}/{seed}"
                        err = (
                            sum(
                                (samples[k][key].double() - base[k]["teacher"].double())
                                .square()
                                .mean()
                                .item()
                                for k in NAMES
                            )
                            / 6
                        )
                        vals.append(err)
                    row = doc["metrics"][t][src]["core"][m]
                    self.assertAlmostEqual(sum(vals) / 10, row["mean"], places=12)
                    for a, b in zip(row["seeds"], vals, strict=True):
                        self.assertAlmostEqual(a, b, places=12)
                    for k in ("vision", "core", "language", "interaction"):
                        r = doc["metrics"][t][src][k][m]
                        ref = jsonread(f"outputs/{t}-metrics.json")[src]["all"][k][m]
                        for a, b in zip(r["seeds"][:3], ref["seeds"], strict=True):
                            self.assertAlmostEqual(a, b, places=10)


if __name__ == "__main__":
    unittest.main()
