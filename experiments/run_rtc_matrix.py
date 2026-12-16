"""Run a 2x2 RTC experiment using the FR3 extension's offline test doubles."""

import argparse
from itertools import product
import json
from pathlib import Path
import sys

from analyze_rtc import read_run


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="RDP checkout with FR3 extensions")
    parser.add_argument("output", type=Path, help="New directory for JSONL and rtc.json")
    args = parser.parse_args()
    root = args.source.resolve()
    if not (root / "tests/test_pi05_rollout.py").is_file():
        parser.error("FR3 extension tests/test_pi05_rollout.py not found")
    sys.path[:0] = [str(root), str(root / "tests")]
    from test_pi05_rollout import FakeObservationNode, FakePolicyClient, FakeRobotClient
    from reactive_diffusion_policy.real_world.model_deployment.rollout import RolloutController

    args.output.mkdir(parents=True, exist_ok=False)
    data = {"action_hz": 24, "delay_ms": 450, "duration_s": 2.5, "runs": []}
    for repeat, initial, horizon in product(range(1, 4), (30, 450), (16, 32)):
        path = args.output / f"h{horizon}_init{initial}_r{repeat}.jsonl"
        controller = RolloutController(
            observation_node=FakeObservationNode(),
            policy_client=FakePolicyClient(delay_s=data["delay_ms"] / 1000,
                                           action_horizon=horizon),
            robot_client=FakeRobotClient(),
            execute=True,  # Dispatch to the in-memory test double only.
            chunk_size=horizon,
            action_fps=data["action_hz"],
            max_duration_s=data["duration_s"],
            max_live_observation_age_s=5,
            rtc=True,
            rtc_initial_latency_ms=initial,
            log_path=path,
        )
        try:
            controller.start()
            if controller.wait(timeout=4) is None:
                raise TimeoutError(f"rollout did not terminate: {path}")
        finally:
            controller.close()
        with path.open(encoding="utf-8") as stream:
            run = read_run(json.loads(line) for line in stream)
        run.update(horizon=horizon, initial_latency_ms=initial, repeat=repeat)
        data["runs"].append(run)
        print(path.name, run["outcome"])
    (args.output / "rtc.json").write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
