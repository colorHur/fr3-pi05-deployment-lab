"""Compare operator preemption with loss of heartbeat on a virtual clock."""

from fr3_lab.control_lease import ControlLease


def timeline():
    now = 0.0
    lease = ControlLease(clock=lambda: now)

    def event(label, result):
        state = lease.snapshot()
        return round(now * 1000), label, result, state["owner"], state["lease_remaining_ms"]

    first, _ = lease.claim_model(0.250)
    yield event("model claim", lease.authorize("model", first)[0])
    now = 0.125
    lease.heartbeat(first, 0.250)
    yield event("heartbeat", True)
    now = 0.250
    yield event("at original deadline", lease.authorize("model", first)[0])
    now = 0.300
    _, preempted = lease.authorize("teleop", None)
    yield event("Quest preempts", preempted)
    yield event("old token accepted", lease.authorize("model", first)[0])
    now = 0.500
    second, _ = lease.claim_model(0.250)
    yield event("new claim", lease.authorize("model", second)[0])
    yield event("old token accepted", lease.authorize("model", first)[0])
    now = 0.750
    yield event("expired token accepted", lease.authorize("model", second)[0])
    yield event("expiry notification", lease.poll_expired())
    yield event("poll again", lease.poll_expired())


if __name__ == "__main__":
    for ms, label, result, owner, remaining in timeline():
        ttl = "-" if remaining is None else f"{remaining:.0f} ms"
        print(f"{ms:3} ms | {label:24} {str(result):5} | owner={owner:6} ttl={ttl}")
