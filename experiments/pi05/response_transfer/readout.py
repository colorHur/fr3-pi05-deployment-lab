"""Compress two five-step flows into two affine readouts of the frozen action expert."""

from torch.nn import functional as F

from expert import Expert


class ReadoutExpert(Expert):
    """Expose the pre-projection activations without changing the teacher computation."""

    def proj(self, x, k):
        if k == "action_out_proj":
            self.last = x
            if self.head is not None:
                return F.linear(x, *self.head)
        return super().proj(x, k)

    def advance(self, x, kv, i, steps, head=None):
        if steps not in self.cache:
            self.cache[steps] = [self.modulation(j, steps) for j in range(steps)]
        self.head = head
        v = self.velocity(x, kv, self.cache[steps][i], True)
        self.head = None
        return x - v / steps, self.last

    def trace(self, x, kv):
        for i in range(10):
            x, _ = self.advance(x, kv, i, 10)
            if i == 4:
                mid = x
        return mid, x

    def two(self, x, kv, heads=(None, None)):
        mid, _ = self.advance(x, kv, 0, 2, heads[0])
        out, _ = self.advance(mid, kv, 1, 2, heads[1])
        return mid, out
