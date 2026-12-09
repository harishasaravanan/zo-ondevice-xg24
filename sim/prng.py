"""Seeded Rademacher generator shared by the PC simulator and the board firmware."""
M = 0xFFFFFFFF


def state(seed, step, i):
    s = (seed ^ ((step * 0x9E3779B9) & M) ^ ((i * 0x85EBCA6B) & M)) & M
    return s or 1


def next32(s):
    s ^= (s << 13) & M
    s ^= s >> 17
    s ^= (s << 5) & M
    return s


def zvec(seed, step, i, n):
    """Return (list of +1/-1 of length n, final generator state)."""
    s, word, out = state(seed, step, i), 0, []
    for _ in range(4):
        s = next32(s)
    for k in range(n):
        if k % 32 == 0:
            s = next32(s)
            word = s
        out.append(1 if (word >> (k % 32)) & 1 else -1)
    return out, s


if __name__ == "__main__":
    for seed, step, i in [(1, 0, 0), (12345, 7, 3), (0xDEADBEEF, 100000, 9)]:
        z, last = zvec(seed, step, i, 2278)
        print(f"{seed} {step} {i} last=0x{last:08x} sum={sum(z)} "
              f"first8={','.join(map(str, z[:8]))} last4={','.join(map(str, z[-4:]))}")
