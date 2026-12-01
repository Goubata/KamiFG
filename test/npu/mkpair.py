# Synthetic NHWC u8 pair (frame0 rgb, frame1 rgb) with a known global shift.
import sys, math, random
W, H = int(sys.argv[1]), int(sys.argv[2]); dx, dy = float(sys.argv[3]), float(sys.argv[4]); out = sys.argv[5]
random.seed(1)
waves = [(random.uniform(0.03, 0.2), random.uniform(0.03, 0.2), random.uniform(0, 6.28), random.uniform(20, 50)) for _ in range(8)]
def tex(x, y, c):
    v = 128 + 40 * (1 if (int(x // 24) + int(y // 24)) % 2 else -1)
    for a, b, p, amp in waves: v += amp / 3 * math.sin(a * x + b * y + p + c)
    return max(0, min(255, int(v)))
b = bytearray(W * H * 6)
i = 0
for y in range(H):
    for x in range(W):
        for c in range(3): b[i + c] = tex(x, y, c)
        for c in range(3): b[i + 3 + c] = tex(x - dx, y - dy, c)
        i += 6
open(out, 'wb').write(b)
