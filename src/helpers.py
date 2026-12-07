import math


def dann_alpha(p, gamma= 10.0):
    return 2.0 / (1.0 + math.exp(-gamma * p)) - 1.0

def cycle(loader):
    while True:
        for b in loader:
            yield b

def format_res(m):
    return (f"loss {m['loss']:.4f} | parcels {m['n']:,} | OA {m['OA']:.2%} mIoU {m['mIoU']:.2%} mF1 {m['mF1']:.2%} | "
              + f"OA_px {m['OA_px']:.2%} mIoU_px {m['mIoU_px']:.2%} mF1_px {m['mF1_px']:.2%}")
