"""Time frozen-encoder feature extraction on this PC's GPU: ViT-B/16 at 224 px (the compute shape of SigLIP-B/16)
vs ResNet-18 at 128 px. Random weights: only speed is measured.   python3 -I bench_vit_features.py"""
import json, time
import os
from pathlib import Path
import torch, torchvision

def rate(m, res, B=256, iters=15):
    m = m.cuda().eval()
    x = torch.randn(B, 3, res, res, device="cuda")
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        for _ in range(3): m(x)
        torch.cuda.synchronize(); t0 = time.perf_counter()
        for _ in range(iters): m(x)
        torch.cuda.synchronize()
    return B * iters / (time.perf_counter() - t0)

out = {"vit_b16_224_images_per_s": rate(torchvision.models.vit_b_16(weights=None), 224),
       "resnet18_128_images_per_s": rate(torchvision.models.resnet18(weights=None), 128)}
print(out)
(Path(os.environ.get("ROBORL_DATA", Path.home() / "data/learnrl")) / "reports" / "scaling" / "features.json").write_text(json.dumps(out, indent=1))
