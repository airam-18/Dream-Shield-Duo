"""Cost measurements for RGB, 4-band and 13-band ResNet-18 classifiers.

Measures, on the local CPU:
  - inference latency (batch 1 and batch 64) at the training input size,
    repeated over several rounds in rotated order (median reported)
  - multiply-accumulate operations (MACs) per image
  - parameter count and memory
  - activation memory (sum of layer outputs, batch 1, float32)

Computes analytically:
  - storage per 64x64 patch (uint16)
  - Copernicus Sentinel Hub processing units (PU) per patch:
      PU = (width * height / 512^2) * (input bands / 3) * (output format factor, 1 for <=16 bit)
  - costs of two-stage pipelines: RGB first, then extra bands for a fraction r of patches

Outputs (written to results/cost/):
  cost_single_models.csv, cost_two_stage.csv, system_info.json
"""
import json
import os
import platform
import time

import torch
import torch.nn as nn
import torch.nn.functional as F

BAND_SETS = {"rgb": 3, "4band": 4, "13band": 13}
NUM_CLASSES = 10
PATCH = 64            # native EuroSAT patch size (pixels)
IMG_SIZE = 224        # model input size used in training (patches are upsampled)
ROUTING_RATES = [0.05, 0.10, 0.20, 0.30, 0.50]
WARMUP, RUNS_B1, RUNS_B64 = 10, 50, 5
ROUNDS = 3            # timing rounds; band sets are measured in a rotated order each round
OUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results", "cost")


# ---------------------------------------------------------------- ResNet-18 (same layout as timm/torchvision)
class BasicBlock(nn.Module):
    def __init__(self, cin, cout, stride):
        super().__init__()
        self.conv1 = nn.Conv2d(cin, cout, 3, stride, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(cout)
        self.conv2 = nn.Conv2d(cout, cout, 3, 1, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(cout)
        self.down = None
        if stride != 1 or cin != cout:
            self.down = nn.Sequential(nn.Conv2d(cin, cout, 1, stride, bias=False), nn.BatchNorm2d(cout))

    def forward(self, x):
        identity = x if self.down is None else self.down(x)
        x = F.relu(self.bn1(self.conv1(x)))
        x = self.bn2(self.conv2(x))
        return F.relu(x + identity)


class ResNet18(nn.Module):
    def __init__(self, in_chans, num_classes=NUM_CLASSES):
        super().__init__()
        self.conv1 = nn.Conv2d(in_chans, 64, 7, 2, 3, bias=False)
        self.bn1 = nn.BatchNorm2d(64)
        self.maxpool = nn.MaxPool2d(3, 2, 1)
        layers, cin = [], 64
        for cout, stride in [(64, 1), (128, 2), (256, 2), (512, 2)]:
            layers += [BasicBlock(cin, cout, stride), BasicBlock(cout, cout, 1)]
            cin = cout
        self.layers = nn.Sequential(*layers)
        self.fc = nn.Linear(512, num_classes)

    def forward(self, x):
        x = self.maxpool(F.relu(self.bn1(self.conv1(x))))
        x = self.layers(x)
        return self.fc(torch.flatten(F.adaptive_avg_pool2d(x, 1), 1))


# ---------------------------------------------------------------- measurements
def count_macs_and_activations(model, in_chans):
    macs, act_bytes, hooks = [0], [0], []

    def hook(module, inputs, output):
        if isinstance(module, nn.Conv2d):
            kh, kw = module.kernel_size
            macs[0] += output.numel() * (module.in_channels // module.groups) * kh * kw
        elif isinstance(module, nn.Linear):
            macs[0] += module.in_features * module.out_features
        act_bytes[0] += output.numel() * output.element_size()

    for m in model.modules():
        if len(list(m.children())) == 0:
            hooks.append(m.register_forward_hook(hook))
    with torch.inference_mode():
        model(torch.zeros(1, in_chans, IMG_SIZE, IMG_SIZE))
    for h in hooks:
        h.remove()
    return macs[0], act_bytes[0]


def time_inference(model, in_chans, batch, runs):
    x = torch.rand(batch, in_chans, PATCH, PATCH)

    def step():
        # includes the 64 -> 224 upsampling done in the training pipeline
        return model(F.interpolate(x, size=IMG_SIZE, mode="bilinear", align_corners=False))

    with torch.inference_mode():
        for _ in range(WARMUP if batch == 1 else 1):
            step()
        times = []
        for _ in range(runs):
            t0 = time.perf_counter()
            step()
            times.append(time.perf_counter() - t0)
    times.sort()
    median = times[len(times) // 2]
    return median * 1000, median * 1000 / batch   # ms per batch, ms per image


def processing_units(bands, width=PATCH, height=PATCH):
    return (width * height) / (512 * 512) * (bands / 3)


def main():
    torch.manual_seed(0)
    os.makedirs(OUT_DIR, exist_ok=True)
    names = list(BAND_SETS)
    models = {n: ResNet18(BAND_SETS[n]).eval() for n in names}
    timings = {n: {"b1": [], "b64": []} for n in names}
    for rnd in range(ROUNDS):
        order = names[rnd % len(names):] + names[:rnd % len(names)]
        for name in order:
            chans = BAND_SETS[name]
            timings[name]["b1"].append(time_inference(models[name], chans, 1, RUNS_B1)[0])
            timings[name]["b64"].append(time_inference(models[name], chans, 64, RUNS_B64)[1])
        print(f"timing round {rnd + 1}/{ROUNDS} done (order: {', '.join(order)})")

    def median(v):
        v = sorted(v)
        return v[len(v) // 2]

    rows = []
    for name in names:
        chans, model = BAND_SETS[name], models[name]
        macs, act = count_macs_and_activations(model, chans)
        params = sum(p.numel() for p in model.parameters())
        b1_ms, b64_per_img = median(timings[name]["b1"]), median(timings[name]["b64"])
        rows.append({
            "band_set": name, "bands": chans,
            "gmacs_per_image": macs / 1e9,
            "params_millions": params / 1e6,
            "param_memory_mb": params * 4 / 1e6,
            "activation_memory_mb_b1": act / 1e6,
            "latency_ms_batch1": b1_ms,
            "latency_ms_batch1_min": min(timings[name]["b1"]),
            "latency_ms_batch1_max": max(timings[name]["b1"]),
            "latency_ms_per_image_batch64": b64_per_img,
            "latency_ms_per_image_batch64_min": min(timings[name]["b64"]),
            "latency_ms_per_image_batch64_max": max(timings[name]["b64"]),
            "storage_bytes_per_patch_uint16": chans * PATCH * PATCH * 2,
            "pu_per_patch": processing_units(chans),
            "pu_per_1000_patches": 1000 * processing_units(chans),
        })
        print(f"{name:7s} {macs/1e9:.3f} GMACs | {params/1e6:.2f} M params | "
              f"batch1 {b1_ms:.1f} ms | batch64 {b64_per_img:.2f} ms/img | PU/1000 patches {1000*processing_units(chans):.2f}")

    by = {r["band_set"]: r for r in rows}
    stages = []
    for second in ["4band", "13band"]:
        extra_bands = BAND_SETS[second] - BAND_SETS["rgb"]
        for r in ROUTING_RATES:
            stages.append({
                "pipeline": f"rgb_then_{second}", "routing_rate": r,
                # data: RGB for all patches, plus only the missing bands for routed patches
                "pu_per_patch": processing_units(3) + r * processing_units(extra_bands),
                "pu_relative_to_13band": (processing_units(3) + r * processing_units(extra_bands)) / by["13band"]["pu_per_patch"],
                "storage_bytes_per_patch": by["rgb"]["storage_bytes_per_patch_uint16"] + r * extra_bands * PATCH * PATCH * 2,
                # compute: RGB model on all patches, second model on routed patches
                "gmacs_per_image": by["rgb"]["gmacs_per_image"] + r * by[second]["gmacs_per_image"],
                "gmacs_relative_to_13band": (by["rgb"]["gmacs_per_image"] + r * by[second]["gmacs_per_image"]) / by["13band"]["gmacs_per_image"],
                "latency_ms_per_image_batch64": by["rgb"]["latency_ms_per_image_batch64"] + r * by[second]["latency_ms_per_image_batch64"],
            })

    def write_csv(path, data):
        keys = list(data[0].keys())
        with open(path, "w", encoding="utf-8") as f:
            f.write(",".join(keys) + "\n")
            for d in data:
                f.write(",".join(f"{d[k]:.6g}" if isinstance(d[k], float) else str(d[k]) for k in keys) + "\n")

    write_csv(os.path.join(OUT_DIR, "cost_single_models.csv"), rows)
    write_csv(os.path.join(OUT_DIR, "cost_two_stage.csv"), stages)
    info = {
        "platform": platform.platform(), "processor": platform.processor(), "python": platform.python_version(),
        "torch": torch.__version__, "torch_threads": torch.get_num_threads(),
        "input_size": IMG_SIZE, "patch_size": PATCH, "runs_batch1": RUNS_B1, "runs_batch64": RUNS_B64,
        "timing_rounds": ROUNDS, "timing_statistic": "median over rounds of per-round median",
        "pu_definition": "Copernicus Sentinel Hub: (w*h/512^2) * (bands/3), 16-bit output",
    }
    with open(os.path.join(OUT_DIR, "system_info.json"), "w", encoding="utf-8") as f:
        json.dump(info, f, indent=1)

    print("\nTwo-stage pipelines (RGB first):")
    for s in stages:
        print(f"  {s['pipeline']:15s} r={s['routing_rate']:.2f}  data {s['pu_relative_to_13band']*100:5.1f}% of 13-band  "
              f"compute {s['gmacs_relative_to_13band']*100:5.1f}% of 13-band")
    print(f"\nSaved to {os.path.abspath(OUT_DIR)}")


if __name__ == "__main__":
    main()