"""Fair from-scratch benchmark for multiple EuroSAT architectures."""

from __future__ import annotations

import argparse
import copy
import json
import random
import time
import urllib.request
import zipfile
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
CLASSES = [
    "AnnualCrop",
    "Forest",
    "HerbaceousVegetation",
    "Highway",
    "Industrial",
    "Pasture",
    "PermanentCrop",
    "Residential",
    "River",
    "SeaLake",
]
TIF_ORDER = ["B01", "B02", "B03", "B04", "B05", "B06", "B07", "B08", "B09", "B10", "B11", "B12", "B8A"]
MODEL_ORDER = ["B01", "B02", "B03", "B04", "B05", "B06", "B07", "B08", "B8A", "B09", "B10", "B11", "B12"]
BAND_SETS = {
    "rgb": ["B04", "B03", "B02"],
    "4band": ["B04", "B03", "B02", "B08"],
    "13band": MODEL_ORDER,
}


def download_eurosat(cache_dir):
    cache_dir.mkdir(parents=True, exist_ok=True)
    zip_path = cache_dir / "EuroSATallBands.zip"
    data_dir = cache_dir / "eurosat"
    if not zip_path.exists():
        url = (
            "https://huggingface.co/datasets/torchgeo/eurosat/resolve/"
            "1ce6f1bfb56db63fd91b6ecc466ea67f2509774c/EuroSATallBands.zip"
        )
        urllib.request.urlretrieve(url, zip_path)
    if not data_dir.exists():
        with zipfile.ZipFile(zip_path) as archive:
            archive.extractall(data_dir)
    root = None
    for dirpath, dirnames, _ in __import__("os").walk(data_dir):
        if all(name in dirnames for name in CLASSES):
            root = Path(dirpath)
            break
    if root is None:
        raise RuntimeError("Could not find EuroSAT class directories")
    return root


def load_images(root):
    import rasterio

    reorder = [TIF_ORDER.index(band) for band in MODEL_ORDER]
    paths = []
    labels = []
    for class_id, class_name in enumerate(CLASSES):
        class_dir = root / class_name
        for path in sorted(class_dir.glob("*.[tT][iI][fF]")):
            paths.append(path)
            labels.append(class_id)
    images = np.empty((len(paths), 13, 64, 64), dtype=np.uint16)
    for index, path in enumerate(paths):
        with rasterio.open(path) as source:
            array = source.read()
            if array.shape != (13, 64, 64):
                raise ValueError(f"Unexpected shape {array.shape} for {path}")
            images[index] = array[reorder]
    return images, np.asarray(labels, dtype=np.int64), paths


def make_model(name, in_channels, num_classes, torch, nn, torchvision):
    if name == "resnet18":
        model = torchvision.models.resnet18(weights=None)
        model.conv1 = nn.Conv2d(in_channels, 64, kernel_size=7, stride=2, padding=3, bias=False)
        model.fc = nn.Linear(model.fc.in_features, num_classes)
        return model
    if name == "resnet50":
        model = torchvision.models.resnet50(weights=None)
        model.conv1 = nn.Conv2d(in_channels, 64, kernel_size=7, stride=2, padding=3, bias=False)
        model.fc = nn.Linear(model.fc.in_features, num_classes)
        return model
    if name == "efficientnet_b0":
        model = torchvision.models.efficientnet_b0(weights=None)
        first = model.features[0][0]
        model.features[0][0] = nn.Conv2d(
            in_channels,
            first.out_channels,
            kernel_size=first.kernel_size,
            stride=first.stride,
            padding=first.padding,
            bias=False,
        )
        model.classifier[-1] = nn.Linear(model.classifier[-1].in_features, num_classes)
        return model
    if name == "mobilenet_v3_small":
        model = torchvision.models.mobilenet_v3_small(weights=None)
        first = model.features[0][0]
        model.features[0][0] = nn.Conv2d(
            in_channels,
            first.out_channels,
            kernel_size=first.kernel_size,
            stride=first.stride,
            padding=first.padding,
            bias=False,
        )
        model.classifier[-1] = nn.Linear(model.classifier[-1].in_features, num_classes)
        return model
    raise ValueError(f"Unknown model: {name}")


def run(args):
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from torch.utils.data import DataLoader, Dataset
    import torchvision
    from sklearn.model_selection import train_test_split

    if not torch.cuda.is_available():
        raise RuntimeError("A CUDA GPU is required for the multimodel benchmark")

    cache_dir = Path(args.cache_dir)
    root = download_eurosat(cache_dir)
    images, labels, _ = load_images(root)
    split_dir = Path(args.split_dir)
    split_dir.mkdir(parents=True, exist_ok=True)

    splits = {}
    lon = np.asarray(json.loads((split_dir / "lon.json").read_text())["lon"]) if (split_dir / "lon.json").exists() else None
    for split_name in args.splits:
        split_file = split_dir / f"splits_{split_name}.json"
        if split_file.exists():
            splits[split_name] = json.loads(split_file.read_text(encoding="utf-8"))
        elif split_name == "random":
            indices = np.arange(len(labels))
            train, rest = train_test_split(indices, test_size=0.30, stratify=labels, random_state=args.seeds[0])
            val, test = train_test_split(rest, test_size=0.50, stratify=labels[rest], random_state=args.seeds[0])
            splits[split_name] = {
                "train": sorted(map(int, train)),
                "val": sorted(map(int, val)),
                "test": sorted(map(int, test)),
            }
            split_file.write_text(json.dumps(splits[split_name]), encoding="utf-8")
        else:
            raise RuntimeError(f"West-to-east split not found: {split_file}")

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    model_order_index = {band: index for index, band in enumerate(MODEL_ORDER)}

    class BandDataset(Dataset):
        def __init__(self, indices, band_set, augment):
            self.indices = np.asarray(indices)
            self.band_indices = [model_order_index[band] for band in BAND_SETS[band_set]]
            self.augment = augment

        def __len__(self):
            return len(self.indices)

        def __getitem__(self, item):
            image_index = self.indices[item]
            array = images[image_index, self.band_indices].astype(np.float32) / 10000.0
            if self.augment:
                if random.random() < 0.5:
                    array = array[:, :, ::-1]
                if random.random() < 0.5:
                    array = array[:, ::-1, :]
                array = np.rot90(array, random.randint(0, 3), axes=(1, 2))
            return torch.from_numpy(np.ascontiguousarray(array)), int(labels[image_index])

    def set_seed(seed):
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)

    @torch.no_grad()
    def predict(model, loader):
        model.eval()
        probabilities = []
        for inputs, _ in loader:
            inputs = F.interpolate(inputs.to("cuda"), size=args.image_size, mode="bilinear", align_corners=False)
            probabilities.append(torch.softmax(model(inputs), dim=1).cpu())
        return torch.cat(probabilities).numpy()

    for model_name in args.models:
        for band_set in args.bandsets:
            for split_name in args.splits:
                split = splits[split_name]
                for seed in args.seeds:
                    tag = f"{model_name}_{band_set}_{split_name}_seed{seed}"
                    run_dir = output_dir / tag
                    prediction_file = run_dir / "test_predictions.npz"
                    if prediction_file.exists():
                        print(f"[skip] {tag}")
                        continue
                    run_dir.mkdir(parents=True, exist_ok=True)
                    set_seed(seed)
                    generator = torch.Generator().manual_seed(seed)
                    train_loader = DataLoader(
                        BandDataset(split["train"], band_set, True),
                        batch_size=args.batch_size,
                        shuffle=True,
                        generator=generator,
                        num_workers=args.workers,
                        pin_memory=True,
                    )
                    val_loader = DataLoader(
                        BandDataset(split["val"], band_set, False),
                        batch_size=args.batch_size,
                        shuffle=False,
                        num_workers=args.workers,
                    )
                    test_loader = DataLoader(
                        BandDataset(split["test"], band_set, False),
                        batch_size=args.batch_size,
                        shuffle=False,
                        num_workers=args.workers,
                    )
                    in_channels = len(BAND_SETS[band_set])
                    model = make_model(model_name, in_channels, len(CLASSES), torch, nn, torchvision).to("cuda")
                    criterion = nn.CrossEntropyLoss(label_smoothing=args.label_smoothing)
                    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay)
                    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
                    history = []
                    best_accuracy = -1.0
                    best_state = None
                    best_epoch = -1

                    val_labels = labels[split["val"]]
                    test_labels = labels[split["test"]]
                    for epoch in range(1, args.epochs + 1):
                        started = time.time()
                        model.train()
                        for inputs, targets in train_loader:
                            inputs = F.interpolate(
                                inputs.to("cuda"),
                                size=args.image_size,
                                mode="bilinear",
                                align_corners=False,
                            )
                            targets = targets.to("cuda")
                            optimizer.zero_grad(set_to_none=True)
                            logits = model(inputs)
                            loss = criterion(logits, targets)
                            loss.backward()
                            optimizer.step()
                        scheduler.step()
                        val_probabilities = predict(model, val_loader)
                        val_accuracy = float(np.mean(val_probabilities.argmax(axis=1) == val_labels))
                        history.append({"epoch": epoch, "val_accuracy": val_accuracy})
                        if val_accuracy > best_accuracy:
                            best_accuracy = val_accuracy
                            best_state = copy.deepcopy(model.state_dict())
                            best_epoch = epoch
                        print(
                            f"{tag} epoch {epoch}/{args.epochs} "
                            f"val={val_accuracy:.4f} time={time.time() - started:.1f}s"
                        )

                    model.load_state_dict(best_state)
                    test_probabilities = predict(model, test_loader)
                    test_accuracy = float(np.mean(test_probabilities.argmax(axis=1) == test_labels))
                    np.savez_compressed(
                        prediction_file,
                        index=np.asarray(split["test"]),
                        label=test_labels,
                        prob=test_probabilities,
                    )
                    log = {
                        "tag": tag,
                        "model": model_name,
                        "band_set": band_set,
                        "split": split_name,
                        "seed": seed,
                        "best_epoch": best_epoch,
                        "best_val_accuracy": best_accuracy,
                        "test_accuracy": test_accuracy,
                        "history": history,
                        "recipe": {
                            "initialization": "torchvision random weights",
                            "epochs": args.epochs,
                            "batch_size": args.batch_size,
                            "learning_rate": args.learning_rate,
                            "weight_decay": args.weight_decay,
                            "label_smoothing": args.label_smoothing,
                            "image_size": args.image_size,
                        },
                    }
                    (run_dir / "log.json").write_text(json.dumps(log, indent=2), encoding="utf-8")
                    print(f"[done] {tag} test={test_accuracy:.4f}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache-dir", default=str(ROOT / ".cache"))
    parser.add_argument("--split-dir", default=str(ROOT / "splits"))
    parser.add_argument("--output-dir", default=str(ROOT / "results" / "multimodel_runs"))
    parser.add_argument("--models", nargs="+", default=["resnet18", "resnet50", "efficientnet_b0", "mobilenet_v3_small"])
    parser.add_argument("--bandsets", nargs="+", default=["rgb", "4band", "13band"])
    parser.add_argument("--splits", nargs="+", default=["random", "westeast"])
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44])
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--weight_decay", type=float, default=1e-4)
    parser.add_argument("--label-smoothing", type=float, default=0.1)
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    run(args)


if __name__ == "__main__":
    main()
