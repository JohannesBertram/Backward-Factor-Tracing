import os

import torch
from torch.utils.data import DataLoader, Subset
from torchvision import datasets
from torchvision.transforms import ToTensor


def get_mnist_loaders(batch_size=32, root="./data/", digit_filter=None):
    train_ds = datasets.MNIST(root, train=True, download=True, transform=ToTensor())
    test_ds = datasets.MNIST(root, train=False, download=True, transform=ToTensor())
    if digit_filter is not None:
        digit_set = set(digit_filter)

        def _keep(ds):
            idx = [i for i, (_, y) in enumerate(ds) if int(y) in digit_set]
            return Subset(ds, idx)

        train_ds = _keep(train_ds)
        test_ds = _keep(test_ds)
    train_loader = DataLoader(dataset=train_ds, batch_size=batch_size, shuffle=True)
    test_loader = DataLoader(dataset=test_ds, batch_size=batch_size, shuffle=False)
    return train_loader, test_loader


def get_imagenet_loaders(
    batch_size=128, root="./data/imagenet/", augment="baseline", img_size=224, num_workers=4
):
    """Return (train_loader, val_loader) for ImageNet.

    Expects ImageNet at root/ with train/ and val/ subdirectories (ImageFolder layout).
    Falls back to torchvision.datasets.ImageNet if the ILSVRC directory structure exists.

    augment: 'baseline' — RandomResizedCrop + RandomHorizontalFlip
             'strong'   — baseline + ColorJitter
             'none'     — no training augmentation (val transforms only)
    Val set always uses Resize(256) + CenterCrop + Normalize.
    """
    import torchvision.transforms as T
    from torchvision import datasets as tv_datasets

    _mean = (0.485, 0.456, 0.406)
    _std = (0.229, 0.224, 0.225)

    test_tfm = T.Compose(
        [
            T.Resize(256),
            T.CenterCrop(img_size),
            T.ToTensor(),
            T.Normalize(_mean, _std),
        ]
    )

    if augment == "baseline":
        train_tfm = T.Compose(
            [
                T.RandomResizedCrop(img_size),
                T.RandomHorizontalFlip(),
                T.ToTensor(),
                T.Normalize(_mean, _std),
            ]
        )
    elif augment == "strong":
        train_tfm = T.Compose(
            [
                T.RandomResizedCrop(img_size),
                T.RandomHorizontalFlip(),
                T.ColorJitter(0.4, 0.4, 0.4, 0.1),
                T.ToTensor(),
                T.Normalize(_mean, _std),
            ]
        )
    elif augment == "none":
        train_tfm = test_tfm
    else:
        raise ValueError(f"augment must be 'baseline', 'strong', or 'none'; got {augment!r}")

    def _load(split, transform):
        try:
            return tv_datasets.ImageNet(root, split=split, transform=transform)
        except Exception:
            folder = "train" if split == "train" else "val"
            return tv_datasets.ImageFolder(os.path.join(root, folder), transform=transform)

    train_ds = _load("train", train_tfm)
    val_ds = _load("val", test_tfm)

    train_loader = DataLoader(
        train_ds, batch_size=batch_size, shuffle=True, num_workers=num_workers, pin_memory=True
    )
    val_loader = DataLoader(
        val_ds, batch_size=256, shuffle=False, num_workers=num_workers, pin_memory=True
    )
    return train_loader, val_loader


def get_cifar10_loaders(batch_size=128, root="./data/", augment="baseline"):
    """Return (train_loader, test_loader) for CIFAR-10.

    augment: 'baseline' — RandomCrop + HorizontalFlip
             'cutout'   — baseline + CutOut(8×8 patch)
             'strong'   — baseline + ColorJitter + CutOut(16×16 patch)
             'none'     — no training augmentation (ToTensor + Normalize only)
    Test set always uses ToTensor + Normalize only.
    """
    import torchvision.transforms as T
    from torchvision import datasets as tv_datasets

    _mean = (0.4914, 0.4822, 0.4465)
    _std = (0.2470, 0.2435, 0.2616)

    class _CutOut:
        """Zero out a random square patch after normalisation."""

        def __init__(self, size):
            self.size = size

        def __call__(self, img):
            _, h, w = img.shape
            cy = torch.randint(0, h, (1,)).item()
            cx = torch.randint(0, w, (1,)).item()
            y1 = max(0, cy - self.size // 2)
            y2 = min(h, cy + self.size // 2)
            x1 = max(0, cx - self.size // 2)
            x2 = min(w, cx + self.size // 2)
            img = img.clone()
            img[:, y1:y2, x1:x2] = 0.0
            return img

    base = [T.ToTensor(), T.Normalize(_mean, _std)]

    if augment == "baseline":
        train_tfm = T.Compose([T.RandomCrop(32, padding=4), T.RandomHorizontalFlip()] + base)
    elif augment == "cutout":
        train_tfm = T.Compose(
            [T.RandomCrop(32, padding=4), T.RandomHorizontalFlip()] + base + [_CutOut(8)]
        )
    elif augment == "strong":
        train_tfm = T.Compose(
            [
                T.RandomCrop(32, padding=4),
                T.RandomHorizontalFlip(),
                T.ColorJitter(0.4, 0.4, 0.4, 0.1),
            ]
            + base
            + [_CutOut(16)]
        )
    elif augment == "none":
        train_tfm = T.Compose(base)
    else:
        raise ValueError(
            f"augment must be 'baseline', 'cutout', 'strong', or 'none'; got {augment!r}"
        )

    test_tfm = T.Compose(base)

    train_ds = tv_datasets.CIFAR10(root, train=True, download=True, transform=train_tfm)
    test_ds = tv_datasets.CIFAR10(root, train=False, download=True, transform=test_tfm)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    test_loader = DataLoader(test_ds, batch_size=256, shuffle=False)
    return train_loader, test_loader
