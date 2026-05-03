"""utils/dataset.py — CIFAR-10 dataloader. Images normalised to [-1,1] to match Tanh output."""
import torch
from torch.utils.data import DataLoader
import torchvision.datasets as D
import torchvision.transforms as T


def get_loader(data_dir, image_size=32, batch_size=64, num_workers=0):
    transform = T.Compose([
        T.Resize(image_size),
        T.RandomHorizontalFlip(),
        T.ToTensor(),
        T.Normalize([0.5]*3, [0.5]*3),   # [0,1] → [-1,1]
    ])
    dataset = D.CIFAR10(root=data_dir, train=True, download=True, transform=transform)
    loader  = DataLoader(dataset, batch_size=batch_size, shuffle=True,
                         num_workers=num_workers, pin_memory=True, drop_last=True)
    print(f"[dataset] CIFAR-10: {len(dataset):,} images, {len(loader):,} batches")
    return loader
