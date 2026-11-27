"""PyTorch Dataset loader for paired underwater image enhancement."""

import random
from pathlib import Path

from PIL import Image
from torch.utils.data import Dataset
import torchvision.transforms.functional as TF


class UnderwaterDataset(Dataset):
    """Loads paired raw and reference underwater PNG images for enhancement training/eval."""

    def __init__(self, root: str | Path = "data", split: str = "train", size: int = 256):
        self.root = Path(root)
        self.split = split
        self.size = size

        self.raw_dir = self.root / split / "raw"
        self.ref_dir = self.root / split / "ref"

        self.files = sorted(
            [p for p in self.raw_dir.glob("*.png") if (self.ref_dir / p.name).exists()]
        )

        if not self.files:
            raise ValueError(f"No matching image pairs found in {self.raw_dir}")

    def __len__(self) -> int:
        return len(self.files)

    def __getitem__(self, index: int):
        path = self.files[index]

        raw = Image.open(path).convert("RGB")
        ref = Image.open(self.ref_dir / path.name).convert("RGB")

        if self.split == "train":
            raw = raw.resize((288, 288))
            ref = ref.resize((288, 288))

            top = random.randint(0, 32)
            left = random.randint(0, 32)

            raw = TF.crop(raw, top, left, 256, 256)
            ref = TF.crop(ref, top, left, 256, 256)

            if random.random() < 0.5:
                raw = TF.hflip(raw)
                ref = TF.hflip(ref)
        else:
            raw = raw.resize((self.size, self.size))
            ref = ref.resize((self.size, self.size))

        return TF.to_tensor(raw), TF.to_tensor(ref)
