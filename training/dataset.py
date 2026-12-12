from pathlib import Path

import albumentations as A
import cv2
import numpy as np
import sklearn.model_selection
import torch
from albumentations.pytorch import ToTensorV2
from torch.utils.data import Dataset


def collect_samples(category_dir: str | Path) -> list[dict]:
    path = Path(category_dir)
    samples = []
    for subdir in ["train", "test"]:
        for image_path in sorted((path / subdir / "good").glob("*.png")):
            samples.append(
                {
                    "image_path": image_path,
                    "mask_path": None,
                    "label": 0,
                    "defect_type": "good",
                }
            )
    for defect_dir in sorted((path / "test").iterdir()):
        if defect_dir.is_dir() and defect_dir.name != "good":
            for image_path in sorted(defect_dir.glob("*.png")):
                mask_path = (
                    path
                    / "ground_truth"
                    / defect_dir.name
                    / f"{image_path.stem}_mask.png"
                )
                if not mask_path.exists():
                    raise FileNotFoundError(f"Missing ground-truth mask: {mask_path}")

                samples.append(
                    {
                        "image_path": image_path,
                        "mask_path": mask_path,
                        "label": 1,
                        "defect_type": defect_dir.name,
                    }
                )
    return samples


def split_samples(
    samples: list[dict], val_ratio: float = 0.2, seed: int = 42
) -> tuple[list[dict], list[dict]]:
    stratify_keys = [s["defect_type"] for s in samples]
    train_samples, val_samples = sklearn.model_selection.train_test_split(
        samples, test_size=val_ratio, random_state=seed, stratify=stratify_keys
    )
    return train_samples, val_samples


def get_transforms(img_size: int = 256) -> tuple[A.Compose, A.Compose]:
    train_transform = A.Compose(
        [
            A.Resize(height=img_size, width=img_size),
            A.HorizontalFlip(p=0.5),
            A.VerticalFlip(p=0.5),
            A.RandomRotate90(p=0.5),
            A.RandomBrightnessContrast(
                brightness_limit=0.15,
                contrast_limit=0.15,
                p=0.5,
            ),
            A.Normalize(
                mean=(0.485, 0.456, 0.406),
                std=(0.229, 0.224, 0.225),
            ),
            ToTensorV2(),
        ]
    )

    val_transform = A.Compose(
        [
            A.Resize(height=img_size, width=img_size),
            A.Normalize(
                mean=(0.485, 0.456, 0.406),
                std=(0.229, 0.224, 0.225),
            ),
            ToTensorV2(),
        ]
    )

    return train_transform, val_transform


class MVTecSegmentationDataset(Dataset):
    def __init__(self, samples: list[dict], transform: A.Compose) -> None:
        self.samples = samples
        self.transform = transform

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        sample = self.samples[idx]
        image = cv2.imread(str(sample["image_path"]))
        if image is None:
            raise ValueError(f"Failed to load image: {sample['image_path']}")
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        if sample["mask_path"] is not None:
            raw_mask = cv2.imread(str(sample["mask_path"]), cv2.IMREAD_GRAYSCALE)
            if raw_mask is None:
                raise ValueError(f"Failed to load mask: {sample['mask_path']}")
            mask = (raw_mask > 0).astype(np.uint8)
        else:
            mask = np.zeros((image.shape[0], image.shape[1]), dtype=np.uint8)

        transformed = self.transform(image=image, mask=mask)
        image_tensor = transformed["image"]
        mask_tensor = transformed["mask"].unsqueeze(0).float()

        return image_tensor, mask_tensor
