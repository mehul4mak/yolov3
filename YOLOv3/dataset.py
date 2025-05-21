"""
Creates a Pytorch dataset to load the Pascal VOC & MS COCO datasets
"""

import config
import numpy as np
import os
import pandas as pd
import torch

from PIL import Image, ImageFile
from torch.utils.data import Dataset, DataLoader
from utils import (
    cells_to_bboxes,
    iou_width_height as iou,
    non_max_suppression as nms,
    plot_image
)

ImageFile.LOAD_TRUNCATED_IMAGES = True

class YOLODataset(Dataset):
    def __init__(
        self,
        csv_file,
        img_dir,
        label_dir,
        anchors,
        image_size=416,
        S=[13, 26, 52],
        C=20,
        transform=None,
    ):
        self.annotations = pd.read_csv(csv_file)
        self.img_dir = img_dir
        self.label_dir = label_dir
        self.image_size = image_size
        self.transform = transform
        self.S = S
        self.anchors = torch.tensor(anchors[0] + anchors[1] + anchors[2])  # for all 3 scales
        self.num_anchors = self.anchors.shape[0]
        self.num_anchors_per_scale = self.num_anchors // 3
        self.C = C
        self.ignore_iou_thresh = 0.5

    def __len__(self):
        return len(self.annotations)

    def __getitem__(self, index):
        # --- Load Labels ---
        label_path = os.path.join(self.label_dir, self.annotations.iloc[index, 1])
        bboxes = np.roll(np.loadtxt(fname=label_path, delimiter=" ", ndmin=2), 4, axis=1).tolist()
        # Format now: [x_center, y_center, width, height, class]

        # --- Load Image ---
        img_path = os.path.join(self.img_dir, self.annotations.iloc[index, 0])
        image = np.array(Image.open(img_path).convert("RGB"))  # shape: (H, W, 3), dtype: uint8

        # --- Apply Transforms (if any) ---
        if self.transform:
            augmentations = self.transform(image=image, bboxes=bboxes)
            image = augmentations["image"]  # torch.Tensor, shape: (3, H, W)
            bboxes = augmentations["bboxes"]  # list of bboxes, each: [x, y, w, h, class]

        # --- Prepare Targets ---
        # Each scale gets (A, S, S, 6) => A anchors per scale
        targets = [torch.zeros((self.num_anchors_per_scale, S, S, 6)) for S in self.S]

        # Convert anchors to tensor (image-relative)
        anchors = self.anchors.to(image.device)  # shape: (9, 2)

        for box in bboxes:
            x, y, w, h, class_label = box
            gt_box = torch.tensor([w, h], device=image.device)

            # --- Compute IoU with all anchors (shape: [9]) ---
            iou_scores = iou(gt_box, anchors)  # custom function, input shape: (2,), (9, 2)

            # --- Sort anchors by IoU descending ---
            sorted_indices = torch.argsort(iou_scores, descending=True)

            # --- Assign one best anchor per scale ---
            assigned_scales = torch.zeros(3, dtype=torch.bool)

            for anchor_idx in sorted_indices:
                scale_idx = anchor_idx // self.num_anchors_per_scale     # 0, 1, 2
                anchor_on_scale = anchor_idx % self.num_anchors_per_scale
                S = self.S[scale_idx]

                i = int(S * y)  # row index of cell
                j = int(S * x)  # col index of cell

                # Skip if cell indices out of bounds (due to augmentation sometimes)
                if i >= S or j >= S:
                    continue

                if not assigned_scales[scale_idx]:
                    if targets[scale_idx][anchor_on_scale, i, j, 0] == 0:
                        targets[scale_idx][anchor_on_scale, i, j, 0] = 1  # objectness
                        targets[scale_idx][anchor_on_scale, i, j, 1:5] = torch.tensor([
                            S * x - j,  # x_cell offset (0-1)
                            S * y - i,  # y_cell offset (0-1)
                            w * S,      # width relative to cell size
                            h * S       # height relative to cell size
                        ])
                        targets[scale_idx][anchor_on_scale, i, j, 5] = int(class_label)
                        assigned_scales[scale_idx] = True

                elif iou_scores[anchor_idx] > self.ignore_iou_thresh:
                    # Mark this anchor as "ignore" if it overlaps but isn't the best
                    if targets[scale_idx][anchor_on_scale, i, j, 0] == 0:
                        targets[scale_idx][anchor_on_scale, i, j, 0] = -1  # ignore prediction

        return image, tuple(targets)


def test():
    anchors = config.ANCHORS

    transform = config.test_transforms

    dataset = YOLODataset(
        "COCO/train.csv",
        "COCO/images/images/",
        "COCO/labels/labels_new/",
        S=[13, 26, 52],
        anchors=anchors,
        transform=transform,
    )
    S = [13, 26, 52]
    scaled_anchors = torch.tensor(anchors) / (
        1 / torch.tensor(S).unsqueeze(1).unsqueeze(1).repeat(1, 3, 2)
    )
    loader = DataLoader(dataset=dataset, batch_size=1, shuffle=True)
    for x, y in loader:
        boxes = []

        for i in range(y[0].shape[1]):
            anchor = scaled_anchors[i]
            print(anchor.shape)
            print(y[i].shape)
            boxes += cells_to_bboxes(
                y[i], is_preds=False, S=y[i].shape[2], anchors=anchor
            )[0]
        boxes = nms(boxes, iou_threshold=1, threshold=0.7, box_format="midpoint")
        print(boxes)
        plot_image(x[0].permute(1, 2, 0).to("cpu"), boxes)


if __name__ == "__main__":
    test()
