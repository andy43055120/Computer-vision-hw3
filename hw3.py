import os
import json
import time
import argparse
import pandas as pd
from pathlib import Path

import numpy as np
from PIL import Image

import tifffile
import torch
import torch.utils.data
from torch.utils.data import Dataset, DataLoader

from torchvision.transforms import functional as F
from torchvision.models.detection import maskrcnn_resnet50_fpn
from torchvision.models import ResNet50_Weights, ResNet101_Weights
from torchvision.models.detection import MaskRCNN
from torchvision.models.detection.backbone_utils import resnet_fpn_backbone
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from torchvision.models.detection.mask_rcnn import MaskRCNNPredictor


from pycocotools import mask as mask_utils
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
from tqdm import tqdm


# =========================================================
# Utils
# =========================================================

def save_training_history_to_excel(history, excel_path):
    df = pd.DataFrame(history)
    df.to_excel(excel_path, index=False)
    print(f"Saved training history to: {excel_path}")


def seed_everything(seed: int = 42):
    import random
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def collate_fn(batch):
    return tuple(zip(*batch))


def ensure_dir(path):
    os.makedirs(path, exist_ok=True)


def load_tif_rgb(path):
    img = tifffile.imread(path)
    img = np.array(img)

    # 如果是 channel-first: (C, H, W) -> (H, W, C)
    if img.ndim == 3 and img.shape[0] in [3, 4]:
        img = np.transpose(img, (1, 2, 0))

    # 如果是灰階: (H, W) -> (H, W, 3)
    if img.ndim == 2:
        img = np.stack([img] * 3, axis=-1)

    # 如果有 4 channels，只保留前 3 個
    if img.ndim == 3 and img.shape[-1] == 4:
        img = img[..., :3]

    # 保證是 uint8
    if img.dtype != np.uint8:
        img = img.astype(np.float32)
        img_min, img_max = img.min(), img.max()
        if img_max > img_min:
            img = (img - img_min) / (img_max - img_min) * 255.0
        else:
            img = np.zeros_like(img)
        img = img.astype(np.uint8)

    return Image.fromarray(img)


def load_tif_mask(path):
    arr = tifffile.imread(path)
    arr = np.array(arr)
    arr = arr.astype(np.int32)
    return arr


def binary_mask_to_rle(binary_mask: np.ndarray):
    """
    Convert binary mask (H, W), values {0,1}, to COCO RLE.
    """
    binary_mask = np.asfortranarray(binary_mask.astype(np.uint8))
    rle = mask_utils.encode(binary_mask)
    rle["counts"] = rle["counts"].decode("utf-8")
    return rle


def rle_area(rle):
    return float(mask_utils.area(rle))


def mask_to_bbox_xyxy(binary_mask: np.ndarray):
    ys, xs = np.where(binary_mask > 0)
    if len(xs) == 0 or len(ys) == 0:
        return None

    x_min = xs.min()
    y_min = ys.min()
    x_max = xs.max()
    y_max = ys.max()

    # skip degenerate boxes
    if x_max <= x_min or y_max <= y_min:
        return None

    return [float(x_min), float(y_min), float(x_max), float(y_max)]


def xyxy_to_xywh(box):
    x1, y1, x2, y2 = box
    return [float(x1), float(y1), float(x2 - x1), float(y2 - y1)]


def build_instance_targets_from_class_masks(
    sample_dir: Path,
    num_classes=4,
    resize_hw=None
):
    masks = []
    boxes = []
    labels = []
    areas = []
    iscrowd = []

    for cls_idx in range(1, num_classes + 1):
        mask_path = sample_dir / f"class{cls_idx}.tif"
        if not mask_path.exists():
            continue

        class_mask = load_tif_mask(mask_path)

        # resize mask
        if resize_hw is not None:
            new_h, new_w = resize_hw
            class_mask = np.array(
                Image.fromarray(class_mask.astype(np.int32)).resize(
                    (new_w, new_h),
                    resample=Image.NEAREST
                )
            ).astype(np.int32)

        unique_ids = np.unique(class_mask)
        unique_ids = unique_ids[unique_ids != 0]

        for inst_id in unique_ids:
            inst_mask = (class_mask == inst_id).astype(np.uint8)
            if inst_mask.sum() <= 1:
                continue

            box = mask_to_bbox_xyxy(inst_mask)
            if box is None:
                continue

            masks.append(inst_mask)
            boxes.append(box)
            labels.append(cls_idx)
            areas.append(float(inst_mask.sum()))
            iscrowd.append(0)

    if len(masks) == 0:
        if resize_hw is None:
            h, w = 1, 1
        else:
            h, w = resize_hw
        masks = torch.zeros((0, h, w), dtype=torch.uint8)
        boxes = torch.zeros((0, 4), dtype=torch.float32)
        labels = torch.zeros((0,), dtype=torch.int64)
        areas = torch.zeros((0,), dtype=torch.float32)
        iscrowd = torch.zeros((0,), dtype=torch.int64)
    else:
        masks = torch.as_tensor(np.stack(masks, axis=0), dtype=torch.uint8)
        boxes = torch.as_tensor(boxes, dtype=torch.float32)
        labels = torch.as_tensor(labels, dtype=torch.int64)
        areas = torch.as_tensor(areas, dtype=torch.float32)
        iscrowd = torch.as_tensor(iscrowd, dtype=torch.int64)

    target = {
        "boxes": boxes,
        "labels": labels,
        "masks": masks,
        "area": areas,
        "iscrowd": iscrowd,
    }
    return target


# =========================================================
# Dataset
# =========================================================

class CellTrainDataset(Dataset):
    def __init__(
        self,
        root_dir,
        num_classes=4,
        horizontal_flip=False,
        random_rotate90=False,
        resize_hw=(384, 384),
    ):
        self.root_dir = Path(root_dir)
        self.num_classes = num_classes
        self.horizontal_flip = horizontal_flip
        self.random_rotate90 = random_rotate90
        self.resize_hw = resize_hw

        self.sample_dirs = []
        for p in sorted(self.root_dir.iterdir()):
            if p.is_dir() and (p / "image.tif").exists():
                self.sample_dirs.append(p)

        if len(self.sample_dirs) == 0:
            raise RuntimeError(f"No training folders found in: {root_dir}")

    def __len__(self):
        return len(self.sample_dirs)

    def __getitem__(self, idx):
        sample_dir = self.sample_dirs[idx]
        image_path = sample_dir / "image.tif"

        image = load_tif_rgb(image_path)

        # resize image
        if self.resize_hw is not None:
            new_h, new_w = self.resize_hw
            image = image.resize((new_w, new_h), resample=Image.BILINEAR)

        target = build_instance_targets_from_class_masks(
            sample_dir,
            self.num_classes,
            resize_hw=self.resize_hw
        )

        image = F.to_tensor(image)

        h, w = image.shape[-2:]
        target["image_id"] = torch.tensor([idx], dtype=torch.int64)

        if self.horizontal_flip and torch.rand(1).item() < 0.5:
            image = torch.flip(image, dims=[2])

            if target["boxes"].numel() > 0:
                boxes = target["boxes"].clone()
                x1 = boxes[:, 0].clone()
                x2 = boxes[:, 2].clone()
                boxes[:, 0] = w - x2
                boxes[:, 2] = w - x1
                target["boxes"] = boxes

            if target["masks"].numel() > 0:
                target["masks"] = torch.flip(target["masks"], dims=[2])

        if self.random_rotate90:
            k = int(torch.randint(0, 4, (1,)).item())

            if k > 0:
                image = torch.rot90(image, k=k, dims=[1, 2])

                if target["masks"].numel() > 0:
                    target["masks"] = torch.rot90(
                        target["masks"],
                        k=k,
                        dims=[1, 2],
                    )

                    masks_np = target["masks"].cpu().numpy()
                    new_boxes = []

                    for m in masks_np:
                        box = mask_to_bbox_xyxy(m)
                        if box is None:
                            box = [0.0, 0.0, 1.0, 1.0]
                        new_boxes.append(box)

                    target["boxes"] = torch.as_tensor(
                        new_boxes,
                        dtype=torch.float32,
                    )

                h, w = image.shape[-2:]

        return image, target


class CellTestDataset(Dataset):
    def __init__(self, test_dir, mapping_json):
        self.test_dir = Path(test_dir)

        with open(mapping_json, "r", encoding="utf-8") as f:
            raw = json.load(f)

        # expected format looks like a list of dicts:
        # [{"file_name": "...", "id": 1, "height": ..., "width": ...}, ...]
        self.samples = sorted(raw, key=lambda x: x["id"])

        self.name_to_meta = {x["file_name"]: x for x in self.samples}

        # verify file existence
        missing = []
        for item in self.samples:
            if not (self.test_dir / item["file_name"]).exists():
                missing.append(item["file_name"])
        if missing:
            raise RuntimeError(f"Missing test files, first few: {missing[:5]}")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        meta = self.samples[idx]
        image_path = self.test_dir / meta["file_name"]
        image = load_tif_rgb(image_path)
        image = F.to_tensor(image)

        return image, meta


# =========================================================
# Model
# =========================================================

def get_instance_segmentation_model(
    num_classes: int,
    backbone_name="resnet50",
):
    """
    num_classes includes background.
    For 4 target classes, pass 5.
    Uses only ImageNet-pretrained backbone.
    """
    if backbone_name == "resnet50":
        model = maskrcnn_resnet50_fpn(
            weights=None,
            weights_backbone=ResNet50_Weights.IMAGENET1K_V2
        )

        # replace box predictor
        in_features = model.roi_heads.box_predictor.cls_score.in_features
        model.roi_heads.box_predictor = FastRCNNPredictor(
            in_features,
            num_classes
        )

        # replace mask predictor
        in_features_mask = (
            model.roi_heads.mask_predictor.conv5_mask.in_channels
        )
        hidden_layer = 512  # or 256 if you want original setting
        model.roi_heads.mask_predictor = MaskRCNNPredictor(
            in_features_mask,
            hidden_layer,
            num_classes
        )

        return model

    elif backbone_name == "resnet101":
        backbone = resnet_fpn_backbone(
            backbone_name="resnet101",
            weights=ResNet101_Weights.IMAGENET1K_V2,
            trainable_layers=5
        )

        model = MaskRCNN(
            backbone=backbone,
            num_classes=num_classes
        )

        # Optional: make mask predictor hidden layer 512
        in_features_mask = (
            model.roi_heads.mask_predictor.conv5_mask.in_channels
        )
        hidden_layer = 512
        model.roi_heads.mask_predictor = MaskRCNNPredictor(
            in_features_mask,
            hidden_layer,
            num_classes
        )

        return model

    else:
        raise ValueError(f"Unsupported backbone: {backbone_name}")


def set_backbone_trainable(model, trainable: bool):
    """
    Freeze or unfreeze the backbone.
    """
    for param in model.backbone.parameters():
        param.requires_grad = trainable


def get_optimizer(model, lr_head, lr_backbone, weight_decay):
    """
    Use smaller LR for backbone and larger LR for heads.
    """
    backbone_params = []
    head_params = []

    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue

        if name.startswith("backbone."):
            backbone_params.append(param)
        else:
            head_params.append(param)

    param_groups = []

    if len(backbone_params) > 0:
        param_groups.append({
            "params": backbone_params,
            "lr": lr_backbone
        })

    if len(head_params) > 0:
        param_groups.append({
            "params": head_params,
            "lr": lr_head
        })

    optimizer = torch.optim.AdamW(
        param_groups,
        weight_decay=weight_decay
    )

    return optimizer


# =========================================================
# Training / Evaluation
# =========================================================

def train_one_epoch(model, optimizer, data_loader, device, epoch, scaler):
    model.train()

    running_loss = 0.0
    start = time.time()

    running_loss_dict = {
        "loss_classifier": 0.0,
        "loss_box_reg": 0.0,
        "loss_mask": 0.0,
        "loss_objectness": 0.0,
        "loss_rpn_box_reg": 0.0,
    }

    pbar = tqdm(data_loader, desc=f"Epoch {epoch}")

    for step, (images, targets) in enumerate(pbar):
        images = [img.to(device) for img in images]
        targets = [
            {
                k: v.to(device) if torch.is_tensor(v) else v
                for k, v in t.items()
            }
            for t in targets
        ]

        optimizer.zero_grad()

        with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
            loss_dict = model(images, targets)
            losses = sum(loss for loss in loss_dict.values())

        loss_value = losses.item()
        running_loss += loss_value

        for k in running_loss_dict:
            if k in loss_dict:
                running_loss_dict[k] += loss_dict[k].item()

        scaler.scale(losses).backward()
        scaler.step(optimizer)
        scaler.update()
        pbar.set_postfix({
            "loss": f"{loss_value:.3f}",
            "cls": f"{loss_dict['loss_classifier'].item():.3f}",
            "mask": f"{loss_dict['loss_mask'].item():.3f}"
        })
    num_steps = max(len(data_loader), 1)
    avg_loss = running_loss / num_steps
    avg_loss_dict = {k: v / num_steps for k, v in running_loss_dict.items()}

    elapsed = time.time() - start
    print(f"[Epoch {epoch}] train loss: {avg_loss:.4f} | time: {elapsed:.1f}s")
    return avg_loss, avg_loss_dict


def build_coco_gt_from_dataset(dataset):
    """
    Build COCO GT dict from training/validation dataset targets.
    """
    images = []
    annotations = []
    categories = [{"id": i, "name": f"class{i}"} for i in range(1, 5)]

    ann_id = 1
    for idx in range(len(dataset)):
        image, target = dataset[idx]
        h, w = image.shape[-2:]
        image_id = idx + 1

        images.append({
            "id": image_id,
            "width": w,
            "height": h,
            "file_name": dataset.sample_dirs[idx].name
        })

        boxes = (
            target["boxes"].numpy()
            if target["boxes"].numel() > 0
            else np.zeros((0, 4))
        )

        labels = (
            target["labels"].numpy()
            if target["labels"].numel() > 0
            else np.zeros((0,))
        )

        masks = (
            target["masks"].numpy()
            if target["masks"].numel() > 0
            else np.zeros((0, h, w))
        )

        for j in range(len(labels)):
            binary_mask = masks[j].astype(np.uint8)
            rle = binary_mask_to_rle(binary_mask)
            bbox_xywh = xyxy_to_xywh(boxes[j])

            annotations.append({
                "id": ann_id,
                "image_id": image_id,
                "category_id": int(labels[j]),
                "segmentation": rle,
                "area": float(binary_mask.sum()),
                "bbox": bbox_xywh,
                "iscrowd": 0
            })
            ann_id += 1

    coco_gt_dict = {
        "images": images,
        "annotations": annotations,
        "categories": categories
    }
    return coco_gt_dict


@torch.no_grad()
def evaluate_ap50(
    model,
    dataset,
    device,
    batch_size=1,
    num_workers=0,
    score_thresh=0.05,
):
    """
    Evaluate segmentation AP50 with COCOeval.
    """
    model.eval()
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        collate_fn=collate_fn,
    )

    coco_gt_dict = build_coco_gt_from_dataset(dataset)
    coco_gt = COCO()
    coco_gt.dataset = coco_gt_dict
    coco_gt.createIndex()

    results = []

    image_id_offset = 1
    for batch_images, _ in loader:
        images = [img.to(device) for img in batch_images]
        outputs = model(images)

        for out in outputs:
            boxes = out["boxes"].detach().cpu().numpy()
            labels = out["labels"].detach().cpu().numpy()
            scores = out["scores"].detach().cpu().numpy()
            masks = out["masks"].detach().cpu().numpy()  # [N,1,H,W]

            for box, label, score, mask_prob in zip(
                boxes,
                labels,
                scores,
                masks,
            ):
                if score < score_thresh:
                    continue

                binary_mask = (mask_prob[0] > 0.5).astype(np.uint8)
                if binary_mask.sum() == 0:
                    continue

                rle = binary_mask_to_rle(binary_mask)
                bbox_xywh = xyxy_to_xywh(box)

                results.append({
                    "image_id": image_id_offset,
                    "category_id": int(label),
                    "bbox": bbox_xywh,
                    "score": float(score),
                    "segmentation": rle
                })

            image_id_offset += 1

    if len(results) == 0:
        print("No predictions found. AP50 = 0.0")
        return 0.0

    coco_dt = coco_gt.loadRes(results)
    coco_eval = COCOeval(coco_gt, coco_dt, iouType="segm")
    coco_eval.params.iouThrs = np.array([0.50])
    coco_eval.evaluate()
    coco_eval.accumulate()
    coco_eval.summarize()

    ap50 = float(coco_eval.stats[1])  # AP @ IoU=0.50
    return ap50


# =========================================================
# Inference / Submission
# =========================================================

@torch.no_grad()
def predict_test(
    model,
    test_dataset,
    device,
    output_json,
    batch_size=1,
    num_workers=0,
    score_thresh=0.05,
):
    model.eval()
    loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        collate_fn=collate_fn,
    )

    submission = []

    for images, metas in loader:
        images = [img.to(device) for img in images]
        outputs = model(images)

        for meta, out in zip(metas, outputs):
            image_id = int(meta["id"])
            h = int(meta["height"])
            w = int(meta["width"])

            boxes = out["boxes"].detach().cpu().numpy()
            labels = out["labels"].detach().cpu().numpy()
            scores = out["scores"].detach().cpu().numpy()
            masks = out["masks"].detach().cpu().numpy()

            for box, label, score, mask_prob in zip(
                boxes,
                labels,
                scores,
                masks,
            ):
                if score < score_thresh:
                    continue

                binary_mask = (mask_prob[0] > 0.5).astype(np.uint8)

                # just in case output mask shape differs unexpectedly
                if binary_mask.shape[0] != h or binary_mask.shape[1] != w:
                    binary_mask = np.array(
                        Image.fromarray(
                            binary_mask.astype(np.uint8)
                        ).resize(
                            (w, h),
                            resample=Image.NEAREST,
                        )
                    )

                if binary_mask.sum() == 0:
                    continue

                rle = binary_mask_to_rle(binary_mask)
                bbox_xywh = xyxy_to_xywh(box)

                submission.append({
                    "image_id": image_id,
                    "category_id": int(label),
                    "bbox": [float(x) for x in bbox_xywh],
                    "score": float(score),
                    "segmentation": {
                        "size": [int(h), int(w)],
                        "counts": rle["counts"]
                    }
                })

    with open(output_json, "w", encoding="utf-8") as f:
        json.dump(submission, f, indent=2)

    print(f"Saved submission to: {output_json}")
    print(f"Total predicted instances: {len(submission)}")


# =========================================================
# Main
# =========================================================

def parse_args():
    parser = argparse.ArgumentParser()

    parser.add_argument("--train_dir", type=str, required=True,
                        help=(
                            "Path to training/validation folder, "
                            "e.g. data/train"
                        ))
    parser.add_argument("--test_dir", type=str, required=True,
                        help="Path to test folder, e.g. data/test")
    parser.add_argument("--test_json", type=str, required=True,
                        help="Path to test_image_name_to_ids.json")

    parser.add_argument("--save_dir", type=str, default="./outputs")
    parser.add_argument(
        "--backbone",
        type=str,
        default="resnet50",
        choices=["resnet50", "resnet101"],
    )
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch_size", type=int, default=2)
    parser.add_argument("--num_workers", type=int, default=0)
    parser.add_argument("--lr", type=float, default=5e-5)
    parser.add_argument("--weight_decay", type=float, default=1e-4)
    parser.add_argument("--score_thresh", type=float, default=0.05)
    parser.add_argument("--seed", type=int, default=42)

    parser.add_argument("--val_ratio", type=float, default=0.2)
    parser.add_argument("--eval_every", type=int, default=1)

    parser.add_argument("--freeze_backbone_epochs", type=int, default=0,
                        help="Number of initial epochs to freeze the backbone")

    parser.add_argument("--lr_backbone", type=float, default=1e-5,
                        help="Learning rate for backbone after unfreezing")

    parser.add_argument("--lr_head", type=float, default=5e-5,
                        help="Learning rate for RPN/ROI/mask heads")

    parser.add_argument("--resume", type=str, default="")
    parser.add_argument("--predict_only", type=str, default="")

    return parser.parse_args()


def save_config(args, save_dir):
    config_path = os.path.join(save_dir, "config.json")
    with open(config_path, "w", encoding="utf-8") as f:
        json.dump(vars(args), f, indent=4)
    print(f"Saved config to: {config_path}")


def main():
    args = parse_args()
    seed_everything(args.seed)
    ensure_dir(args.save_dir)

    save_config(args, args.save_dir)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Device:", device)

    train_base = CellTrainDataset(
        root_dir=args.train_dir,
        num_classes=4,
        horizontal_flip=True,
        random_rotate90=True,
        resize_hw=(416, 416)
    )

    val_base = CellTrainDataset(
        root_dir=args.train_dir,
        num_classes=4,
        horizontal_flip=False,
        random_rotate90=False,
        resize_hw=(416, 416)
    )
    total_len = len(train_base)
    val_len = max(1, int(total_len * args.val_ratio))
    train_len = total_len - val_len

    indices = torch.randperm(
        total_len,
        generator=torch.Generator().manual_seed(args.seed),
    ).tolist()
    train_indices = indices[:train_len]
    val_indices = indices[train_len:]

    train_dataset = torch.utils.data.Subset(train_base, train_indices)
    val_dataset = torch.utils.data.Subset(val_base, val_indices)

    class SubsetAdapter(Dataset):
        def __init__(self, base_dataset, indices):
            self.base = base_dataset
            self.indices = indices
            self.sample_dirs = [self.base.sample_dirs[i] for i in self.indices]

        def __len__(self):
            return len(self.indices)

        def __getitem__(self, idx):
            return self.base[self.indices[idx]]

    train_dataset = SubsetAdapter(train_base, train_indices)
    val_dataset = SubsetAdapter(val_base, val_indices)

    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        collate_fn=collate_fn
    )

    test_dataset = CellTestDataset(args.test_dir, args.test_json)

    model = get_instance_segmentation_model(
        num_classes=5,
        backbone_name=args.backbone,
    )
    model.to(device)

    num_params = sum(
        p.numel()
        for p in model.parameters()
        if p.requires_grad
    )
    print(f"Trainable params: {num_params / 1e6:.2f}M")

    if args.freeze_backbone_epochs > 0:
        set_backbone_trainable(model, False)
        print(
            f"Backbone frozen for first "
            f"{args.freeze_backbone_epochs} epochs"
        )
    else:
        set_backbone_trainable(model, True)

    optimizer = get_optimizer(
        model,
        lr_head=args.lr_head,
        lr_backbone=args.lr_backbone,
        weight_decay=args.weight_decay
    )

    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=args.epochs
    )

    start_epoch = 1
    best_ap50 = -1.0

    if args.resume:
        ckpt = torch.load(args.resume, map_location="cpu")
        model.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        scheduler.load_state_dict(ckpt["scheduler"])
        start_epoch = ckpt["epoch"] + 1
        best_ap50 = ckpt.get("best_ap50", -1.0)
        print(
            f"Resumed from {args.resume}, "
            f"epoch={start_epoch}, "
            f"best_ap50={best_ap50:.4f}"
        )

    if args.predict_only:
        ckpt = torch.load(args.predict_only, map_location="cpu")
        model.load_state_dict(ckpt["model"])
        print(f"Loaded checkpoint from {args.predict_only}")

        output_json = os.path.join(args.save_dir, "submission.json")
        predict_test(
            model=model,
            test_dataset=test_dataset,
            device=device,
            output_json=output_json,
            batch_size=1,
            num_workers=args.num_workers,
            score_thresh=args.score_thresh
        )
        return
    history = []
    excel_path = os.path.join(args.save_dir, "training_log.xlsx")

    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))
    for epoch in range(start_epoch, args.epochs + 1):

        if (
            args.freeze_backbone_epochs > 0
            and epoch == args.freeze_backbone_epochs + 1
        ):
            print("Unfreezing backbone...")

            set_backbone_trainable(model, True)

            optimizer = get_optimizer(
                model,
                lr_head=args.lr_head,
                lr_backbone=args.lr_backbone,
                weight_decay=args.weight_decay
            )

            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                optimizer,
                T_max=args.epochs - args.freeze_backbone_epochs
            )

        train_loss, avg_loss_dict = train_one_epoch(
            model, optimizer, train_loader, device, epoch, scaler
        )

        ap50 = None
        if epoch % args.eval_every == 0:
            ap50 = evaluate_ap50(
                model=model,
                dataset=val_dataset,
                device=device,
                batch_size=1,
                num_workers=args.num_workers,
                score_thresh=args.score_thresh
            )
            print(f"[Epoch {epoch}] Val AP50: {ap50:.4f}")

            ckpt = {
                "epoch": epoch,
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(),
                "best_ap50": best_ap50,
                "args": vars(args)
            }

            torch.save(ckpt, os.path.join(args.save_dir, "last.pth"))

            if ap50 > best_ap50:
                best_ap50 = ap50
                ckpt["best_ap50"] = best_ap50
                torch.save(ckpt, os.path.join(args.save_dir, "best.pth"))
                print(f"New best AP50: {best_ap50:.4f}")

        # record this epoch
        row = {
            "epoch": epoch,
            "train_loss": train_loss,
            "loss_classifier": avg_loss_dict["loss_classifier"],
            "loss_box_reg": avg_loss_dict["loss_box_reg"],
            "loss_mask": avg_loss_dict["loss_mask"],
            "loss_objectness": avg_loss_dict["loss_objectness"],
            "loss_rpn_box_reg": avg_loss_dict["loss_rpn_box_reg"],
            "val_ap50": ap50,
        }
        history.append(row)
        save_training_history_to_excel(history, excel_path)
        scheduler.step()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    print("Training finished.")
    print(f"Best AP50: {best_ap50:.4f}")

    best_ckpt = os.path.join(args.save_dir, "best.pth")
    if os.path.exists(best_ckpt):
        ckpt = torch.load(best_ckpt, map_location="cpu")
        model.load_state_dict(ckpt["model"])
        print(f"Loaded best checkpoint: {best_ckpt}")

    output_json = os.path.join(args.save_dir, "submission.json")
    predict_test(
        model=model,
        test_dataset=test_dataset,
        device=device,
        output_json=output_json,
        batch_size=1,
        num_workers=args.num_workers,
        score_thresh=args.score_thresh
    )


if __name__ == "__main__":
    main()
