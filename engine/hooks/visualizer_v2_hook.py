import cv2
import torch
import numpy as np
import math
from pathlib import Path

from .base_hook import BaseHook
from .registry import HOOKS

try:
    from metrics_factory.metrics.tracknetv2_metric import _heatmap_to_coords
except ImportError:
    def _heatmap_to_coords(heatmap, threshold):
        return None, None


@HOOKS.register_module
class ValidationVisualizerV2Hook(BaseHook):
    def __init__(self, num_samples_to_save=5, heatmap_threshold=127, original_size=(720, 1280)):
        self.num_samples_to_save = num_samples_to_save
        self.heatmap_threshold = heatmap_threshold
        self.original_h, self.original_w = original_size
        self.vis_count = 0

    def before_val_epoch(self, runner):
        self.vis_count = 0
        self.vis_dir = runner.work_dir / f'val_epoch_{runner.epoch + 1}'
        self.vis_dir.mkdir(parents=True, exist_ok=True)

    def after_val_iter(self, runner):
        if self.vis_count >= self.num_samples_to_save:
            return

        batch = runner.outputs['val_batch']
        logits = runner.outputs['val_logits']

        input_tensor = batch['image'].cpu()
        target_tensor = batch['target'].cpu()
        coords_gt_batch = batch['coords']
        pred_tensor = logits.cpu() * 255

        for i in range(input_tensor.size(0)):
            if self.vis_count >= self.num_samples_to_save:
                break

            input_frames = []
            for frame_idx in range(3):
                frame_rgb = input_tensor[i, frame_idx * 3:(frame_idx + 1) * 3, :, :].permute(1, 2, 0).numpy()
                frame_rgb = (frame_rgb * 255).astype(np.uint8)
                frame_bgr = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2BGR)
                input_frames.append(frame_bgr)
            h, w, _ = input_frames[0].shape

            gt_heatmaps = []
            for frame_idx in range(3):
                gt_heatmap = target_tensor[i, frame_idx].numpy().astype(np.uint8)
                gt_heatmap_color = cv2.applyColorMap(gt_heatmap, cv2.COLORMAP_JET)
                gt_heatmaps.append(gt_heatmap_color)

            pred_heatmaps = []
            pred_coords = []
            for frame_idx in range(3):
                pred_heatmap_np = pred_tensor[i, frame_idx].numpy().astype(np.uint8)
                pred_heatmap_color = cv2.applyColorMap(pred_heatmap_np, cv2.COLORMAP_JET)
                pred_heatmaps.append(pred_heatmap_color)

                x_pred, y_pred = _heatmap_to_coords(pred_heatmap_np, threshold=self.heatmap_threshold)
                pred_coords.append((x_pred, y_pred))

            x_gt = []
            y_gt = []
            for frame_idx in range(3):
                x_gt_raw = coords_gt_batch[i][frame_idx][0].item()
                y_gt_raw = coords_gt_batch[i][frame_idx][1].item()
                x_gt.append(x_gt_raw)
                y_gt.append(y_gt_raw)

            frames_with_marks = []
            for frame_idx in range(3):
                input_img = input_frames[frame_idx].copy()

                if not math.isnan(x_gt[frame_idx]) and not math.isnan(y_gt[frame_idx]):
                    x_gt_scaled = int(x_gt[frame_idx] * (w / self.original_w))
                    y_gt_scaled = int(y_gt[frame_idx] * (h / self.original_h))
                    cv2.drawMarker(input_img, (x_gt_scaled, y_gt_scaled),
                                   color=(0, 255, 0), markerType=cv2.MARKER_CROSS,
                                   markerSize=15, thickness=2)

                x_pred, y_pred = pred_coords[frame_idx]
                if x_pred is not None:
                    x_pred_scaled = int(x_pred * (w / self.original_w))
                    y_pred_scaled = int(y_pred * (h / self.original_h))
                    cv2.drawMarker(input_img, (x_pred_scaled, y_pred_scaled),
                                   color=(0, 0, 255), markerType=cv2.MARKER_CROSS,
                                   markerSize=15, thickness=2)

                frames_with_marks.append(input_img)

            canvas = np.zeros((h * 3, w * 3, 3), dtype=np.uint8)
            for frame_idx in range(3):
                canvas[frame_idx * h:(frame_idx + 1) * h, 0:w] = frames_with_marks[frame_idx]
                canvas[frame_idx * h:(frame_idx + 1) * h, w:2 * w] = pred_heatmaps[frame_idx]
                canvas[frame_idx * h:(frame_idx + 1) * h, 2 * w:3 * w] = gt_heatmaps[frame_idx]

            save_path = self.vis_dir / f'sample_{self.vis_count}.jpg'
            cv2.imwrite(str(save_path), canvas)
            self.vis_count += 1
