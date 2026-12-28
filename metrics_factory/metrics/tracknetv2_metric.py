import cv2
import numpy as np
from scipy.spatial import distance
import torch
import math
from ..builder import METRICS


def _heatmap_to_coords(heatmap, threshold=127):
    if heatmap.dtype != np.uint8:
        heatmap = heatmap.astype(np.uint8)
    _, binary_map = cv2.threshold(heatmap, threshold, 255, cv2.THRESH_BINARY)
    contours, _ = cv2.findContours(binary_map, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if contours:
        largest_contour = max(contours, key=cv2.contourArea)
        M = cv2.moments(largest_contour)
        if M["m00"] > 0:
            cx = int(M["m10"] / M["m00"])
            cy = int(M["m01"] / M["m00"])
            return cx, cy
    return None, None


@METRICS.register_module
class TrackNetV2Metric:
    def __init__(self, min_dist=10, heatmap_threshold=127, original_size=(720, 1280)):
        self.min_dist = min_dist
        self.heatmap_threshold = heatmap_threshold
        self.original_h, self.original_w = original_size
        self.reset()

    def reset(self):
        self.tp, self.fp1, self.fp2, self.fp, self.tn, self.fn = 0, 0, 0, 0, 0, 0

    def update(self, logits, batch):
        predictions = logits.cpu().numpy() * 255
        _, c, h, w = predictions.shape
        coords_gt = batch['coords']  # (B, 3, 2) — normalized [0, 1]
        visibility_gt = batch['visibility']  # (B, 3)

        for i in range(len(predictions)):
            for j in range(c):
                x_pred, y_pred = _heatmap_to_coords(predictions[i][j], threshold=self.heatmap_threshold)

                x_gt = coords_gt[i][j][0].item()
                y_gt = coords_gt[i][j][1].item()
                vis = visibility_gt[i][j].item()

                if x_pred is not None:
                    if vis != 0:
                        try:
                            x_gt_scaled = int(x_gt)
                            y_gt_scaled = int(y_gt)
                        except Exception:
                            self.fp2 += 1
                            continue
                        dist = distance.euclidean((x_pred, y_pred), (x_gt_scaled, y_gt_scaled))
                        if dist < self.min_dist:
                            self.tp += 1
                        else:
                            self.fp1 += 1
                    else:
                        self.fp2 += 1
                else:
                    if vis != 0:
                        self.fn += 1
                    else:
                        self.tn += 1

    def compute(self):
        eps = 1e-15
        self.fp = self.fp1 + self.fp2
        total = self.tp + self.fp + self.tn + self.fn
        accuracy = (self.tp + self.tn) / (total + eps)
        precision = self.tp / (self.tp + self.fp + eps)
        recall = self.tp / (self.tp + self.fn + eps)
        f1 = 2 * precision * recall / (precision + recall + eps)

        return {
            'Total': total,
            'TP': self.tp,
            'FP1': self.fp1,
            'FP2': self.fp2,
            'FP': self.fp,
            'TN': self.tn,
            'FN': self.fn,
            'Accuracy': accuracy,
            'Precision': precision,
            'Recall': recall,
            'F1-Score': f1
        }
