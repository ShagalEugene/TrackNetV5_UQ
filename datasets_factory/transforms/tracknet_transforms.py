import cv2
import numpy as np
import torch
from pathlib import Path
from ..builder import TRANSFORMS


@TRANSFORMS.register_module
class LoadMultiImagesFromPaths:
    def __init__(self, to_rgb=True):
        self.to_rgb = to_rgb

    def __call__(self, results):
        for key in results['img_fields']:
            img_path = results[key]
            if not isinstance(img_path, Path) or not img_path.exists():
                # Return black placeholder if file missing
                h, w = results.get('input_height', 288), results.get('input_width', 512)
                img = np.zeros((h, w, 3), dtype=np.uint8)
                if self.to_rgb:
                    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                results[key] = img
            else:
                img = cv2.imread(str(img_path))
                if self.to_rgb:
                    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                results[key] = img
        return results


@TRANSFORMS.register_module
class Resize:
    def __init__(self, keys, size):
        self.keys = keys
        self.target_size = size  # (H, W)

    def __call__(self, results):
        # Store original size of FIRST image for coordinate scaling
        orig_h, orig_w = None, None
        for key in self.keys:
            if key in results:
                img = results[key]
                orig_h, orig_w = img.shape[:2]
                break
        
        # Resize ALL images to target size (always, even if already correct size)
        for key in self.keys:
            if key in results:
                results[key] = cv2.resize(results[key], (self.target_size[1], self.target_size[0]))
        
        # Scale coordinates based on first image's original size
        if 'coords' in results and orig_h is not None:
            scale_x = self.target_size[1] / orig_w
            scale_y = self.target_size[0] / orig_h
            coords = results['coords']  # (N, 2)
            coords[:, 0] = coords[:, 0] * scale_x
            coords[:, 1] = coords[:, 1] * scale_y
            results['coords'] = coords
        
        return results


@TRANSFORMS.register_module
class ConcatChannels:
    def __init__(self, keys, output_key='image'):
        self.keys = keys
        self.output_key = output_key

    def __call__(self, results):
        imgs_to_stack = [results[key] for key in self.keys]
        results[self.output_key] = np.concatenate(imgs_to_stack, axis=2)
        return results


@TRANSFORMS.register_module
class LoadAndFormatMultiTargets:
    def __init__(self, keys=None, output_key='target'):
        self.keys = keys or ['gt_path_prev', 'gt_path', 'gt_path_next']
        self.output_key = output_key

    def __call__(self, results):
        targets = []
        size = (results['input_width'], results['input_height'])

        for key in self.keys:
            if key in results:
                gt_path = results[key]
                target_np = cv2.imread(str(gt_path), cv2.IMREAD_GRAYSCALE)
                if target_np is not None:
                    target_np = cv2.resize(target_np, size, interpolation=cv2.INTER_NEAREST)
                    targets.append(target_np)
                else:
                    h, w = size
                    targets.append(np.zeros((h, w), dtype=np.float32))
            else:
                h, w = size
                targets.append(np.zeros((h, w), dtype=np.float32))

        target_stack = np.stack(targets, axis=0)
        results[self.output_key] = torch.from_numpy(target_stack.astype(np.float32))
        return results


@TRANSFORMS.register_module
class Finalize:
    def __init__(self, image_key='image', final_keys=None):
        self.image_key = image_key
        self.final_keys = final_keys or ['image', 'target', 'coords', 'visibility']

    def __call__(self, results):
        img = results[self.image_key]
        results[self.image_key] = torch.from_numpy(img.transpose(2, 0, 1)).float().div(255)

        final_data = {}
        for key in self.final_keys:
            if key in results:
                final_data[key] = results[key]
        return final_data
