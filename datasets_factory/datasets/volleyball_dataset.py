import cv2
import numpy as np
import pandas as pd
import torch
from pathlib import Path
from torch.utils.data import Dataset
from ..builder import DATASETS, build_pipeline


@DATASETS.register_module
class VolleyballDataset(Dataset):
    def __init__(self, csv_path, pipeline, data_dir='',
                 input_height=288, input_width=512):
        super().__init__()
        self.data_dir = Path(data_dir)
        self.data_info = pd.read_csv(csv_path)
        self.pipeline = build_pipeline(pipeline)
        self.input_height = input_height
        self.input_width = input_width
        
        # Pre-check which samples have valid files, skip invalid ones
        valid_indices = []
        skipped = 0
        for idx in range(len(self.data_info)):
            row = self.data_info.iloc[idx].to_dict()
            path_fields = [k for k in row.keys() if 'path' in k and not k.startswith('gt_')]
            valid = True
            for key in path_fields:
                if key in row and pd.notna(row[key]):
                    full_path = self.data_dir / str(row[key])
                    if not full_path.exists():
                        valid = False
                        break
            if valid:
                valid_indices.append(idx)
            else:
                skipped += 1
        
        self.valid_indices = valid_indices
        if skipped > 0:
            print(f"WARNING: Skipped {skipped} samples with missing files ({skipped/len(self.data_info)*100:.1f}%)")
        print(f"Dataset '{self.__class__.__name__}' initialized.")
        print(f"Loaded {Path(csv_path).name}, total samples = {len(self.data_info)}, valid = {len(valid_indices)}")
        print(f"CSV columns: {self.data_info.columns.tolist()}")

    def __len__(self):
        return len(self.valid_indices)

    def __getitem__(self, idx):
        real_idx = self.valid_indices[idx]
        row_info = self.data_info.iloc[real_idx].to_dict()

        results = {
            'data_dir': self.data_dir,
            'input_height': self.input_height,
            'input_width': self.input_width,
            'original_info': row_info,
            **row_info
        }

        # Extract coordinates: order is [prev, current, next]
        x_fields = [k for k in row_info.keys() if k.startswith('x_') or k == 'x-coordinate']
        y_fields = [k for k in row_info.keys() if k.startswith('y_') or k == 'y-coordinate']

        x_fields_sorted = sorted(x_fields, key=lambda x:
            {'x_prev': 0, 'x-coordinate': 1, 'x_current': 1, 'x_next': 2}.get(x, 3))
        y_fields_sorted = sorted(y_fields, key=lambda x:
            {'y_prev': 0, 'y-coordinate': 1, 'y_current': 1, 'y_next': 2}.get(x, 3))

        coords_list = []
        for x_key, y_key in zip(x_fields_sorted, y_fields_sorted):
            if x_key in row_info and y_key in row_info:
                x_val = float(row_info[x_key]) if pd.notna(row_info[x_key]) else 0.0
                y_val = float(row_info[y_key]) if pd.notna(row_info[y_key]) else 0.0
                coords_list.append([x_val, y_val])

        # Convert coords to tensor (3, 2)
        if len(coords_list) == 3:
            results['coords'] = torch.tensor(coords_list, dtype=torch.float32)
        else:
            results['coords'] = torch.zeros(3, 2, dtype=torch.float32)

        # Extract visibility: order is [prev, current, next]
        vis_fields = [k for k in row_info.keys() if k.startswith('visibility')]
        vis_fields_sorted = sorted(vis_fields, key=lambda x:
            {'visibility_prev': 0, 'visibility': 1, 'visibility_current': 1, 'visibility_next': 2}.get(x, 3))

        visibility_list = []
        for vis_key in vis_fields_sorted:
            if vis_key in row_info:
                val = row_info[vis_key]
                if pd.notna(val):
                    visibility_list.append(float(val))
                else:
                    visibility_list.append(0.0)

        # Convert visibility to tensor (3,)
        if len(visibility_list) == 3:
            results['visibility'] = torch.tensor(visibility_list, dtype=torch.float32)
        else:
            results['visibility'] = torch.zeros(3, dtype=torch.float32)

        # Extract image paths
        img_fields = [k for k in row_info.keys() if 'path' in k and not k.startswith('gt_')]
        results['img_fields'] = img_fields

        # Build full paths
        all_path_fields = img_fields.copy()
        gt_fields = [k for k in row_info.keys() if k.startswith('gt_path')]
        all_path_fields.extend(gt_fields)

        for key in all_path_fields:
            if key in results and pd.notna(results[key]):
                path_str = str(results[key])
                full_path = self.data_dir / path_str
                results[key] = full_path

        return self.pipeline(results)
