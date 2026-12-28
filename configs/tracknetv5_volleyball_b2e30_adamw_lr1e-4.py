"""
config for tracknetv5 with volleyball dataset
"""

from pathlib import Path

# ------------------- 1. Model Definition -------------------
model = dict(
    type='TrackNetV5',
    backbone=dict(
        type='TrackNetV2Backbone',
        in_channels=13
    ),
    neck=dict(
        type='TrackNetV2Neck'
    ),
    head=dict( 
        type='R_STRHead',
        in_channels=64,
        out_channels=3
    )
)

# ------------------- 2. Data Definition -------------------
input_size = (288, 512)  # (height, width) — matches volleyball images
original_size = (288, 512)  # original video size (same as input for volleyball)

# Volleyball dataset root
data_root = './volleyball_dataset'

# ------------------- 3. Pipeline -------------------
pipeline = [
    dict(type='LoadMultiImagesFromPaths', to_rgb=True),
    dict(type='Resize', keys=['path_prev', 'path', 'path_next'], size=input_size),
    dict(type='ConcatChannels',
         keys=['path_prev', 'path', 'path_next'],
         output_key='image'),
    dict(type='LoadAndFormatMultiTargets',
         keys=['gt_path_prev', 'gt_path', 'gt_path_next'],
         output_key='target'),
    dict(type='Finalize',
         image_key='image',
         final_keys=['image', 'target', 'coords', 'visibility', 'original_info'])
]

# ------------------- 4. Data Loaders -------------------
data = dict(
    samples_per_gpu=2,
    workers_per_gpu=4,
    train=dict(
        type='VolleyballDataset',
        data_dir=data_root,
        csv_path=f'{data_root}/labels_context_train.csv',
        input_height=input_size[0],
        input_width=input_size[1],
        pipeline=pipeline
    ),
    val=dict(
        type='VolleyballDataset',
        data_dir=data_root,
        csv_path=f'{data_root}/labels_context_val.csv',
        input_height=input_size[0],
        input_width=input_size[1],
        pipeline=pipeline
    ),
    test=dict(
        type='VolleyballDataset',
        data_dir=data_root,
        csv_path=f'{data_root}/labels_context_val.csv',
        input_height=input_size[0],
        input_width=input_size[1],
        pipeline=pipeline
    )
)

# ------------------- 5. Loss Function -------------------
loss = dict(
    type='TrackNetV2Loss'
)

# ------------------- 6. Optimization -------------------
optimizer = dict(type='AdamW', lr=1e-4)

optimizer_config = dict(
    grad_clip=dict(max_norm=1.0)
)

lr_config = dict(
    policy='Step',
    step=[20, 25],
    gamma=0.1
)

# ------------------- 7. Evaluation -------------------
evaluation = dict(
    interval=1,
    metric=dict(
        type='TrackNetV2Metric',
        min_dist=4,
        original_size=original_size
    )
)

# ------------------- 8. Runtime -------------------
total_epochs = 30
work_dir = f'./work_dirs/tracknetv5_volleyball_b2e30_adamw_lr1e-4'

log_config = dict(
    interval=100,
    hooks=[
        dict(type='TextLoggerHook'),
        dict(type='TensorboardLoggerHook')
    ]
)

custom_hooks = [
    dict(type='ValidationVisualizerV2Hook', num_samples_to_save=100, original_size=original_size)
]

seed = 42
resume_from = None
