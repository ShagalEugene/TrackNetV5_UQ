import os
import argparse
import numpy as np
from tqdm import tqdm

import torch
from torch.utils.data import DataLoader

from test import predict_location, get_ensemble_weight, generate_inpaint_mask
from dataset import Shuttlecock_Trajectory_Dataset, Video_IterableDataset
from utils.general import *

# V5 imports
try:
    from models_factory.builder import build_model
    HAS_V5_INFERENCE = True
except ImportError:
    HAS_V5_INFERENCE = False

# -----------------------------------------------------------------------------
# PyTorch inference device
# -----------------------------------------------------------------------------
#
# TrackNetV3 originally assumes an NVIDIA GPU and uses CUDA directly.
# Select the best available PyTorch backend so inference can also run on
# Apple Silicon through MPS, while preserving CUDA and CPU support.
# -----------------------------------------------------------------------------
if torch.cuda.is_available():
    device = torch.device("cuda")
elif torch.backends.mps.is_available():
    device = torch.device("mps")
else:
    device = torch.device("cpu")

print(f"Using PyTorch device: {device}")


def predict(indices, y_pred=None, c_pred=None, img_scaler=(1, 1)):
    """ Predict coordinates from heatmap or inpainted coordinates. 

        Args:
            indices (torch.Tensor): indices of input sequence with shape (N, L, 2)
            y_pred (torch.Tensor, optional): predicted heatmap sequence with shape (N, L, H, W)
            c_pred (torch.Tensor, optional): predicted inpainted coordinates sequence with shape (N, L, 2)
            img_scaler (Tuple): image scaler (w_scaler, h_scaler)

        Returns:
            pred_dict (Dict): dictionary of predicted coordinates
                Format: {'Frame':[], 'X':[], 'Y':[], 'Visibility':[]}
    """

    pred_dict = {'Frame':[], 'X':[], 'Y':[], 'Visibility':[]}

    batch_size, seq_len = indices.shape[0], indices.shape[1]
    indices = indices.detach().cpu().numpy()if torch.is_tensor(indices) else indices.numpy()
    
    # Transform input for heatmap prediction
    if y_pred is not None:
        y_pred = y_pred > 0.5
        y_pred = y_pred.detach().cpu().numpy() if torch.is_tensor(y_pred) else y_pred
        y_pred = to_img_format(y_pred) # (N, L, H, W)
    
    # Transform input for coordinate prediction
    if c_pred is not None:
        c_pred = c_pred.detach().cpu().numpy() if torch.is_tensor(c_pred) else c_pred

    prev_f_i = -1
    for n in range(batch_size):
        for f in range(seq_len):
            f_i = indices[n][f][1]
            if f_i != prev_f_i:
                if c_pred is not None:
                    # Predict from coordinate
                    c_p = c_pred[n][f]
                    cx_pred, cy_pred = int(c_p[0] * WIDTH * img_scaler[0]), int(c_p[1] * HEIGHT* img_scaler[1]) 
                elif y_pred is not None:
                    # Predict from heatmap
                    y_p = y_pred[n][f]
                    bbox_pred = predict_location(to_img(y_p))
                    cx_pred, cy_pred = int(bbox_pred[0]+bbox_pred[2]/2), int(bbox_pred[1]+bbox_pred[3]/2)
                    cx_pred, cy_pred = int(cx_pred*img_scaler[0]), int(cy_pred*img_scaler[1])
                else:
                    raise ValueError('Invalid input')
                vis_pred = 0 if cx_pred == 0 and cy_pred == 0 else 1
                pred_dict['Frame'].append(int(f_i))
                pred_dict['X'].append(cx_pred)
                pred_dict['Y'].append(cy_pred)
                pred_dict['Visibility'].append(vis_pred)
                prev_f_i = f_i
            else:
                break
    
    return pred_dict    

def predict_v5(video_file, weights_path, arch='v5', device='cuda:0', threshold=0.5,
               inpaintnet_weights=None, start_frame=0, end_frame=None):
    """V5 inference with optional InpaintNet rectification and frame range."""
    if not HAS_V5_INFERENCE:
        raise ImportError("V5 inference requires models_factory.")

    MODEL_CONFIGS = {
        'v2': dict(
            type='TrackNetV2',
            backbone=dict(type='TrackNetV2Backbone', in_channels=9),
            neck=dict(type='TrackNetV2Neck'),
            head=dict(type='TrackNetV2Head', in_channels=64, out_channels=3)
        ),
        'v5': dict(
            type='TrackNetV5',
            backbone=dict(type='TrackNetV2Backbone', in_channels=13),
            neck=dict(type='TrackNetV2Neck'),
            head=dict(type='R_STRHead', in_channels=64, out_channels=3)
        )
    }

    model_cfg = MODEL_CONFIGS.get(arch)
    if model_cfg is None:
        raise ValueError(f"Unknown architecture '{arch}'. Choose from: {list(MODEL_CONFIGS.keys())}")

    device = torch.device(device if torch.cuda.is_available() else "cpu")

    tracknet = build_model(model_cfg)
    tracknet.load_state_dict(torch.load(weights_path, map_location='cpu', weights_only=True))
    tracknet.to(device).eval()

    inpaintnet = None
    if inpaintnet_weights:
        try:
            from models_factory.models.inpaintnet_v5 import InpaintNetV5
            inpaintnet = InpaintNetV5().to(device)
            inpaintnet.load_state_dict(torch.load(inpaintnet_weights, map_location='cpu', weights_only=True))
            inpaintnet.to(device).eval()
            print(f"InpaintNet loaded from {inpaintnet_weights}")
        except Exception as e:
            print(f"Warning: Could not load InpaintNet: {e}")
            inpaintnet = None

    print(f"TrackNetV5 loaded from {weights_path} on {device}")
    print(f"Rectification: {'ON' if inpaintnet else 'OFF'}")

    import cv2
    import numpy as np
    from pathlib import Path

    cap = cv2.VideoCapture(video_file)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = int(cap.get(cv2.CAP_PROP_FPS))
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    if end_frame is None:
        end_frame = total_frames
    print(f"Processing frames {start_frame}–{end_frame} of {total_frames}")

    input_size = (288, 512)  # (H, W)
    seq_len = 16  # InpaintNet sequence length
    trajectory_points = []
    frame_idx = 0
    num_frames_to_process = end_frame - start_frame

    # Buffer for sliding window of 3 frames
    frame_buffer = []  # List of (frame_idx, resized_tensor)
    coord_buffer = []
    processed_frames = set()  # Track already-processed frame indices to avoid duplicates

    progress = tqdm(range(num_frames_to_process), desc="Processing frames", unit="frame")

    skip_count = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # Skip frames before start_frame
        if frame_idx < start_frame:
            frame_idx += 1
            skip_count += 1
            continue

        # Stop after end_frame
        if frame_idx >= end_frame:
            break

        # Resize and normalize
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        resized = cv2.resize(frame_rgb, (input_size[1], input_size[0]))
        img_tensor = torch.from_numpy(resized.transpose(2, 0, 1)).float().div(255)

        frame_buffer.append((frame_idx, img_tensor))
        frame_idx += 1

        # Need at least 3 frames for TrackNetV5 input
        if len(frame_buffer) >= 3:
            # Stack last 3 frames into (1, 9, H, W) tensor
            frames = torch.cat([f[1].unsqueeze(0) for f in frame_buffer[-3:]], dim=1)  # (1, 9, H, W)

            # Add dummy MVDR attention channels (zeros) to make 13 channels
            # MVDR attention is computed during training, but for inference we use zeros
            dummy_attention = torch.zeros(1, 4, input_size[0], input_size[1], device=device)
            input_tensor = torch.cat([frames, dummy_attention], dim=1)  # (1, 13, H, W)

            with torch.no_grad():
                heatmaps = tracknet(input_tensor)  # (1, 3, H, W)

            # Extract coordinates from all 3 heatmaps (only for unprocessed frames)
            for i in range(3):
                buf_idx = frame_buffer[-3 + i][0]
                if buf_idx in processed_frames:
                    continue  # Skip already processed frames
                if buf_idx >= total_frames:
                    break

                processed_frames.add(buf_idx)
                hm = heatmaps[0, i].cpu().numpy()
                hm_uint8 = (hm * 255).astype(np.uint8)
                _, binary = cv2.threshold(hm_uint8, int(threshold * 255), 255, cv2.THRESH_BINARY)
                contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

                if contours:
                    largest = max(contours, key=cv2.contourArea)
                    M = cv2.moments(largest)
                    if M["m00"] > 0:
                        cx = int(M["m10"] / M["m00"])
                        cy = int(M["m01"] / M["m00"])
                        cx_orig = int(cx * w / input_size[1])
                        cy_orig = int(cy * h / input_size[0])
                        coord_buffer.append((buf_idx, cx_orig, cy_orig, 1))
                    else:
                        coord_buffer.append((buf_idx, 0, 0, 0))
                else:
                    coord_buffer.append((buf_idx, 0, 0, 0))

            # Slide window: step = 3, clear buffer for next window
            frame_buffer = []

        progress.update(1)
        progress.set_postfix({"last_frame": frame_buffer[-1][0] if frame_buffer else "-"})

    progress.close()

    cap.release()

    # Sort by frame index to ensure correct order
    coord_buffer.sort(key=lambda x: x[0])

    if inpaintnet and len(coord_buffer) >= seq_len:
        print(f"Applying InpaintNet rectification (seq_len={seq_len})...")
        coords = np.array([[c[1]/input_size[1], c[2]/input_size[0]] for c in coord_buffer])
        vis = np.array([c[3] for c in coord_buffer])

        mask = np.zeros_like(vis)
        i = 0
        while i < len(vis):
            if vis[i] == 1:
                i += 1
                continue
            j = i
            while j < len(vis) and vis[j] == 0:
                j += 1
            if i > 0 and j < len(vis):
                mask[i:j] = 1.0
            i = j

        rectified = coords.copy()
        for start in range(0, len(coords) - seq_len + 1, 1):
            seq_pred = torch.from_numpy(coords[start:start+seq_len]).unsqueeze(0).float().to(device)
            seq_mask = torch.from_numpy(mask[start:start+seq_len]).unsqueeze(0).float().to(device)
            with torch.no_grad():
                seq_rect = inpaintnet(seq_pred, seq_mask)
            rectified[start:start+seq_len] = seq_rect.cpu().numpy()[0]

        for i, (fr, _, _, vis) in enumerate(coord_buffer):
            if vis == 1:
                x = int(rectified[i][0] * w)
                y = int(rectified[i][1] * h)
                trajectory_points.append((fr, x, y, 1))
            else:
                trajectory_points.append((fr, 0, 0, 0))
    else:
        for fr, x, y, vis in coord_buffer:
            trajectory_points.append((fr, x, y, vis))

    suffix = '_v5_rectified' if inpaintnet else '_v5'
    out_dir = Path(video_file).parent / f'pred_result{suffix}'
    out_dir.mkdir(exist_ok=True)
    video_name = Path(video_file).stem
    csv_file = out_dir / f'{video_name}_ball.csv'

    with open(csv_file, 'w', newline='') as f:
        f.write('Frame,X,Y,Visibility\n')
        for fr, x, y, vis in trajectory_points:
            f.write(f'{fr},{x},{y},{vis}\n')

    print(f"Results saved to {csv_file}")
    return csv_file


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    # Legacy TrackNetV3 arguments
    parser.add_argument('--video_file', type=str, help='file path of the video')
    parser.add_argument('--tracknet_file', type=str, help='file path of the TrackNet model checkpoint')
    parser.add_argument('--inpaintnet_file', type=str, default='', help='file path of the InpaintNet model checkpoint')
    parser.add_argument('--batch_size', type=int, default=16, help='batch size for inference')
    parser.add_argument('--eval_mode', type=str, default='weight', choices=['nonoverlap', 'average', 'weight'], help='evaluation mode')
    parser.add_argument('--max_sample_num', type=int, default=1800, help='maximum number of frames to sample for generating median image')
    parser.add_argument('--video_range', type=lambda splits: [int(s) for s in splits.split(',')], default=None, help='range of start second and end second of the video for generating median image')
    parser.add_argument('--save_dir', type=str, default='pred_result', help='directory to save the prediction result')
    parser.add_argument('--large_video', action='store_true', default=False, help='whether to process large video')
    parser.add_argument('--output_video', action='store_true', default=False, help='whether to output video with predicted trajectory')
    parser.add_argument('--traj_len', type=int, default=8, help='length of trajectory to draw on video')
    # V5-specific arguments
    parser.add_argument('--v5_config', type=str, default=None, help='Path to V5 config file')
    parser.add_argument('--v5_weights', type=str, default=None, help='Path to TrackNetV5 weights')
    parser.add_argument('--v5_inpaintnet', type=str, default=None, help='Path to InpaintNetV5 weights')
    parser.add_argument('--v5_arch', type=str, default='v5', choices=['v2', 'v5'], help='V5 architecture')
    parser.add_argument('--v5_threshold', type=float, default=0.5, help='Detection threshold for V5')
    parser.add_argument('--v5_device', type=str, default='cuda', help='Device for V5 inference')
    parser.add_argument('--v5_start_frame', type=int, default=0, help='Start frame index for V5 inference')
    parser.add_argument('--v5_end_frame', type=int, default=None, help='End frame index for V5 inference (default: video length)')
    args = parser.parse_args()

    # V5 inference path
    if args.v5_config or args.v5_weights:
        if not args.v5_weights:
            print("Error: --v5_weights is required for V5 inference")
            exit(1)
        predict_v5(
            video_file=args.video_file,
            weights_path=args.v5_weights,
            arch=args.v5_arch,
            device=args.v5_device,
            threshold=args.v5_threshold,
            inpaintnet_weights=args.v5_inpaintnet,
            start_frame=args.v5_start_frame,
            end_frame=args.v5_end_frame
        )
        exit(0)

    num_workers = args.batch_size if args.batch_size <= 16 else 16
    video_file = args.video_file
    video_name = video_file.split('/')[-1][:-4]
    video_range = args.video_range if args.video_range else None
    large_video = args.large_video
    out_csv_file = os.path.join(args.save_dir, f'{video_name}_ball.csv')
    out_video_file = os.path.join(args.save_dir, f'{video_name}.mp4')

    if not os.path.exists(args.save_dir):
        os.makedirs(args.save_dir)
    
    # Load model
    # Load checkpoint tensors onto the selected inference device.
    # This allows CUDA-trained checkpoints to be restored on MPS or CPU systems.
    tracknet_ckpt = torch.load(
        args.tracknet_file,
        map_location=device
    )
    tracknet_seq_len = tracknet_ckpt['param_dict']['seq_len']
    bg_mode = tracknet_ckpt['param_dict']['bg_mode']
    tracknet = get_model('TrackNet', tracknet_seq_len, bg_mode).to(device)
    tracknet.load_state_dict(tracknet_ckpt['model'])

    if args.inpaintnet_file:
        inpaintnet_ckpt = torch.load(
            args.inpaintnet_file,
            map_location=device
        )
        inpaintnet_seq_len = inpaintnet_ckpt['param_dict']['seq_len']
        inpaintnet = get_model('InpaintNet').to(device)
        inpaintnet.load_state_dict(inpaintnet_ckpt['model'])
    else:
        inpaintnet = None

    cap = cv2.VideoCapture(args.video_file)
    w, h = (int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
    w_scaler, h_scaler = w / WIDTH, h / HEIGHT
    img_scaler = (w_scaler, h_scaler)

    tracknet_pred_dict = {'Frame':[], 'X':[], 'Y':[], 'Visibility':[], 'Inpaint_Mask':[],
                        'Img_scaler': (w_scaler, h_scaler), 'Img_shape': (w, h)}

    # Test on TrackNet
    tracknet.eval()
    seq_len = tracknet_seq_len
    if args.eval_mode == 'nonoverlap':
        # Create dataset with non-overlap sampling
        if large_video:
            dataset = Video_IterableDataset(video_file, seq_len=seq_len, sliding_step=seq_len, bg_mode=bg_mode, 
                                            max_sample_num=args.max_sample_num, video_range=video_range)
            data_loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False, drop_last=False)
            print(f'Video length: {dataset.video_len}')
        else:
            # Sample all frames from video
            frame_list = generate_frames(args.video_file)
            dataset = Shuttlecock_Trajectory_Dataset(seq_len=seq_len, sliding_step=seq_len, data_mode='heatmap', bg_mode=bg_mode,
                                                 frame_arr=np.array(frame_list)[:, :, :, ::-1], padding=True)
            data_loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False, num_workers=num_workers, drop_last=False)

        for step, (i, x) in enumerate(tqdm(data_loader)):
            x = x.float().to(device)
            with torch.no_grad():
                y_pred = tracknet(x).detach().cpu()
            
            # Predict
            tmp_pred = predict(i, y_pred=y_pred, img_scaler=img_scaler)
            for key in tmp_pred.keys():
                tracknet_pred_dict[key].extend(tmp_pred[key])
    else:
        # Create dataset with overlap sampling for temporal ensemble
        if large_video:
            dataset = Video_IterableDataset(video_file, seq_len=seq_len, sliding_step=1, bg_mode=bg_mode,
                                            max_sample_num=args.max_sample_num, video_range=video_range)
            data_loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False, drop_last=False)
            video_len = dataset.video_len
            print(f'Video length: {video_len}')
            
        else:
            # Sample all frames from video
            frame_list = generate_frames(args.video_file)
            dataset = Shuttlecock_Trajectory_Dataset(seq_len=seq_len, sliding_step=1, data_mode='heatmap', bg_mode=bg_mode,
                                                 frame_arr=np.array(frame_list)[:, :, :, ::-1])
            data_loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False, num_workers=num_workers, drop_last=False)
            video_len = len(frame_list)
        
        # Init prediction buffer params
        num_sample, sample_count = video_len-seq_len+1, 0
        buffer_size = seq_len - 1
        batch_i = torch.arange(seq_len) # [0, 1, 2, 3, 4, 5, 6, 7]
        frame_i = torch.arange(seq_len-1, -1, -1) # [7, 6, 5, 4, 3, 2, 1, 0]
        y_pred_buffer = torch.zeros((buffer_size, seq_len, HEIGHT, WIDTH), dtype=torch.float32)
        weight = get_ensemble_weight(seq_len, args.eval_mode)
        for step, (i, x) in enumerate(tqdm(data_loader)):
            x = x.float().to(device)
            b_size, seq_len = i.shape[0], i.shape[1]
            with torch.no_grad():
                y_pred = tracknet(x).detach().cpu()
            
            y_pred_buffer = torch.cat((y_pred_buffer, y_pred), dim=0)
            ensemble_i = torch.empty((0, 1, 2), dtype=torch.float32)
            ensemble_y_pred = torch.empty((0, 1, HEIGHT, WIDTH), dtype=torch.float32)

            for b in range(b_size):
                if sample_count < buffer_size:
                    # Imcomplete buffer
                    y_pred = y_pred_buffer[batch_i+b, frame_i].sum(0) / (sample_count+1)
                else:
                    # General case
                    y_pred = (y_pred_buffer[batch_i+b, frame_i] * weight[:, None, None]).sum(0)
                
                ensemble_i = torch.cat((ensemble_i, i[b][0].reshape(1, 1, 2)), dim=0)
                ensemble_y_pred = torch.cat((ensemble_y_pred, y_pred.reshape(1, 1, HEIGHT, WIDTH)), dim=0)
                sample_count += 1

                if sample_count == num_sample:
                    # Last batch
                    y_zero_pad = torch.zeros((buffer_size, seq_len, HEIGHT, WIDTH), dtype=torch.float32)
                    y_pred_buffer = torch.cat((y_pred_buffer, y_zero_pad), dim=0)

                    for f in range(1, seq_len):
                        # Last input sequence
                        y_pred = y_pred_buffer[batch_i+b+f, frame_i].sum(0) / (seq_len-f)
                        ensemble_i = torch.cat((ensemble_i, i[-1][f].reshape(1, 1, 2)), dim=0)
                        ensemble_y_pred = torch.cat((ensemble_y_pred, y_pred.reshape(1, 1, HEIGHT, WIDTH)), dim=0)

            # Predict
            tmp_pred = predict(ensemble_i, y_pred=ensemble_y_pred, img_scaler=img_scaler)
            for key in tmp_pred.keys():
                tracknet_pred_dict[key].extend(tmp_pred[key])

            # Update buffer, keep last predictions for ensemble in next iteration
            y_pred_buffer = y_pred_buffer[-buffer_size:]

    #assert video_len == len(tracknet_pred_dict['Frame']), 'Prediction length mismatch'
    # Test on TrackNetV3 (TrackNet + InpaintNet)
    if inpaintnet is not None:
        inpaintnet.eval()
        seq_len = inpaintnet_seq_len
        tracknet_pred_dict['Inpaint_Mask'] = generate_inpaint_mask(tracknet_pred_dict, th_h=h*0.05)
        inpaint_pred_dict = {'Frame':[], 'X':[], 'Y':[], 'Visibility':[]}

        if args.eval_mode == 'nonoverlap':
            # Create dataset with non-overlap sampling
            dataset = Shuttlecock_Trajectory_Dataset(seq_len=seq_len, sliding_step=seq_len, data_mode='coordinate', pred_dict=tracknet_pred_dict, padding=True)
            data_loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False, num_workers=num_workers, drop_last=False)

            for step, (i, coor_pred, inpaint_mask) in enumerate(tqdm(data_loader)):
                coor_pred, inpaint_mask = coor_pred.float(), inpaint_mask.float()
                with torch.no_grad():
                    coor_inpaint = inpaintnet(coor_pred.to(device), inpaint_mask.to(device)).detach().cpu()
                    coor_inpaint = coor_inpaint * inpaint_mask + coor_pred * (1-inpaint_mask) # replace predicted coordinates with inpainted coordinates
                
                # Thresholding
                th_mask = ((coor_inpaint[:, :, 0] < COOR_TH) & (coor_inpaint[:, :, 1] < COOR_TH))
                coor_inpaint[th_mask] = 0.
                
                # Predict
                tmp_pred = predict(i, c_pred=coor_inpaint, img_scaler=img_scaler)
                for key in tmp_pred.keys():
                    inpaint_pred_dict[key].extend(tmp_pred[key])
                
        else:
            # Create dataset with overlap sampling for temporal ensemble
            dataset = Shuttlecock_Trajectory_Dataset(seq_len=seq_len, sliding_step=1, data_mode='coordinate', pred_dict=tracknet_pred_dict)
            data_loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False, num_workers=num_workers, drop_last=False)
            weight = get_ensemble_weight(seq_len, args.eval_mode)

            # Init buffer params
            num_sample, sample_count = len(dataset), 0
            buffer_size = seq_len - 1
            batch_i = torch.arange(seq_len) # [0, 1, 2, 3, 4, 5, 6, 7]
            frame_i = torch.arange(seq_len-1, -1, -1) # [7, 6, 5, 4, 3, 2, 1, 0]
            coor_inpaint_buffer = torch.zeros((buffer_size, seq_len, 2), dtype=torch.float32)
            
            for step, (i, coor_pred, inpaint_mask) in enumerate(tqdm(data_loader)):
                coor_pred, inpaint_mask = coor_pred.float(), inpaint_mask.float()
                b_size = i.shape[0]
                with torch.no_grad():
                    coor_inpaint = inpaintnet(coor_pred.to(device), inpaint_mask.to(device)).detach().cpu()
                    coor_inpaint = coor_inpaint * inpaint_mask + coor_pred * (1-inpaint_mask)
                
                # Thresholding
                th_mask = ((coor_inpaint[:, :, 0] < COOR_TH) & (coor_inpaint[:, :, 1] < COOR_TH))
                coor_inpaint[th_mask] = 0.

                coor_inpaint_buffer = torch.cat((coor_inpaint_buffer, coor_inpaint), dim=0)
                ensemble_i = torch.empty((0, 1, 2), dtype=torch.float32)
                ensemble_coor_inpaint = torch.empty((0, 1, 2), dtype=torch.float32)
                
                for b in range(b_size):
                    if sample_count < buffer_size:
                        # Imcomplete buffer
                        coor_inpaint = coor_inpaint_buffer[batch_i+b, frame_i].sum(0)
                        coor_inpaint /= (sample_count+1)
                    else:
                        # General case
                        coor_inpaint = (coor_inpaint_buffer[batch_i+b, frame_i] * weight[:, None]).sum(0)
                    
                    ensemble_i = torch.cat((ensemble_i, i[b][0].view(1, 1, 2)), dim=0)
                    ensemble_coor_inpaint = torch.cat((ensemble_coor_inpaint, coor_inpaint.view(1, 1, 2)), dim=0)
                    sample_count += 1

                    if sample_count == num_sample:
                        # Last input sequence
                        coor_zero_pad = torch.zeros((buffer_size, seq_len, 2), dtype=torch.float32)
                        coor_inpaint_buffer = torch.cat((coor_inpaint_buffer, coor_zero_pad), dim=0)
                        
                        for f in range(1, seq_len):
                            coor_inpaint = coor_inpaint_buffer[batch_i+b+f, frame_i].sum(0)
                            coor_inpaint /= (seq_len-f)
                            ensemble_i = torch.cat((ensemble_i, i[-1][f].view(1, 1, 2)), dim=0)
                            ensemble_coor_inpaint = torch.cat((ensemble_coor_inpaint, coor_inpaint.view(1, 1, 2)), dim=0)

                # Thresholding
                th_mask = ((ensemble_coor_inpaint[:, :, 0] < COOR_TH) & (ensemble_coor_inpaint[:, :, 1] < COOR_TH))
                ensemble_coor_inpaint[th_mask] = 0.

                # Predict
                tmp_pred = predict(ensemble_i, c_pred=ensemble_coor_inpaint, img_scaler=img_scaler)
                for key in tmp_pred.keys():
                    inpaint_pred_dict[key].extend(tmp_pred[key])
                
                # Update buffer, keep last predictions for ensemble in next iteration
                coor_inpaint_buffer = coor_inpaint_buffer[-buffer_size:]
        

    # Write csv file
    pred_dict = inpaint_pred_dict if inpaintnet is not None else tracknet_pred_dict
    write_pred_csv(pred_dict, save_file=out_csv_file)

    # Write video with predicted coordinates
    if args.output_video:
        write_pred_video(video_file, pred_dict, save_file=out_video_file, traj_len=args.traj_len)

    print('Done.')
