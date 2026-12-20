import os
import sys
import copy
import cv2
import torch
import argparse
import numpy as np
import matplotlib.pyplot as plt
from types import SimpleNamespace

sys.path.append(os.getcwd())

from lib.hrnet.gen_kpts import (
    reset_config, model_load, yolo_model, yolo_det,
    PreProcess, get_final_preds, cfg,
)
from lib.preprocess import h36m_coco_format
from model.cfro_pose import CFROPose
from common.camera import normalize_screen_coordinates, camera_to_world

JOINTS_LEFT = [4, 5, 6, 11, 12, 13]
JOINTS_RIGHT = [1, 2, 3, 14, 15, 16]


def show2Dpose(kps, img):
    colors = [(255, 128, 255), (255, 127, 127), (127, 127, 255)]
    connections = [
        [0, 1], [1, 2], [2, 3],
        [0, 4], [4, 5], [5, 6],
        [0, 7], [7, 8], [8, 9], [9, 10],
        [8, 11], [11, 12], [12, 13],
        [8, 14], [14, 15], [15, 16]
    ]
    LR = [3, 3, 3, 3, 3, 3, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2]

    for j, c in enumerate(connections):
        start = tuple(map(int, kps[c[0]]))
        end = tuple(map(int, kps[c[1]]))
        cv2.line(img, start, end, colors[LR[j] - 1], 3)
        cv2.circle(img, start, 4, colors[LR[j] - 1], -1)
        cv2.circle(img, end, 4, colors[LR[j] - 1], -1)
    return img


def show3Dpose(vals, ax):
    ax.view_init(elev=15., azim=70)
    colors = [
        (255 / 255, 128 / 255, 255 / 255),
        (127 / 255, 127 / 255, 255 / 255),
        (255 / 255, 127 / 255, 127 / 255)
    ]
    I = np.array([0, 0, 1, 4, 2, 5, 0, 7, 8, 8, 14, 15, 11, 12, 8, 9])
    J = np.array([1, 4, 2, 5, 3, 6, 7, 8, 14, 11, 15, 16, 12, 13, 9, 10])
    LR = [3, 3, 3, 3, 3, 3, 1, 1, 2, 2, 2, 2, 2, 2, 1, 1]

    for i in range(len(I)):
        x, y, z = [np.array([vals[I[i], j], vals[J[i], j]]) for j in range(3)]
        ax.plot(x, y, z, lw=3, color=colors[LR[i] - 1])

    radius, radius_z = 0.72, 0.7
    xroot, yroot, zroot = vals[0, 0], vals[0, 1], vals[0, 2]
    ax.set_xlim3d([-radius + xroot, radius + xroot])
    ax.set_ylim3d([-radius + yroot, radius + yroot])
    ax.set_zlim3d([-radius_z + zroot, radius_z + zroot])
    ax.set_aspect('equal')

    white = (1.0, 1.0, 1.0, 0.0)
    ax.xaxis.set_pane_color(white)
    ax.yaxis.set_pane_color(white)
    ax.zaxis.set_pane_color(white)
    ax.tick_params('x', labelbottom=False)
    ax.tick_params('y', labelleft=False)
    ax.tick_params('z', labelleft=False)
    ax.grid(True)


def load_3d_model(checkpoint_path, device, channel=256, d_hid=512, cfro_channels=64):
    args = SimpleNamespace(
        frames=1, layers=3, channel=channel, d_hid=d_hid,
        cfro_channels=cfro_channels, token_dim=256, dropout=0.0,
        n_joints=17, variant='ours'
    )
    model = CFROPose(args).to(device)
    checkpoint = torch.load(checkpoint_path, map_location=device)
    if isinstance(checkpoint, dict) and 'state_dict' in checkpoint:
        state_dict = checkpoint['state_dict']
    elif isinstance(checkpoint, dict) and 'model' in checkpoint:
        state_dict = checkpoint['model']
    else:
        state_dict = checkpoint

    state_dict = {k[7:] if k.startswith('module.') else k: v for k, v in state_dict.items()}
    model.load_state_dict(state_dict, strict=True)
    model.eval()
    return model


def get_2d_pose(image_path, device):
    hrnet_args = SimpleNamespace(
        cfg='demo/lib/hrnet/experiments/w48_384x288_adam_lr1e-3.yaml',
        opts=[],
        modelDir='demo/lib/checkpoint/pose_hrnet_w48_384x288.pth'
    )
    reset_config(hrnet_args)

    frame = cv2.imread(image_path)
    if frame is None:
        raise FileNotFoundError('Cannot read image: ' + image_path)

    human_model = yolo_model(inp_dim=416)
    pose_model = model_load(cfg)

    bboxs, _ = yolo_det(frame, human_model, reso=416, confidence=0.30)
    if bboxs is None or len(bboxs) == 0:
        raise RuntimeError('No person detected.')

    bbox = bboxs[0]
    if torch.is_tensor(bbox):
        bbox = bbox.detach().cpu().numpy()
    track_bboxs = [[float(v) for v in np.asarray(bbox).reshape(-1)[:4]]]

    with torch.no_grad():
        inputs, _, center, scale = PreProcess(frame, track_bboxs, cfg, 1)
        inputs = inputs[:, [2, 1, 0]].to(device)
        output = pose_model(inputs)
        preds, maxvals = get_final_preds(cfg, output.clone().cpu().numpy(), np.asarray(center), np.asarray(scale))

    coco_kpts = preds[:, None, :, :]
    coco_scores = maxvals.squeeze(-1)[:, None, :]
    h36m_kpts, _, _ = h36m_coco_format(coco_kpts, coco_scores)
    return frame, h36m_kpts[0, 0]


def predict_3d(model, pose_2d, image_width, image_height, device):
    input_2d = normalize_screen_coordinates(pose_2d, w=image_width, h=image_height)[None, :, :]

    input_flip = copy.deepcopy(input_2d)
    input_flip[:, :, 0] *= -1
    input_flip[:, JOINTS_LEFT + JOINTS_RIGHT] = input_flip[:, JOINTS_RIGHT + JOINTS_LEFT]

    input_2d = torch.from_numpy(input_2d.astype(np.float32))[None].to(device)
    input_flip = torch.from_numpy(input_flip.astype(np.float32))[None].to(device)

    with torch.no_grad():
        output = model(input_2d)
        output_flip = model(input_flip)

    output_flip[:, :, :, 0] *= -1
    output_flip[:, :, JOINTS_LEFT + JOINTS_RIGHT, :] = output_flip[:, :, JOINTS_RIGHT + JOINTS_LEFT, :]

    output_3d = (output + output_flip) / 2.0
    output_3d[:, :, 0, :] = 0
    return output_3d[0, 0].cpu().numpy()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--image', type=str, default='demo/image/test.jpg')
    parser.add_argument('--checkpoint', type=str, default='checkpoint/gt_backbone_3472/model_3_3472.pth')
    parser.add_argument('--channel', type=int, default=256)
    parser.add_argument('--d_hid', type=int, default=512)
    parser.add_argument('--cfro_channels', type=int, default=64)
    parser.add_argument('--output_dir', type=str, default='demo/image')
    args = parser.parse_args()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    os.makedirs(args.output_dir, exist_ok=True)

    frame, pose_2d = get_2d_pose(args.image, device)
    model = load_3d_model(
        args.checkpoint, device,
        channel=args.channel, d_hid=args.d_hid, cfro_channels=args.cfro_channels
    )
    pose_3d = predict_3d(model, pose_2d, frame.shape[1], frame.shape[0], device)

    cv2.imwrite(os.path.join(args.output_dir, 'result_2d.jpg'), show2Dpose(pose_2d, frame.copy()))

    rot = np.array([0.1407056450843811, -0.1500701755285263, -0.755240797996521, 0.6223280429840088], dtype=np.float32)
    pose_3d_vis = camera_to_world(pose_3d, R=rot, t=0)
    pose_3d_vis[:, 2] -= np.min(pose_3d_vis[:, 2])

    fig = plt.figure(figsize=(6, 6))
    ax = fig.add_subplot(111, projection='3d')
    show3Dpose(pose_3d_vis, ax)
    plt.savefig(os.path.join(args.output_dir, 'result_3d.png'), dpi=200, bbox_inches='tight')
    plt.close()

    np.save(os.path.join(args.output_dir, 'result_3d.npy'), pose_3d)
    print('Saved results to:', args.output_dir)


if __name__ == '__main__':
    main()
