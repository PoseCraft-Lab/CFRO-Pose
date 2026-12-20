import os
import torch
import random
import matplotlib
import numpy as np
matplotlib.use('Agg')
from tqdm import tqdm
import torch.optim as optim
import matplotlib.pyplot as plt

from common.utils import *
from common.camera import *
import common.eval_cal as eval_cal
from common.arguments import parse_args

from common.load_data_hm36 import Fusion
from common.load_data_3dhp import Fusion_3dhp
from common.h36m_dataset import Human36mDataset
from common.mpi_inf_3dhp_dataset import Mpi_inf_3dhp_Dataset

from model.block.cipr import CIPRRefiner, refine_pose
from model.cfro_pose import CFROPose

args = parse_args()

os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu

# Official MPI-INF-3DHP test-scene split:
# TS1-TS2: Studio with Green Screen (GS)
# TS3-TS4: Studio without Green Screen (noGS)
# TS5-TS6: Outdoor
THREEDHP_SCENES = {
    'GS': {'TS1', 'TS2'},
    'noGS': {'TS3', 'TS4'},
    'Outdoor': {'TS5', 'TS6'},
}


def _new_3dhp_scene_stats():
    return {
        scene: {'pck_correct': 0.0, 'joint_count': 0, 'auc_correct_sum': 0.0}
        for scene in THREEDHP_SCENES
    }


def _update_3dhp_scene_stats(scene_stats, predicted, target, subjects):
    """Accumulate scene-wise PCK@150mm and AUC consistent with common/eval_cal.py."""
    subjects = list(subjects)
    for scene, scene_subjects in THREEDHP_SCENES.items():
        ids = [i for i, subject in enumerate(subjects) if subject in scene_subjects]
        if not ids:
            continue

        idx = torch.as_tensor(ids, dtype=torch.long, device=predicted.device)
        pred_scene = predicted.index_select(0, idx)
        target_scene = target.index_select(0, idx)

        dist = torch.norm(pred_scene - target_scene, dim=-1)
        joint_count = dist.numel()

        scene_stats[scene]['pck_correct'] += (dist < 0.150).sum().item()
        scene_stats[scene]['joint_count'] += joint_count

        auc_correct = 0.0
        for threshold_mm in range(150):
            auc_correct += (dist < (threshold_mm / 1000.0)).sum().item()
        scene_stats[scene]['auc_correct_sum'] += auc_correct


def _print_3dhp_scene_stats(scene_stats, all_pck, all_auc):
    print('\n===== MPI-INF-3DHP Scene-wise Evaluation =====')
    for scene in ('GS', 'noGS', 'Outdoor'):
        stats = scene_stats[scene]
        count = stats['joint_count']
        if count == 0:
            print('{:<8} PCK:   n/a   AUC:   n/a'.format(scene))
            continue

        pck_scene = stats['pck_correct'] / count * 100.0
        auc_scene = stats['auc_correct_sum'] / (150.0 * count) * 100.0
        print('{:<8} PCK: {:6.2f}   AUC: {:6.2f}'.format(scene, pck_scene, auc_scene))

    print('All      PCK: {:6.2f}   AUC: {:6.2f}'.format(all_pck, all_auc))
    print('==============================================')


def train(dataloader, model, model_refine, optimizer, epoch):
    model.train()
    loss_all = {'loss': AccumLoss()}

    for i, data in enumerate(tqdm(dataloader, 0)):
        batch_cam, gt_3D, input_2D, input_2D_GT, action, subject, cam_ind = data
        [input_2D, input_2D_GT, gt_3D, batch_cam] = get_varialbe('train', [input_2D, input_2D_GT, gt_3D, batch_cam])

        output_3D = model(input_2D)

        out_target = gt_3D.clone()
        out_target[:, :, args.root_joint] = 0
        out_target = out_target[:, args.pad].unsqueeze(1)

        if args.refine:
            model_refine.train()
            output_3D = refine_pose(model_refine, output_3D, input_2D, gt_3D, batch_cam, args.pad, args.root_joint)
            loss = eval_cal.mpjpe(output_3D, out_target)
        else:
            loss = eval_cal.mpjpe(output_3D, out_target)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        N = input_2D.shape[0]
        loss_all['loss'].update(loss.detach().cpu().numpy() * N, N)

    return loss_all['loss'].avg


def test(actions, dataloader, model, model_refine):
    model.eval()

    action_error = define_error_list(actions)
    scene_stats = _new_3dhp_scene_stats() if args.dataset.startswith('3dhp') else None

    for i, data in enumerate(tqdm(dataloader, 0)):
        batch_cam, gt_3D, input_2D, input_2D_GT, action, subject, cam_ind = data
        [input_2D, input_2D_GT, gt_3D, batch_cam] = get_varialbe('test', [input_2D, input_2D_GT, gt_3D, batch_cam])

        output_3D_non_flip = model(input_2D[:, 0])
        output_3D_flip = model(input_2D[:, 1])

        output_3D_flip[:, :, :, 0] *= -1
        output_3D_flip[:, :, args.joints_left + args.joints_right, :] = (
            output_3D_flip[:, :, args.joints_right + args.joints_left, :]
        )

        output_3D = (output_3D_non_flip + output_3D_flip) / 2

        out_target = gt_3D.clone()
        out_target = out_target[:, args.pad].unsqueeze(1)

        if args.refine:
            model_refine.eval()
            output_3D = refine_pose(model_refine, output_3D, input_2D[:, 0], gt_3D, batch_cam, args.pad, args.root_joint)

        output_3D[:, :, args.root_joint] = 0
        out_target[:, :, args.root_joint] = 0

        if scene_stats is not None:
            _update_3dhp_scene_stats(scene_stats, output_3D, out_target, subject)

        action_error = eval_cal.test_calculation(output_3D, out_target, action, action_error, args.dataset, subject)

    p1, p2, pck, auc = print_error(args.dataset, action_error, args.train)

    if scene_stats is not None and not args.train:
        _print_3dhp_scene_stats(scene_stats, pck, auc)

    return p1, p2, pck, auc


if __name__ == '__main__':
    seed = 1
    random.seed(seed)
    torch.manual_seed(seed)
    np.random.seed(seed)
    torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True

    if args.dataset == 'h36m':
        dataset_path = os.path.join(args.root_path, 'data_3d_' + args.dataset + '.npz')
        dataset = Human36mDataset(dataset_path, args)
        actions = define_actions(args.actions)

        if args.train:
            train_data = Fusion(args, dataset, args.root_path, train=True)
            train_dataloader = torch.utils.data.DataLoader(
                train_data, batch_size=args.batch_size,
                shuffle=True, num_workers=int(args.workers), pin_memory=True
            )
        test_data = Fusion(args, dataset, args.root_path, train=False)
        test_dataloader = torch.utils.data.DataLoader(
            test_data, batch_size=args.batch_size,
            shuffle=False, num_workers=int(args.workers), pin_memory=True
        )

    elif args.dataset == '3dhp':
        dataset_path = os.path.join(args.root_path, 'data_3d_' + args.dataset + '.npz')
        dataset = Mpi_inf_3dhp_Dataset(dataset_path, args)
        actions = define_actions_3dhp(args.actions, 0)

        if args.train:
            train_data = Fusion_3dhp(args, dataset, args.root_path, train=True)
            train_dataloader = torch.utils.data.DataLoader(
                train_data, batch_size=args.batch_size,
                shuffle=True, num_workers=int(args.workers), pin_memory=True
            )
        test_data = Fusion_3dhp(args, dataset, args.root_path, train=False)
        test_dataloader = torch.utils.data.DataLoader(
            test_data, batch_size=args.batch_size,
            shuffle=False, num_workers=int(args.workers), pin_memory=True
        )

    model = CFROPose(args).cuda()
    model_refine = CIPRRefiner(args).cuda()

    print('===== RUN CONFIG =====')
    print('dataset       :', args.dataset)
    print('keypoints     :', args.keypoints)
    print('frames        :', args.frames)
    print('channel       :', args.channel)
    print('d_hid         :', args.d_hid)
    print('cfro_channels :', args.cfro_channels)
    print('variant       :', args.variant)
    print('dropout       :', args.dropout)
    print('refine        :', args.refine)
    print('refine_reload :', args.refine_reload)
    print('previous_dir  :', args.previous_dir)
    print('checkpoint    :', args.checkpoint)
    print('lr backbone   :', args.lr)
    print('lr refine     :', args.lr_refine)
    print('======================')

    if args.previous_dir != '':
        Load_model(args, model, model_refine)

    lr = args.lr

    if args.refine:
        optimizer = optim.Adam([
            {'params': model.parameters(), 'lr': args.lr},
            {'params': model_refine.parameters(), 'lr': args.lr_refine}
        ], amsgrad=True)
    else:
        optimizer = optim.Adam(model.parameters(), lr=args.lr, amsgrad=True)

    best_epoch = 0
    best_p1 = float('inf')
    loss_epochs = []
    mpjpes = []

    for epoch in range(1, args.nepoch + 1):
        if args.train:
            loss = train(train_dataloader, model, model_refine, optimizer, epoch)
            loss_epochs.append(loss * 1000)

        with torch.no_grad():
            p1, p2, pck, auc = test(actions, test_dataloader, model, model_refine)
            mpjpes.append(p1)

        if args.train:
            torch.save(model.state_dict(), os.path.join(args.checkpoint, 'model_last.pth'))

            if args.refine:
                torch.save(model_refine.state_dict(), os.path.join(args.checkpoint, 'refine_last.pth'))
                torch.save({
                    'epoch': epoch,
                    'p1': float(p1),
                    'p2': float(p2),
                    'model': model.state_dict(),
                    'refine': model_refine.state_dict(),
                    'optimizer': optimizer.state_dict()
                }, os.path.join(args.checkpoint, 'joint_last.pth.tar'))

        if args.train and p1 < best_p1:
            best_p1 = p1
            best_epoch = epoch
            tag = '{}_{}'.format(epoch, int(round(p1 * 100)))

            torch.save(model.state_dict(), os.path.join(args.checkpoint, 'model_{}.pth'.format(tag)))

            if args.refine:
                torch.save(model_refine.state_dict(), os.path.join(args.checkpoint, 'refine_{}.pth'.format(tag)))
                torch.save({
                    'epoch': epoch,
                    'p1': float(p1),
                    'p2': float(p2),
                    'model': model.state_dict(),
                    'refine': model_refine.state_dict(),
                    'optimizer': optimizer.state_dict()
                }, os.path.join(args.checkpoint, 'joint_{}.pth.tar'.format(tag)))

            tqdm.write('[BEST] epoch={}, p1={:.2f}, p2={:.2f}'.format(epoch, p1, p2))

        if args.train:
            lr_backbone = optimizer.param_groups[0]['lr']

            if args.refine:
                lr_refine_now = optimizer.param_groups[1]['lr']
                msg = (
                    '[EPOCH {:02d}/{:02d}] '
                    'loss={:.4f}, p1={:.2f}, p2={:.2f}, '
                    'lr_backbone={:.8f}, lr_refine={:.8f}'
                ).format(epoch, args.nepoch, loss, p1, p2, lr_backbone, lr_refine_now)
            else:
                msg = (
                    '[EPOCH {:02d}/{:02d}] '
                    'loss={:.4f}, p1={:.2f}, p2={:.2f}, '
                    'lr={:.8f}'
                ).format(epoch, args.nepoch, loss, p1, p2, lr_backbone)

            tqdm.write(msg)

            with open(os.path.join(args.checkpoint, 'train.log'), 'a', encoding='utf-8') as f:
                f.write(msg + '\n')
                f.flush()

            if epoch % args.lr_decay_epoch == 0:
                lr *= args.lr_decay_large
                for param_group in optimizer.param_groups:
                    param_group['lr'] *= args.lr_decay_large
            else:
                lr *= args.lr_decay
                for param_group in optimizer.param_groups:
                    param_group['lr'] *= args.lr_decay
        else:
            if args.dataset == 'h36m':
                print('p1: %.2f, p2: %.2f' % (p1, p2))
            elif args.dataset == '3dhp':
                print('pck: %.2f, auc: %.2f, p1: %.2f, p2: %.2f' % (pck, auc, p1, p2))
            break

        if epoch == 1:
            start_epoch = 3

        if args.train and epoch > start_epoch:
            plt.figure()
            epoch_x = np.arange(start_epoch + 1, len(loss_epochs) + 1)
            plt.plot(epoch_x, loss_epochs[start_epoch:], '.-', color='C0')
            plt.plot(epoch_x, mpjpes[start_epoch:], '.-', color='C1')
            plt.legend(['Loss', 'Test'])
            plt.ylabel('MPJPE')
            plt.xlabel('Epoch')
            plt.xlim((start_epoch + 1, len(loss_epochs) + 1))
            plt.savefig(os.path.join(args.checkpoint, 'loss.png'))
            plt.close()
