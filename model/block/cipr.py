import torch
import torch.nn as nn


class CIPRRefiner(nn.Module):
    """Geometry-assisted planar fusion with 3D coordinate-increment refinement."""

    def __init__(self, opt, fc_unit=1024):
        super().__init__()
        if opt.refine:
            fc_unit = 1536

        fc_in = 3 * 2 * opt.n_joints
        self.planar_fusion = nn.Sequential(
            nn.Linear(fc_in, fc_unit),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(fc_unit, 2 * opt.n_joints),
            nn.Sigmoid()
        )
        self.coord_increment = nn.Sequential(
            nn.Linear(fc_in, 512),
            nn.GELU(),
            nn.Linear(512, 3 * opt.n_joints)
        )
        nn.init.zeros_(self.coord_increment[-1].weight)
        nn.init.zeros_(self.coord_increment[-1].bias)

    def forward(self, x, x_geo):
        N, T, V, _ = x.size()
        x_in = torch.cat((x, x_geo), -1).view(N, -1)

        weight = self.planar_fusion(x_in).view(N, T, V, 2)
        weight_cm = torch.ones_like(weight) - weight
        x_fused = x.clone()
        x_fused[:, :, :, :2] = weight * x[:, :, :, :2] + weight_cm * x_geo[:, :, :, :2]

        delta_xyz = self.coord_increment(x_in).view(N, T, V, 3)
        return x_fused + delta_xyz


def get_uvd2xyz(uvd, gt_3D, cam):
    N, T, V, _ = uvd.size()

    dec_out_all = uvd.view(-1, T, V, 3).clone()
    root = gt_3D[:, :, 0, :].unsqueeze(-2).repeat(1, 1, V, 1).clone()
    enc_in_all = uvd[:, :, :, :2].view(-1, T, V, 2).clone()

    cam_f_all = cam[..., :2].view(-1, 1, 1, 2).repeat(1, T, V, 1)
    cam_c_all = cam[..., 2:4].view(-1, 1, 1, 2).repeat(1, T, V, 1)

    z_global = dec_out_all[:, :, :, 2]
    z_global[:, :, 0] = root[:, :, 0, 2]
    z_global[:, :, 1:] = dec_out_all[:, :, 1:, 2] + root[:, :, 1:, 2]
    z_global = z_global.unsqueeze(-1)

    uv = enc_in_all - cam_c_all
    xy = uv * z_global.repeat(1, 1, 1, 2) / cam_f_all
    xyz_global = torch.cat((xy, z_global), -1)
    xyz_offset = xyz_global - xyz_global[:, :, 0, :].unsqueeze(-2).repeat(1, 1, V, 1)

    return xyz_offset


def refine_pose(model_refine, output_3D, input_2D, gt_3D, batch_cam, pad, root_joint):
    input_2D_single = input_2D[:, pad, :, :].unsqueeze(1)
    output_3D_single = output_3D[:, pad, :, :].unsqueeze(1) if output_3D.size(1) > 1 else output_3D
    gt_3D_single = gt_3D[:, pad, :, :].unsqueeze(1) if gt_3D.size(1) > 1 else gt_3D

    uvd = torch.cat((input_2D_single, output_3D_single[:, :, :, 2].unsqueeze(-1)), -1)
    xyz = get_uvd2xyz(uvd, gt_3D_single, batch_cam)
    xyz[:, :, root_joint, :] = 0
    return model_refine(output_3D_single, xyz)
