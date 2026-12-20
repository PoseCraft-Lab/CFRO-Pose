import torch
import torch.nn as nn
import torch.nn.functional as F
from functools import partial
from einops import rearrange
from timm.models.layers import DropPath, trunc_normal_


def channel_shuffle_1d(x, groups):
    if groups <= 1:
        return x
    b, c, j = x.size()
    channels_per_group = c // groups
    x = x.view(b, groups, channels_per_group, j)
    x = torch.transpose(x, 1, 2).contiguous()
    return x.view(b, c, j)


def symmetrize_kernel_1d(kernel):
    return (kernel + kernel.flip([2])) / 2


class GRN1D(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.gamma = nn.Parameter(torch.zeros(1, dim, 1, 1))
        self.beta = nn.Parameter(torch.zeros(1, dim, 1, 1))

    def forward(self, x):
        gx = torch.norm(x, p=2, dim=-1, keepdim=True)
        nx = gx / (gx.mean(dim=1, keepdim=True) + 1e-6)
        return self.gamma * (x * nx) + self.beta + x


class BaselineGraphConv(nn.Module):
    def __init__(self, in_channels, out_channels, adj):
        super().__init__()
        self.adj = nn.Parameter(adj.clone(), requires_grad=False)
        self.kernel_size = adj.size(0)
        self.conv = nn.Conv2d(in_channels, out_channels * self.kernel_size, kernel_size=(1, 1))

    def forward(self, x):
        x = self.conv(x)
        n, kc, t, v = x.size()
        x = x.view(n, self.kernel_size, kc // self.kernel_size, t, v)
        x = torch.einsum('nkctv,kvw->nctw', (x, self.adj))
        return x.contiguous()


class JREGraphConv(nn.Module):
    """Multi-order skeletal graph convolution with learnable first/second-order fusion."""

    def __init__(self, in_channels, out_channels, adj, first_order_only=False):
        super().__init__()
        adj_2hop = torch.matmul(adj, adj)
        self.adj = nn.Parameter(adj.clone(), requires_grad=False)
        self.adj_2hop = nn.Parameter(adj_2hop, requires_grad=False)

        self.kernel_size = adj.size(0)
        self.conv = nn.Conv2d(in_channels, out_channels * self.kernel_size, kernel_size=(1, 1))
        self.alpha_logit = nn.Parameter(torch.full((self.kernel_size, 1, 1), -1.386))
        self.first_order_only = first_order_only
        self.grn = GRN1D(out_channels)

    def forward(self, x):
        x_conv = self.conv(x)
        n, kc, t, v = x_conv.size()
        x_conv = x_conv.view(n, self.kernel_size, kc // self.kernel_size, t, v)

        if self.first_order_only:
            adj_fused = self.adj
        else:
            alpha = torch.sigmoid(self.alpha_logit)
            adj_fused = (1 - alpha) * self.adj + alpha * self.adj_2hop

        out = torch.einsum('nkctv,kvw->nctw', (x_conv, adj_fused))
        return self.grn(out).contiguous()


class CFROConv1D(nn.Module):
    """Partial-channel static-dynamic dual-branch sequence convolution."""

    def __init__(self, pdim, mode='both'):
        super().__init__()
        self.pdim = pdim
        self.sk_size = 3
        self.mode = mode
        self.dyn_kernel_gen = None

        if mode in ['both', 'dynamic_only']:
            hidden = max(pdim // 2, 1)
            self.dyn_kernel_gen = nn.Sequential(
                nn.AdaptiveAvgPool1d(1),
                nn.Conv1d(self.pdim, hidden, 1),
                nn.GELU(),
                nn.Conv1d(hidden, pdim * self.sk_size, 1)
            )
            nn.init.zeros_(self.dyn_kernel_gen[-1].weight)
            nn.init.zeros_(self.dyn_kernel_gen[-1].bias)

    def forward(self, x, static_kernel):
        b, c, j = x.shape
        x_proc = x[:, :self.pdim, :]
        x_keep = x[:, self.pdim:, :] if self.pdim < c else None

        out_dyn = None
        if self.mode in ['both', 'dynamic_only']:
            dyn_kernel = self.dyn_kernel_gen(x_proc).reshape(-1, 1, self.sk_size)
            x_grouped = x_proc.reshape(1, b * self.pdim, j)
            out_dyn = F.conv1d(x_grouped, dyn_kernel, padding=self.sk_size // 2, groups=b * self.pdim)
            out_dyn = out_dyn.reshape(b, self.pdim, j)

        out_static = None
        if self.mode in ['both', 'static_only']:
            out_static = F.conv1d(x_proc, static_kernel, padding=static_kernel.shape[-1] // 2)

        if self.mode == 'both':
            x_out = out_static + out_dyn
        elif self.mode == 'static_only':
            x_out = out_static
        elif self.mode == 'dynamic_only':
            x_out = out_dyn
        else:
            raise ValueError(f"Unknown CFRO mode: {self.mode}")

        return x_out if x_keep is None else torch.cat([x_out, x_keep], dim=1)


class ChannelMLP(nn.Module):
    def __init__(self, in_features, hidden_features=None, out_features=None, act_layer=nn.GELU, drop=0.):
        super().__init__()
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features
        self.fc1 = nn.Linear(in_features, hidden_features)
        self.act = act_layer()
        self.fc2 = nn.Linear(hidden_features, out_features)
        self.drop = nn.Dropout(drop)

    def forward(self, x):
        x = self.drop(self.act(self.fc1(x)))
        x = self.drop(self.fc2(x))
        return x


class CFROJREBlock(nn.Module):
    def __init__(
        self, length, dim, tokens_dim, channels_dim, adj,
        cfro_channels=16, shuffle_groups=None, drop=0., drop_path=0.,
        act_layer=nn.GELU, norm_layer=nn.LayerNorm, variant='ours'
    ):
        super().__init__()
        self.variant = variant

        self.norm1 = norm_layer(length)
        if variant == 'wo_cfro':
            self.baseline_graph = BaselineGraphConv(dim, dim, adj)
            self.token_mlp = ChannelMLP(in_features=length, hidden_features=tokens_dim, act_layer=act_layer, drop=drop)
        else:
            cfro_mode = variant if variant in ['static_only', 'dynamic_only'] else 'both'
            self.cfro = CFROConv1D(pdim=cfro_channels, mode=cfro_mode)
            self.cfro_fuse = nn.Conv1d(dim, dim, 1)
            self.groups = max(dim // cfro_channels, 1) if shuffle_groups is None else max(shuffle_groups, 1)

        self.norm2 = norm_layer(dim)
        self.jre_graph = JREGraphConv(dim, dim, adj, first_order_only=(variant == 'first_order'))
        self.channel_mlp = ChannelMLP(in_features=dim, hidden_features=channels_dim, act_layer=act_layer, drop=drop)
        self.drop_path = DropPath(drop_path) if drop_path > 0. else nn.Identity()

    def forward(self, x, static_kernel=None):
        if self.variant == 'wo_cfro':
            x = rearrange(x, 'b j c -> b c j')
            res = x
            x_s = self.norm1(x)
            x_gcn = rearrange(self.baseline_graph(rearrange(x_s, 'b c j -> b c 1 j')), 'b c 1 j -> b c j')
            x = res + self.drop_path(self.token_mlp(x_s) + x_gcn)
        else:
            res = rearrange(x, 'b j c -> b c j')
            x_s = self.cfro_fuse(self.cfro(self.norm1(res), static_kernel))
            x_s = channel_shuffle_1d(x_s, groups=self.groups)
            x = res + self.drop_path(x_s)

        x = rearrange(x, 'b c j -> b j c')
        res = x
        x_c = self.norm2(res)
        x_jre = rearrange(self.jre_graph(rearrange(x_c, 'b j c -> b c 1 j')), 'b c 1 j -> b j c')
        return res + self.drop_path(self.channel_mlp(x_c) + x_jre)


class CFROJREBackbone(nn.Module):
    def __init__(
        self, depth, embed_dim, channels_dim, tokens_dim, adj,
        drop_rate=0.10, length=17, frames=1, cfro_channels=16, variant='ours'
    ):
        super().__init__()
        self.variant = variant
        drop_path_rate = 0.2
        norm_layer = partial(nn.LayerNorm, eps=1e-6)

        self.cfro_channels = embed_dim if variant == 'full_channel' else cfro_channels
        shuffle_groups = max(embed_dim // cfro_channels, 1)

        if variant not in ['wo_cfro', 'dynamic_only']:
            self.static_kernel = nn.Parameter(torch.randn(self.cfro_channels, self.cfro_channels, 13))
            trunc_normal_(self.static_kernel, std=.02)

        dpr = [x.item() for x in torch.linspace(0, drop_path_rate, depth)]
        self.blocks = nn.ModuleList([
            CFROJREBlock(
                length=length, dim=embed_dim, tokens_dim=tokens_dim,
                channels_dim=channels_dim, adj=adj, cfro_channels=self.cfro_channels,
                shuffle_groups=shuffle_groups, drop=drop_rate, drop_path=dpr[i],
                norm_layer=norm_layer, variant=variant
            )
            for i in range(depth)
        ])
        self.norm = norm_layer(embed_dim)

    def forward(self, x):
        static_k = None if self.variant in ['wo_cfro', 'dynamic_only'] else symmetrize_kernel_1d(self.static_kernel)
        for blk in self.blocks:
            x = blk(x, static_k)
        return self.norm(x)
