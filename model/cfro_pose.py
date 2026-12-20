import torch
import torch.nn as nn
from einops import rearrange

from model.block.skeleton_graph import SkeletonGraph
from model.block.cfro_jre import CFROJREBackbone


class CFROPose(nn.Module):
    def __init__(self, args):
        super().__init__()
        self.graph = SkeletonGraph('hm36_gt', 'spatial', pad=1)
        self.A = nn.Parameter(torch.tensor(self.graph.A, dtype=torch.float32), requires_grad=False)

        self.embedding = nn.Linear(2 * args.frames, args.channel)
        self.backbone = CFROJREBackbone(
            depth=args.layers,
            embed_dim=args.channel,
            channels_dim=args.d_hid,
            tokens_dim=args.token_dim,
            adj=self.A,
            drop_rate=getattr(args, 'dropout', 0.1),
            length=args.n_joints,
            frames=args.frames,
            cfro_channels=getattr(args, 'cfro_channels', 16),
            variant=getattr(args, 'variant', 'ours')
        )
        self.head = nn.Linear(args.channel, 3)

    def forward(self, x):
        x = rearrange(x, 'b f j c -> b j (c f)').contiguous()
        x = self.embedding(x)
        x = self.backbone(x)
        x = self.head(x)
        return rearrange(x, 'b j c -> b 1 j c').contiguous()
