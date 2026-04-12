import torch
import torch.nn as nn
import torch.nn.functional as F

from .update import BasicUpdateBlock, SmallUpdateBlock, SEABasicUpdateBlock
from .extractor import BasicEncoder, SmallEncoder, WTBasicEncoder
from .corr import CorrBlock, CorrBlock_fb, AlternateCorrBlock
from .utils.utils import bilinear_sampler, coords_grid, upflow8
from .update import FlowHead

try:
    autocast = torch.cuda.amp.autocast
except:
    # dummy autocast for PyTorch < 1.6
    class autocast:
        def __init__(self, enabled):
            pass

        def __enter__(self):
            pass

        def __exit__(self, *args):
            pass


class RAFT(nn.Module):
    def __init__(self, args):
        super().__init__()
        self.args = args
        self.iters = args.iters
        self.enc_dims = [64, 64, 96, 128]
        self.out_dim_f = 256

        # self.num_samples = self.out_dim_f if args.num_samples is None else args.num_samples

        if args.raft_mode == 'small':
            self.hidden_dim = hdim = 96
            self.context_dim = cdim = 64
            args.corr_levels = 4
            args.corr_radius = 3

        else:
            self.hidden_dim = hdim = 128
            self.context_dim = cdim = 128
            args.corr_levels = 4
            args.corr_radius = 4

        self.out_dim_c = hdim + cdim
        self.upsample_weight = nn.Sequential(
            # convex combination of 3x3 patches
            nn.Conv2d(hdim, hdim * 2, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(hdim * 2, 64 * 9, 1, padding=0)
        )
        self.flow_head = nn.Sequential(
            # flow(2) + weight(2) + log_b(2)
            nn.Conv2d(cdim, 2 * cdim, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(2 * cdim, 2, 3, padding=1)
        )

        if 'dropout' not in self.args:
            self.args.dropout = 0

        if 'alternate_corr' not in self.args:
            self.args.alternate_corr = False

        # feature network, context network, and update block
        if args.raft_mode == 'small':
            self.fnet = SmallEncoder(layers_dims=self.enc_dims, output_dim=self.out_dim_f, norm_fn='instance',
                                     dropout=args.dropout, pad_mode=args.pad_mode)
            self.cnet = SmallEncoder(layers_dims=self.enc_dims, output_dim=self.out_dim_c, norm_fn='none',
                                     dropout=args.dropout)
            self.update_block = SmallUpdateBlock(self.args, hidden_dim=hdim, out_dim=args.dim_out_flow)

        if args.raft_mode == 'basic':
            self.fnet = BasicEncoder(layers_dims=self.enc_dims, output_dim=self.out_dim_f, norm_fn='instance',
                                     dropout=args.dropout, pad_mode=args.pad_mode)
            self.cnet = BasicEncoder(layers_dims=self.enc_dims, output_dim=self.out_dim_c, norm_fn='instance',
                                     dropout=args.dropout)
            self.update_block = SEABasicUpdateBlock(self.args, hidden_dim=hdim, out_dim=args.dim_out_flow)
        else:
            self.fnet = WTBasicEncoder(layers_dims=self.enc_dims, output_dim=self.out_dim_f, norm_fn='instance',
                                       dropout=args.dropout, pad_mode=args.pad_mode)
            self.cnet = WTBasicEncoder(layers_dims=self.enc_dims, output_dim=self.out_dim_c, norm_fn='instance',
                                       dropout=args.dropout, input_dim = 6)
            self.update_block = SEABasicUpdateBlock(self.args, hidden_dim=hdim, out_dim=args.dim_out_flow)

    def freeze_bn(self):
        for m in self.modules():
            if isinstance(m, nn.BatchNorm2d):
                m.eval()

    def initialize_flow(self, img, ctxt):
        """ Flow is represented as difference between two coordinate grids flow = coords1 - coords0"""
        _, _, H, W = img.shape
        N = ctxt.size(0)
        coords0 = coords_grid(N, H // 8, W // 8, device=img.device)
        coords1 = coords_grid(N, H // 8, W // 8, device=img.device)

        # optical flow computed as difference: flow = coords1 - coords0
        return coords0, coords1

    def upsample_flow(self, flow, mask):
        """ Upsample flow field [H/8, W/8, 2] -> [H, W, 2] using convex combination """
        N, _, H, W = flow.shape
        mask = mask.view(N, 1, 9, 8, 8, H, W)
        mask = torch.softmax(mask, dim=2)

        up_flow = F.unfold(8 * flow, [3, 3], padding=1)
        up_flow = up_flow.view(N, 2, 9, 1, 1, H, W)

        up_flow = torch.einsum('bdn..., bdn...->bd...', mask, up_flow)
        up_flow = up_flow.permute(0, 1, 4, 2, 5, 3)
        return up_flow.reshape(N, 2, 8 * H, 8 * W)

    def compute_flow(self, image, ctxt, corr_fn, flow_init=None, return_last_flow_only=False):

        net, inp = torch.split(ctxt, [self.hidden_dim, self.context_dim], dim=1)
        net = torch.tanh(net)
        inp = torch.relu(inp)

        coords0, coords1 = self.initialize_flow(image, ctxt)
        flow = self.flow_head(net)
        weight = self.upsample_weight(net)
        flow_up = self.upsample_flow(flow, weight)
        coords1 = coords1 + flow
        flow_predictions = []
        flow_predictions.append(flow_up)
        for _ in range(self.iters-1):
            coords1 = coords1.detach()
            corr = corr_fn(coords1)  # index correlation volume

            flow = coords1 - coords0
            with autocast(enabled=self.args.mixed_precision):
                net, up_mask, delta_flow = self.update_block(net, inp, corr, flow)

            # F(t+1) = F(t) + \Delta(t)
            coords1 = coords1 + delta_flow
            flow = coords1 - coords0

            # upsample predictions
            if up_mask is None:
                flow_up = upflow8(flow, mode=self.args.upsampling_mode)
            else:
                flow_up = self.upsample_flow(flow, up_mask)

            flow_predictions.append(flow_up)

        if return_last_flow_only:
            return flow_up

        flow_predictions.reverse()
        return flow_predictions

    def expand_tensor(self, tensor):
        # 获取输入张量的维度信息
        batch, _, _, h, w = tensor.size()
        # 分别提取第一张图片和第二张图片
        first_image = tensor[:, 0, :, :, :]  # 形状为 (batch, 3, h, w)
        second_image = tensor[:, 1, :, :, :]  # 形状为 (batch, 3, h, w)

        # 对于第一张图片，拼接第二张图片的通道
        expanded_first = torch.cat([first_image, second_image], dim=1)  # 形状为 (batch, 6, h, w)
        # 对于第二张图片，拼接第一张图片的通道
        expanded_second = torch.cat([second_image, first_image], dim=1)  # 形状为 (batch, 6, h, w)

        # 在第二个维度上拼接两张扩展后的图片
        result = torch.stack([expanded_first, expanded_second], dim=1)  # 形状为 (batch, 2, 6, h, w)
        return result

    def forward(self, images, flow_init=None, return_last_flow_only=False, fwd_bwd=True, suffix=''):
        """ Estimate optical flow between pair of frames """
        outputs = {}

        dims = images.size()

        images_norm = (2 * (images / 255.0) - 1.0).contiguous()

        # run the feature network
        with autocast(enabled=self.args.mixed_precision):
            fmaps = self.fnet(images_norm.flatten(end_dim=-4)).unflatten(dim=0, sizes=dims[:2])

        corrs_fn = CorrBlock_fb(fmaps[:, 0], fmaps[:, 1], radius=self.args.corr_radius, fwd_bwd=fwd_bwd)

        images_norm = self.expand_tensor(images_norm).contiguous()
        images_norm_flatten = images_norm.flatten(end_dim=-4)

        if fwd_bwd:
            with autocast(enabled=self.args.mixed_precision):
                ctxts = self.cnet(images_norm_flatten)

            flows = self.compute_flow(images_norm_flatten, ctxts, corrs_fn, return_last_flow_only=return_last_flow_only)

            if return_last_flow_only:
                outputs['flows' + suffix] = flows.unflatten(dim=0, sizes=dims[:2])
            else:
                outputs['flows' + suffix] = torch.stack(flows, dim=-4).unflatten(dim=0, sizes=dims[:2])

        else:
            images_norm1 = images_norm[:, 0]
            with autocast(enabled=self.args.mixed_precision):
                ctxt1 = self.cnet(images_norm1)
                if suffix == '_stud':
                    outputs['flow_f' + suffix] = torch.stack(
                        self.compute_flow(images_norm1, ctxt1, corrs_fn, flow_init=flow_init,
                                          return_last_flow_only=False), dim=-4)
                else:
                    outputs['flow_f' + suffix] = self.compute_flow(images_norm1, ctxt1, corrs_fn, flow_init=flow_init,
                                                                   return_last_flow_only=True)
        return outputs