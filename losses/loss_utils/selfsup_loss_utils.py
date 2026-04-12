import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from functools import partial
from enum import Enum

from utils.distances import robust_l1

def charbonnier(x, y, eps=0.01, q=0.4):
  """The so-called robust loss used by DDFlow."""
  return (robust_l1(x, y) + eps) ** q

def robust_l1(x, y):
  """Robust L1 metric."""
  return ((x - y)**2 + 0.001**2)**0.5

def huber_charbonnier(x, y, eps=1., q=0.4):
  """Home made mix between Charbonnier  and Huber loss"""
  return ((x - y)**2 + eps)**0.2


class Distances(Enum):
    L1 = 'l1'
    CHARBONNIER = 'charbonnier'
    HUBER = 'huber'
    CHARBONNIER_HUBER = 'huber_charbonnier'


class SelfSupLoss(nn.Module):
    def __init__(self, args):
        super().__init__()
        self.args = args
        self.sequence_weights = args.sequence_weight ** torch.arange(args.iters, dtype=torch.float, device=torch.device('cuda:'+str(args.gpu))).view(1, 1, args.iters)
        self.selfsup_loss = self.selfsup_loss_sequence_flows
        if args.selfsup_distance == 'l1':
            self.distance = robust_l1
        elif args.selfsup_distance == 'charbonnier':
            self.distance = charbonnier
        elif args.selfsup_distance == 'huber':
            self.distance = partial(F.huber_loss, reduction='none')
        elif args.selfsup_distance == 'huber_charbonnier':
            self.distance = huber_charbonnier

    def apply_warp_to_flow(self, warping_list, flow):

        batch, _, _, _ = warping_list.shape
        _, h, w, _ = flow.shape

        warping_list = warping_list.reshape(batch, -1, 4)

        # 获取 h, w 索引和 u, v 值
        h_indices = warping_list[:, :, 1].long()  # h 索引
        w_indices = warping_list[:, :, 0].long()  # w 索引
        u_values = warping_list[:, :, 2]  # u 值
        v_values = warping_list[:, :, 3]  # v 值

        valid_mask = (h_indices >= 0) & (h_indices < h) & (w_indices >= 0) & (w_indices < w)

        for b in range(batch):
            # 获取当前 batch 的合法掩码
            batch_valid_mask = valid_mask[b]
            # 筛选出当前 batch 的合法索引和值
            batch_h_indices = h_indices[b][batch_valid_mask]
            batch_w_indices = w_indices[b][batch_valid_mask]
            batch_u_values = u_values[b][batch_valid_mask]
            batch_v_values = v_values[b][batch_valid_mask]

            # 并行赋值
            flow[b, batch_h_indices, batch_w_indices, 0] = batch_u_values
            flow[b, batch_h_indices, batch_w_indices, 1] = batch_v_values

        return flow

    def generate_inverse_gaussian(self, flow):
        # 获取 flow 的最后两个维度的尺寸
        h, w = flow.shape[-2:]
        # 创建坐标网格
        x = np.linspace(-1, 1, w)
        y = np.linspace(-1, 1, h)
        X, Y = np.meshgrid(x, y)

        # 定义高斯函数的标准差
        sigma = 0.8
        # 计算高斯函数的反函数
        inverse_gaussian = 1 / (np.exp(-(X ** 2 + Y ** 2) / (2 * sigma ** 2)))

        # 将 numpy 数组转换为 torch 张量
        inverse_gaussian_tensor = torch.from_numpy(inverse_gaussian).float()

        # 通过 unsqueeze 增加维度以匹配 flow 的维度
        num_unsqueezes = len(flow.shape) - 2
        for _ in range(num_unsqueezes):
            inverse_gaussian_tensor = inverse_gaussian_tensor.unsqueeze(0)

        # 停止梯度更新
        inverse_gaussian_tensor = inverse_gaussian_tensor.detach()
        # 移动到与输入 flow 相同的设备上
        inverse_gaussian_tensor = inverse_gaussian_tensor.to(flow.device)

        return inverse_gaussian_tensor

    def selfsup_transform_flow(self, x):
        dims = x.size()
        x = x.view(-1, *dims[-3:])
        H, W = dims[-2], dims[-1]
        x = x[..., 64:-64, 64:-64]
        _, _, H_down, W_down = x.size()
        x_up = F.interpolate(x, (H, W), mode='bilinear', align_corners=True)
        x_up[:, 0] *= W / W_down
        x_up[:, 1] *= H / H_down
        return x_up.unflatten(dim=0, sizes=dims[:-3])
    
    def selfsup_loss_sequence_flows(self, flows_stud, flows_teacher, masks_eraser, weights=1.):
        flows_teacher = self.selfsup_transform_flow(flows_teacher)
        flows_teacher = flows_teacher.unsqueeze(2)
        gaussian = self.generate_inverse_gaussian(flows_teacher)
        masks_eraser = masks_eraser.unsqueeze(2)
        #masks_eraser = masks_eraser * gaussian
        selfsup_loss = (self.distance(flows_teacher, flows_stud) * masks_eraser * weights).sum((-1, -2, -3)) / (masks_eraser.sum((-1, -2, -3)) + 1e-6)
        return ((selfsup_loss * self.sequence_weights).sum(-1)).mean()

    def selfsup_loss_sequence_flows_affine(self, flows_stud, flows_teacher, masks_eraser, weights=1.):
        flows_teacher = self.selfsup_transform_flow(flows_teacher)
        flows_teacher = flows_teacher.unsqueeze(1)
        masks_eraser = masks_eraser[:, 0, :, :, :]
        masks_eraser = masks_eraser.unsqueeze(1)
        selfsup_loss = (self.distance(flows_teacher, flows_stud) * weights).sum((-1, -2, -3))/(masks_eraser.sum((-1, -2, -3)) + 1e-6)
        return ((selfsup_loss * self.sequence_weights).sum(-1)).mean()
    
    def selfsup_loss_last_flow(self, flows_stud, flows_teacher, masks_eraser, weights=1.):
        flows_teacher = self.selfsup_transform_flow(flows_teacher)
        selfsup_loss = (self.distance(flows_teacher, flows_stud[..., 0, :, :, :]) * masks_eraser).sum((-1, -2, -3)) / (masks_eraser.sum((-1, -2, -3)) + 1e-6)
        return selfsup_loss.mean()

    def forward(self, flows_stud, flows_teacher, masks_eraser, total_step, weights=1, warping=None):
        if warping!=None:
            with torch.no_grad():
                flows_teacher=self.apply_warp_to_flow(warping, flows_teacher)
            return self.selfsup_loss_sequence_flows_affine(flows_stud, flows_teacher, masks_eraser, weights)
        else:
            return self.selfsup_loss_sequence_flows(flows_stud, flows_teacher, masks_eraser, weights)
