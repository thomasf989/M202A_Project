"""Convert the supplied RoomLocate ALIKED and LightGlue weights for fixed-size iOS inference."""
import argparse
from pathlib import Path
import sys
import types

import coremltools as ct
import torch
import torch.nn.functional as F

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("desktop", type=Path)
parser.add_argument("output", type=Path)
args = parser.parse_args()
sys.path.insert(0, str(args.desktop))
from wifi_localization._vendor.lightglue import ALIKED, LightGlue
from wifi_localization._vendor.lightglue.aliked import DeformableConv2d

W, H, N = 512, 384, 256


def deform(layer, x):
    # Equivalent torchvision deform_conv2d using nine bilinear Core ML resamples.
    h, w = int(x.shape[2]), int(x.shape[3])
    offsets = layer.offset_conv(x).clamp(-max(h, w) / 4, max(h, w) / 4)
    assert not layer.mask
    y, u = torch.meshgrid(torch.arange(h), torch.arange(w), indexing="ij")
    terms = []
    for i in range(9):
        gx = (u + i % 3 - 1 + offsets[:, 2*i+1]) * (2 / (w-1)) - 1
        gy = (y + i // 3 - 1 + offsets[:, 2*i]) * (2 / (h-1)) - 1
        sample = F.grid_sample(x, torch.stack((gx, gy), -1), align_corners=True)
        weight = layer.regular_conv.weight[:, :, i//3, i%3, None, None]
        terms.append(F.conv2d(sample, weight))
    return sum(terms)


class Extract(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.net = ALIKED(max_num_keypoints=N)
        for block in self.net.modules():
            if isinstance(block, DeformableConv2d):
                block.forward = types.MethodType(deform, block)

    def forward(self, rgb):
        fmap, score = self.net.extract_dense_map(rgb)
        maxima = F.max_pool2d(score, 5, 1, 2)
        peaks = torch.where(score == maxima, score, 0.)[:,:,4:-4,4:-4]
        _, idx = peaks.flatten().topk(N)
        rows = torch.floor(idx.float() / (W-8))
        xy = torch.stack((idx.float() - rows*(W-8) + 4, rows + 4), 1)
        scale = rgb.new_tensor([W-1, H-1])
        head = self.net.desc_head
        k, npos = head.kernel_size, head.n_pos
        axis = torch.arange(k, dtype=xy.dtype)
        dy, dx = torch.meshgrid(axis, axis, indexing="ij")
        corner = torch.floor(xy - k/2 + 1)
        grid = corner[:, None, None, :] + torch.stack((dx, dy), -1)
        patches = F.grid_sample(fmap, (grid*2/scale-1).reshape(1,N*k,k,2), align_corners=True)
        patches = patches.reshape(128,N,k,k).permute(1,0,2,3)
        offset = head.offset_conv(patches).reshape(N,2,npos).transpose(1,2).clamp(-128.,128.)
        grid = ((xy[:,None,:]+offset)*2/scale-1).reshape(1,N,npos,2)
        sampled = F.grid_sample(fmap, grid, align_corners=True).permute(2,1,3,0)
        features = F.selu(head.sf_conv(sampled)).squeeze(-1)
        desc = F.normalize(torch.einsum("ncp,pcd->nd",features,head.agg_weights),dim=-1)
        return xy, desc


class Match(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.net = LightGlue(features="aliked", flash=False)

    def forward(self, qxy, rxy, qdesc, rdesc):
        net = self.net
        e0, e1 = net.posenc(qxy), net.posenc(rxy)
        a, b = net.input_proj(qdesc), net.input_proj(rdesc)
        for block in net.transformers:
            a, b = block(a, b, e0, e1)
        assign = net.log_assignment[-1]
        pa, pb = assign.final_proj(a), assign.final_proj(b)
        sim = pa @ pb.transpose(-1,-2) / (pa.shape[-1] ** .5)
        return (sim.log_softmax(-1) + sim.log_softmax(-2)
                + torch.log(torch.sigmoid(assign.matchability(a)))
                + torch.log(torch.sigmoid(assign.matchability(b))).transpose(-1,-2))


def convert(name, module, shapes, outputs):
    args.output.mkdir(exist_ok=True, parents=True)
    tensors = [torch.rand(shape) for shape in shapes.values()]
    with torch.no_grad():
        trace = torch.jit.trace(module.eval(), tuple(tensors), check_trace=False)
        model = ct.convert(trace, inputs=[ct.TensorType(name=k,shape=v) for k,v in shapes.items()],
                           outputs=[ct.TensorType(name=n) for n in outputs],
                           compute_precision=ct.precision.FLOAT32, minimum_deployment_target=ct.target.iOS16, skip_model_load=True)
    model.save(str(args.output / (name + ".mlpackage")))


convert("RoomMatch", Match(), dict(qxy=(1,N,2),rxy=(1,N,2),qdesc=(1,N,128),rdesc=(1,N,128)), ["scores"])
convert("RoomExtract", Extract(), dict(rgb=(1,3,H,W)), ["xy","desc"])
