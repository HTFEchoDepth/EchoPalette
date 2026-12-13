"""Checkpoint-compatible audio-only networks. See docs/provenance.md."""
import torch
from torch import nn
import torch.nn.functional as F
from simple_audio import SimpleAudioDepthNet
from metrics import prediction_native_meters


class EchoNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.net_audio = SimpleAudioDepthNet(8, [2, 256, 256], 512)

    def forward(self, x):
        d, _ = self.net_audio(x)
        return F.interpolate(d * 30.0, size=(256, 256), mode="bilinear", align_corners=False)


class Skip(nn.Module):
    """Build inside out to preserve initialization order and state keys."""

    def __init__(self, channels, hidden, nested=None, outer=False):
        super().__init__()
        self.outer = outer
        down = nn.Conv2d(2 if outer else channels, hidden, 4, 2, 1, bias=False)
        up = nn.ConvTranspose2d(
            hidden if nested is None else 2 * hidden, channels, 4, 2, 1, bias=outer
        )
        if outer:
            layers = [down, nested, nn.ReLU(True), up, nn.Sigmoid()]
        else:
            layers = [nn.LeakyReLU(0.2, True), down]
            if nested is not None:
                layers.extend([nn.BatchNorm2d(hidden), nested])
            layers.extend([nn.ReLU(True), up, nn.BatchNorm2d(channels)])
        self.model = nn.Sequential(*layers)

    def forward(self, x):
        if self.outer:
            return self.model(x)
        return torch.cat((x, self.model(x)), dim=1)


class BatNet(nn.Module):
    def __init__(self):
        super().__init__()
        child = None
        for c, h in [(512, 512)] * 4 + [(256, 512), (128, 256), (64, 128)]:
            child = Skip(c, h, child)
        self.model = Skip(1, 64, child, outer=True)

    def forward(self, x):
        return self.model(x)


class Attention(nn.Module):
    def __init__(self, width):
        super().__init__()
        k = 3 if width == 64 else 5
        self.conv1 = nn.Conv1d(1, 1, k, padding=k // 2, bias=False)

    def forward(self, x):
        v = F.adaptive_avg_pool2d(x, 1).flatten(2).transpose(1, 2)
        return torch.sigmoid(self.conv1(v).transpose(1, 2).unsqueeze(3))


class Residual(nn.Module):
    def __init__(self, a, b):
        super().__init__()

        def pair(cin, cout, k):
            return [nn.Conv2d(cin, cout, k, padding=k // 2, bias=False), nn.BatchNorm2d(cout)]

        self.residual_function = nn.Sequential(*pair(a, b, 3), nn.ReLU(True), *pair(b, b, 3))
        self.channel = Attention(b)
        self.shortcut = nn.Sequential(*pair(a, b, 1)) if a != b else nn.Identity()

    def forward(self, x):
        z = self.residual_function(x)
        return F.relu(z * self.channel(z) + self.shortcut(x))


class Context(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.core = nn.ModuleDict({"conv": nn.Conv2d(c, c, 1), "atrous_block1": nn.Conv2d(c, c, 1)})
        for r in [6, 12, 18]:
            self.core["atrous_block" + str(r)] = nn.Conv2d(c, c, 3, padding=r, dilation=r)
        self.core["conv_1x1_output"] = nn.Conv2d(5 * c, c, 1)

    def forward(self, x):
        pooled = self.core["conv"](F.adaptive_avg_pool2d(x, 1))
        features = [F.interpolate(pooled, x.shape[-2:], mode="bilinear", align_corners=False)]
        features.extend(self.core["atrous_block" + str(r)](x) for r in [1, 6, 12, 18])
        return self.core["conv_1x1_output"](torch.cat(features, 1))


class Fusion(nn.Module):
    def __init__(self):
        super().__init__()
        self.convs = nn.ModuleList(nn.Conv2d(32, 32, 3, padding=1) for _ in range(5))

    def forward(self, levels, target):
        shape = levels[target].shape[-2:]
        z = torch.ones_like(levels[target])
        for i, (v, conv) in enumerate(zip(levels, self.convs)):
            if i < target:
                v = F.adaptive_avg_pool2d(v, shape)
            elif i > target:
                v = F.interpolate(v, shape, mode="bilinear", align_corners=True)
            z = z * conv(v)
        return z


class AHMF(nn.Module):
    def __init__(self):
        super().__init__()

        def stem(cin):
            return nn.Sequential(nn.Conv2d(cin, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU())

        self.conv0_0 = nn.Sequential()
        self.conv0_0.add_module("first", stem(2))
        self.conv0_0.add_module("second", stem(32))
        widths = [32, 64, 128, 256, 512]
        for i, n in enumerate([3, 4, 6, 3], 1):
            b = widths[i]
            layer = nn.Sequential(*(Residual(widths[i - 1] if j == 0 else b, b) for j in range(n)))
            self.add_module(f"conv{i}_0", layer)
        self.multi_scale_cores = nn.ModuleList(Context(c) for c in widths[:-1])
        for i in range(1, 6):
            self.add_module(f"sdi_{i}", Fusion())
        for i, c in enumerate(widths, 1):
            proj = nn.Sequential()
            proj.add_module("conv", nn.Conv2d(c, 32, 1, bias=False))
            proj.add_module("bn", nn.BatchNorm2d(32))
            self.add_module(f"Translayer_{i}", proj)
        for i in range(2, 6):
            self.add_module(f"deconv{i}", nn.ConvTranspose2d(32, 32, 4, 2, 1, bias=False))
        self.seg_outs = nn.ModuleList(nn.Conv2d(32, 1, 1) for _ in widths)

    def forward(self, x):
        levels = []
        for i in range(5):
            x = getattr(self, f"conv{i}_0")(F.max_pool2d(x, 2) if i else x)
            if i < 4:
                x = self.multi_scale_cores[i](x)
            levels.append(x)
        for i in reversed(range(5)):
            levels[i] = getattr(self, f"Translayer_{i+1}")(levels[i])
        skip = [getattr(self, f"sdi_{i+1}")(levels, i) for i in (3, 2, 1, 0)]
        z = levels[4]
        maps = [self.seg_outs[0](z)]
        for j, v in enumerate(skip, 1):
            z = getattr(self, f"deconv{j+1}")(z) + v
            maps.append(self.seg_outs[j](z))
        return F.interpolate(maps[-1], scale_factor=1.0, mode="bilinear", align_corners=False)


def initialize(layer):
    if isinstance(layer, (nn.Conv1d, nn.Conv2d, nn.ConvTranspose2d, nn.Linear, nn.BatchNorm2d)):
        nn.init.normal_(layer.weight, float(isinstance(layer, nn.BatchNorm2d)), 0.02)
        if layer.bias is not None:
            nn.init.zeros_(layer.bias)


def build_model(name):
    return {"echonet": EchoNet, "batnet": BatNet, "ahmf": AHMF}[name]().apply(initialize)


def forward_meters(net, x, name):
    return prediction_native_meters(net(x), name != "echonet")
