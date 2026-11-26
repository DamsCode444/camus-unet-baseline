"""Plain table-defined CAMUS U-Net 1: independent decoders, nearest upsampling."""
import torch
from torch import nn
from torch.nn import functional as F


def double_conv(in_channels, out_channels):
    return nn.Sequential(nn.Conv2d(in_channels, out_channels, 3, padding=1),
                         nn.ReLU(inplace=True),
                         nn.Conv2d(out_channels, out_channels, 3, padding=1),
                         nn.ReLU(inplace=True))


class CamusUnet1(nn.Module):
    """Six encoder levels and five independent decoder levels from Table I."""
    def __init__(self, num_classes=4):
        super().__init__()
        widths = [32, 32, 64, 128, 128, 128]
        self.encoder = nn.ModuleList()
        previous = 1
        for width in widths:
            self.encoder.append(double_conv(previous, width))
            previous = width
        self.pool = nn.MaxPool2d(2)
        self.decoder = nn.ModuleList()
        for skip_width, width in zip(reversed(widths[:-1]), [128,128,64,32,16]):
            self.decoder.append(double_conv(previous + skip_width, width))
            previous = width
        self.output = nn.Conv2d(previous, num_classes, 1)

    def forward(self, image):
        if image.ndim != 4 or image.shape[1] != 1:
            raise ValueError("Expected N,1,H,W grayscale tensors")
        if image.shape[-2] % 32 or image.shape[-1] % 32:
            raise ValueError("Image dimensions must be divisible by 32")
        skips = []
        x = image
        for i, block in enumerate(self.encoder):
            if i: x = self.pool(x)
            x = block(x)
            skips.append(x)
        for block, skip in zip(self.decoder, reversed(skips[:-1])):
            x = F.interpolate(x, scale_factor=2, mode="nearest")
            x = block(torch.cat([skip, x], dim=1))
        return self.output(x)


def create_model(name="camus_unet1_table"):
    if name != "camus_unet1_table":
        raise ValueError("The initial baseline supports only the reviewed table-defined U-Net 1")
    return CamusUnet1()
