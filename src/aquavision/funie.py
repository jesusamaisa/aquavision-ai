"""Convert the pretrained FUnIE-GAN generator to ONNX.

Architecture and weights: Islam et al., "Fast Underwater Image Enhancement for Improved Visual
Perception", 2020, https://github.com/xahidbuffon/FUnIE-GAN (MIT licence). The module and
attribute names below follow the original so that the published weights can be loaded.
"""

import hashlib
import urllib.request
from pathlib import Path

import numpy as np
import torch
from torch import nn

from aquavision.enhance import Enhancer, funie_input, funie_output

URL = (
    "https://raw.githubusercontent.com/xahidbuffon/FUnIE-GAN/master/"
    "PyTorch/models/funie_generator.pth"
)
SHA256 = "e4fcb50e03868f1683c244b1c125def30df335ec43d9bb001b8700c03b8f2bd6"


class _Down(nn.Module):
    def __init__(self, inputs: int, outputs: int, normalise: bool = True) -> None:
        super().__init__()
        layers = [nn.Conv2d(inputs, outputs, 4, 2, 1, bias=False)]
        if normalise:
            layers.append(nn.BatchNorm2d(outputs, momentum=0.8))
        self.model = nn.Sequential(*layers, nn.LeakyReLU(0.2))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.model(x)


class _Up(nn.Module):
    def __init__(self, inputs: int, outputs: int) -> None:
        super().__init__()
        self.model = nn.Sequential(
            nn.ConvTranspose2d(inputs, outputs, 4, 2, 1, bias=False),
            nn.BatchNorm2d(outputs, momentum=0.8),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        return torch.cat((self.model(x), skip), 1)


class Generator(nn.Module):
    """Five-level U-Net that maps an image in ``[-1, 1]`` to its enhanced version."""

    def __init__(self) -> None:
        """Create the layers with the names used in the published weights."""
        super().__init__()
        self.down1 = _Down(3, 32, normalise=False)
        self.down2 = _Down(32, 128)
        self.down3 = _Down(128, 256)
        self.down4 = _Down(256, 256)
        self.down5 = _Down(256, 256, normalise=False)
        self.up1 = _Up(256, 256)
        self.up2 = _Up(512, 256)
        self.up3 = _Up(512, 128)
        self.up4 = _Up(256, 32)
        self.final = nn.Sequential(
            nn.Upsample(scale_factor=2),
            nn.ZeroPad2d((1, 0, 1, 0)),
            nn.Conv2d(64, 3, 4, padding=1),
            nn.Tanh(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Enhance a batch of RGB images."""
        d1 = self.down1(x)
        d2 = self.down2(d1)
        d3 = self.down3(d2)
        d4 = self.down4(d3)
        d5 = self.down5(d4)
        up = self.up3(self.up2(self.up1(d5, d4), d3), d2)
        return self.final(self.up4(up, d1))


def load_generator(folder: Path) -> Generator:
    """Download the weights once, check their hash and load them."""
    source = folder / "pretrained" / "funie_generator.pth"
    if not source.exists():
        source.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(URL, source)
    if hashlib.sha256(source.read_bytes()).hexdigest() != SHA256:
        raise ValueError(f"{source} does not have the expected content")
    model = Generator()
    # weights_only refuses pickled code, which matters for files published by third parties.
    model.load_state_dict(torch.load(source, map_location="cpu", weights_only=True))
    return model.eval()


def gpu_enhancer(folder: Path) -> Enhancer:
    """Return the same enhancement as ``enhance.funie_gan`` on the GPU, for building datasets."""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = load_generator(folder).to(device)

    @torch.inference_mode()
    def enhance(image: np.ndarray) -> np.ndarray:
        output = model(torch.from_numpy(funie_input(image)).to(device))[0].cpu().numpy()
        return funie_output(output, *image.shape[:2])

    return enhance


def export_generator(folder: Path) -> Path:
    """Write the generator as ``funie_gan.onnx``."""
    model = load_generator(folder)
    target = folder / "funie_gan.onnx"
    torch.onnx.export(
        model,
        (torch.zeros(1, 3, 544, 960),),
        str(target),
        input_names=["image"],
        output_names=["enhanced"],
        opset_version=17,
        dynamo=False,
    )
    return target
