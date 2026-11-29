"""The three architectures compared in the project. All are trained from scratch.

1. BaselineCNN       - 3 convolution blocks + small fully connected head.
2. SmallResNet       - ResNet-18 layout (4 stages x 2 basic blocks) at half width.
3. MobileNetV3-small - torchvision implementation, weights=None (no pretraining).

This file is copied into app/ for deployment, so it must only depend on torch
and torchvision.
"""
import torch
import torch.nn as nn
from torchvision.models import mobilenet_v3_small


class BaselineCNN(nn.Module):
    """Each block: 3x3 conv -> batch norm -> ReLU -> 2x2 max pool.
    128x128x3 -> 64x64x32 -> 32x32x64 -> 16x16x128 -> pooled to 4x4x128
    -> FC 256 -> dropout 0.5 -> FC 3 (logits)."""

    def __init__(self, num_classes=3):
        super().__init__()

        def block(c_in, c_out):
            return nn.Sequential(
                nn.Conv2d(c_in, c_out, 3, padding=1, bias=False),
                nn.BatchNorm2d(c_out),
                nn.ReLU(inplace=True),
                nn.MaxPool2d(2),
            )

        self.features = nn.Sequential(block(3, 32), block(32, 64), block(64, 128))
        self.pool = nn.AdaptiveAvgPool2d(4)
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128 * 4 * 4, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(256, num_classes),
        )

    def forward(self, x):
        return self.classifier(self.pool(self.features(x)))


class BasicBlock(nn.Module):
    """Two 3x3 convs with a skip connection: out = ReLU(F(x) + shortcut(x)).
    The shortcut is the identity, or a 1x1 conv when the shape changes."""

    def __init__(self, c_in, c_out, stride=1):
        super().__init__()
        self.conv1 = nn.Conv2d(c_in, c_out, 3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(c_out)
        self.conv2 = nn.Conv2d(c_out, c_out, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(c_out)
        self.relu = nn.ReLU(inplace=True)
        self.shortcut = nn.Identity()
        if stride != 1 or c_in != c_out:
            self.shortcut = nn.Sequential(
                nn.Conv2d(c_in, c_out, 1, stride=stride, bias=False), nn.BatchNorm2d(c_out)
            )

    def forward(self, x):
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        return self.relu(out + self.shortcut(x))


class SmallResNet(nn.Module):
    """Stem: 3x3 conv stride 2 (128 -> 64). Stages of widths 32/64/128/256 with
    strides 1/2/2/2 (64 -> 64 -> 32 -> 16 -> 8), 2 basic blocks each = 16 conv
    layers + stem + FC, i.e. 18 weighted layers like ResNet-18."""

    def __init__(self, num_classes=3, widths=(32, 64, 128, 256), blocks=(2, 2, 2, 2)):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(3, widths[0], 3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(widths[0]),
            nn.ReLU(inplace=True),
        )
        layers, c_in = [], widths[0]
        for i, (w, n) in enumerate(zip(widths, blocks)):
            stride = 1 if i == 0 else 2
            stage = [BasicBlock(c_in, w, stride)] + [BasicBlock(w, w) for _ in range(n - 1)]
            layers.append(nn.Sequential(*stage))
            c_in = w
        self.layer1, self.layer2, self.layer3, self.layer4 = layers
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Linear(c_in, num_classes)
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")

    def forward(self, x):
        x = self.stem(x)
        x = self.layer4(self.layer3(self.layer2(self.layer1(x))))
        return self.fc(torch.flatten(self.pool(x), 1))


def build_model(name, num_classes=3):
    if name == "baseline":
        return BaselineCNN(num_classes)
    if name == "resnet":
        return SmallResNet(num_classes)
    if name == "mobilenet":
        # weights=None -> random initialisation, trained from scratch.
        model = mobilenet_v3_small(weights=None, num_classes=num_classes)
        # torchvision sets BatchNorm momentum to 0.01 (tuned for long ImageNet
        # training). With only ~49 steps per epoch here, the running mean/var
        # were still near their initial values when early stopping ended
        # training, so in eval mode the model predicted one class for every image.
        # 0.1 is PyTorch's default and lets the running statistics catch up.
        # This changes no learnable parameter (still 1,520,931).
        for m in model.modules():
            if isinstance(m, nn.BatchNorm2d):
                m.momentum = 0.1
        return model
    raise ValueError(f"Unknown model: {name}")


def gradcam_layer(model, name):
    """Last convolutional feature map of each model, used for Grad-CAM."""
    if name == "baseline":
        return model.features[-1]
    if name == "resnet":
        return model.layer4
    if name == "mobilenet":
        return model.features
    raise ValueError(name)


MODEL_DISPLAY_NAMES = {
    "baseline": "Baseline CNN",
    "resnet": "Small ResNet",
    "mobilenet": "MobileNetV3-small",
}
