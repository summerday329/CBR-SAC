import numpy as np
import torch
import torch.nn as nn


def standardize_windows(X: np.ndarray, eps: float = 1e-6) -> np.ndarray:

    mean = X.mean(axis=1, keepdims=True)
    std = X.std(axis=1, keepdims=True)
    X_norm = (X - mean) / (std + eps)
    return X_norm[:, np.newaxis, :].astype(np.float32)


class ResBlock1D(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, kernel_size: int = 5, stride: int = 2):
        super().__init__()
        padding = kernel_size // 2
        self.conv1 = nn.Conv1d(in_ch, out_ch, kernel_size, stride=stride, padding=padding, bias=False)
        self.bn1 = nn.BatchNorm1d(out_ch)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv1d(out_ch, out_ch, kernel_size, stride=1, padding=padding, bias=False)
        self.bn2 = nn.BatchNorm1d(out_ch)

        if stride != 1 or in_ch != out_ch:
            self.shortcut = nn.Sequential(
                nn.Conv1d(in_ch, out_ch, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm1d(out_ch),
            )
        else:
            self.shortcut = nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out = self.relu(out + self.shortcut(x))
        return out


class EdgeResNet1D(nn.Module):


    def __init__(self, num_classes: int = 3, feat_dim: int = 256):
        super().__init__()
        self.feat_dim = feat_dim
        self.num_classes = num_classes


        self.stem = nn.Sequential(
            nn.Conv1d(1, 32, kernel_size=64, stride=4, padding=30, bias=False),
            nn.BatchNorm1d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(kernel_size=2, stride=2),
        )

        self.layer1 = ResBlock1D(32, 64, kernel_size=7, stride=2)
        self.layer2 = ResBlock1D(64, 128, kernel_size=5, stride=2)
        self.layer3 = ResBlock1D(128, feat_dim, kernel_size=3, stride=2)

        self.gap = nn.AdaptiveAvgPool1d(1)
        self.fc = nn.Linear(feat_dim, num_classes)

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        feat = self.gap(x).flatten(1)
        return feat

    def forward(self, x: torch.Tensor, return_features: bool = False):
        feat = self.forward_features(x)
        logits = self.fc(feat)
        if return_features:
            return logits, feat
        return logits
