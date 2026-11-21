"""BetaChess neural network architecture — AlphaZero-style residual net.

All classes accept explicit constructor parameters. When omitted, they
fall back to values from config.load_config() (which reads settings.json).
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from encoding import MOVE_REPRESENTATION_SIZE


def _get_model_defaults():
    """Lazy-load architecture defaults from the cached config."""
    from config import load_config

    cfg = load_config()
    t = cfg.training
    return {
        "input_channels": t.input_channels,
        "conv_channels": t.conv_channels,
        "se_channels": t.se_channels,
        "policy_channels": t.policy_channels,
        "value_fc_size": t.value_fc_size,
        "moves_left_fc_size": t.moves_left_fc_size,
        "num_residual_blocks": t.num_residual_blocks,
    }


class SqueezeExcitation(nn.Module):
    def __init__(self, channels, se_channels):
        super().__init__()
        self.fc1 = nn.Linear(channels, se_channels)
        self.fc2 = nn.Linear(se_channels, channels * 2)

    def forward(self, x):
        pooled = x.mean(dim=(2, 3))
        se = F.relu(self.fc1(pooled))
        scale, bias = self.fc2(se).chunk(2, dim=1)
        scale = torch.sigmoid(scale).view(-1, x.size(1), 1, 1)
        bias = bias.view(-1, x.size(1), 1, 1)
        return (scale * x) + bias


class ConvBlock(nn.Module):
    def __init__(self, input_channels=None, conv_channels=None):
        super().__init__()
        if input_channels is None or conv_channels is None:
            d = _get_model_defaults()
        in_ch = input_channels if input_channels is not None else d["input_channels"]
        conv_ch = conv_channels if conv_channels is not None else d["conv_channels"]
        self._in_ch = in_ch
        self.conv = nn.Conv2d(in_ch, conv_ch, 3, stride=1, padding=1)
        self.bn = nn.BatchNorm2d(conv_ch)

    def forward(self, x):
        # Fail loud on a layout mismatch. A (N, 8, 8, C) HWC tensor would
        # otherwise be silently reshaped into garbage by the view below.
        if x.dim() != 4 or x.shape[1] != self._in_ch:
            raise ValueError(
                f"ConvBlock expects (N, {self._in_ch}, 8, 8) CHW input, got {tuple(x.shape)}"
            )
        x = x.view(-1, self._in_ch, 8, 8)
        return F.relu(self.bn(self.conv(x)))


class ResBlock(nn.Module):
    def __init__(self, channels, se_channels=None):
        super().__init__()
        if se_channels is None:
            d = _get_model_defaults()
            se_ch = d["se_channels"]
        else:
            se_ch = se_channels
        self.conv1 = nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(channels)
        self.conv2 = nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(channels)
        self.drop = nn.Dropout2d(0.15)
        self.se = SqueezeExcitation(channels, se_ch) if se_ch > 0 else nn.Identity()

    def forward(self, x):
        residual = x
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out = self.drop(out)
        out = self.se(out)
        out = out + residual
        return F.relu(out)


class OutBlock(nn.Module):
    def __init__(self, conv_channels=None, policy_channels=None, value_fc_size=None, moves_left_fc_size=None):
        super().__init__()
        if any(v is None for v in (conv_channels, policy_channels, value_fc_size, moves_left_fc_size)):
            d = _get_model_defaults()
        conv_ch = conv_channels if conv_channels is not None else d["conv_channels"]
        pol_ch = policy_channels if policy_channels is not None else d["policy_channels"]
        v_fc = value_fc_size if value_fc_size is not None else d["value_fc_size"]
        ml_fc = moves_left_fc_size if moves_left_fc_size is not None else d["moves_left_fc_size"]

        self.policy_conv1 = nn.Conv2d(conv_ch, pol_ch, kernel_size=3, padding=1)
        self.policy_bn1 = nn.BatchNorm2d(pol_ch)
        self.policy_drop = nn.Dropout2d(0.1)
        self.policy_conv2 = nn.Conv2d(pol_ch, 73, kernel_size=1)

        self.value_conv = nn.Conv2d(conv_ch, 32, kernel_size=1)
        self.value_bn = nn.BatchNorm2d(32)
        self.value_fc1 = nn.Linear(32 * 8 * 8, v_fc)
        self.value_drop = nn.Dropout(0.1)
        self.value_fc2 = nn.Linear(v_fc, 3)

        self.moves_left_conv = nn.Conv2d(conv_ch, 32, kernel_size=1)
        self.moves_left_bn = nn.BatchNorm2d(32)
        self.moves_left_fc1 = nn.Linear(32 * 8 * 8, ml_fc)
        self.moves_left_drop = nn.Dropout(0.1)
        self.moves_left_fc2 = nn.Linear(ml_fc, 1)

    def forward(self, x):
        policy = F.relu(self.policy_bn1(self.policy_conv1(x)))
        policy = self.policy_drop(policy)
        policy = self.policy_conv2(policy)
        policy = policy.permute(0, 2, 3, 1).contiguous()
        policy = policy.view(-1, MOVE_REPRESENTATION_SIZE)
        # log_softmax (not softmax): the CE loss consumes log-probabilities
        # directly, so the gradient is the bounded softmax-onehot (no 1/p term)
        # and near-zero targets keep their exact -log p instead of a clamp floor.
        policy = F.log_softmax(policy, dim=1)

        value = F.relu(self.value_bn(self.value_conv(x)))
        value = value.reshape(-1, 32 * 8 * 8)
        value = F.relu(self.value_fc1(value))
        value = self.value_drop(value)
        value = F.softmax(self.value_fc2(value), dim=1)

        moves_left = F.relu(self.moves_left_bn(self.moves_left_conv(x)))
        moves_left = moves_left.reshape(-1, 32 * 8 * 8)
        moves_left = F.relu(self.moves_left_fc1(moves_left))
        moves_left = self.moves_left_drop(moves_left)
        moves_left = self.moves_left_fc2(moves_left)
        moves_left = torch.sigmoid(moves_left)

        return policy, value, moves_left


class ChessNet(nn.Module):
    def __init__(
        self,
        input_channels=None,
        num_residual_blocks=None,
        conv_channels=None,
        se_channels=None,
        policy_channels=None,
        value_fc_size=None,
        moves_left_fc_size=None,
    ):
        if any(
            v is None
            for v in (
                input_channels,
                num_residual_blocks,
                conv_channels,
                se_channels,
                policy_channels,
                value_fc_size,
                moves_left_fc_size,
            )
        ):
            d = _get_model_defaults()
        else:
            d = {}
        super().__init__()
        in_ch = input_channels if input_channels is not None else d["input_channels"]
        nr = num_residual_blocks if num_residual_blocks is not None else d["num_residual_blocks"]
        conv_ch = conv_channels if conv_channels is not None else d["conv_channels"]
        se_ch = se_channels if se_channels is not None else d["se_channels"]
        pol_ch = policy_channels if policy_channels is not None else d["policy_channels"]
        v_fc = value_fc_size if value_fc_size is not None else d["value_fc_size"]
        ml_fc = moves_left_fc_size if moves_left_fc_size is not None else d["moves_left_fc_size"]

        self.conv = ConvBlock(input_channels=in_ch, conv_channels=conv_ch)
        self.res_blocks = nn.ModuleList([ResBlock(conv_ch, se_channels=se_ch) for _ in range(nr)])
        self.outblock = OutBlock(
            conv_channels=conv_ch, policy_channels=pol_ch, value_fc_size=v_fc, moves_left_fc_size=ml_fc
        )

    def forward(self, x):
        x = self.conv(x)
        for block in self.res_blocks:
            x = block(x)
        return self.outblock(x)
