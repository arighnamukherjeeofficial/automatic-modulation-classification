"""Neural network models for automatic modulation classification (AMC).

Input: frames shaped (batch, C, 128), where C = 2 (I, Q) or 4 (I, Q, amplitude,
phase; see data.add_amp_phase).  Output: logits over 11 classes.
"""
import torch
import torch.nn as nn


class VTCNN2(nn.Module):
    """CNN after O'Shea, Corgan & Clancy (2016), 'Convolutional Radio Modulation
    Recognition Networks'.  Two conv layers + dense.  Full width is 256 / 80
    filters; the input rows (I, Q[, A, P]) are treated as an image's height."""

    def __init__(self, n_classes=11, in_ch=2, L=128, drop=0.5, f1=256, f2=80):
        super().__init__()
        self.features = nn.Sequential(
            nn.ZeroPad2d((2, 2, 0, 0)),
            nn.Conv2d(1, f1, (1, 3)), nn.ReLU(), nn.Dropout(drop),
            nn.ZeroPad2d((2, 2, 0, 0)),
            nn.Conv2d(f1, f2, (2, 3)), nn.ReLU(), nn.Dropout(drop),
        )
        with torch.no_grad():
            n = self.features(torch.zeros(1, 1, in_ch, L)).numel()
        self.head = nn.Sequential(nn.Flatten(), nn.Linear(n, 256), nn.ReLU(),
                                  nn.Dropout(drop), nn.Linear(256, n_classes))

    def forward(self, x):
        return self.head(self.features(x.unsqueeze(1)))


class ResBlock1d(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv1d(c, c, 5, padding=2), nn.BatchNorm1d(c), nn.ReLU(),
            nn.Conv1d(c, c, 5, padding=2), nn.BatchNorm1d(c))

    def forward(self, x):
        return torch.relu(x + self.body(x))


class ResNet1d(nn.Module):
    """1-D residual network (in the spirit of O'Shea, Roy & Clancy 2018):
    stacks of [conv -> 2 residual blocks -> max-pool]."""

    def __init__(self, n_classes=11, in_ch=2, c=32, stacks=4, drop=0.3):
        super().__init__()
        layers, cin = [], in_ch
        for _ in range(stacks):
            layers += [nn.Conv1d(cin, c, 1), ResBlock1d(c), ResBlock1d(c), nn.MaxPool1d(2)]
            cin = c
        self.features = nn.Sequential(*layers)
        self.head = nn.Sequential(nn.Flatten(), nn.Linear(c * (128 // 2 ** stacks), 128),
                                  nn.SELU(), nn.AlphaDropout(drop), nn.Linear(128, n_classes))

    def forward(self, x):
        return self.head(self.features(x))


class CNNLSTM(nn.Module):
    """Conv front-end followed by a 2-layer LSTM over time (CLDNN-style)."""

    def __init__(self, n_classes=11, in_ch=2, c=64, h=64, drop=0.3, pool=True):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv1d(in_ch, c, 7, padding=3), nn.BatchNorm1d(c), nn.ReLU(),
            nn.Conv1d(c, c, 5, padding=2), nn.BatchNorm1d(c), nn.ReLU(),
            nn.MaxPool1d(2) if pool else nn.Identity())
        self.lstm = nn.LSTM(c, h, num_layers=2, batch_first=True, dropout=drop)
        self.head = nn.Sequential(nn.Dropout(drop), nn.Linear(h, n_classes))

    def forward(self, x):
        z = self.conv(x).transpose(1, 2)          # (B, T, C)
        out, _ = self.lstm(z)
        return self.head(out[:, -1])


class MCLDNN(nn.Module):
    """Multi-channel CNN + LSTM after Xu et al. (2020), 'A spatiotemporal
    multi-channel learning framework for automatic modulation recognition'.
    Uses the I and Q rows only (channels 0 and 1), whatever else is supplied."""

    def __init__(self, n_classes=11, in_ch=2, L=128, drop=0.5):
        super().__init__()
        self.c_iq = nn.Conv2d(1, 50, (2, 8), padding=(0, 0))
        self.c_i = nn.Conv1d(1, 50, 8)
        self.c_q = nn.Conv1d(1, 50, 8)
        self.c_2 = nn.Conv2d(50, 50, (1, 8))
        self.c_3 = nn.Conv2d(100, 100, (2, 5))
        self.lstm = nn.LSTM(100, 128, num_layers=2, batch_first=True)
        self.head = nn.Sequential(nn.Linear(128, 128), nn.SELU(), nn.Dropout(drop),
                                  nn.Linear(128, 128), nn.SELU(), nn.Dropout(drop),
                                  nn.Linear(128, n_classes))

    @staticmethod
    def _same(x, k):              # causal-free 'same' padding along time
        return nn.functional.pad(x, ((k - 1) // 2, k // 2))

    def forward(self, x):
        iq = x[:, :2]                                              # (B, 2, L)
        a = torch.relu(self.c_iq(self._same(iq.unsqueeze(1), 8)))  # (B, 50, 1, L)
        a = a.expand(-1, -1, 2, -1)                                # (B, 50, 2, L)
        i = torch.relu(self.c_i(self._same(iq[:, :1], 8)))         # (B, 50, L)
        q = torch.relu(self.c_q(self._same(iq[:, 1:2], 8)))
        b = torch.stack([i, q], 2)                                 # (B, 50, 2, L)
        b = torch.relu(self.c_2(self._same(b, 8)))                 # (B, 50, 2, L)
        z = torch.relu(self.c_3(torch.cat([a, b], 1)))             # (B, 100, 1, L-4)
        z = z.squeeze(2).transpose(1, 2)                           # (B, L-4, 100)
        out, _ = self.lstm(z)
        return self.head(out[:, -1])


def vtcnn2_slim(n_classes=11, in_ch=2):
    """VT-CNN2 with reduced filter counts (64, 32) so it trains on 2 CPU cores."""
    return VTCNN2(n_classes, in_ch=in_ch, f1=64, f2=32)


MODELS = {
    "VT-CNN2": vtcnn2_slim,       # reduced width (CPU run)
    "VT-CNN2-full": VTCNN2,       # published width (GPU)
    "ResNet1d": ResNet1d,
    "CNN-LSTM": CNNLSTM,
    "MCLDNN": MCLDNN,
}
