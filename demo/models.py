import torch
import torch.nn as nn

# PyTorch generator def matching trained checkpoints

class ConvCVAE(nn.Module):
    def __init__(self, img_channels=3, num_classes=7, latent_dim=64):
        super().__init__()
        self.num_classes = num_classes
        self.latent_dim = latent_dim

        self.encoder_conv = nn.Sequential(
            nn.Conv2d(img_channels, 32, 3, stride=2, padding=1), nn.GroupNorm(8, 32), nn.LeakyReLU(0.2, True),
            nn.Conv2d(32, 64, 3, stride=2, padding=1),           nn.GroupNorm(8, 64), nn.LeakyReLU(0.2, True),
            nn.Conv2d(64, 128, 3, stride=2, padding=1),          nn.GroupNorm(8, 128), nn.LeakyReLU(0.2, True),
            nn.Conv2d(128, 256, 3, stride=2, padding=1),         nn.GroupNorm(8, 256), nn.LeakyReLU(0.2, True),
            nn.Flatten(),
        )
        self.flat_dim = 256 * 8 * 8
        self.fc_mu = nn.Linear(self.flat_dim + num_classes, latent_dim)
        self.fc_logvar = nn.Linear(self.flat_dim + num_classes, latent_dim)

        self.decoder_fc = nn.Sequential(
            nn.Linear(latent_dim + num_classes, self.flat_dim),
            nn.LeakyReLU(0.2, True),
        )
        self.decoder_conv = nn.Sequential(
            nn.Unflatten(1, (256, 8, 8)),
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
            nn.Conv2d(256, 128, 3, padding=1), nn.GroupNorm(8, 128), nn.LeakyReLU(0.2, True),
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
            nn.Conv2d(128, 64, 3, padding=1),  nn.GroupNorm(8, 64),  nn.LeakyReLU(0.2, True),
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
            nn.Conv2d(64, 32, 3, padding=1),   nn.GroupNorm(8, 32),  nn.LeakyReLU(0.2, True),
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
            nn.Conv2d(32, img_channels, 3, padding=1), nn.Sigmoid(),
        )

    def decode(self, z, y_onehot):
        return self.decoder_conv(self.decoder_fc(torch.cat([z, y_onehot], dim=1)))


class CondGenerator128(nn.Module):
    def __init__(self, z_dim=100, num_classes=7, emb_dim=32, base_ch=32):
        super().__init__()
        self.label_emb = nn.Embedding(num_classes, emb_dim)
        self.project = nn.Sequential(
            nn.Linear(z_dim + emb_dim, base_ch * 16 * 4 * 4, bias=False),
            nn.BatchNorm1d(base_ch * 16 * 4 * 4),
            nn.ReLU(True),
        )
        self.base_ch = base_ch

        def up_block(in_c, out_c):
            return nn.Sequential(
                nn.Upsample(scale_factor=2, mode="nearest"),
                nn.Conv2d(in_c, out_c, 3, 1, 1, bias=False),
                nn.BatchNorm2d(out_c),
                nn.ReLU(True),
            )

        self.blocks = nn.Sequential(
            up_block(base_ch * 16, base_ch * 8),
            up_block(base_ch * 8,  base_ch * 4),
            up_block(base_ch * 4,  base_ch * 2),
            up_block(base_ch * 2,  base_ch),
            up_block(base_ch,      base_ch),
            nn.Conv2d(base_ch, 3, 3, 1, 1),
            nn.Tanh(),
        )

    def forward(self, z, labels):
        h = self.project(torch.cat([z, self.label_emb(labels)], dim=1))
        h = h.view(-1, self.base_ch * 16, 4, 4)
        return self.blocks(h)