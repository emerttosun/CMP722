# ============================================================
# CMP722 Assignment 2 - Baseline vs Fine-Tune vs SSL(Pretrain)+Probe
# NO CHECKPOINTS
# CIFAR-10 + ResNet18 (32x32 hızlı)
# ============================================================

import os
import time
import torch
import torch.nn as nn
import torch.optim as optim
import torchvision
import torchvision.transforms as T
from torch.utils.data import DataLoader
from torchvision.models import resnet18, ResNet18_Weights
from sklearn.metrics import f1_score
import matplotlib.pyplot as plt

# -----------------------------
# AYARLAR
# -----------------------------
SEED = 42
torch.manual_seed(SEED)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Cihaz:", DEVICE)
if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))

BATCH_SIZE = 128
EPOCHS_BASE = 5
EPOCHS_FT   = 5
EPOCHS_SSL  = 2
EPOCHS_PROBE = 5

LR_BASE  = 1e-3
LR_FT    = 1e-4     # full fine-tune için düşük LR daha iyi
LR_SSL   = 1e-3
LR_PROBE = 1e-3

# -----------------------------
# EĞİTİM / DEĞERLENDİRME
# -----------------------------
def train_epochs(model, loader, optimizer, criterion, epochs, name):
    model.to(DEVICE)
    for ep in range(epochs):
        t0 = time.time()
        model.train()
        running = 0.0

        for x, y in loader:
            x, y = x.to(DEVICE), y.to(DEVICE)
            optimizer.zero_grad()
            out = model(x)
            loss = criterion(out, y)
            loss.backward()
            optimizer.step()
            running += loss.item()

        dt = time.time() - t0
        print(f"[{name}] Epoch {ep+1}/{epochs} | Loss {running/len(loader):.4f} | {dt:.1f}s")

def evaluate(model, loader, name):
    model.eval()
    preds, labels = [], []
    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(DEVICE), y.to(DEVICE)
            out = model(x)
            preds.extend(out.argmax(1).cpu().numpy())
            labels.extend(y.cpu().numpy())

    acc = (sum(p == l for p, l in zip(preds, labels)) / len(labels)) * 100.0
    f1  = f1_score(labels, preds, average="macro")
    print(f"[{name}] Acc: {acc:.2f}% | F1: {f1:.4f}")
    return acc, f1

# -----------------------------
# DATASET
# -----------------------------
# Baseline / Fine-tune için augmentation (başarıyı artırır)
train_tf = T.Compose([
    T.RandomCrop(32, padding=4),
    T.RandomHorizontalFlip(),
    T.ToTensor(),
    T.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
])

test_tf = T.Compose([
    T.ToTensor(),
    T.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
])

# SSL için iki farklı “view” üreten transform
class SimCLRTransform:
    def __init__(self):
        self.t = T.Compose([
            T.RandomResizedCrop(32, scale=(0.6, 1.0)),
            T.RandomHorizontalFlip(),
            T.ColorJitter(0.4, 0.4, 0.4, 0.1),
            T.RandomGrayscale(p=0.2),
            T.ToTensor(),
            T.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
        ])
    def __call__(self, x):
        return self.t(x), self.t(x)

train_ds = torchvision.datasets.CIFAR10("./data", train=True,  download=True, transform=train_tf)
test_ds  = torchvision.datasets.CIFAR10("./data", train=False, download=True, transform=test_tf)
ssl_ds   = torchvision.datasets.CIFAR10("./data", train=True,  download=True, transform=SimCLRTransform())

train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True,  num_workers=0)
test_loader  = DataLoader(test_ds,  batch_size=BATCH_SIZE, shuffle=False, num_workers=0)
ssl_loader   = DataLoader(ssl_ds,   batch_size=BATCH_SIZE, shuffle=True,  drop_last=True, num_workers=0)

criterion = nn.CrossEntropyLoss()

# ============================================================
# 1) BASELINE (from scratch)
# ============================================================
print("\n==================== 1) BASELINE ====================")
baseline = resnet18(weights=None)
baseline.fc = nn.Linear(512, 10)
baseline.to(DEVICE)

opt_base = optim.Adam(baseline.parameters(), lr=LR_BASE)

train_epochs(baseline, train_loader, opt_base, criterion, EPOCHS_BASE, "Baseline")
base_acc, base_f1 = evaluate(baseline, test_loader, "Baseline")

# ============================================================
# 2) FINE-TUNE (pretrained + FULL fine-tune)  ✅ DÜZELTİLMİŞ
# ============================================================
print("\n==================== 2) FINE-TUNE (FULL) ====================")

ft = resnet18(weights=ResNet18_Weights.DEFAULT)

# CIFAR-10 için çıkış katmanı
ft.fc = nn.Linear(512, 10)
ft.to(DEVICE)

# ✅ Freeze YOK: tüm katmanlar eğitilecek
# ✅ LR düşük: ImageNet ağırlıklarını bozmadan adapte olur
opt_ft = optim.Adam(ft.parameters(), lr=LR_FT)

train_epochs(ft, train_loader, opt_ft, criterion, EPOCHS_FT, "FineTune-Full")
ft_acc, ft_f1 = evaluate(ft, test_loader, "FineTune-Full")

# ============================================================
# 3) SSL Pretrain + Linear Probe (hızlı sürüm)
# ============================================================
print("\n==================== 3) SSL + PROBE ====================")

encoder = resnet18(weights=None)
encoder.fc = nn.Identity()   # 512-dim feature
encoder.to(DEVICE)

opt_ssl = optim.Adam(encoder.parameters(), lr=LR_SSL)

def ssl_pos_loss(z1, z2):
    z1 = nn.functional.normalize(z1, dim=1)
    z2 = nn.functional.normalize(z2, dim=1)
    return 1.0 - (z1 * z2).sum(dim=1).mean()

for ep in range(EPOCHS_SSL):
    t0 = time.time()
    encoder.train()
    total = 0.0

    for (x1, x2), _ in ssl_loader:
        x1, x2 = x1.to(DEVICE), x2.to(DEVICE)
        opt_ssl.zero_grad()
        z1 = encoder(x1)
        z2 = encoder(x2)
        loss = ssl_pos_loss(z1, z2)
        loss.backward()
        opt_ssl.step()
        total += loss.item()

    dt = time.time() - t0
    print(f"[SSL] Epoch {ep+1}/{EPOCHS_SSL} | Loss {total/len(ssl_loader):.4f} | {dt:.1f}s")

# Linear Probe: encoder dondur, sadece classifier eğit
probe = resnet18(weights=None)
probe.fc = nn.Linear(512, 10)

# encoder ağırlıklarını probe'a yükle
probe.load_state_dict(encoder.state_dict(), strict=False)
probe.to(DEVICE)

for p in probe.parameters():
    p.requires_grad = False
probe.fc.weight.requires_grad = True
probe.fc.bias.requires_grad = True

opt_probe = optim.Adam(probe.fc.parameters(), lr=LR_PROBE)

train_epochs(probe, train_loader, opt_probe, criterion, EPOCHS_PROBE, "SSL+Probe")
ssl_acc, ssl_f1 = evaluate(probe, test_loader, "SSL+Probe")

# ============================================================
# SONUÇLAR + GRAFİK
# ============================================================
results = {
    "Baseline": base_acc,
    "FineTune-Full": ft_acc,
    "SSL+Probe": ssl_acc
}

print("\n=== SONUÇLAR (Accuracy) ===")
for k, v in results.items():
    print(f"{k}: {v:.2f}%")

plt.figure(figsize=(7, 5))
plt.bar(list(results.keys()), list(results.values()))
plt.ylabel("Accuracy (%)")
plt.title("CIFAR-10: Baseline vs FineTune(FULL) vs SSL+Probe (No CKPT)")
plt.ylim(0, 100)
plt.tight_layout()
plt.savefig("cmp722_results_no_ckpt.png", dpi=200)
print("Grafik kaydedildi: cmp722_results_no_ckpt.png")
