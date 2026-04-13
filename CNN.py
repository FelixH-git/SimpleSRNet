import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from PIL import Image
import numpy as np
import pandas as pd
from skimage.metrics import structural_similarity as ssim
import math

# ----------------------------
# Dataset
# ----------------------------
class SARDataset(Dataset):
    def __init__(self, low_res_dir, high_res_dir):
        self.low_res_files = sorted([os.path.join(low_res_dir, f) for f in os.listdir(low_res_dir)])
        self.high_res_files = sorted([os.path.join(high_res_dir, f) for f in os.listdir(high_res_dir)])
    
    def __len__(self):
        return len(self.low_res_files)
    
    def __getitem__(self, idx):
        low_img = Image.open(self.low_res_files[idx]).convert('L')
        high_img = Image.open(self.high_res_files[idx]).convert('L')
        
        low_arr = np.array(low_img, dtype=np.float32) / 255.0
        high_arr = np.array(high_img, dtype=np.float32) / 255.0
        
        # Add channel dimension
        low_arr = np.expand_dims(low_arr, axis=0)
        high_arr = np.expand_dims(high_arr, axis=0)
        
        return torch.tensor(low_arr), torch.tensor(high_arr)

# ----------------------------
# Simple CNN for Super-Resolution
# ----------------------------
class SimpleSRNet(nn.Module):
    def __init__(self, scale_factor=2):
        super(SimpleSRNet, self).__init__()
        self.upsample = nn.Upsample(scale_factor=scale_factor, mode='bilinear', align_corners=False)
        self.conv1 = nn.Conv2d(1, 32, 3, padding=1)
        self.relu1 = nn.ReLU()
        self.conv2 = nn.Conv2d(32, 64, 3, padding=1)
        self.relu2 = nn.ReLU()
        self.conv3 = nn.Conv2d(64, 32, 3, padding=1)
        self.relu3 = nn.ReLU()
        self.conv4 = nn.Conv2d(32, 1, 3, padding=1)
    
    def forward(self, x):
        x = self.upsample(x)
        x = self.relu1(self.conv1(x))
        x = self.relu2(self.conv2(x))
        x = self.relu3(self.conv3(x))
        x = self.conv4(x)
        return x

# ----------------------------
# Metrics
# ----------------------------
def psnr(target, pred):
    mse_val = ((target - pred) ** 2).mean()
    if mse_val == 0:
        return float('inf')
    return 20 * math.log10(1.0 / math.sqrt(mse_val))

def ssim_index(target, pred):
    return ssim(target, pred, data_range=pred.max() - pred.min())

# ----------------------------
# Directories and DataLoader
# ----------------------------
low_res_dir = "dataset/low_res1000"
high_res_dir = "dataset/high_res1000"

dataset = SARDataset(low_res_dir, high_res_dir)
train_size = int(0.8 * len(dataset))
val_size = len(dataset) - train_size
train_dataset, val_dataset = torch.utils.data.random_split(dataset, [train_size, val_size])

train_loader = DataLoader(train_dataset, batch_size=4, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=4, shuffle=False)

# ----------------------------
# Model, Loss, Optimizer
# ----------------------------
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = SimpleSRNet(scale_factor=2).to(device)
criterion = nn.MSELoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)

# ----------------------------
# Training Loop with Metrics Logging
# ----------------------------
num_epochs = 10
history = []

for epoch in range(num_epochs):
    # Training
    model.train()
    train_mse, train_psnr, train_ssim = 0, 0, 0
    for low, high in train_loader:
        low = low.to(device)
        high = high.to(device)
        optimizer.zero_grad()
        outputs = model(low)
        loss = criterion(outputs, high)
        loss.backward()
        optimizer.step()
        
        outputs_np = outputs.detach().cpu().numpy()
        high_np = high.detach().cpu().numpy()
        for out_img, hi_img in zip(outputs_np, high_np):
            out_img = out_img.squeeze(0)
            hi_img = hi_img.squeeze(0)
            train_mse += ((out_img - hi_img) ** 2).mean()
            train_psnr += psnr(hi_img, out_img)
            train_ssim += ssim_index(hi_img, out_img)
    train_len = len(train_dataset)
    train_mse /= train_len
    train_psnr /= train_len
    train_ssim /= train_len

    # Validation
    model.eval()
    val_mse, val_psnr, val_ssim = 0, 0, 0
    with torch.no_grad():
        for low, high in val_loader:
            low = low.to(device)
            high = high.to(device)
            outputs = model(low)
            outputs_np = outputs.cpu().numpy()
            high_np = high.cpu().numpy()
            for out_img, hi_img in zip(outputs_np, high_np):
                out_img = out_img.squeeze(0)
                hi_img = hi_img.squeeze(0)
                val_mse += ((out_img - hi_img) ** 2).mean()
                val_psnr += psnr(hi_img, out_img)
                val_ssim += ssim_index(hi_img, out_img)
    val_len = len(val_dataset)
    val_mse /= val_len
    val_psnr /= val_len
    val_ssim /= val_len

    print(f"Epoch [{epoch+1}/{num_epochs}] "
          f"Train MSE: {train_mse:.4f}, PSNR: {train_psnr:.2f}, SSIM: {train_ssim:.4f} | "
          f"Val MSE: {val_mse:.4f}, PSNR: {val_psnr:.2f}, SSIM: {val_ssim:.4f}")
    
    history.append({
        'epoch': epoch+1,
        'train_mse': train_mse,
        'train_psnr': train_psnr,
        'train_ssim': train_ssim,
        'val_mse': val_mse,
        'val_psnr': val_psnr,
        'val_ssim': val_ssim
    })

# ----------------------------
# Save metrics to CSV
# ----------------------------
metrics_df = pd.DataFrame(history)
metrics_df.to_csv("cnn_training_metrics.csv", index=False)
print("Metrics saved to cnn_training_metrics.csv")