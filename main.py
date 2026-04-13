


# ==========================
# 2. Requirements and Data Analysis
# ==========================
import os
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error

# Paths
high_res_dir = r"dataset/high_res1000"
low_res_dir = r"dataset/low_res1000"

# Load images into numpy arrays
def load_images(path):
    images = []
    for file_name in os.listdir(path):
        file_path = os.path.join(path, file_name)
        if os.path.isfile(file_path):
            img = Image.open(file_path).convert('L')  # grayscale SAR images
            images.append(np.array(img))
    return images

high_res_images = load_images(high_res_dir)
low_res_images = load_images(low_res_dir)

# Flatten images for regression input
X = np.array([img.flatten() for img in low_res_images])
y = np.array([img.flatten() for img in high_res_images])

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Data visualization
plt.figure(figsize=(8,4))
plt.subplot(1,2,1)
plt.imshow(low_res_images[0], cmap='gray')
plt.title("Example Low-Res")
plt.subplot(1,2,2)
plt.imshow(high_res_images[0], cmap='gray')
plt.title("Example High-Res")
plt.show()






# Algorithm 1: Linear Regression (baseline)
lr_model = LinearRegression()
lr_model.fit(X_train, y_train)
y_pred = lr_model.predict(X_test)
mse = mean_squared_error(y_test, y_pred)
print(f"Linear Regression MSE: {mse}")

# Algorithm 2: Ridge Regression (regularized)
from sklearn.linear_model import Ridge
ridge_model = Ridge(alpha=1.0)
ridge_model.fit(X_train, y_train)
y_pred_ridge = ridge_model.predict(X_test)
mse_ridge = mean_squared_error(y_test, y_pred_ridge)
print(f"Ridge Regression MSE: {mse_ridge}")


from skimage.metrics import structural_similarity as ssim
import math

# --------------------------
# Metrics functions
# --------------------------
def psnr(target, pred):
    mse_val = ((target - pred) ** 2).mean()
    if mse_val == 0:
        return float('inf')
    return 20 * math.log10(255.0 / math.sqrt(mse_val))  # assuming pixel range [0,255]

def ssim_index(target, pred):
    # target and pred must be 2D uint8 arrays
    return ssim(target.astype(np.uint8), pred.astype(np.uint8))

# --------------------------
# Linear Regression Metrics
# --------------------------
y_pred_img = y_pred.reshape(-1, high_res_images[0].shape[0], high_res_images[0].shape[1])
y_test_img = y_test.reshape(-1, high_res_images[0].shape[0], high_res_images[0].shape[1])

mse_list, psnr_list, ssim_list = [], [], []

for pred_img, true_img in zip(y_pred_img, y_test_img):
    mse_list.append(((pred_img - true_img) ** 2).mean())
    psnr_list.append(psnr(true_img, pred_img))
    ssim_list.append(ssim_index(true_img, pred_img))

lr_mse_avg = np.mean(mse_list)
lr_psnr_avg = np.mean(psnr_list)
lr_ssim_avg = np.mean(ssim_list)

print(f"Linear Regression - MSE: {lr_mse_avg:.4f}, PSNR: {lr_psnr_avg:.2f}, SSIM: {lr_ssim_avg:.4f}")

# --------------------------
# Ridge Regression Metrics
# --------------------------
y_pred_ridge_img = y_pred_ridge.reshape(-1, high_res_images[0].shape[0], high_res_images[0].shape[1])

mse_list, psnr_list, ssim_list = [], [], []

for pred_img, true_img in zip(y_pred_ridge_img, y_test_img):
    mse_list.append(((pred_img - true_img) ** 2).mean())
    psnr_list.append(psnr(true_img, pred_img))
    ssim_list.append(ssim_index(true_img, pred_img))

ridge_mse_avg = np.mean(mse_list)
ridge_psnr_avg = np.mean(psnr_list)
ridge_ssim_avg = np.mean(ssim_list)

print(f"Ridge Regression - MSE: {ridge_mse_avg:.4f}, PSNR: {ridge_psnr_avg:.2f}, SSIM: {ridge_ssim_avg:.4f}")

# --------------------------
# Save metrics to CSV for comparison
# --------------------------
import pandas as pd

metrics_data = {
    "Model": ["Linear Regression", "Ridge Regression"],
    "MSE": [lr_mse_avg, ridge_mse_avg],
    "PSNR": [lr_psnr_avg, ridge_psnr_avg],
    "SSIM": [lr_ssim_avg, ridge_ssim_avg]
}

metrics_df = pd.DataFrame(metrics_data)
metrics_df.to_csv("regression_metrics.csv", index=False)
print("Regression metrics saved to regression_metrics.csv")


