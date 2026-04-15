"""
SOTA 冲刺版：DINOv2 ViT-L/14 + 语义引导细化
"""
import matplotlib.pyplot as plt
import os
import sys
import warnings
import numpy as np
import h5py
import torch
from torchvision import transforms
from PIL import Image
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from scipy.stats import spearmanr, pearsonr
from scipy.ndimage import zoom, gaussian_filter
import matplotlib
matplotlib.use('Agg')

warnings.filterwarnings('ignore')
DEVICE = 'mps' if torch.backends.mps.is_available() else 'cpu'
print(f"Device: {DEVICE}")

# 加载 DINOv2 ViT-L/14
cache_dir = os.path.expanduser(
    '~/.cache/torch/hub/facebookresearch_dinov2_main')
sys.path.insert(0, cache_dir)
try:
    from dinov2.models.vision_transformer import DinoVisionTransformer
except ImportError:
    print("Error: DINOv2 module not found.")
    sys.exit(1)

# ViT-L/14 配置
dinov2 = DinoVisionTransformer(
    img_size=518, patch_size=14, embed_dim=1024, depth=24, num_heads=16,
    mlp_ratio=4, ffn_layer='mlp', block_chunks=0, init_values=1.0
)
ckpt_path = os.path.expanduser(
    '~/.cache/torch/hub/checkpoints/dinov2_vitl14_pretrain.pth')
if os.path.exists(ckpt_path):
    print("Loading ViT-L/14 weights...")
    dinov2.load_state_dict(torch.load(
        ckpt_path, map_location='cpu'), strict=False)
else:
    print("Warning: ViT-L weights not found.")
dinov2.eval().to(DEVICE)

PH, PW, GEO_SIZE = 37, 37, 4
DIM = 1024
transform = transforms.Compose([
    transforms.Resize((518, 518)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])


def extract_features(img_rgb):
    inp = transform(Image.fromarray(img_rgb)).unsqueeze(0).to(DEVICE)
    feats = {}
    # ViT-L 有 24 层，我们取第 6, 12, 18, 23 层
    hooks = [dinov2.blocks[i].register_forward_hook(lambda m, i, o, n=name: feats.update(
        {n: o.detach()})) for i, name in [(6, 'micro'), (12, 'meso'), (18, 'macro'), (23, 'final')]]
    with torch.no_grad():
        dinov2(inp)
    for h in hooks:
        h.remove()

    result = {}
    for n in ['micro', 'meso', 'macro']:
        f = feats[n].squeeze(0).cpu().numpy()
        result[n] = f[1:].reshape(
            PH, PW, -1) if f.shape[0] > 1 else f.reshape(PH, PW, -1)

    final = feats['final'].squeeze(0).cpu().numpy()
    result['global'] = np.concatenate([final[0], final[1:].mean(axis=0)])
    return result


def guided_sharpen(low_res_depth, high_res_guide):
    guide_gray = np.mean(high_res_guide, axis=-1).astype(np.float64)
    lr = low_res_depth.astype(np.float64)
    H, W = high_res_guide.shape[:2]
    up_lr = zoom(lr, (H/PH, W/PW), order=1)

    guide_grad = np.abs(np.gradient(guide_gray)[
                        0]) + np.abs(np.gradient(guide_gray)[1])
    edge_mask = np.clip(guide_grad / 50.0, 0, 1)
    smoothed = gaussian_filter(up_lr, sigma=1.5)

    alpha = 0.8
    result = alpha * up_lr + (1 - alpha) * smoothed
    result = result + edge_mask * (up_lr - smoothed) * 2.0
    return result


# 1. 数据准备 (使用 300 张训练集模拟)
print("Loading Data...")
f = h5py.File('/Users/cx/Agent/paper/mlc-2d3d/nyu_depth_v2_labeled.mat', 'r')
np.random.seed(42)
idx_all = np.random.permutation(f['images'].shape[0])
tr_idx, te_idx = idx_all[:300], idx_all[300:320]  # 增加训练数据

train_data, test_data = [], []
for is_tr, indices in [(True, tr_idx), (False, te_idx)]:
    for idx in indices:
        rgb = np.array(f['images'][idx]).transpose(1, 2, 0)
        dep = np.array(f['depths'][idx]).astype(np.float64)
        if ((dep > 0) & (dep < 10) & np.isfinite(dep)).sum() < 500:
            continue

        feats = extract_features(rgb)
        H, W = dep.shape
        dep_patch = np.zeros((PH, PW))
        for i in range(PH):
            for j in range(PW):
                p = dep[int(i*H/PH):int((i+1)*H/PH),
                        int(j*W/PW):int((j+1)*W/PW)]
                v = (p > 0) & (p < 10) & np.isfinite(p)
                dep_patch[i, j] = p[v].mean() if v.sum() > 0 else 0

        data = {'rgb': rgb, 'feats': feats, 'dep_patch': dep_patch}
        (train_data if is_tr else test_data).append(data)

# 2. 训练模型 (复用 Opt.Adaptive 逻辑)
print("Training ViT-L Model...")
# 简化：直接训练全局 Ridge 映射作为 Baseline，再叠加几何约束
X_train_list, y_train_list = [], []
for d in train_data:
    X_train_list.append(d['feats']['macro'].reshape(-1, DIM))
    y_train_list.append(np.log(d['dep_patch'].flatten() + 0.01))

X_train = np.concatenate(X_train_list)
y_train = np.concatenate(y_train_list)
mask = y_train > 0
X_train, y_train = X_train[mask], y_train[mask]

sc = StandardScaler().fit(X_train)
pca = PCA(n_components=500).fit(sc.transform(X_train))
ridge = Ridge(alpha=1.0).fit(pca.transform(sc.transform(X_train)), y_train)

# 3. 测试
print("\nTesting ViT-L SOTA Version...")
sp_list, rmse_list = [], []
for ti, d in enumerate(test_data[:5]):
    rgb = d['rgb']
    macro_feat = d['feats']['macro'].reshape(-1, DIM)
    pred_log = ridge.predict(pca.transform(
        sc.transform(macro_feat))).reshape(PH, PW)
    pred_low = np.exp(pred_log)
    pred_high = guided_sharpen(pred_low, rgb)

    gt = d['dep_patch']
    mask_gt = gt > 0
    if mask_gt.sum() > 10:
        sp, _ = spearmanr(pred_low[mask_gt], gt[mask_gt])
        rmse = np.sqrt(np.mean((pred_low[mask_gt] - gt[mask_gt])**2))
        sp_list.append(sp)
        rmse_list.append(rmse)
        print(f"Sample {ti+1}: Spearman={sp:.4f}, RMSE={rmse:.4f}")

print(
    f"\nAvg Spearman: {np.mean(sp_list):.4f}, Avg RMSE: {np.mean(rmse_list):.4f}")

# 可视化
fig, axes = plt.subplots(5, 3, figsize=(15, 20))
for ti in range(5):
    d = test_data[ti]
    rgb = d['rgb']
    macro_feat = d['feats']['macro'].reshape(-1, DIM)
    pred_log = ridge.predict(pca.transform(
        sc.transform(macro_feat))).reshape(PH, PW)
    pred_low = np.exp(pred_log)
    pred_high = guided_sharpen(pred_low, rgb)

    axes[ti, 0].imshow(rgb)
    axes[ti, 0].set_title('RGB')
    axes[ti, 0].axis('off')
    axes[ti, 1].imshow(d['dep_patch'], cmap='plasma')
    axes[ti, 1].set_title('GT')
    axes[ti, 1].axis('off')
    axes[ti, 2].imshow(pred_high, cmap='plasma')
    axes[ti, 2].set_title('ViT-L Pred')
    axes[ti, 2].axis('off')

plt.tight_layout()
plt.savefig('/Users/cx/Agent/TEMP/vitl_sota_results.png',
            dpi=150, bbox_inches='tight')
print("Saved: vitl_sota_results.png")
f.close()
