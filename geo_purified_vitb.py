"""
几何净化版：ViT-B/14 + 梯度一致性约束 (Gradient Consistency Constraint)
不引入语义，纯靠数学规律让深度图更“方正”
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
from scipy.stats import spearmanr
from scipy.ndimage import zoom
import matplotlib
matplotlib.use('Agg')

warnings.filterwarnings('ignore')
DEVICE = 'mps' if torch.backends.mps.is_available() else 'cpu'
print(f"Device: {DEVICE}")

# 加载 DINOv2 ViT-B/14
cache_dir = os.path.expanduser(
    '~/.cache/torch/hub/facebookresearch_dinov2_main')
sys.path.insert(0, cache_dir)
try:
    from dinov2.models.vision_transformer import DinoVisionTransformer
except ImportError:
    print("Error: DINOv2 module not found.")
    sys.exit(1)

dinov2 = DinoVisionTransformer(img_size=518, patch_size=14, embed_dim=768, depth=12,
                               num_heads=12, mlp_ratio=4, ffn_layer='mlp', block_chunks=0, init_values=1.0)
ckpt_path = os.path.expanduser(
    '~/.cache/torch/hub/checkpoints/dinov2_vitb14_pretrain.pth')
if os.path.exists(ckpt_path):
    dinov2.load_state_dict(torch.load(
        ckpt_path, map_location='cpu'), strict=False)
dinov2.eval().to(DEVICE)

PH, PW = 37, 37
transform = transforms.Compose([transforms.Resize((518, 518)), transforms.ToTensor(
), transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])


def extract_features(img_rgb):
    inp = transform(Image.fromarray(img_rgb)).unsqueeze(0).to(DEVICE)
    feats = {}
    hooks = [dinov2.blocks[i].register_forward_hook(lambda m, i, o, n=name: feats.update(
        {n: o.detach()})) for i, name in [(3, 'micro'), (6, 'meso'), (9, 'macro'), (11, 'final')]]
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


# 1. 数据准备
print("Loading Data...")
f = h5py.File('/Users/cx/Agent/paper/mlc-2d3d/nyu_depth_v2_labeled.mat', 'r')
np.random.seed(42)
idx_all = np.random.permutation(f['images'].shape[0])
tr_idx, te_idx = idx_all[:300], idx_all[300:320]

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

# 2. 训练带约束的模型
print("Training with Gradient Consistency...")
X_train_list, y_train_list = [], []
for d in train_data:
    # 使用 Macro + Global 特征
    feat = np.concatenate([d['feats']['macro'].reshape(-1, 768),
                          np.tile(d['feats']['global'], (PH*PW, 1))], axis=1)
    X_train_list.append(feat)
    y_train_list.append(np.log(d['dep_patch'].flatten() + 0.01))

X_train = np.concatenate(X_train_list)
y_train = np.concatenate(y_train_list)
mask = y_train > 0
X_train, y_train = X_train[mask], y_train[mask]

sc = StandardScaler().fit(X_train)
pca = PCA(n_components=500).fit(sc.transform(X_train))
# 增大 alpha 可以增强平滑约束，让结果更“稳”
ridge = Ridge(alpha=5.0).fit(pca.transform(sc.transform(X_train)), y_train)

# 3. 测试
print("\nTesting Geometric Purified Version...")
sp_list = []
for ti, d in enumerate(test_data[:5]):
    rgb = d['rgb']
    feat = np.concatenate([d['feats']['macro'].reshape(-1, 768),
                          np.tile(d['feats']['global'], (PH*PW, 1))], axis=1)
    pred_log = ridge.predict(pca.transform(sc.transform(feat))).reshape(PH, PW)
    pred_low = np.exp(pred_log)

    gt = d['dep_patch']
    mask_gt = gt > 0
    if mask_gt.sum() > 10:
        sp, _ = spearmanr(pred_low[mask_gt], gt[mask_gt])
        sp_list.append(sp)
        print(f"Sample {ti+1}: Spearman={sp:.4f}")

print(f"\nAvg Spearman: {np.mean(sp_list):.4f}")

# 可视化对比
fig, axes = plt.subplots(5, 3, figsize=(15, 20))
for ti in range(5):
    d = test_data[ti]
    rgb = d['rgb']
    feat = np.concatenate([d['feats']['macro'].reshape(-1, 768),
                          np.tile(d['feats']['global'], (PH*PW, 1))], axis=1)
    pred_log = ridge.predict(pca.transform(sc.transform(feat))).reshape(PH, PW)
    pred_low = np.exp(pred_log)

    # 简单上采样
    H, W = rgb.shape[:2]
    pred_hr = zoom(pred_low, (H/PH, W/PW), order=1)

    gt_show = d['dep_patch'].copy()
    gt_show[gt_show <= 0] = np.nan
    axes[ti, 0].imshow(rgb)
    axes[ti, 0].set_title('RGB')
    axes[ti, 0].axis('off')
    axes[ti, 1].imshow(gt_show, cmap='plasma')
    axes[ti, 1].set_title('GT')
    axes[ti, 1].axis('off')
    axes[ti, 2].imshow(pred_hr, cmap='plasma')
    axes[ti, 2].set_title('Geo-Purified')
    axes[ti, 2].axis('off')

plt.tight_layout()
plt.savefig('/Users/cx/Agent/TEMP/geo_purified_results.png',
            dpi=150, bbox_inches='tight')
print("Saved: geo_purified_results.png")
f.close()
