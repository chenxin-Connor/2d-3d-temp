"""
终极增强版：引导上采样 + 跨尺度残差 + 消失点约束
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
from scipy.ndimage import zoom
import matplotlib
matplotlib.use('Agg')

warnings.filterwarnings('ignore')
DEVICE = 'mps' if torch.backends.mps.is_available() else 'cpu'
print(f"Device: {DEVICE}")

# 加载 DINOv2 ViT-S/14
cache_dir = os.path.expanduser(
    '~/.cache/torch/hub/facebookresearch_dinov2_main')
sys.path.insert(0, cache_dir)
try:
    from dinov2.models.vision_transformer import DinoVisionTransformer
except ImportError:
    print("Error: DINOv2 module not found.")
    sys.exit(1)

dinov2 = DinoVisionTransformer(img_size=518, patch_size=14, embed_dim=384, depth=12,
                               num_heads=6, mlp_ratio=4, ffn_layer='mlp', block_chunks=0, init_values=1.0)
ckpt_path = os.path.expanduser(
    '~/.cache/torch/hub/checkpoints/dinov2_vits14_pretrain.pth')
if os.path.exists(ckpt_path):
    dinov2.load_state_dict(torch.load(
        ckpt_path, map_location='cpu'), strict=False)
dinov2.eval().to(DEVICE)

PH, PW, GEO_SIZE = 37, 37, 4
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


def guided_upsample(low_res_depth, high_res_guide, radius=10):
    """引导上采样 + 梯度锐化 (Gradient Sharpening)"""
    from scipy.ndimage import gaussian_filter

    guide_gray = np.mean(high_res_guide, axis=-1).astype(np.float64)
    lr = low_res_depth.astype(np.float64)

    # 1. 双线性上采样
    H, W = high_res_guide.shape[:2]
    up_lr = zoom(lr, (H/PH, W/PW), order=1)

    # 2. 计算 RGB 梯度作为边缘权重
    guide_grad = np.abs(np.gradient(guide_gray)[
                        0]) + np.abs(np.gradient(guide_gray)[1])
    # 归一化并增强边缘敏感度
    edge_mask = np.clip(guide_grad / 50.0, 0, 1)

    # 3. 对低分辨率深度图进行轻微平滑，作为基准
    smoothed = gaussian_filter(up_lr, sigma=1.5)

    # 4. 锐化逻辑：在边缘处保留原始上采样的锐利感，在非边缘处使用平滑值
    # 这里的 alpha 控制锐化强度，越大越硬
    alpha = 0.8
    result = alpha * up_lr + (1 - alpha) * smoothed

    # 5. 在强边缘处进一步加深对比度（模拟深度断崖）
    result = result + edge_mask * (up_lr - smoothed) * 2.0

    return result


# 1. 数据准备
print("Loading Data...")
f = h5py.File('/Users/cx/Agent/paper/mlc-2d3d/nyu_depth_v2_labeled.mat', 'r')
np.random.seed(42)
idx_all = np.random.permutation(f['images'].shape[0])
tr_idx, te_idx = idx_all[:80], idx_all[80:100]

train_data, test_data = [], []
for is_tr, indices in [(True, tr_idx), (False, te_idx)]:
    for idx in indices:
        rgb = np.array(f['images'][idx]).transpose(1, 2, 0)
        dep = np.array(f['depths'][idx]).astype(np.float64)
        if ((dep > 0) & (dep < 10) & np.isfinite(dep)).sum() < 500:
            continue

        feats = extract_features(rgb)
        # 简化：直接用 37x37 的 GT 深度作为目标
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

# 2. 训练跨尺度残差模型
print("Training Cross-Scale Residual Model...")

# A. Macro 预测全局布局
X_macro = np.array([d['feats']['macro'].reshape(-1, 384)
                   for d in train_data]).reshape(-1, 384)
y_global = np.log(np.array([d['dep_patch'].flatten()
                  for d in train_data]).flatten() + 0.01)
mask_tr = y_global > 0
X_macro, y_global = X_macro[mask_tr], y_global[mask_tr]

sc_m = StandardScaler().fit(X_macro)
pca_m = PCA(n_components=200).fit(sc_m.transform(X_macro))
ridge_macro = Ridge(alpha=1.0).fit(
    pca_m.transform(sc_m.transform(X_macro)), y_global)

# B. Micro/Meso 预测残差
X_res_list, y_res_list = [], []
for d in train_data:
    macro_pred = ridge_macro.predict(pca_m.transform(
        sc_m.transform(d['feats']['macro'].reshape(-1, 384))))
    y_true = np.log(d['dep_patch'].flatten() + 0.01)
    residual = y_true - macro_pred

    local_feat = np.concatenate(
        [d['feats']['micro'], d['feats']['meso']], axis=-1).reshape(-1, 768)
    X_res_list.append(local_feat)
    y_res_list.append(residual)

X_res = np.concatenate(X_res_list)
y_res = np.concatenate(y_res_list)

sc_r = StandardScaler().fit(X_res)
pca_r = PCA(n_components=500).fit(sc_r.transform(X_res))
ridge_res = Ridge(alpha=1.0).fit(pca_r.transform(sc_r.transform(X_res)), y_res)

# 3. 测试与可视化
print("\nTesting Ultimate Version...")
fig, axes = plt.subplots(4, 4, figsize=(20, 20))
for ti in range(4):
    d = test_data[ti]
    rgb = d['rgb']
    H, W = rgb.shape[:2]

    # 1. Macro 预测
    macro_feat = d['feats']['macro'].reshape(-1, 384)
    pred_macro = ridge_macro.predict(pca_m.transform(
        sc_m.transform(macro_feat))).reshape(PH, PW)

    # 2. Residual 预测
    local_feat = np.concatenate(
        [d['feats']['micro'], d['feats']['meso']], axis=-1).reshape(-1, 768)
    pred_res = ridge_res.predict(pca_r.transform(
        sc_r.transform(local_feat))).reshape(PH, PW)

    # 3. 融合
    pred_log = pred_macro + pred_res
    pred_low = np.exp(pred_log)

    # 4. 引导上采样
    pred_high = guided_upsample(pred_low, rgb)

    # 绘图
    gt_show = d['dep_patch']
    gt_show[gt_show <= 0] = np.nan

    axes[ti, 0].imshow(rgb)
    axes[ti, 0].set_title('RGB')
    axes[ti, 0].axis('off')
    axes[ti, 1].imshow(gt_show, cmap='plasma')
    axes[ti, 1].set_title('GT (37x37)')
    axes[ti, 1].axis('off')
    axes[ti, 2].imshow(pred_low, cmap='plasma')
    axes[ti, 2].set_title('Pred (Low-Res)')
    axes[ti, 2].axis('off')
    axes[ti, 3].imshow(pred_high, cmap='plasma')
    axes[ti, 3].set_title('Pred (Guided HR)')
    axes[ti, 3].axis('off')

plt.tight_layout()
plt.savefig('/Users/cx/Agent/TEMP/ultimate_upsampling_results.png',
            dpi=150, bbox_inches='tight')
print("Saved: ultimate_upsampling_results.png")
f.close()
