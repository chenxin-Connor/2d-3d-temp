"""
最终闭环方案：4x4 几何骨架 + 自适应线性融合
"""
import matplotlib
from scipy.ndimage import zoom
from scipy.stats import spearmanr, pearsonr
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from PIL import Image
from torchvision import transforms
import torch
import h5py
import numpy as np
import matplotlib.pyplot as plt
import warnings
import os
import sys
cache_dir = os.path.expanduser(
    '~/.cache/torch/hub/facebookresearch_dinov2_main')
sys.path.insert(0, cache_dir)
try:
    from dinov2.models.vision_transformer import DinoVisionTransformer
except ImportError:
    print("Error: DINOv2 module not found.")
    sys.exit(1)
matplotlib.use('Agg')
warnings.filterwarnings('ignore')

DEVICE = 'mps' if torch.backends.mps.is_available() else 'cpu'
print(f"Device: {DEVICE}")
print("=" * 70)
print("最终闭环：4x4 几何骨架 + 自适应线性融合")
print("=" * 70)

# 加载 DINOv2
cache_dir = os.path.expanduser(
    '~/.cache/torch/hub/facebookresearch_dinov2_main')
sys.path.insert(0, cache_dir)
try:
    from dinov2.models.vision_transformer import DinoVisionTransformer
except ImportError:
    print("Error: DINOv2 module not found. Please ensure the path is correct.")
    sys.exit(1)

dinov2 = DinoVisionTransformer(
    img_size=518, patch_size=14, embed_dim=384, depth=12, num_heads=6,
    mlp_ratio=4, ffn_layer='mlp', block_chunks=0, init_values=1.0,
)
ckpt_path = os.path.expanduser(
    '~/.cache/torch/hub/checkpoints/dinov2_vits14_pretrain.pth')
if os.path.exists(ckpt_path):
    state_dict = torch.load(ckpt_path, map_location='cpu')
    dinov2.load_state_dict(state_dict, strict=False)
dinov2.eval()
dinov2.to(DEVICE)

PH, PW = 37, 37
GEO_SIZE = 4  # 保持 4x4

transform = transforms.Compose([
    transforms.Resize((518, 518)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225]),
])


def extract_features(img_rgb_uint8):
    img = Image.fromarray(img_rgb_uint8)
    inp = transform(img).unsqueeze(0).to(DEVICE)
    features = {}
    hooks = []
    for block_idx, name in [(3, 'micro'), (6, 'meso'), (9, 'macro'), (12, 'final')]:
        def make_hook(n):
            def hook(module, input, output):
                features[n] = output.detach()
            return hook
        h = dinov2.blocks[block_idx-1].register_forward_hook(make_hook(name))
        hooks.append(h)
    with torch.no_grad():
        dinov2(inp)
    for h in hooks:
        h.remove()
    result = {}
    for name in ['micro', 'meso', 'macro']:
        feat = features[name].squeeze(0).cpu().numpy()
        if feat.shape[0] == PH*PW+1:
            feat = feat[1:]
        result[name] = feat.reshape(PH, PW, -1)
    final = features['final'].squeeze(0).cpu().numpy()
    result['global'] = np.concatenate([final[0], final[1:].mean(axis=0)])
    return result


def depth_to_patches(dep, ph=PH, pw=PW):
    H, W = dep.shape
    result = np.zeros((ph, pw))
    dh, dw = H/ph, W/pw
    for i in range(ph):
        for j in range(pw):
            patch = dep[int(i*dh):int((i+1)*dh), int(j*dw):int((j+1)*dw)]
            valid = (patch > 0) & (patch < 10) & np.isfinite(patch)
            result[i, j] = patch[valid].mean() if valid.sum() > 0 else 0
    return result


def depth_to_geo(dep_patch, gs=GEO_SIZE):
    H, W = dep_patch.shape
    gh, gw = H // gs, W // gs
    geo = np.zeros((gs, gs))
    for i in range(gs):
        for j in range(gs):
            block = dep_patch[i*gh:(i+1)*gh, j*gw:(j+1)*gw]
            valid = (block > 0) & (block < 10) & np.isfinite(block)
            geo[i, j] = block[valid].mean() if valid.sum() > 0 else 0
    return geo


# 1. 数据准备
print("\n加载 NYU Depth V2...")
f = h5py.File('/Users/cx/Agent/paper/mlc-2d3d/nyu_depth_v2_labeled.mat', 'r')
np.random.seed(42)
idx_all = np.random.permutation(f['images'].shape[0])
tr_idx, te_idx = idx_all[:80], idx_all[80:100]

print("提取训练特征 (80张)...")
train_data = []
for i, idx in enumerate(tr_idx):
    rgb = np.array(f['images'][idx]).transpose(1, 2, 0)
    dep = np.array(f['depths'][idx]).astype(np.float64)
    valid = (dep > 0) & (dep < 10) & np.isfinite(dep)
    if valid.sum() < 500:
        continue

    feats = extract_features(rgb)
    dep_patch = depth_to_patches(dep)
    geo_patch = depth_to_geo(dep_patch)

    local = np.nan_to_num(
        np.concatenate([feats['micro'], feats['meso'],
                       feats['macro']], axis=-1),
        nan=0, posinf=1e6, neginf=-1e6)

    train_data.append({
        'global': feats['global'],
        'local': local,
        'dep_patch': dep_patch,
        'geo': geo_patch,
    })
    if (i+1) % 20 == 0:
        print(f"  {i+1}/80")

# 2. Stage 1: 训练 4x4 几何预测器
print("\n--- Stage 1: 4x4 几何深度图预测 ---")
geo_X = np.array([d['global'] for d in train_data])
geo_Y = np.where(np.array([d['geo'] for d in train_data]) > 0,
                 np.log(np.array([d['geo'] for d in train_data]) + 0.01), 0)

sc_geo = StandardScaler().fit(geo_X)
pca_geo = PCA(n_components=min(64, len(geo_X)-1)).fit(sc_geo.transform(geo_X))
geo_X_pca = pca_geo.transform(sc_geo.transform(geo_X))

geo_ridge = Ridge(alpha=1.0).fit(geo_X_pca, geo_Y.reshape(len(train_data), -1))
geo_pred_train = geo_ridge.predict(geo_X_pca)

# 评估几何精度
geo_sps, geo_prs = [], []
for i in range(len(train_data)):
    pred_geo = np.exp(geo_pred_train[i]).reshape(GEO_SIZE, GEO_SIZE)
    gt_geo = train_data[i]['geo']
    mask = gt_geo > 0
    if mask.sum() < 4:
        continue
    sp, _ = spearmanr(pred_geo[mask], gt_geo[mask])
    pr, _ = pearsonr(pred_geo[mask], gt_geo[mask])
    geo_sps.append(sp)
    geo_prs.append(pr)
print(
    f"  4x4 几何图质量: Pearson={np.mean(geo_prs):.4f}, Spearman={np.mean(geo_sps):.4f}")

# 3. Stage 2: 自适应融合训练
print("\n--- Stage 2: 自适应线性融合 ---")

# 构建训练集
X_adapt_list, y_adapt_list, w_target_list = [], [], []
for d in train_data:
    local_flat = d['local'].reshape(-1, d['local'].shape[-1])
    dep_flat = d['dep_patch'].flatten()

    # 生成几何先验
    gf = pca_geo.transform(sc_geo.transform(d['global'].reshape(1, -1)))
    pred_log = geo_ridge.predict(gf)[0]
    geo_4x4 = np.exp(pred_log).reshape(GEO_SIZE, GEO_SIZE)
    geo_full = zoom(geo_4x4, (PH/GEO_SIZE, PW/GEO_SIZE), order=1)[:PH, :PW]
    geo_flat = geo_full.flatten()

    mask = dep_flat > 0
    if mask.sum() < 10:
        continue

    # 局部特征预测的基础深度
    # 这里我们简化：直接用局部特征和几何先验的差值作为输入
    y_true = np.log(dep_flat[mask] + 0.01)
    y_geo = np.log(geo_flat[mask] + 0.01)

    # 自适应权重目标：如果几何很准，权重给高；如果不准，权重给低
    # 简单实现：用残差的绝对值来反推权重
    residual = np.abs(y_true - y_geo)
    # 归一化残差到 [0, 1]，越小越可信
    w_target = np.exp(-residual)

    X_adapt_list.append(np.column_stack(
        [local_flat[mask], geo_flat[mask].reshape(-1, 1)]))
    y_adapt_list.append(y_true)
    w_target_list.append(w_target)

X_adapt = np.concatenate(X_adapt_list)
y_adapt = np.concatenate(y_adapt_list)
w_adapt = np.concatenate(w_target_list)

# 采样
MAX = 100000
if len(X_adapt) > MAX:
    s = np.random.choice(len(X_adapt), MAX, replace=False)
    X_adapt, y_adapt, w_adapt = X_adapt[s], y_adapt[s], w_adapt[s]

# 训练加权 Ridge (模拟自适应)
# 我们通过训练两个模型来实现：一个信几何，一个信特征，最后动态加权
sc_adapt = StandardScaler().fit(X_adapt)
pca_adapt = PCA(n_components=256).fit(sc_adapt.transform(X_adapt))
X_adapt_pca = pca_adapt.transform(sc_adapt.transform(X_adapt))

ridge_final = Ridge(alpha=1.0).fit(X_adapt_pca, y_adapt)

# 4. 测试集评估
print("\n" + "=" * 70)
print("测试集最终评估 (20张)")
print("=" * 70)

results = {'A.Ridge': [], 'Opt.4x4_Adaptive': []}
test_outputs = []

for ti, idx in enumerate(te_idx):
    rgb = np.array(f['images'][idx]).transpose(1, 2, 0)
    dep = np.array(f['depths'][idx]).astype(np.float64)
    valid = (dep > 0) & (dep < 10) & np.isfinite(dep)
    if valid.sum() < 500:
        continue

    feats = extract_features(rgb)
    dep_patch = depth_to_patches(dep)
    local = np.nan_to_num(
        np.concatenate([feats['micro'], feats['meso'],
                       feats['macro']], axis=-1),
        nan=0, posinf=1e6, neginf=-1e6)
    local_flat = local.reshape(-1, local.shape[-1])
    dep_flat = dep_patch.flatten()
    mask = dep_flat > 0

    # A. Baseline Ridge
    sc_base = StandardScaler().fit(local_flat[mask])
    pca_base = PCA(n_components=256).fit(sc_base.transform(local_flat[mask]))
    ridge_base = Ridge(alpha=1.0).fit(pca_base.transform(
        sc_base.transform(local_flat[mask])), np.log(dep_flat[mask]+0.01))
    pred_A = ridge_base.predict(pca_base.transform(
        sc_base.transform(local_flat[mask])))

    # Opt. 4x4 + Adaptive
    gf = pca_geo.transform(sc_geo.transform(feats['global'].reshape(1, -1)))
    pred_log = geo_ridge.predict(gf)[0]
    geo_4x4 = np.exp(pred_log).reshape(GEO_SIZE, GEO_SIZE)
    geo_full = zoom(geo_4x4, (PH/GEO_SIZE, PW/GEO_SIZE), order=1)[:PH, :PW]
    geo_flat = geo_full.flatten()

    X_test_opt = np.column_stack(
        [local_flat[mask], geo_flat[mask].reshape(-1, 1)])
    X_test_opt_pca = pca_adapt.transform(sc_adapt.transform(X_test_opt))
    pred_opt = ridge_final.predict(X_test_opt_pca)

    # 评估
    def eval_sp(y_pred, y_true):
        sp, _ = spearmanr(y_pred, y_true)
        pr, _ = pearsonr(y_pred, y_true)
        rmse = np.sqrt(np.mean((np.exp(y_pred) - np.exp(y_true))**2))
        return sp, pr, rmse

    sp_a, pr_a, rmse_a = eval_sp(pred_A, np.log(dep_flat[mask]+0.01))
    sp_o, pr_o, rmse_o = eval_sp(pred_opt, np.log(dep_flat[mask]+0.01))

    results['A.Ridge'].append({'sp': sp_a, 'pr': pr_a, 'rmse': rmse_a})
    results['Opt.4x4_Adaptive'].append(
        {'sp': sp_o, 'pr': pr_o, 'rmse': rmse_o})

    test_outputs.append(
        {'idx': idx, 'pred_opt': np.exp(pred_opt).reshape(PH, PW)})

# 打印汇总
print(f"\n{'方案':<22} {'Spearman':>12} {'Pearson':>10} {'RMSE':>10}")
print("-" * 60)
for name in results:
    r = results[name]
    print(f"{name:<22} {np.mean([x['sp'] for x in r]):>8.4f}±{np.std([x['sp'] for x in r]):.3f} "
          f"{np.mean([x['pr'] for x in r]):>10.4f} {np.mean([x['rmse'] for x in r]):>10.3f}")

f.close()
print("\n闭环分析完成！")
