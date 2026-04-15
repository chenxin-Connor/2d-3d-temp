"""
最终闭环方案：4x4 几何骨架 + 自适应线性融合 (修正版 - 无数据泄露)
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

# 加载 DINOv2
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
    result = {n: feats[n].squeeze(0).cpu().numpy()[1:].reshape(PH, PW, -1) if feats[n].shape[1]
              > 1 else feats[n].squeeze(0).cpu().numpy()[1:] for n in ['micro', 'meso', 'macro']}
    final = feats['final'].squeeze(0).cpu().numpy()
    result['global'] = np.concatenate([final[0], final[1:].mean(axis=0)])
    return result


def get_patches(dep, ph=PH, pw=PW):
    H, W = dep.shape
    res = np.zeros((ph, pw))
    for i in range(ph):
        for j in range(pw):
            p = dep[int(i*H/ph):int((i+1)*H/ph), int(j*W/pw):int((j+1)*W/pw)]
            v = (p > 0) & (p < 10) & np.isfinite(p)
            res[i, j] = p[v].mean() if v.sum() > 0 else 0
    return res


def get_geo(dep_p, gs=GEO_SIZE):
    H, W = dep_p.shape
    gh, gw = H//gs, W//gs
    geo = np.zeros((gs, gs))
    for i in range(gs):
        for j in range(gs):
            b = dep_p[i*gh:(i+1)*gh, j*gw:(j+1)*gw]
            v = (b > 0) & (b < 10) & np.isfinite(b)
            geo[i, j] = b[v].mean() if v.sum() > 0 else 0
    return geo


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
        dp = get_patches(dep)
        local = np.nan_to_num(np.concatenate(
            [feats['micro'], feats['meso'], feats['macro']], axis=-1), 0, 1e6, -1e6)
        data = {'global': feats['global'], 'local': local, 'dep': dp}
        if is_tr:
            data['geo'] = get_geo(dp)
        (train_data if is_tr else test_data).append(data)

# 2. 训练全局模型
print("Training Global Models...")
# A. Baseline Ridge
X_tr = np.array([d['local'].reshape(-1, 1152)
                for d in train_data]).reshape(-1, 1152)
y_tr = np.log(np.array([d['dep'].flatten()
              for d in train_data]).flatten() + 0.01)
mask_tr = y_tr > 0
X_tr, y_tr = X_tr[mask_tr], y_tr[mask_tr]

sc_A = StandardScaler().fit(X_tr)
pca_A = PCA(n_components=256).fit(sc_A.transform(X_tr))
ridge_A = Ridge(alpha=1.0).fit(pca_A.transform(sc_A.transform(X_tr)), y_tr)

# B. Geo Predictor
X_g = np.array([d['global'] for d in train_data])
Y_g = np.where(np.array([d['geo'] for d in train_data]) > 0, np.log(
    np.array([d['geo'] for d in train_data]) + 0.01), 0)
sc_g = StandardScaler().fit(X_g)
pca_g = PCA(n_components=64).fit(sc_g.transform(X_g))
ridge_g = Ridge(alpha=1.0).fit(pca_g.transform(
    sc_g.transform(X_g)), Y_g.reshape(len(train_data), -1))

# C. Adaptive Fusion (Global)
# 简单实现：将几何先验作为额外特征拼接到局部特征后
print("Training Adaptive Fusion...")
X_c_list, y_c_list = [], []
for d in train_data:
    gf = pca_g.transform(sc_g.transform(d['global'].reshape(1, -1)))
    geo_4x4 = np.exp(ridge_g.predict(gf)[0]).reshape(GEO_SIZE, GEO_SIZE)
    geo_full = zoom(geo_4x4, (PH/GEO_SIZE, PW/GEO_SIZE), order=1)[:PH, :PW]
    lf = d['local'].reshape(-1, 1152)
    gf_flat = geo_full.flatten()
    mask = d['dep'].flatten() > 0
    X_c_list.append(np.column_stack([lf[mask], gf_flat[mask].reshape(-1, 1)]))
    y_c_list.append(np.log(d['dep'].flatten()[mask] + 0.01))

X_c = np.concatenate(X_c_list)
y_c = np.concatenate(y_c_list)
sc_C = StandardScaler().fit(X_c)
pca_C = PCA(n_components=256).fit(sc_C.transform(X_c))
ridge_C = Ridge(alpha=1.0).fit(pca_C.transform(sc_C.transform(X_c)), y_c)

# 3. 测试
print("\nTesting...")
results = {'A.Baseline_Ridge': [], 'C.Geo_Fusion': []}
for d in test_data:
    lf = d['local'].reshape(-1, 1152)
    dep_f = d['dep'].flatten()
    mask = dep_f > 0

    # A
    pred_A = ridge_A.predict(pca_A.transform(sc_A.transform(lf[mask])))

    # C
    gf = pca_g.transform(sc_g.transform(d['global'].reshape(1, -1)))
    geo_4x4 = np.exp(ridge_g.predict(gf)[0]).reshape(GEO_SIZE, GEO_SIZE)
    geo_full = zoom(geo_4x4, (PH/GEO_SIZE, PW/GEO_SIZE), order=1)[:PH, :PW]
    X_test_c = np.column_stack(
        [lf[mask], geo_full.flatten()[mask].reshape(-1, 1)])
    pred_C = ridge_C.predict(pca_C.transform(sc_C.transform(X_test_c)))

    def ev(y_p, y_t):
        s, _ = spearmanr(y_p, y_t)
        p, _ = pearsonr(y_p, y_t)
        r = np.sqrt(np.mean((np.exp(y_p)-np.exp(y_t))**2))
        return s, p, r

    s_a, p_a, r_a = ev(pred_A, np.log(dep_f[mask]+0.01))
    s_c, p_c, r_c = ev(pred_C, np.log(dep_f[mask]+0.01))
    results['A.Baseline_Ridge'].append((s_a, p_a, r_a))
    results['C.Geo_Fusion'].append((s_c, p_c, r_c))

print(f"\n{'Scheme':<25} {'Spearman':>10} {'Pearson':>10} {'RMSE':>10}")
for k, v in results.items():
    vs = np.array(v)
    print(
        f"{k:<25} {vs[:, 0].mean():>8.4f}±{vs[:, 0].std():.3f} {vs[:, 1].mean():>10.4f} {vs[:, 2].mean():>10.3f}")

f.close()
print("\nFinal Closed Loop Complete.")
