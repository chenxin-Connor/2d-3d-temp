"""
优化版3D重建：4×4几何图 + 自适应融合

改进1: 自适应融合 — 根据几何先验置信度动态混合 C1和A
改进2: 4×4几何深度图 (比8×8更精准, Pearson 0.952 vs 0.935)
改进3: 置信度预测 — 从全局特征预测几何先验可靠性

对比: A(纯Ridge) vs B(纯4×4几何) vs C(几何+残差) vs Opt(自适应融合)
"""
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
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings('ignore')

DEVICE = 'mps' if torch.backends.mps.is_available() else 'cpu'
print(f"Device: {DEVICE}")
print("=" * 70)
print("优化版3D重建：4×4几何图 + 自适应融合")
print("=" * 70)

FX, FY = 518.8579, 519.4696
CX, CY = 325.5824, 253.7361

# =============================================================================
# 0. DINOv2 (本地缓存)
# =============================================================================
print("加载 DINOv2 ViT-S/14...")
import sys, os
cache_dir = os.path.expanduser('~/.cache/torch/hub/facebookresearch_dinov2_main')
sys.path.insert(0, cache_dir)
from dinov2.models.vision_transformer import DinoVisionTransformer

dinov2 = DinoVisionTransformer(
    img_size=518, patch_size=14, embed_dim=384, depth=12, num_heads=6,
    mlp_ratio=4, ffn_layer='mlp', block_chunks=0, init_values=1.0,
)
ckpt_path = os.path.expanduser('~/.cache/torch/hub/checkpoints/dinov2_vits14_pretrain.pth')
state_dict = torch.load(ckpt_path, map_location='cpu')
dinov2.load_state_dict(state_dict, strict=False)
dinov2.eval()
dinov2.to(DEVICE)

PH, PW = 37, 37
GEO_SIZE = 4  # 4×4 (比8×8更精准, Pearson 0.952 vs 0.935)

transform = transforms.Compose([
    transforms.Resize((518, 518)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])

def extract_features(img_rgb_uint8):
    img = Image.fromarray(img_rgb_uint8)
    inp = transform(img).unsqueeze(0).to(DEVICE)
    features = {}
    hooks = []
    for block_idx, name in [(3,'micro'),(6,'meso'),(9,'macro'),(12,'final')]:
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
    for name in ['micro','meso','macro']:
        feat = features[name].squeeze(0).cpu().numpy()
        if feat.shape[0] == PH*PW+1: feat = feat[1:]
        result[name] = feat.reshape(PH, PW, -1)
    final = features['final'].squeeze(0).cpu().numpy()
    result['global'] = np.concatenate([final[0], final[1:].mean(axis=0)])
    return result

# =============================================================================
# 1. 数据
# =============================================================================
print("加载 NYU Depth V2...")
f = h5py.File('/Users/cx/Agent/paper/mlc-2d3d/nyu_depth_v2_labeled.mat', 'r')
np.random.seed(42)
idx_all = np.random.permutation(f['images'].shape[0])
tr_idx, te_idx = idx_all[:80], idx_all[80:100]

def depth_to_patches(dep, ph=PH, pw=PW):
    H, W = dep.shape
    result = np.zeros((ph, pw))
    dh, dw = H/ph, W/pw
    for i in range(ph):
        for j in range(pw):
            patch = dep[int(i*dh):int((i+1)*dh), int(j*dw):int((j+1)*dw)]
            valid = (patch > 0) & (patch < 10) & np.isfinite(patch)
            result[i,j] = patch[valid].mean() if valid.sum() > 0 else 0
    return result

def depth_to_geo(dep_patch, gs=GEO_SIZE):
    H, W = dep_patch.shape
    gh, gw = H // gs, W // gs
    geo = np.zeros((gs, gs))
    for i in range(gs):
        for j in range(gs):
            block = dep_patch[i*gh:(i+1)*gh, j*gw:(j+1)*gw]
            valid = (block > 0) & (block < 10) & np.isfinite(block)
            geo[i,j] = block[valid].mean() if valid.sum() > 0 else 0
    return geo

# =============================================================================
# 2. 提取特征
# =============================================================================
print("提取训练特征 (80张)...")
train_data = []
for i, idx in enumerate(tr_idx):
    rgb = np.array(f['images'][idx]).transpose(1,2,0)
    dep = np.array(f['depths'][idx]).astype(np.float64)
    valid = (dep > 0) & (dep < 10) & np.isfinite(dep)
    if valid.sum() < 500: continue
    feats = extract_features(rgb)
    dep_patch = depth_to_patches(dep)
    geo_patch = depth_to_geo(dep_patch)
    local = np.nan_to_num(
        np.concatenate([feats['micro'], feats['meso'], feats['macro']], axis=-1),
        nan=0, posinf=1e6, neginf=-1e6)
    train_data.append({
        'global': feats['global'], 'local': local,
        'dep_patch': dep_patch, 'geo': geo_patch,
    })
    if (i+1) % 20 == 0: print(f"  {i+1}/80")
print(f"  有效: {len(train_data)} 张")

# =============================================================================
# 3. Stage 1: 几何深度图 (8×8=64 params)
# =============================================================================
print("\n--- Stage 1: 几何深度图 (4×4) ---")

geo_X = np.array([d['global'] for d in train_data])
geo_Y = np.array([d['geo'].flatten() for d in train_data])  # (80, 64)
geo_Y_log = np.where(geo_Y > 0, np.log(geo_Y + 0.01), 0)

sc_geo = StandardScaler().fit(geo_X)
pca_geo = PCA(n_components=min(64, len(geo_X)-1)).fit(sc_geo.transform(geo_X))
geo_X_pca = pca_geo.transform(sc_geo.transform(geo_X))

geo_ridge = Ridge(alpha=1.0).fit(geo_X_pca, geo_Y_log)

# 评估
geo_sps, geo_prs = [], []
for i in range(len(train_data)):
    pred = np.exp(geo_ridge.predict(geo_X_pca)[i]).reshape(GEO_SIZE, GEO_SIZE)
    gt = train_data[i]['geo']
    mask = gt > 0
    if mask.sum() < 4: continue
    sp, _ = spearmanr(pred[mask], gt[mask])
    pr, _ = pearsonr(pred[mask], gt[mask])
    geo_sps.append(sp); geo_prs.append(pr)
print(f"  几何深度图(训练集): Pearson={np.mean(geo_prs):.4f}, Spearman={np.mean(geo_sps):.4f}")

# =============================================================================
# 4. 置信度模型 (改进1)
# =============================================================================
print("\n--- 置信度模型 ---")
# 对每张训练图, 计算几何先验的Spearman作为"置信度"
train_confidences = []
for i in range(len(train_data)):
    pred_geo_log = geo_ridge.predict(geo_X_pca)[i]
    pred_geo = np.exp(pred_geo_log).reshape(GEO_SIZE, GEO_SIZE)
    # 上采样到37×37
    geo_up = zoom(pred_geo, (PH/GEO_SIZE, PW/GEO_SIZE), order=1)[:PH, :PW]
    dep_p = train_data[i]['dep_patch']
    mask = (dep_p > 0) & (geo_up > 0)
    if mask.sum() < 10:
        train_confidences.append(0.0)
    else:
        sp, _ = spearmanr(geo_up[mask], dep_p[mask])
        train_confidences.append(max(sp, 0.0))  # clip to [0, 1]

train_confidences = np.array(train_confidences)
print(f"  训练集置信度: mean={train_confidences.mean():.4f}, "
      f"min={train_confidences.min():.4f}, max={train_confidences.max():.4f}")

# 训练置信度预测器: global features → confidence
conf_ridge = Ridge(alpha=1.0).fit(geo_X_pca, train_confidences)

# =============================================================================
# 5. Stage 2: 局部特征 → 深度
# =============================================================================
print("\n--- Stage 2: 特征融合 ---")

def predict_geo_depth(global_feat):
    gf = pca_geo.transform(sc_geo.transform(global_feat.reshape(1,-1)))
    pred_log = geo_ridge.predict(gf)[0]
    geo_8x8 = np.exp(pred_log).reshape(GEO_SIZE, GEO_SIZE)
    geo_full = zoom(geo_8x8, (PH/GEO_SIZE, PW/GEO_SIZE), order=1)[:PH, :PW]
    # 置信度
    conf = np.clip(conf_ridge.predict(gf)[0], 0, 1)
    return geo_full, conf

print("  构建训练数据...")
X_A_list, X_C_list, y_list, res_list = [], [], [], []

for d in train_data:
    local_flat = d['local'].reshape(-1, d['local'].shape[-1])
    dep_flat = d['dep_patch'].flatten()
    geo_prior, _ = predict_geo_depth(d['global'])
    geo_flat = geo_prior.flatten()

    mask = dep_flat > 0
    if mask.sum() < 10: continue

    X_A_list.append(local_flat[mask])
    y_list.append(np.log(dep_flat[mask] + 0.01))

    G = geo_flat[mask].reshape(-1, 1)
    y_geo = np.log(geo_flat[mask] + 0.01)
    y_true = np.log(dep_flat[mask] + 0.01)
    residual = y_true - y_geo

    feat_C = np.concatenate([
        local_flat[mask], local_flat[mask] * G, G, np.log(G + 0.01),
    ], axis=1)
    X_C_list.append(feat_C)
    res_list.append(residual)

X_A = np.concatenate(X_A_list)
X_C = np.concatenate(X_C_list)
y_all = np.concatenate(y_list)
res_all = np.concatenate(res_list)

MAX = 150000
if len(X_A) > MAX:
    s = np.random.choice(len(X_A), MAX, replace=False)
    X_A, X_C, y_all, res_all = X_A[s], X_C[s], y_all[s], res_all[s]

print(f"  A: {X_A.shape}, C: {X_C.shape}")

# 训练
print("  训练...")
sc_A = StandardScaler().fit(X_A)
pca_A = PCA(n_components=500).fit(sc_A.transform(X_A))
ridge_A = Ridge(alpha=1.0).fit(pca_A.transform(sc_A.transform(X_A)), y_all)

sc_C = StandardScaler().fit(X_C)
pca_C = PCA(n_components=500).fit(sc_C.transform(X_C))
ridge_C = Ridge(alpha=1.0).fit(pca_C.transform(sc_C.transform(X_C)), res_all)

print("  训练完成")

# =============================================================================
# 6. 测试
# =============================================================================
print("\n" + "=" * 70)
print("测试集评估 (20张)")
print("=" * 70)

def evaluate(pred_flat, dep_flat):
    mask = dep_flat > 0
    if mask.sum() < 10: return 0, 0, 0.5, 0
    sp, _ = spearmanr(pred_flat[mask], dep_flat[mask])
    pr_log, _ = pearsonr(pred_flat[mask], np.log(dep_flat[mask]+0.01))
    vd = dep_flat[mask]; vp = np.exp(pred_flat[mask])
    n = min(1000, len(vd))
    ia, ib = np.random.choice(len(vd), n), np.random.choice(len(vd), n)
    pw = np.mean((vd[ia] < vd[ib]) == (vp[ia] < vp[ib]))
    rmse = np.sqrt(np.mean((vp - vd)**2))
    return sp, pr_log, pw, rmse

all_res = {k: {'sp':[],'pr':[],'pw':[],'rmse':[]} for k in
           ['A.Ridge', 'B.Geo4x4', 'C.GeoRes', 'Opt.Adaptive']}
all_confs = []  # 置信度

for ti, idx in enumerate(te_idx):
    rgb = np.array(f['images'][idx]).transpose(1,2,0)
    dep = np.array(f['depths'][idx]).astype(np.float64)
    valid = (dep > 0) & (dep < 10) & np.isfinite(dep)
    if valid.sum() < 500: continue

    feats = extract_features(rgb)
    dep_patch = depth_to_patches(dep)
    local = np.nan_to_num(
        np.concatenate([feats['micro'], feats['meso'], feats['macro']], axis=-1),
        nan=0, posinf=1e6, neginf=-1e6)
    local_flat = local.reshape(-1, local.shape[-1])
    dep_flat = dep_patch.flatten()

    # 几何先验 + 置信度
    geo_prior, conf = predict_geo_depth(feats['global'])
    geo_flat = geo_prior.flatten()
    all_confs.append(conf)

    # A: 纯Ridge
    pred_A = ridge_A.predict(pca_A.transform(sc_A.transform(local_flat)))
    sp, pr, pw, rmse = evaluate(pred_A, dep_flat)
    for k, v in zip(['sp','pr','pw','rmse'], [sp,pr,pw,rmse]):
        all_res['A.Ridge'][k].append(v)

    # B: 纯几何先验 (4×4)
    pred_B = np.log(geo_flat + 0.01)
    sp, pr, pw, rmse = evaluate(pred_B, dep_flat)
    for k, v in zip(['sp','pr','pw','rmse'], [sp,pr,pw,rmse]):
        all_res['B.Geo4x4'][k].append(v)

    # C: 几何+残差
    G = geo_flat.reshape(-1, 1)
    feat_C = np.concatenate([local_flat, local_flat*G, G, np.log(G+0.01)], axis=1)
    residual = ridge_C.predict(pca_C.transform(sc_C.transform(feat_C)))
    pred_C = np.log(geo_flat + 0.01) + residual
    sp, pr, pw, rmse = evaluate(pred_C, dep_flat)
    for k, v in zip(['sp','pr','pw','rmse'], [sp,pr,pw,rmse]):
        all_res['C.GeoRes'][k].append(v)

    # Opt: 自适应融合
    # conf 高 → 信任 C; conf 低 → 信任 A
    pred_opt = conf * pred_C + (1 - conf) * pred_A
    sp, pr, pw, rmse = evaluate(pred_opt, dep_flat)
    for k, v in zip(['sp','pr','pw','rmse'], [sp,pr,pw,rmse]):
        all_res['Opt.Adaptive'][k].append(v)

# 打印
print(f"\n{'方案':<22} {'Spearman':>12} {'Pearson':>10} {'PW':>8} {'RMSE':>8}")
print("-" * 65)
for name in all_res:
    r = all_res[name]
    print(f"{name:<22} {np.mean(r['sp']):>8.4f}±{np.std(r['sp']):.3f} "
          f"{np.mean(r['pr']):>10.4f} {np.mean(r['pw']):>8.4f} {np.mean(r['rmse']):>8.3f}")

# 逐图
print(f"\n{'#':>3} {'A.Ridge':>8} {'B.Geo4':>8} {'C.Res':>8} {'Opt':>8} {'conf':>6} {'最佳':>8}")
print("-" * 60)
wins = {'A':0, 'B':0, 'C':0, 'Opt':0}
for ti in range(len(all_res['A.Ridge']['sp'])):
    sps = {k.split('.')[0]: all_res[k]['sp'][ti] for k in all_res}
    best = max(sps, key=sps.get)
    wins[best] += 1
    conf_val = all_confs[ti]
    print(f"{ti+1:>3} {sps['A']:>8.4f} {sps['B']:>8.4f} {sps['C']:>8.4f} "
          f"{sps['Opt']:>8.4f} {conf_val:>6.3f} {best:>8}")
print(f"\n胜出: {wins}")

# =============================================================================
# 7. 可视化
# =============================================================================
print("\n生成可视化...")
n_vis = min(6, len(all_res['A.Ridge']['sp']))
fig, axes = plt.subplots(n_vis, 6, figsize=(30, 4*n_vis))
if n_vis == 1: axes = axes[np.newaxis, :]

for ti in range(n_vis):
    idx = te_idx[ti]
    rgb = np.array(f['images'][idx]).transpose(1,2,0)
    dep = np.array(f['depths'][idx]).astype(np.float64)
    dep_show = dep.copy()
    dep_show[dep_show <= 0] = np.nan
    H, W = dep.shape

    # 各方案上采样
    pred_names = ['A.Ridge', 'B.Geo4x4', 'C.GeoRes', 'Opt.Adaptive']
    # 只提取一次特征
    feats = extract_features(rgb)
    dep_patch = depth_to_patches(dep)
    local = np.nan_to_num(
        np.concatenate([feats['micro'], feats['meso'], feats['macro']], axis=-1),
        nan=0, posinf=1e6, neginf=-1e6)
    local_flat = local.reshape(-1, local.shape[-1])
    geo_prior_v, conf_v = predict_geo_depth(feats['global'])
    geo_flat_v = geo_prior_v.flatten()

    # 预计算各方案
    pred_A_v = ridge_A.predict(pca_A.transform(sc_A.transform(local_flat)))
    G_v = geo_flat_v.reshape(-1,1)
    feat_C_v = np.concatenate([local_flat, local_flat*G_v, G_v, np.log(G_v+0.01)], axis=1)
    residual_v = ridge_C.predict(pca_C.transform(sc_C.transform(feat_C_v)))
    pred_C_v = np.log(geo_flat_v+0.01) + residual_v

    preds = {
        'A.Ridge': pred_A_v,
        'B.Geo4x4': np.log(geo_flat_v + 0.01),
        'C.GeoRes': pred_C_v,
        'Opt.Adaptive': conf_v * pred_C_v + (1-conf_v) * pred_A_v,
    }

    for si, name in enumerate(pred_names):
        pred = preds[name]

        pred_depth = np.exp(pred).reshape(PH, PW)
        pred_up = zoom(pred_depth, (H/PH, W/PW), order=1)
        sp = all_res[name]['sp'][ti]
        label = f"{name.split('.')[0]}(ρ={sp:.3f})"

        if si == 0:
            axes[ti, 0].imshow(rgb)
            axes[ti, 0].set_title('RGB')
            axes[ti, 0].axis('off')
            axes[ti, 1].imshow(dep_show, cmap='plasma', vmin=0, vmax=8)
            axes[ti, 1].set_title('GT')
            axes[ti, 1].axis('off')

        im = axes[ti, si+2].imshow(pred_up, cmap='plasma')
        axes[ti, si+2].set_title(label)
        axes[ti, si+2].axis('off')

plt.tight_layout()
plt.savefig('/Users/cx/Agent/paper/mlc-2d3d/optimized_3d_results.png', dpi=150, bbox_inches='tight')
print("已保存: optimized_3d_results.png")

print("\n" + "=" * 70)
print("实验完成")
print("=" * 70)
f.close()
