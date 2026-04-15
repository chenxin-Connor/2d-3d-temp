"""
几何约束3D重建：粗到细两阶段

Stage 1: 全局特征 → 低分辨率几何深度图 (4×4=16 params) → 上采样到 37×37
Stage 2: 局部特征 → 残差校正 → 最终深度图
     Depth = Geometric_Prior × (1 + Residual)

加上NYU相机内参 → 3D点云重建

80训练 / 20测试, 全程线性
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
print("几何约束3D重建：粗到细两阶段")
print("=" * 70)

# NYU Depth V2 相机内参
FX, FY = 518.8579, 519.4696
CX, CY = 325.5824, 253.7361

# =============================================================================
# 0. DINOv2
# =============================================================================
print("加载 DINOv2 ViT-S/14 (本地缓存)...")
import sys, os
# 直接从本地缓存加载
cache_dir = os.path.expanduser('~/.cache/torch/hub/facebookresearch_dinov2_main')
sys.path.insert(0, cache_dir)
from dinov2.models.vision_transformer import DinoVisionTransformer
import torch.nn as nn

dinov2 = DinoVisionTransformer(
    img_size=518, patch_size=14, embed_dim=384, depth=12, num_heads=6,
    mlp_ratio=4, ffn_layer='mlp', block_chunks=0, init_values=1.0,
)
# 加载预训练权重
ckpt_path = os.path.expanduser('~/.cache/torch/hub/checkpoints/dinov2_vits14_pretrain.pth')
if os.path.exists(ckpt_path):
    state_dict = torch.load(ckpt_path, map_location='cpu')
    dinov2.load_state_dict(state_dict, strict=False)
else:
    print("  警告: 未找到预训练权重, 使用随机初始化")
dinov2.eval()
dinov2.to(DEVICE)

PH, PW = 37, 37
GEO_SIZE = 4  # 几何深度图分辨率 4×4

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
    """GT深度图 → 低分辨率几何深度图 (4×4)"""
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
        'global': feats['global'],
        'local': local,
        'dep_patch': dep_patch,
        'geo': geo_patch,
    })
    if (i+1) % 20 == 0: print(f"  {i+1}/80")

print(f"  有效: {len(train_data)} 张")

# =============================================================================
# 3. Stage 1: 全局特征 → 几何深度图
# =============================================================================
print("\n--- Stage 1: 全局特征 → 几何深度图 ---")

geo_X = np.array([d['global'] for d in train_data])
geo_Y = np.array([d['geo'].flatten() for d in train_data])  # (80, 16)
# 用log深度
geo_Y_log = np.log(geo_Y[geo_Y > 0].mean() * np.ones_like(geo_Y) + 0.01)  # avoid log(0)
# Actually, predict log of depth, handle zeros
geo_Y_log = np.where(geo_Y > 0, np.log(geo_Y + 0.01), 0)

sc_geo = StandardScaler().fit(geo_X)
pca_geo = PCA(n_components=min(64, len(geo_X)-1)).fit(sc_geo.transform(geo_X))
geo_X_pca = pca_geo.transform(sc_geo.transform(geo_X))

# 16个Ridge (每个4×4位置一个)
geo_ridge = Ridge(alpha=1.0).fit(geo_X_pca, geo_Y_log)
geo_pred_train = geo_ridge.predict(geo_X_pca)

# 评估几何深度图质量
geo_sps, geo_prs = [], []
for i in range(len(train_data)):
    pred_geo = np.exp(geo_pred_train[i]).reshape(GEO_SIZE, GEO_SIZE)
    gt_geo = train_data[i]['geo']
    mask = gt_geo > 0
    if mask.sum() < 4: continue
    sp, _ = spearmanr(pred_geo[mask], gt_geo[mask])
    pr, _ = pearsonr(pred_geo[mask], gt_geo[mask])
    geo_sps.append(sp); geo_prs.append(pr)
print(f"  几何深度图(训练集): Pearson={np.mean(geo_prs):.4f}, Spearman={np.mean(geo_sps):.4f}")

# =============================================================================
# 4. Stage 2: 局部特征 × 几何先验 → 残差
# =============================================================================
print("\n--- Stage 2: 局部特征 × 几何先验 → 深度 ---")

def predict_geo_depth(global_feat, geo_model, sc, pca):
    """从全局特征预测几何深度图 → 上采样到 37×37"""
    gf = pca.transform(sc.transform(global_feat.reshape(1,-1)))
    pred_log = geo_model.predict(gf)[0]
    geo_4x4 = np.exp(pred_log).reshape(GEO_SIZE, GEO_SIZE)
    # 上采样到 37×37
    geo_full = zoom(geo_4x4, (PH/GEO_SIZE, PW/GEO_SIZE), order=1)[:PH, :PW]
    return geo_full

# 构建训练集
print("  构建训练数据...")
X_A_list, X_C_list, y_list = [], [], []
residual_list = []

for d in train_data:
    local_flat = d['local'].reshape(-1, d['local'].shape[-1])
    dep_flat = d['dep_patch'].flatten()

    # 几何先验
    geo_prior = predict_geo_depth(d['global'], geo_ridge, sc_geo, pca_geo)
    geo_flat = geo_prior.flatten()

    mask = dep_flat > 0
    if mask.sum() < 10: continue

    # A: 纯局部特征 (baseline)
    X_A_list.append(local_flat[mask])
    y_list.append(np.log(dep_flat[mask] + 0.01))

    # C: 局部特征 × 几何先验 + 几何先验本身
    G = geo_flat[mask].reshape(-1, 1)
    # 残差目标: log(depth) - log(geo_prior) = log(depth/geo_prior)
    y_geo = np.log(geo_flat[mask] + 0.01)
    y_true = np.log(dep_flat[mask] + 0.01)
    residual_target = y_true - y_geo  # 残差

    feat_C = np.concatenate([
        local_flat[mask],          # 原始特征
        local_flat[mask] * G,      # 特征 × 几何
        G,                          # 几何先验
        np.log(G + 0.01),          # log几何先验
    ], axis=1)
    X_C_list.append(feat_C)
    residual_list.append(residual_target)

X_A = np.concatenate(X_A_list)
X_C = np.concatenate(X_C_list)
y_all = np.concatenate(y_list)
res_all = np.concatenate(residual_list)

MAX = 150000
if len(X_A) > MAX:
    s = np.random.choice(len(X_A), MAX, replace=False)
    X_A, X_C, y_all, res_all = X_A[s], X_C[s], y_all[s], res_all[s]

print(f"  A: {X_A.shape}, C: {X_C.shape}")

# 训练
print("  训练...")
sc_A = StandardScaler().fit(X_A)
pca_A = PCA(n_components=256).fit(sc_A.transform(X_A))
ridge_A = Ridge(alpha=1.0).fit(pca_A.transform(sc_A.transform(X_A)), y_all)

sc_C = StandardScaler().fit(X_C)
pca_C = PCA(n_components=256).fit(sc_C.transform(X_C))
# C预测残差
ridge_C = Ridge(alpha=1.0).fit(pca_C.transform(sc_C.transform(X_C)), res_all)

# 也训练一个C_direct (直接预测depth, 不是残差)
ridge_C_direct = Ridge(alpha=1.0).fit(pca_C.transform(sc_C.transform(X_C)), y_all)

print("  训练完成")

# =============================================================================
# 5. 测试 + 3D重建
# =============================================================================
print("\n" + "=" * 70)
print("测试集评估 (20张) + 3D重建精度")
print("=" * 70)

def evaluate(pred_2d, dep_2d):
    pf, df = pred_2d.flatten(), dep_2d.flatten()
    mask = df > 0
    if mask.sum() < 10: return 0, 0, 0.5, 0
    sp, _ = spearmanr(pf[mask], df[mask])
    pr, _ = pearsonr(np.exp(pf[mask]) if pf.min() < 0 else pf[mask], df[mask])
    # 也算log空间的pearson
    pr_log, _ = pearsonr(pf[mask], np.log(df[mask]+0.01))
    vd, vp = df[mask], pf[mask] if pf.min() < -1 else np.exp(pf[mask])
    n = min(1000, len(vd))
    ia, ib = np.random.choice(len(vd), n), np.random.choice(len(vd), n)
    pw = np.mean((vd[ia] < vd[ib]) == (vp[ia] < vp[ib]))
    # RMSE (在有效像素上)
    rmse = np.sqrt(np.mean((vp - vd)**2))
    return sp, pr_log, pw, rmse

schemes = {
    "A.纯Ridge": [],
    "B.纯几何先验": [],
    "C1.几何+残差": [],
    "C2.几何+直接": [],
}

all_results = {k: {'sp':[],'pr':[],'pw':[],'rmse':[]} for k in schemes}
test_outputs = []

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

    # 几何先验
    geo_prior = predict_geo_depth(feats['global'], geo_ridge, sc_geo, pca_geo)
    geo_flat = geo_prior.flatten()

    # A: Baseline
    pred_A = ridge_A.predict(pca_A.transform(sc_A.transform(local_flat)))
    sp, pr, pw, rmse = evaluate(pred_A, dep_flat)
    for k, v in zip(['sp','pr','pw','rmse'], [sp,pr,pw,rmse]):
        all_results['A.纯Ridge'][k].append(v)

    # B: 纯几何先验
    pred_B = np.log(geo_flat + 0.01)
    sp, pr, pw, rmse = evaluate(pred_B, dep_flat)
    for k, v in zip(['sp','pr','pw','rmse'], [sp,pr,pw,rmse]):
        all_results['B.纯几何先验'][k].append(v)

    # C1: 几何先验 + 残差
    G = geo_flat.reshape(-1, 1)
    feat_C = np.concatenate([local_flat, local_flat*G, G, np.log(G+0.01)], axis=1)
    residual = ridge_C.predict(pca_C.transform(sc_C.transform(feat_C)))
    pred_C1 = np.log(geo_flat + 0.01) + residual
    sp, pr, pw, rmse = evaluate(pred_C1, dep_flat)
    for k, v in zip(['sp','pr','pw','rmse'], [sp,pr,pw,rmse]):
        all_results['C1.几何+残差'][k].append(v)

    # C2: 几何特征 + 直接预测
    pred_C2 = ridge_C_direct.predict(pca_C.transform(sc_C.transform(feat_C)))
    sp, pr, pw, rmse = evaluate(pred_C2, dep_flat)
    for k, v in zip(['sp','pr','pw','rmse'], [sp,pr,pw,rmse]):
        all_results['C2.几何+直接'][k].append(v)

    test_outputs.append({
        'idx': idx, 'rgb': rgb, 'dep': dep,
        'pred_A': np.exp(pred_A).reshape(PH, PW),
        'pred_B': geo_prior,
        'pred_C1': np.exp(pred_C1).reshape(PH, PW),
        'pred_C2': np.exp(pred_C2).reshape(PH, PW),
    })

# 打印结果
print(f"\n{'方案':<22} {'Spearman':>12} {'Pearson':>10} {'PW':>8} {'RMSE':>8}")
print("-" * 65)
for name in all_results:
    r = all_results[name]
    print(f"{name:<22} {np.mean(r['sp']):>8.4f}±{np.std(r['sp']):.3f} "
          f"{np.mean(r['pr']):>10.4f} {np.mean(r['pw']):>8.4f} {np.mean(r['rmse']):>8.3f}")

# 逐图
print(f"\n{'#':>3} {'A.Ridge':>8} {'B.几何':>8} {'C1.残差':>8} {'C2.直接':>8} {'最佳':>8}")
print("-" * 50)
wins = {'A':0,'B':0,'C1':0,'C2':0}
for ti in range(len(all_results['A.纯Ridge']['sp'])):
    sps = {k: all_results[k]['sp'][ti] for k in all_results}
    best = max(sps, key=sps.get)
    bkey = best.split('.')[0] if '.' in best else best
    if bkey in wins: wins[bkey] += 1
    elif 'C1' in best: wins['C1'] += 1
    elif 'C2' in best: wins['C2'] += 1
    print(f"{ti+1:>3} {sps['A.纯Ridge']:>8.4f} {sps['B.纯几何先验']:>8.4f} "
          f"{sps['C1.几何+残差']:>8.4f} {sps['C2.几何+直接']:>8.4f} {best[:3]:>8}")
print(f"\n胜出: {wins}")

# =============================================================================
# 6. 3D重建可视化
# =============================================================================
print("\n生成3D重建可视化...")
n_vis = min(4, len(test_outputs))
fig = plt.figure(figsize=(24, 6*n_vis))

for ti in range(n_vis):
    t = test_outputs[ti]
    H, W = t['dep'].shape
    dep_gt = t['dep'].copy()
    dep_gt[dep_gt<=0] = np.nan

    # 用最佳方案 (C1或C2中较好的) 上采样
    pred_best = t['pred_C1'] if all_results['C1.几何+残差']['sp'][ti] > all_results['A.纯Ridge']['sp'][ti] else t['pred_A']
    pred_up = zoom(pred_best, (H/PH, W/PW), order=1)

    # 生成3D点云 (稀疏采样)
    step = 8
    v_idx, u_idx = np.mgrid[0:H:step, 0:W:step]
    gt_z = dep_gt[::step, ::step].flatten()
    pred_z = pred_up[::step, ::step].flatten()
    u_flat = u_idx.flatten().astype(float)
    v_flat = v_idx.flatten().astype(float)

    # GT 3D
    gt_mask = ~np.isnan(gt_z) & (gt_z > 0) & (gt_z < 10)
    if gt_mask.sum() > 10:
        gt_x = (u_flat[gt_mask] - CX) * gt_z[gt_mask] / FX
        gt_y = (v_flat[gt_mask] - CY) * gt_z[gt_mask] / FY
        gt_zv = gt_z[gt_mask]

        ax = fig.add_subplot(n_vis, 5, ti*5+1, projection='3d')
        ax.scatter(gt_x, gt_zv, -gt_y, c=gt_zv, cmap='plasma', s=1, alpha=0.5)
        ax.set_xlabel('X'); ax.set_ylabel('Z'); ax.set_zlabel('Y')
        ax.set_title(f'GT 3D (图{ti+1})')
        ax.view_init(elev=20, azim=-60)

    # Pred 3D
    pred_mask = (pred_z > 0) & (pred_z < 15) & ~np.isnan(pred_z)
    if pred_mask.sum() > 10:
        pred_x = (u_flat[pred_mask] - CX) * pred_z[pred_mask] / FX
        pred_y = (v_flat[pred_mask] - CY) * pred_z[pred_mask] / FY
        pred_zv = pred_z[pred_mask]

        ax = fig.add_subplot(n_vis, 5, ti*5+2, projection='3d')
        ax.scatter(pred_x, pred_zv, -pred_y, c=pred_zv, cmap='plasma', s=1, alpha=0.5)
        ax.set_xlabel('X'); ax.set_ylabel('Z'); ax.set_zlabel('Y')
        ax.set_title('Predicted 3D')
        ax.view_init(elev=20, azim=-60)

    # RGB
    ax_rgb = fig.add_subplot(n_vis, 5, ti*5+3)
    ax_rgb.imshow(t['rgb'])
    ax_rgb.set_title('RGB')
    ax_rgb.axis('off')

    # GT depth
    ax_gt = fig.add_subplot(n_vis, 5, ti*5+4)
    ax_gt.imshow(dep_gt, cmap='plasma', vmin=0, vmax=8)
    ax_gt.set_title('GT Depth')
    ax_gt.axis('off')

    # Pred depth
    ax_pred = fig.add_subplot(n_vis, 5, ti*5+5)
    ax_pred.imshow(pred_up, cmap='plasma')
    sp = all_results['A.纯Ridge']['sp'][ti]
    ax_pred.set_title(f'Pred (ρ={sp:.3f})')
    ax_pred.axis('off')

plt.tight_layout()
plt.savefig('/Users/cx/Agent/paper/mlc-2d3d/3d_reconstruction_results.png', dpi=150, bbox_inches='tight')
print("已保存: 3d_reconstruction_results.png")

print("\n" + "=" * 70)
print("实验完成")
print("=" * 70)
f.close()
