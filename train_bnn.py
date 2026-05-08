"""
train_bnn.py
策略整合自三篇论文:
  Real-to-Binary (ICLR 2020): 中间层 attention map 匹配 + 渐进式教师-学生训练
  AdamBNN (ICML 2021)       : Adam 优化器 + Step1 wd=5e-6, Step2 wd=0 + 从 Step1 初始化
  ReActNet (ECCV 2020)      : KL 分布损失对齐最终输出

两阶段:
  Step1: 激活二值化 + 权重浮点, wd=5e-6, warmup=5, teacher=浮点模型
  Step2: 全二值化, 从 Step1 权重初始化, wd=0, teacher=Step1 模型
         不 clamp 潜权重以形成高置信度三峰分布 (AdamBNN)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader, WeightedRandomSampler
from torchvision import datasets, transforms
import numpy as np
import os
import shutil

# ==========================================
# 0. 配置
# ==========================================
PATCH_DIR   = r"C:\FPGA\BNN_LeNet5\coco_patches"
FLOAT_CKPT  = "float_pretrained.pth"
STEP1_CKPT  = "bnn_step1.pth"
BEST_CKPT   = "bnn_traffic_best.pth"
NUM_CLASSES = 4
CLASS_NAMES = ["pedestrian", "vehicle", "traffic_light", "background"]

# ==========================================
# 1. 二值化算子（标准 STE）
# ==========================================

class STESign(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):
        ctx.save_for_backward(x)
        return x.sign()

    @staticmethod
    def backward(ctx, grad_out):
        x, = ctx.saved_tensors
        grad = grad_out.clone()
        grad[x.abs() > 1] = 0
        return grad

def binarize(x):
    return STESign.apply(x)

# ==========================================
# 2. 网络定义（带中间层输出用于 attention matching）
# ==========================================

class FloatLeNet(nn.Module):
    """浮点 teacher，forward 返回 (logits, [feat1, feat2, feat3])"""
    def __init__(self):
        super().__init__()
        self.c0  = nn.Conv2d(1, 1, 5, 1, 2);  self.bn0 = nn.BatchNorm2d(1)
        self.c1  = nn.Conv2d(1, 6, 5, 1, 0);  self.bn1 = nn.BatchNorm2d(6)
        self.c3  = nn.Conv2d(6,16, 5, 1, 0);  self.bn2 = nn.BatchNorm2d(16)
        self.fc5 = nn.Linear(256,120);          self.bn3 = nn.BatchNorm1d(120)
        self.fc6 = nn.Linear(120, 84);          self.bn4 = nn.BatchNorm1d(84)
        self.fc7 = nn.Linear(84, NUM_CLASSES)
        self.pool = nn.MaxPool2d(2, 2)

    def forward(self, x, return_feats=False):
        f0 = torch.relu(self.bn0(self.c0(x)))
        f1 = self.pool(torch.relu(self.bn1(self.c1(f0))))
        f2 = self.pool(torch.relu(self.bn2(self.c3(f1))))
        f2_flat = f2.view(-1, 256)
        f3 = torch.relu(self.bn3(self.fc5(f2_flat)))
        f4 = torch.relu(self.bn4(self.fc6(f3)))
        out = self.fc7(f4)
        if return_feats:
            return out, [f0, f1, f2]
        return out


class LeNet5_Step1(nn.Module):
    """Step1: 激活二值化，权重浮点"""
    def __init__(self):
        super().__init__()
        self.c0  = nn.Conv2d(1, 1, 5, 1, 2);  self.bn0 = nn.BatchNorm2d(1)
        self.c1  = nn.Conv2d(1, 6, 5, 1, 0);  self.bn1 = nn.BatchNorm2d(6)
        self.c3  = nn.Conv2d(6,16, 5, 1, 0);  self.bn2 = nn.BatchNorm2d(16)
        self.fc5 = nn.Linear(256,120);          self.bn3 = nn.BatchNorm1d(120)
        self.fc6 = nn.Linear(120, 84);          self.bn4 = nn.BatchNorm1d(84)
        self.fc7 = nn.Linear(84, NUM_CLASSES)
        self.pool = nn.MaxPool2d(2, 2)

    def forward(self, x, return_feats=False):
        f0 = binarize(self.bn0(self.c0(x)))
        f1 = self.pool(binarize(self.bn1(self.c1(f0))))
        f2 = self.pool(binarize(self.bn2(self.c3(f1))))
        f2_flat = f2.view(-1, 256)
        f3 = binarize(self.bn3(self.fc5(f2_flat)))
        f4 = binarize(self.bn4(self.fc6(f3)))
        out = self.fc7(f4)
        if return_feats:
            return out, [f0, f1, f2]
        return out


class LeNet5_BNN(nn.Module):
    """Step2: 权重和激活全部二值化"""
    def __init__(self):
        super().__init__()
        self.c0  = nn.Conv2d(1, 1, 5, 1, 2);  self.bn0 = nn.BatchNorm2d(1)
        self.c1  = nn.Conv2d(1, 6, 5, 1, 0);  self.bn1 = nn.BatchNorm2d(6)
        self.c3  = nn.Conv2d(6,16, 5, 1, 0);  self.bn2 = nn.BatchNorm2d(16)
        self.fc5 = nn.Linear(256,120);          self.bn3 = nn.BatchNorm1d(120)
        self.fc6 = nn.Linear(120, 84);          self.bn4 = nn.BatchNorm1d(84)
        self.fc7 = nn.Linear(84, NUM_CLASSES)
        self.pool = nn.MaxPool2d(2, 2)

    def _bconv(self, x, layer):
        return F.conv2d(x, binarize(layer.weight), layer.bias,
                        layer.stride, layer.padding)

    def _blinear(self, x, layer):
        return F.linear(x, binarize(layer.weight), layer.bias)

    def forward(self, x, return_feats=False):
        f0 = binarize(self.bn0(self._bconv(x,  self.c0)))
        f1 = self.pool(binarize(self.bn1(self._bconv(f0, self.c1))))
        f2 = self.pool(binarize(self.bn2(self._bconv(f1, self.c3))))
        f2_flat = f2.view(-1, 256)
        f3 = binarize(self.bn3(self._blinear(f2_flat, self.fc5)))
        f4 = binarize(self.bn4(self._blinear(f3,      self.fc6)))
        out = self._blinear(f4, self.fc7)
        if return_feats:
            return out, [f0, f1, f2]
        return out

# ==========================================
# 3. 数据加载
# ==========================================

def get_train_transform():
    return transforms.Compose([
        transforms.Grayscale(1),
        transforms.RandomHorizontalFlip(),
        transforms.RandomAffine(degrees=10, translate=(0.05, 0.05)),
        transforms.ToTensor(),
    ])

def get_val_transform():
    return transforms.Compose([
        transforms.Grayscale(1),
        transforms.ToTensor(),
    ])

def make_loader(split, batch_size):
    t  = get_train_transform() if split == 'train' else get_val_transform()
    ds = datasets.ImageFolder(os.path.join(PATCH_DIR, split), transform=t)
    if split == 'train':
        counts  = np.bincount([s[1] for s in ds.samples], minlength=NUM_CLASSES)
        print(f"  [train] { {CLASS_NAMES[i]: int(counts[i]) for i in range(NUM_CLASSES)} }")
        weights = [1.0 / counts[s[1]] for s in ds.samples]
        sampler = WeightedRandomSampler(weights, len(ds), replacement=True)
        return DataLoader(ds, batch_size=batch_size, sampler=sampler, num_workers=0)
    return DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=0)

# ==========================================
# 4. 评估
# ==========================================

def evaluate(model, loader):
    model.eval()
    correct = 0
    cc = np.zeros(NUM_CLASSES)
    ct = np.zeros(NUM_CLASSES)
    with torch.no_grad():
        for data, target in loader:
            pred = model(data).argmax(1)
            correct += pred.eq(target).sum().item()
            for c in range(NUM_CLASSES):
                m = (target == c)
                cc[c] += pred[m].eq(target[m]).sum().item()
                ct[c] += m.sum().item()
    acc = 100. * correct / sum(ct)
    per = "  ".join(
        f"{CLASS_NAMES[c]}:{100.*cc[c]/max(ct[c],1):.1f}%" for c in range(NUM_CLASSES))
    return acc, per

# ==========================================
# 5. 损失函数
# ==========================================

def kl_loss(bnn_logits, teacher_logits, T=4.0):
    """ReActNet: KL 散度对齐最终输出分布"""
    p_t  = F.softmax(teacher_logits / T, dim=1)
    lp_b = F.log_softmax(bnn_logits  / T, dim=1)
    return F.kl_div(lp_b, p_t, reduction='batchmean') * (T ** 2)


def attention_map(feat):
    """
    Real-to-Binary: 空间 attention map
    Q = sum_c |A_c|^2，对 channel 求平方和，得到 [B, H, W]
    然后 L2 归一化展平为向量
    """
    # feat: [B, C, H, W]
    Q = feat.pow(2).sum(dim=1)          # [B, H, W]
    Q_flat = Q.view(Q.size(0), -1)      # [B, H*W]
    Q_norm = Q_flat / (Q_flat.norm(dim=1, keepdim=True) + 1e-8)
    return Q_norm


def attention_loss(bnn_feats, teacher_feats):
    """
    对每个中间层计算 attention map 的 L2 距离之和
    论文公式: L_att = sum_j ||Q_s/||Q_s|| - Q_t/||Q_t||||_2
    """
    loss = 0.0
    for bf, tf in zip(bnn_feats, teacher_feats):
        Q_s = attention_map(bf)
        Q_t = attention_map(tf)
        loss = loss + (Q_s - Q_t).pow(2).mean()
    return loss

# ==========================================
# 6. 权重迁移
# ==========================================

LAYER_NAMES = ['c0','c1','c3','fc5','fc6','fc7','bn0','bn1','bn2','bn3','bn4']

def copy_weights(src, dst):
    for name in LAYER_NAMES:
        getattr(dst, name).load_state_dict(
            getattr(src, name).state_dict())

# ==========================================
# 7. 单轮训练
# ==========================================

def train_one_epoch(model, loader, optimizer, ce, teacher,
                    kl_w=0.5, att_w=1000.0, clamp=True):
    """
    loss = CE + kl_w * KL(teacher||bnn) + att_w * attention_matching
    att_w=1000 参照 Real-to-Binary 论文量级（attention map 值很小）
    clamp: Step1 可限制潜权重范围；Step2 建议 False，允许权重超出 [-1,1]
           以形成 AdamBNN 论文所述的三峰高置信度分布
    """
    model.train()
    teacher.eval()
    total = 0
    for data, target in loader:
        optimizer.zero_grad()

        bnn_out, bnn_feats = model(data, return_feats=True)
        with torch.no_grad():
            t_out, t_feats = teacher(data, return_feats=True)

        loss_ce  = ce(bnn_out, target)
        loss_kl  = kl_loss(bnn_out, t_out)
        loss_att = attention_loss(bnn_feats, t_feats)

        loss = loss_ce + kl_w * loss_kl + att_w * loss_att
        loss.backward()
        optimizer.step()

        # Step1: 轻 clamp 维持稳定；Step2: 不 clamp，让潜权重增长到 ±1 之外形成高置信度
        if clamp:
            for n, p in model.named_parameters():
                if 'bn' not in n:
                    p.data.clamp_(-1, 1)

        total += loss_ce.item()   # 只记录 CE loss 方便观察
    return total / len(loader)

# ==========================================
# 8. 硬件导出
# ==========================================

def export_hardware_data(model, patch_dir):
    print("\n[Export] 生成硬件对齐文件...")
    save_dir = r"C:\FPGA\BNN_LeNet5\BNN_LeNet5\software\fpga_weights_bin"
    os.makedirs(save_dir, exist_ok=True)
    model.eval()

    def get_hw_params(conv, bn, scale_factor=1.0):
        w      = conv.weight.detach().numpy()
        b_conv = conv.bias.detach().numpy() if conv.bias is not None else np.zeros(w.shape[0])
        gamma  = bn.weight.detach().numpy()
        beta   = bn.bias.detach().numpy()
        mu     = bn.running_mean.detach().numpy()
        var    = bn.running_var.detach().numpy()
        scale  = gamma / (np.sqrt(var + bn.eps) + 1e-10)
        sign_g = np.sign(scale);  sign_g[sign_g == 0] = 1.0
        abs_sc = np.abs(scale)
        w_hw   = w * sign_g.reshape(-1,1,1,1) if w.ndim == 4 else w * sign_g.reshape(-1,1)
        w_fpga = np.where(w_hw >= 0, 1, 0).astype(int)
        thresh = np.floor(((mu - b_conv) * sign_g - beta / abs_sc) * scale_factor).astype(int)
        return w_fpga, thresh

    def save_weights(fname, arr):
        with open(os.path.join(save_dir, fname), 'w') as f:
            for v in arr.flatten(): f.write(f"{int(v)}\n")

    def save_thresh(fname, arr):
        with open(os.path.join(save_dir, fname), 'w') as f:
            for v in arr: f.write(f"{int(v) & 0xFFFF:016b}\n")

    def export_fc(w_mat, fname, sw=16):
        r, c = w_mat.shape
        chunks = (c + sw - 1) // sw
        pc = chunks * sw
        with open(os.path.join(save_dir, fname), 'w') as f:
            for row in w_mat:
                row_p = np.append(row, np.zeros(pc - c, dtype=int))
                for i in range(0, pc, sw):
                    f.write(''.join(map(str, row_p[i:i+sw][::-1])) + '\n')

    w, t = get_hw_params(model.c0, model.bn0, 255.0)
    save_weights("c0_weight.txt", w);  save_thresh("c0_threshold.txt", t)

    w, t = get_hw_params(model.c1, model.bn1)
    save_weights("c1_weight.txt", w);  save_thresh("c1_threshold.txt", t)

    w, t = get_hw_params(model.c3, model.bn2)
    save_weights("c3_weight.txt", w.transpose(0,2,3,1))
    save_thresh("c3_threshold.txt", t)

    w, t = get_hw_params(model.fc5, model.bn3)
    export_fc(w.reshape(120,16,4,4).transpose(0,2,3,1).reshape(120,256), "fc5_weight.txt")
    save_thresh("fc5_threshold.txt", t)

    w, t = get_hw_params(model.fc6, model.bn4)
    export_fc(w, "fc6_weight.txt");  save_thresh("fc6_threshold.txt", t)

    w7 = np.where(model.fc7.weight.detach().numpy() >= 0, 1, 0).astype(int)
    export_fc(w7, "fc7_weight.txt")
    b7 = model.fc7.bias.detach().numpy() if model.fc7.bias is not None else np.zeros(NUM_CLASSES)
    save_thresh("fc7_threshold.txt", np.floor(-b7).astype(int))

    img_dir = os.path.join(save_dir, "test_images")
    if os.path.exists(img_dir): shutil.rmtree(img_dir)
    os.makedirs(img_dir)

    val_ds = datasets.ImageFolder(
        os.path.join(patch_dir, 'val'), transform=get_val_transform())
    data, target = next(iter(
        DataLoader(val_ds, batch_size=19, shuffle=True, num_workers=0)))

    all_pix, ref = [], []
    for i in range(19):
        img_t = data[i:i+1]
        pix   = torch.floor(img_t[0][0] * 255).cpu().numpy().astype(int).flatten()
        label = target[i].item()
        with torch.no_grad():
            pred = model(img_t).argmax(1).item()
        fname = os.path.join(img_dir,
            f"img_{i:02d}_truth_{CLASS_NAMES[label]}_pypred_{CLASS_NAMES[pred]}.txt")
        with open(fname, 'w') as f:
            for p in pix: f.write(f"{p & 0xFF:08b}\n")
        all_pix.extend(pix)
        ref.append(pred)

    with open(os.path.join(img_dir, "img_19_batch.txt"), 'w') as f:
        for p in all_pix: f.write(f"{p & 0xFF:08b}\n")
    with open(os.path.join(img_dir, "ref_19_batch.txt"), 'w') as f:
        for p in ref: f.write(f"{p:02b}\n")
    with open(os.path.join(save_dir, "input_img.txt"), 'w') as f:
        for p in all_pix[:784]: f.write(f"{p & 0xFF:08b}\n")

    print("-> 完成，ref 格式 2-bit (0=ped 1=veh 2=tl 3=bg)")

# ==========================================
# 9. 训练主流程
# ==========================================

def train_and_export():

    print("构建数据加载器...")
    # CPU 训练：增大 batch_size 以获得更稳定的梯度
    train_loader = make_loader('train', 128)
    eval_loader  = make_loader('val',   256)

    # ── 浮点预训练（有缓存则跳过）──────────────────────────
    float_model = FloatLeNet()
    if os.path.exists(FLOAT_CKPT):
        float_model.load_state_dict(torch.load(FLOAT_CKPT))
        print(f"\n已加载浮点缓存: {FLOAT_CKPT}")
    else:
        print("\n=== 浮点预训练 (5 epochs) ===")
        opt_f = optim.Adam(float_model.parameters(), lr=0.001)
        sch_f = optim.lr_scheduler.CosineAnnealingLR(opt_f, T_max=5)
        ce_f  = nn.CrossEntropyLoss()
        for ep in range(1, 6):
            float_model.train()
            for d, t in train_loader:
                opt_f.zero_grad()
                ce_f(float_model(d), t).backward()
                opt_f.step()
            sch_f.step()
            acc, per = evaluate(float_model, eval_loader)
            print(f"  Float {ep:2d}/15 | {acc:.1f}%  {per}")
        torch.save(float_model.state_dict(), FLOAT_CKPT)
        print(f"  已保存 -> {FLOAT_CKPT}")

    acc, per = evaluate(float_model, eval_loader)
    print(f"  浮点精度: {acc:.1f}%  {per}")
    float_model.eval()

    ce = nn.CrossEntropyLoss()

    # ── Step 1：激活二值化，权重浮点（有缓存则跳过）─────────
    s1 = LeNet5_Step1()

    if os.path.exists(STEP1_CKPT):
        s1.load_state_dict(torch.load(STEP1_CKPT))
        print(f"\n已加载 Step1 缓存: {STEP1_CKPT} (跳过训练)")
        acc, per = evaluate(s1, eval_loader)
        print(f"  Step1 精度: {acc:.1f}%  {per}")
    else:
        print("\n=== Step 1 (激活二值化/权重浮点, 12 epochs, wd=5e-6, warmup=5) ===")
        copy_weights(float_model, s1)

        acc0, per0 = evaluate(s1, eval_loader)
        print(f"  初始精度 (激活sign+浮点权重): {acc0:.1f}%  {per0}\n")

        base_lr = 1e-4
        warmup_epochs = 5
        total_epochs1 = 12
        opt1  = optim.Adam(s1.parameters(), lr=base_lr, weight_decay=5e-6)
        # CosineAnnealing 从 warmup 结束后开始
        sch1  = optim.lr_scheduler.CosineAnnealingLR(opt1, T_max=total_epochs1 - warmup_epochs)
        best1 = 0.0

        for ep in range(1, total_epochs1 + 1):
            # Warm-up: 前 5 epoch 线性升温 (Real-to-Binary)
            if ep <= warmup_epochs:
                for pg in opt1.param_groups:
                    pg['lr'] = base_lr * ep / warmup_epochs

            # Step1 关闭 attention matching：sign 输出的 attention map 是均匀常数，
            # 无法匹配浮点 ReLU 的非均匀分布，反而会引入错误梯度
            loss = train_one_epoch(s1, train_loader, opt1, ce,
                                   float_model, kl_w=0.5, att_w=0.0,
                                   clamp=False)
            if ep > warmup_epochs:
                sch1.step()
            acc, per = evaluate(s1, eval_loader)
            print(f"  Step1 {ep:2d}/{total_epochs1} | CE:{loss:.4f} | lr:{opt1.param_groups[0]['lr']:.2e} | {acc:.2f}%  {per}")
            if acc > best1:
                best1 = acc
                torch.save(s1.state_dict(), STEP1_CKPT)

        s1.load_state_dict(torch.load(STEP1_CKPT))
        print(f"\n  Step1 最佳: {best1:.2f}% -> {STEP1_CKPT}")

    # ── Step 2：全二值化，从 Step 1 权重初始化，wd=0 ────────
    total_epochs2 = 30
    print(f"\n=== Step 2 (全二值化, {total_epochs2} epochs, 随机初始化, wd=0) ===")
    print("  纯 CE 训练（无蒸馏），lr=5e-5")
    print("  关闭 attention matching，二值特征图无法产生有意义的注意力分布")
    print("  clamp 潜权重到 [-1,1] 以稳定随机初始化 (AdamBNN)\n")

    s2 = LeNet5_BNN()
    # 从随机初始化开始：实验表明 Step1 的权重符号对 Step2 有误导性
    # （vehicle 类别严重偏向），随机初始化配合强 teacher 蒸馏更稳定

    acc0, per0 = evaluate(s2, eval_loader)
    print(f"  初始精度 (随机初始化): {acc0:.1f}%  {per0}\n")

    # AdamBNN: Step2 weight_decay 必须设为 0，否则降低潜权重置信度、增加 FF ratio
    # 关闭 KL 蒸馏：随机初始化的 BNN 与浮点模型分布差异过大，
    # 强行蒸馏导致训练不稳定、类别崩溃。先用纯 CE 稳定收敛。
    opt2  = optim.Adam(s2.parameters(), lr=5e-5, weight_decay=0.0)
    sch2  = optim.lr_scheduler.CosineAnnealingLR(opt2, T_max=total_epochs2)
    best2 = 0.0

    for ep in range(1, total_epochs2 + 1):
        # 纯 CE 训练，不使用 teacher 蒸馏；
        # clamp=True 对随机初始化的 Step2 有稳定作用：
        # 限制潜权重范围可防止权重过大导致 sign 固化无法 flip
        loss = train_one_epoch(s2, train_loader, opt2, ce,
                               float_model, kl_w=0.0, att_w=0.0,
                               clamp=True)
        sch2.step()
        acc, per = evaluate(s2, eval_loader)
        print(f"  Step2 {ep:2d}/{total_epochs2} | CE:{loss:.4f} | lr:{opt2.param_groups[0]['lr']:.2e} | {acc:.2f}%  {per}")
        if acc > best2:
            best2 = acc
            torch.save(s2.state_dict(), BEST_CKPT)

    print(f"\n最佳 BNN: {best2:.2f}% -> {BEST_CKPT}")
    s2.load_state_dict(torch.load(BEST_CKPT))
    export_hardware_data(s2, PATCH_DIR)


if __name__ == '__main__':
    train_and_export()