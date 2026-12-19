# LAB: Plain vs Residual CNN, Augmentation + BatchNorm, Transfer Learning
#      (Frozen vs Partial Fine-tuning), Feature Maps & Grad-CAM  -- CIFAR-10 subset (PyTorch)
import torch, torch.nn as nn, torch.nn.functional as F, matplotlib.pyplot as plt
from torchvision import datasets, transforms as T, models
from torch.utils.data import DataLoader, Subset

dev = 'cuda' if torch.cuda.is_available() else 'cpu'
names = ['plane','car','bird','cat','deer','dog','frog','horse','ship','truck']
EP = 10
print("Device:", dev)

# ---------------- 1. DATA + AUGMENTATION ----------------
aug  = T.Compose([T.RandomHorizontalFlip(), T.RandomRotation(10),
                  T.RandomCrop(32, padding=4), T.ToTensor()])
test_tf = T.ToTensor()
tr = Subset(datasets.CIFAR10('data', True,  aug,     download=True), range(5000))
te = Subset(datasets.CIFAR10('data', False, test_tf, download=True), range(1000))
trl, tel = DataLoader(tr, 64, shuffle=True), DataLoader(te, 256)
print("Train:", len(tr), " Test:", len(te))

# ---------------- 2. PLAIN vs RESIDUAL CNN (with BatchNorm) ----------------
class Block(nn.Module):
    def __init__(s, cin, cout, res):
        super().__init__(); s.res = res
        s.c1, s.b1 = nn.Conv2d(cin, cout, 3, padding=1), nn.BatchNorm2d(cout)
        s.c2, s.b2 = nn.Conv2d(cout, cout, 3, padding=1), nn.BatchNorm2d(cout)
        s.sc = nn.Conv2d(cin, cout, 1) if cin != cout else nn.Identity()
    def forward(s, x):
        y = s.b2(s.c2(F.relu(s.b1(s.c1(x)))))
        if s.res: y = y + s.sc(x)          # residual (skip) connection
        return F.relu(y)

class CNN(nn.Module):
    def __init__(s, res):
        super().__init__()
        s.stem = nn.Sequential(nn.Conv2d(3, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU())
        s.b0, s.b1, s.b2 = Block(32, 32, res), Block(32, 64, res), Block(64, 128, res)
        s.fc = nn.Linear(128, 10)
    def forward(s, x):
        x = F.max_pool2d(s.b0(s.stem(x)), 2)
        x = F.max_pool2d(s.b1(x), 2)
        x = s.b2(x)                         # last conv block (used for Grad-CAM)
        return s.fc(F.adaptive_avg_pool2d(x, 1).flatten(1))

def evaluate(m):
    m.eval(); c = 0
    with torch.no_grad():
        for x, y in tel: c += (m(x.to(dev)).argmax(1).cpu() == y).sum().item()
    return c / len(te)

def train(m, epochs, lr, tag):
    opt = torch.optim.Adam([p for p in m.parameters() if p.requires_grad], lr=lr)
    print(f"\n===== Training {tag} =====")
    hist = []
    for e in range(epochs):
        m.train(); tot = 0
        for x, y in trl:
            x, y = x.to(dev), y.to(dev)
            loss = F.cross_entropy(m(x), y)
            opt.zero_grad(); loss.backward(); opt.step(); tot += loss.item()
        acc = evaluate(m); hist.append(acc)
        print(f"Epoch {e+1:2d}/{epochs}  loss: {tot/len(trl):.4f}  test_acc: {acc*100:.2f}%")
    return hist

results, curves = {}, {}
for tag, r in [('Plain CNN', False), ('Residual CNN', True)]:
    m = CNN(r).to(dev)
    curves[tag] = train(m, EP, 1e-3, tag); results[tag] = curves[tag][-1]
    if r: resnet = m

# ---------------- 3. TRANSFER LEARNING: MobileNetV2 ----------------
class TL(nn.Module):
    def __init__(s):
        super().__init__()
        s.net = models.mobilenet_v2(weights='IMAGENET1K_V1')
        s.net.classifier[1] = nn.Linear(1280, 10)
        s.norm = T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    def forward(s, x):
        return s.net(s.norm(F.interpolate(x, size=96, mode='bilinear')))

tl = TL().to(dev)
for p in tl.net.features.parameters(): p.requires_grad = False        # (a) frozen
train(tl, EP, 1e-3, 'MobileNetV2 Frozen Feature Extraction')
results['MobileNetV2 Frozen'] = evaluate(tl)

for p in tl.net.features[-5:].parameters(): p.requires_grad = True    # (b) unfreeze last 5 blocks
train(tl, EP, 1e-4, 'MobileNetV2 Partial Fine-tuning')
results['MobileNetV2 Fine-tuned'] = evaluate(tl)

# ---------------- 4. RESULTS ----------------
print("\n" + "=" * 40 + "\n          TEST ACCURACY COMPARISON\n" + "=" * 40)
for k, v in results.items(): print(f"{k:25s}: {v*100:6.2f}%")
print("=" * 40)

plt.figure(figsize=(12, 4))
plt.subplot(1, 2, 1)
for k, v in curves.items(): plt.plot(range(1, EP + 1), v, marker='o', label=k)
plt.xlabel('Epoch'); plt.ylabel('Test Accuracy'); plt.title('Plain vs Residual CNN'); plt.legend()
plt.subplot(1, 2, 2)
plt.barh(list(results), [v * 100 for v in results.values()], color=['gray','teal','orange','green'])
plt.xlabel('Test Accuracy (%)'); plt.title('Model Comparison')
plt.tight_layout(); plt.show()

# ---------------- 5. FEATURE MAPS ----------------
img = te[0][0].unsqueeze(0).to(dev)
resnet.eval()
with torch.no_grad(): fm = resnet.b0(resnet.stem(img))[0].cpu()
plt.figure(figsize=(12, 4))
plt.subplot(2, 9, 1); plt.imshow(img[0].cpu().permute(1, 2, 0)); plt.title('Input'); plt.axis('off')
for j in range(16):
    plt.subplot(2, 9, j + 2 + (j >= 8)); plt.imshow(fm[j], cmap='viridis'); plt.axis('off')
plt.suptitle('Feature Maps - Residual CNN Block 1 (16 of 32 filters)'); plt.show()

# ---------------- 6. GRAD-CAM ----------------
def gradcam(m, x):
    store = {}
    h1 = m.b2.register_forward_hook(lambda mod, i, o: store.update(a=o))
    h2 = m.b2.register_full_backward_hook(lambda mod, gi, go: store.update(g=go[0]))
    out = m(x); c = out.argmax(1).item()
    m.zero_grad(); out[0, c].backward(); h1.remove(); h2.remove()
    w = store['g'].mean(dim=(2, 3), keepdim=True)                     # channel weights
    cam = F.relu((w * store['a']).sum(1, keepdim=True))
    cam = F.interpolate(cam, size=32, mode='bilinear')[0, 0]
    return (cam / (cam.max() + 1e-8)).detach().cpu(), c

plt.figure(figsize=(12, 5))
for j in range(5):
    x, y = te[j]
    cam, c = gradcam(resnet, x.unsqueeze(0).to(dev))
    plt.subplot(2, 5, j + 1); plt.imshow(x.permute(1, 2, 0)); plt.title(f'True: {names[y]}'); plt.axis('off')
    plt.subplot(2, 5, j + 6); plt.imshow(x.permute(1, 2, 0)); plt.imshow(cam, cmap='jet', alpha=0.5)
    plt.title(f'Pred: {names[c]}'); plt.axis('off')
plt.suptitle('Grad-CAM - Residual CNN'); plt.show()
