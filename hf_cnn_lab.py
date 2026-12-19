# LAB: Hugging Face Hub, NumPy Convolution & Max-Pooling, Kernel/Stride/Padding,
#      Basic CNN on CIFAR-10 (PyTorch)
# pip install torch torchvision datasets huggingface_hub scikit-learn matplotlib
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F, matplotlib.pyplot as plt
from torchvision import transforms as T
from datasets import load_dataset
from huggingface_hub import DatasetCard, ModelCard, list_models
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
torch.manual_seed(0)

# =============== 1. HUGGING FACE HUB: DATASET + MODEL CARDS ===============
print("=" * 55 + "\n1. HUGGING FACE HUB\n" + "=" * 55)
dc = DatasetCard.load("uoft-cs/cifar10")
print("Dataset card  ->  License:", dc.data.get("license"),
      "| Task:", dc.data.get("task_categories"))
print(dc.text[:400], "...\n")

mc = ModelCard.load("google/vit-base-patch16-224")
print("Model card (google/vit-base-patch16-224)  ->  License:", mc.data.get("license"),
      "| Trained on:", mc.data.get("datasets"))
print(mc.text[:400], "...\n")

print("Top CIFAR-10 models on the Hub:")
for m in list_models(search="cifar10", sort="downloads", limit=5): print("  -", m.id)

ds = load_dataset("uoft-cs/cifar10")
names = ds["train"].features["label"].names
print("\n", ds, "\nClasses:", names)

# =============== 2. NUMPY CONVOLUTION & MAX-POOLING ===============
print("\n" + "=" * 55 + "\n2. NUMPY CONVOLUTION & MAX-POOLING\n" + "=" * 55)
def conv2d(x, k, stride=1, pad=0):
    x = np.pad(x, pad); kh, kw = k.shape
    oh, ow = (x.shape[0] - kh) // stride + 1, (x.shape[1] - kw) // stride + 1
    out = np.zeros((oh, ow))
    for i in range(oh):
        for j in range(ow):
            out[i, j] = np.sum(x[i*stride:i*stride+kh, j*stride:j*stride+kw] * k)
    return out

def maxpool(x, size=2, stride=2):
    oh, ow = (x.shape[0] - size) // stride + 1, (x.shape[1] - size) // stride + 1
    out = np.zeros((oh, ow))
    for i in range(oh):
        for j in range(ow):
            out[i, j] = np.max(x[i*stride:i*stride+size, j*stride:j*stride+size])
    return out

X = np.array([[1, 2, 3, 0, 1],
              [4, 5, 6, 1, 0],
              [7, 8, 9, 0, 2],
              [1, 0, 2, 3, 4],
              [2, 1, 0, 4, 5]], dtype=float)
K = np.array([[1, 0, -1],
              [1, 0, -1],
              [1, 0, -1]], dtype=float)          # vertical edge detector
C = conv2d(X, K)
print("Input (5x5):\n", X, "\nKernel (3x3):\n", K)
print("Convolution output (3x3):\n", C)
P = maxpool(conv2d(X, K, pad=1))
print("Max-pool 2x2 on padded conv (5x5 -> 2x2):\n", P)

# verify against PyTorch
t = lambda a: torch.tensor(a, dtype=torch.float32)[None, None]
print("Conv matches PyTorch:", np.allclose(C, F.conv2d(t(X), t(K))[0, 0].numpy()))
print("Pool matches PyTorch:", np.allclose(P, F.max_pool2d(F.conv2d(t(X), t(K), padding=1), 2)[0, 0].numpy()))

# =============== 3. KERNEL SIZE, STRIDE, PADDING ===============
print("\n" + "=" * 55 + "\n3. OUTPUT SIZE = (N + 2P - K) / S + 1   (N = 32)\n" + "=" * 55)
img = np.random.rand(32, 32)
print(f"{'K':>3}{'S':>4}{'P':>4}{'Formula':>10}{'NumPy':>8}{'PyTorch':>9}")
for k, s, p in [(3,1,0), (3,1,1), (5,1,0), (5,1,2), (3,2,1), (7,2,3), (1,1,0)]:
    f = (32 + 2*p - k) // s + 1
    npy = conv2d(img, np.ones((k, k)), s, p).shape[0]
    pt = nn.Conv2d(3, 8, k, s, p)(torch.rand(1, 3, 32, 32)).shape[-1]
    print(f"{k:>3}{s:>4}{p:>4}{f:>10}{npy:>8}{pt:>9}")
print("-> Bigger kernel shrinks output, stride 2 halves it, padding (K-1)/2 keeps size same.")

# =============== 4. RGB -> TENSOR, TRAIN / VAL / TEST ===============
print("\n" + "=" * 55 + "\n4. RGB IMAGES -> TENSORS, DATA SPLITS\n" + "=" * 55)
tf = T.Compose([T.ToTensor(), T.Normalize([0.5]*3, [0.5]*3)])
def to_tensors(split, n):
    d = ds[split].select(range(n))
    return torch.stack([tf(im) for im in d["img"]]), torch.tensor(d["label"])

Xall, yall = to_tensors("train", 6000)
Xtr, ytr, Xva, yva = Xall[:5000], yall[:5000], Xall[5000:], yall[5000:]
Xte, yte = to_tensors("test", 1000)
im0 = np.array(ds["train"][0]["img"])
print("Raw image :", im0.shape, im0.dtype, f"range [{im0.min()}, {im0.max()}]")
print("Tensor    :", tuple(Xtr[0].shape), Xtr.dtype, f"range [{Xtr.min():.1f}, {Xtr.max():.1f}]")
print(f"Train: {len(Xtr)} | Validation: {len(Xva)} | Test: {len(Xte)}")
print("Train = learn weights, Validation = tune/monitor, Test = final unseen evaluation")

# =============== 5. BASIC CNN ===============
print("\n" + "=" * 55 + "\n5. BASIC CNN TRAINING\n" + "=" * 55)
model = nn.Sequential(
    nn.Conv2d(3, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),    # 32 -> 16
    nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),   # 16 -> 8
    nn.Flatten(), nn.Linear(64*8*8, 128), nn.ReLU(), nn.Linear(128, 10))
print(model)
opt, EP = torch.optim.Adam(model.parameters(), 1e-3), 15
H = {k: [] for k in ["tl", "vl", "ta", "va"]}

def run(X, y, train=False):
    model.train(train); L = A = 0
    for i in range(0, len(X), 64):
        xb, yb = X[i:i+64], y[i:i+64]
        with torch.set_grad_enabled(train):
            out = model(xb); loss = F.cross_entropy(out, yb)
        if train: opt.zero_grad(); loss.backward(); opt.step()
        L += loss.item() * len(xb); A += (out.argmax(1) == yb).sum().item()
    return L / len(X), A / len(X)

for e in range(EP):
    idx = torch.randperm(len(Xtr))
    tl, ta = run(Xtr[idx], ytr[idx], True); vl, va = run(Xva, yva)
    for k, v in zip(H, [tl, vl, ta, va]): H[k].append(v)
    print(f"Epoch {e+1:2d}/{EP}  train_loss {tl:.3f}  train_acc {ta*100:5.1f}%  "
          f"val_loss {vl:.3f}  val_acc {va*100:5.1f}%")

_, test_acc = run(Xte, yte)
print(f"\nTEST ACCURACY: {test_acc*100:.2f}%")

# learning curves
plt.figure(figsize=(12, 4))
plt.subplot(1, 2, 1); plt.plot(H["tl"], label="Train"); plt.plot(H["vl"], label="Validation")
plt.title("Loss"); plt.xlabel("Epoch"); plt.legend()
plt.subplot(1, 2, 2); plt.plot(H["ta"], label="Train"); plt.plot(H["va"], label="Validation")
plt.title("Accuracy"); plt.xlabel("Epoch"); plt.legend()
plt.tight_layout(); plt.show()

# confusion matrix
model.eval()
with torch.no_grad(): pred = model(Xte).argmax(1)
ConfusionMatrixDisplay(confusion_matrix(yte, pred), display_labels=names).plot(
    cmap="Blues", xticks_rotation=45)
plt.title("Confusion Matrix (Test)"); plt.tight_layout(); plt.show()

# example predictions
plt.figure(figsize=(12, 5))
for i in range(10):
    plt.subplot(2, 5, i + 1); plt.imshow(Xte[i].permute(1, 2, 0) * 0.5 + 0.5)
    ok = pred[i] == yte[i]
    plt.title(f"T: {names[yte[i]]}\nP: {names[pred[i]]}", color="green" if ok else "red")
    plt.axis("off")
plt.suptitle("Example Predictions (green = correct, red = wrong)"); plt.tight_layout(); plt.show()
