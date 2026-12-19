# LAB: Basic RNN + Backpropagation Through Time in NumPy, Gradient Check,
#      Hidden-State Visualization, Spoken-Digit Classification from MFCC sequences
# pip install numpy matplotlib scikit-learn librosa
# Uses mfcc_digits.npz if your lab provides it (keys X, y, test); otherwise builds it once from
# the Free Spoken Digit Dataset (3000 recordings, digits 0-9).
import os, glob, zipfile, urllib.request, numpy as np, matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
np.random.seed(0)

# ---------------- 1. RNN WITH BPTT ----------------
class RNN:
    def __init__(s, D, H, C):
        s.p = {"Wx": np.random.randn(D, H) * 0.1, "Wh": np.random.randn(H, H) * 0.1,
               "b": np.zeros(H), "Wy": np.random.randn(H, C) * 0.1, "by": np.zeros(C)}

    def forward(s, X):                              # X: (B, T, D)
        p = s.p; B, T, _ = X.shape
        hs = np.zeros((B, T + 1, p["Wh"].shape[0]))      # hs[:, 0] = h0 = 0
        for t in range(T):                          # h_t = tanh(x_t Wx + h_{t-1} Wh + b)
            hs[:, t+1] = np.tanh(X[:, t] @ p["Wx"] + hs[:, t] @ p["Wh"] + p["b"])
        s.X, s.hs = X, hs
        return hs[:, -1] @ p["Wy"] + p["by"]        # classify from last hidden state

    def loss(s, X, y):
        z = s.forward(X); z = z - z.max(1, keepdims=True)
        s.prob = np.exp(z) / np.exp(z).sum(1, keepdims=True)
        return -np.log(s.prob[np.arange(len(y)), y] + 1e-12).mean()

    def backward(s, y):                             # Backpropagation Through Time
        p, X, hs = s.p, s.X, s.hs; B, T, _ = X.shape
        dz = s.prob.copy(); dz[np.arange(B), y] -= 1; dz /= B
        g = {k: np.zeros_like(v) for k, v in p.items()}
        g["Wy"], g["by"] = hs[:, -1].T @ dz, dz.sum(0)
        dh = dz @ p["Wy"].T
        for t in reversed(range(T)):
            da = dh * (1 - hs[:, t+1] ** 2)         # through tanh
            g["Wx"] += X[:, t].T @ da
            g["Wh"] += hs[:, t].T @ da
            g["b"]  += da.sum(0)
            dh = da @ p["Wh"].T                     # pass gradient to previous time step
        return g

# ---------------- 2. NUMERICAL GRADIENT CHECK ----------------
print("=" * 50 + "\nGRADIENT CHECK (analytic BPTT vs numerical)\n" + "=" * 50)
r = RNN(4, 5, 3); Xs = np.random.randn(2, 6, 4); ys = np.array([0, 2]); eps = 1e-5
r.loss(Xs, ys); g = r.backward(ys)
for k, v in r.p.items():
    num = np.zeros_like(v)
    for i in np.ndindex(v.shape):
        o = v[i]
        v[i] = o + eps; lp = r.loss(Xs, ys)
        v[i] = o - eps; lm = r.loss(Xs, ys)
        v[i] = o; num[i] = (lp - lm) / (2 * eps)
    rel = np.linalg.norm(num - g[k]) / (np.linalg.norm(num) + np.linalg.norm(g[k]) + 1e-12)
    print(f"{k:3s} shape {str(v.shape):8s} relative error: {rel:.2e}  {'PASS' if rel < 1e-6 else 'FAIL'}")

# ---------------- 3. MFCC DATA (spoken digits) ----------------
def load_mfcc(T=40, path="mfcc_digits.npz"):
    if not os.path.exists(path):
        import librosa
        if not os.path.exists("fsdd"):
            print("\nDownloading Free Spoken Digit Dataset ...")
            urllib.request.urlretrieve("https://github.com/Jakobovski/free-spoken-digit-dataset/"
                                       "archive/refs/heads/master.zip", "fsdd.zip")
            zipfile.ZipFile("fsdd.zip").extractall("fsdd")
        X, y, test = [], [], []
        for f in sorted(glob.glob("fsdd/*/recordings/*.wav")):
            sig, sr = librosa.load(f, sr=8000)
            m = librosa.feature.mfcc(y=sig, sr=sr, n_mfcc=13, n_fft=256, hop_length=128).T
            m = (m - m.mean(0)) / (m.std(0) + 1e-8)                     # per-utterance CMVN
            m = m[:T]; m = np.pad(m, ((T - len(m), 0), (0, 0)))         # pre-pad to T frames
            d, _, idx = os.path.basename(f)[:-4].split("_")
            X.append(m); y.append(int(d)); test.append(int(idx) < 5)    # official split
        np.savez(path, X=np.array(X), y=np.array(y), test=np.array(test))
    d = np.load(path); return d["X"], d["y"], d["test"]

X, y, is_test = load_mfcc()
Xtr, ytr, Xte, yte = X[~is_test], y[~is_test], X[is_test], y[is_test]
print("\nMFCC data  ->  each sample (T frames, 13 coeffs):", X.shape[1:])
print(f"Train: {len(Xtr)} | Test: {len(Xte)} | Classes: digits 0-9")

# ---------------- 4. TRAIN RNN (Adam + gradient clipping) ----------------
print("\n" + "=" * 50 + "\nTRAINING NUMPY RNN (H = 64)\n" + "=" * 50)
net, EP, lr = RNN(13, 64, 10), 30, 0.002
mo = {k: np.zeros_like(v) for k, v in net.p.items()}; ve = {k: np.zeros_like(v) for k, v in net.p.items()}
acc = lambda Xa, ya: (net.forward(Xa).argmax(1) == ya).mean()
hist, step = {"loss": [], "train": [], "test": []}, 0
for e in range(EP):
    idx = np.random.permutation(len(Xtr)); tot = 0
    for i in range(0, len(Xtr), 32):
        b = idx[i:i+32]; tot += net.loss(Xtr[b], ytr[b]) * len(b); g = net.backward(ytr[b])
        norm = np.sqrt(sum((v ** 2).sum() for v in g.values()))
        step += 1
        for k in net.p:
            gk = g[k] * min(1, 5 / (norm + 1e-8))                       # clip gradient norm to 5
            mo[k] = 0.9 * mo[k] + 0.1 * gk; ve[k] = 0.999 * ve[k] + 0.001 * gk ** 2
            net.p[k] -= lr * (mo[k] / (1 - 0.9 ** step)) / (np.sqrt(ve[k] / (1 - 0.999 ** step)) + 1e-8)
    hist["loss"].append(tot / len(Xtr)); hist["train"].append(acc(Xtr, ytr)); hist["test"].append(acc(Xte, yte))
    print(f"Epoch {e+1:2d}/{EP}  loss {hist['loss'][-1]:.4f}  train_acc {hist['train'][-1]*100:5.1f}%"
          f"  test_acc {hist['test'][-1]*100:5.1f}%")
pred = net.forward(Xte).argmax(1)
print(f"\nFINAL TEST ACCURACY: {(pred == yte).mean()*100:.2f}%")

# ---------------- 5. PLOTS ----------------
# Fig 1: learning curves
plt.figure(figsize=(12, 4))
plt.subplot(1, 2, 1); plt.plot(hist["loss"]); plt.title("Training Loss"); plt.xlabel("Epoch")
plt.subplot(1, 2, 2); plt.plot(hist["train"], label="Train"); plt.plot(hist["test"], label="Test")
plt.title("Accuracy"); plt.xlabel("Epoch"); plt.legend(); plt.tight_layout(); plt.show()

# Fig 2: hidden-state evolution for 3 different digits
plt.figure(figsize=(14, 7))
for j, d in enumerate([0, 3, 7]):
    i = np.where(yte == d)[0][0]; net.forward(Xte[i:i+1]); H = net.hs[0, 1:]     # (T, 64)
    plt.subplot(2, 3, j + 1); plt.imshow(Xte[i].T, aspect="auto", cmap="magma")
    plt.title(f"MFCC input - digit '{d}'"); plt.ylabel("MFCC coeff")
    plt.subplot(2, 3, j + 4); plt.imshow(H.T, aspect="auto", cmap="coolwarm", vmin=-1, vmax=1)
    plt.title(f"Hidden states h_t  (pred: {pred[i]})")
    plt.xlabel("Time step"); plt.ylabel("Hidden unit")
plt.suptitle("Hidden-State Evolution over Time"); plt.tight_layout(); plt.show()

# Fig 3: confusion matrix
ConfusionMatrixDisplay(confusion_matrix(yte, pred)).plot(cmap="Blues")
plt.title("Confusion Matrix - Spoken Digits (Test)"); plt.show()
