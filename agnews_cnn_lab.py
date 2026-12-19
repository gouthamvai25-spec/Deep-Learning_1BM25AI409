# LAB: Multi-kernel 1D CNN for AG News vs Mean-Pooled Embedding Baseline
#      Extension: GATED CONVOLUTION (GLU)  +  Ablation  +  Robustness to spelling errors
# pip install torch datasets matplotlib
import re, random, torch, torch.nn as nn, torch.nn.functional as F, matplotlib.pyplot as plt
from collections import Counter
from datasets import load_dataset
torch.manual_seed(0); random.seed(0)

# ---------------- 1. DATA ----------------
ds = load_dataset("fancyzhx/ag_news")
names = ds["train"].features["label"].names            # World, Sports, Business, Sci/Tech
tr = ds["train"].shuffle(seed=0).select(range(20000))
te = ds["test"].shuffle(seed=0).select(range(2000))
print("Classes:", names, "| Train:", len(tr), "| Test:", len(te))
print("Sample:", tr[0]["text"][:100], "->", names[tr[0]["label"]])

tok = lambda s: re.findall(r"[a-z0-9']+", s.lower())
cnt = Counter(w for t in tr["text"] for w in tok(t))
vocab = {w: i + 2 for i, (w, _) in enumerate(cnt.most_common(20000))}   # 0 = PAD, 1 = UNK
V, L = len(vocab) + 2, 60

def encode(texts):
    X = torch.zeros(len(texts), L, dtype=torch.long)
    for i, t in enumerate(texts):
        ids = [vocab.get(w, 1) for w in tok(t)][:L]
        X[i, :len(ids)] = torch.tensor(ids)
    return X

def typo(text, p=0.2):                                  # swap two letters in 20% of words
    out = []
    for w in text.split():
        if len(w) > 3 and random.random() < p:
            i = random.randint(1, len(w) - 3); w = w[:i] + w[i+1] + w[i] + w[i+2:]
        out.append(w)
    return " ".join(out)

Xtr, ytr = encode(tr["text"]), torch.tensor(tr["label"])
Xte, yte = encode(te["text"]), torch.tensor(te["label"])
Xno = encode([typo(t) for t in te["text"]])             # noisy test set
print("Vocab size:", V, "| Seq length:", L, "| Noisy sample:", typo(te[0]["text"])[:80])

# ---------------- 2. MODELS ----------------
class MeanEmb(nn.Module):                               # baseline: average of word embeddings
    def __init__(s, E=100):
        super().__init__(); s.emb = nn.Embedding(V, E, padding_idx=0); s.fc = nn.Linear(E, 4)
    def forward(s, x):
        m = (x > 0).float().unsqueeze(-1)
        return s.fc((s.emb(x) * m).sum(1) / m.sum(1).clamp(min=1))

class TextCNN(nn.Module):                               # multi-kernel 1D CNN (+ optional gating)
    def __init__(s, ks=(3, 4, 5), gated=False, E=100, nf=100):
        super().__init__(); s.gated = gated
        s.emb = nn.Embedding(V, E, padding_idx=0)
        s.convs = nn.ModuleList([nn.Conv1d(E, nf * (2 if gated else 1), k, padding=k // 2) for k in ks])
        s.drop, s.fc = nn.Dropout(0.5), nn.Linear(nf * len(ks), 4)
    def forward(s, x):
        e = s.emb(x).transpose(1, 2)                    # (B, E, L)
        feats = []
        for conv in s.convs:
            h = conv(e)
            h = F.glu(h, dim=1) if s.gated else F.relu(h)   # GLU: A * sigmoid(B)
            feats.append(h.max(dim=2).values)           # max-pool over time
        return s.fc(s.drop(torch.cat(feats, 1)))

# ---------------- 3. TRAIN / EVAL ----------------
def acc(m, X, y):
    m.eval()
    with torch.no_grad(): return (m(X).argmax(1) == y).float().mean().item()

def train(m, tag, EP=5):
    opt = torch.optim.Adam(m.parameters(), 1e-3); hist = []
    print(f"\n===== {tag} =====")
    for e in range(EP):
        m.train(); idx = torch.randperm(len(Xtr)); tot = 0
        for i in range(0, len(Xtr), 64):
            b = idx[i:i+64]; loss = F.cross_entropy(m(Xtr[b]), ytr[b])
            opt.zero_grad(); loss.backward(); opt.step(); tot += loss.item() * len(b)
        a = acc(m, Xte, yte); hist.append(a)
        print(f"Epoch {e+1}/{EP}  loss {tot/len(Xtr):.4f}  test_acc {a*100:.2f}%")
    return hist

exps = {"Mean-Emb Baseline":           MeanEmb(),
        "CNN k=3 only":                TextCNN(ks=(3,)),
        "CNN k=3,4,5 (no gate)":       TextCNN(),
        "CNN k=3,4,5 + GATE (ext.)":   TextCNN(gated=True)}
res, curves = {}, {}
for tag, m in exps.items():
    curves[tag] = train(m, tag)
    res[tag] = (sum(p.numel() for p in m.parameters()), acc(m, Xte, yte), acc(m, Xno, yte))

# ---------------- 4. RESULTS + ABLATION ----------------
print("\n" + "=" * 72)
print(f"{'Model':30s}{'Params':>12}{'Clean Acc':>12}{'Noisy Acc':>12}{'Drop':>8}")
print("=" * 72)
for k, (p, c, n) in res.items():
    print(f"{k:30s}{p:>12,}{c*100:>11.2f}%{n*100:>11.2f}%{(c-n)*100:>7.2f}")
print("=" * 72)
g, ng = res["CNN k=3,4,5 + GATE (ext.)"], res["CNN k=3,4,5 (no gate)"]
mk, sk = res["CNN k=3,4,5 (no gate)"], res["CNN k=3 only"]
print("ABLATION:")
print(f"  Contribution of gating      (gate - no gate)  : {(g[1]-ng[1])*100:+.2f}% clean, {(g[2]-ng[2])*100:+.2f}% noisy")
print(f"  Contribution of multi-kernel (3,4,5 - 3 only) : {(mk[1]-sk[1])*100:+.2f}% clean")
print(f"  CNN vs Baseline                               : {(ng[1]-res['Mean-Emb Baseline'][1])*100:+.2f}% clean")

plt.figure(figsize=(13, 4.5))
plt.subplot(1, 2, 1)
for k, v in curves.items(): plt.plot(range(1, len(v) + 1), [a * 100 for a in v], marker="o", label=k)
plt.xlabel("Epoch"); plt.ylabel("Test Accuracy (%)"); plt.title("Learning Curves"); plt.legend()
plt.subplot(1, 2, 2)
x = range(len(res)); w = 0.38
plt.bar([i - w/2 for i in x], [v[1]*100 for v in res.values()], w, label="Clean")
plt.bar([i + w/2 for i in x], [v[2]*100 for v in res.values()], w, label="With typos")
plt.xticks(list(x), [k.replace(" (", "\n(") for k in res], fontsize=8)
plt.ylim(60, 95); plt.ylabel("Accuracy (%)"); plt.title("Ablation: Clean vs Noisy Test"); plt.legend()
plt.tight_layout(); plt.show()
