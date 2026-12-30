# -*- coding: utf-8 -*-
"""
kws_lstm.py - keyword spotting with an LSTM whose gates are OUR sigmoid.

Data    : Google Speech Commands v0.02, 1-second recordings, 12 classes
          (10 keywords + "silence" + "unknown" = any other word).
Input   : MFCC, 49 time steps x 10 numbers (computed in Python, not in hardware).
Network : LSTM(H units) -> Linear(H, 12) on the last state -> argmax.

LSTM step, S = our sigmoid. tanh needs no extra block, because tanh(y) = 2*S(2y) - 1:
    f = S(Wf[x,h] + bf)      i = S(Wi[x,h] + bi)      o = S(Wo[x,h] + bo)
    g = tanh(Wg[x,h] + bg)   c = f*c + i*g            h = o*tanh(c)

Integer formats: weights int8 (one power-of-2 scale F per gate), x and h signed Q1.7 (-128..128,
fits a 9-bit multiplier), gates Q1.7 (0..128), cell state c 16-bit Q3.12 with saturation.

The data has official train / validation / test parts. Every epoch prints VALIDATION accuracy.
The test part is used only once, at the end.

Colab: Runtime -> Change runtime type -> T4 GPU, paste into one cell, Run all.
The first run downloads the data (about 2.3 GB).
"""
import os
import tarfile
import time
import urllib.request
import zlib
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F_

# ------------------------------------------------------------------ settings
SIZES = [int(s) for s in os.environ.get("SIZES", "64,128").split(",")]     # LSTM units to try
EPOCHS = int(os.environ.get("EPOCHS", 30))
QAT_EPOCHS = int(os.environ.get("QAT_EPOCHS", 8))      # fine-tuning with 8 bits and our sigmoid
SYNTH = os.environ.get("SYNTH", "0") == "1"            # fake beeps, only to check that the code works
BATCH, SEED = 128, 0
DATA = "./kws_data"
URL = "http://download.tensorflow.org/data/speech_commands_v0.02.tar.gz"
WORDS = ["yes", "no", "up", "down", "left", "right", "on", "off", "stop", "go"]
SILENCE, UNKNOWN, N_CLASS = 10, 11, 12
STEPS, N_MFCC, SR = 49, 10, 16000
C_FRAC, C_MAX = 12, 2 ** 15 - 1
DEV = "cuda" if torch.cuda.is_available() else "cpu"


# ================================================================== our sigmoid
def our_sigmoid_8bit(acc, acc_frac_bits):
    """Our hardware sigmoid (sigmoid_57), same code as quant_vs_ideal.py. numpy int64 in and out."""
    s = acc_frac_bits - 4
    z = np.clip((acc + (1 << (s - 1))) >> s, -127, 127)
    a = np.abs(z)
    idx = sum((a >= t).astype(np.int64) for t in (11, 24, 36, 48, 64, 80))
    a10 = a << 6
    slope = np.select(
        [idx == 0, idx == 1, idx == 2, idx == 3, idx == 4, idx == 5],
        [a10 >> 2, (a10 >> 3) + (a10 >> 4), a10 >> 3, a10 >> 4, a10 >> 5, a10 >> 6], default=0)
    intercept = np.array([64, 69, 80, 98, 110, 118, 128]) << 3
    sigma_abs = (slope + intercept[idx]) >> 3
    return np.where(z < 0, 128 - sigma_abs, sigma_abs)


SIG_TABLE = torch.tensor(our_sigmoid_8bit(np.arange(-127, 128) << 9, 13) / 128.0,
                         dtype=torch.float32, device=DEV)


class OurSigmoidSTE(torch.autograd.Function):
    """Forward: our 8-bit sigmoid. Backward: gradient of the exact sigmoid."""
    @staticmethod
    def forward(ctx, y):
        ctx.save_for_backward(y)
        return SIG_TABLE[torch.clamp(torch.floor(y * 16 + 0.5), -127, 127).long() + 127]

    @staticmethod
    def backward(ctx, g):
        s = torch.sigmoid(ctx.saved_tensors[0])
        return g * s * (1 - s)


# ================================================================== the network
def rnd(x, frac):
    """Round half up to `frac` fraction bits; the gradient passes through."""
    s = 2.0 ** frac
    return x + (torch.floor(x * s + 0.5) / s - x).detach()


def fake_quant(w, b):
    F = torch.floor(torch.log2(127.0 / w.detach().abs().max()))
    sw, sb = 2.0 ** F, 2.0 ** (7 + F)
    return (w + (torch.round(w * sw) / sw - w).detach(),
            b + (torch.round(b * sb) / sb - b).detach())


class KwsLstm(nn.Module):
    def __init__(self, H):
        super().__init__()
        self.H, self.quant = H, False
        self.w = nn.ParameterList()             # gates f, i, o, g, then the output layer
        self.b = nn.ParameterList()
        for k in range(4):
            w = torch.empty(H, N_MFCC + H)
            nn.init.xavier_uniform_(w[:, :N_MFCC])
            nn.init.orthogonal_(w[:, N_MFCC:])
            self.w.append(nn.Parameter(w))
            self.b.append(nn.Parameter(torch.full((H,), 1.0 if k == 0 else 0.0)))   # remember at start
        self.w.append(nn.Parameter(nn.init.xavier_uniform_(torch.empty(N_CLASS, H))))
        self.b.append(nn.Parameter(torch.zeros(N_CLASS)))
        self.drop = nn.Dropout(0.2)

    def forward(self, x):                       # x: (N, 49, 10) in -1..1, already on the 1/128 grid
        q, H = self.quant, self.H
        if q:
            pairs = [fake_quant(w, b) for w, b in zip(self.w, self.b)]
        else:
            pairs = list(zip(self.w, self.b))
        W, B = torch.cat([p[0] for p in pairs[:4]]), torch.cat([p[1] for p in pairs[:4]])
        h = c = x.new_zeros(len(x), H)
        top = C_MAX / 2.0 ** C_FRAC
        for t in range(x.shape[1]):
            y = F_.linear(torch.cat([x[:, t], h], 1), W, B)
            yf, yi, yo, yg = y.split(H, 1)
            if q:
                S = OurSigmoidSTE.apply
                f, i, o, g = S(yf), S(yi), S(yo), 2 * S(2 * yg) - 1
                c = torch.clamp(rnd(f * c, C_FRAC) + rnd(i * g, C_FRAC), -top, top)
                h = rnd(o * (2 * S(2 * c) - 1), 7)
            else:
                f, i, o, g = torch.sigmoid(yf), torch.sigmoid(yi), torch.sigmoid(yo), torch.tanh(yg)
                c = torch.clamp(f * c + i * g, -top, top)
                h = o * torch.tanh(c)
        return F_.linear(self.drop(h), *pairs[4])


def to_integers(net):
    out = []
    for w, b in zip(net.w, net.b):
        w, b = w.detach().cpu().double().numpy(), b.detach().cpu().double().numpy()
        F = int(np.floor(np.log2(127 / np.abs(w).max())))
        out.append((np.round(w * 2.0 ** F).astype(np.int64), np.round(b * 2.0 ** (7 + F)).astype(np.int64), F))
    return out


def run_int(x, q):
    """The whole LSTM in integers, like the hardware. x: ints (N, 49, 10). Returns logits, max |acc|."""
    def mac(v, w, b):                            # float64 holds these integers exactly
        return np.rint(v.astype(np.float64) @ w.T.astype(np.float64)).astype(np.int64) + b

    def tanh(acc, frac):                         # 2*S(2y) - 1 in Q1.7; doubling = one fraction bit less
        return 2 * our_sigmoid_8bit(acc, frac - 1) - 128

    H = q[0][0].shape[0]
    h = c = np.zeros((len(x), H), dtype=np.int64)
    acc_max = 0
    for t in range(x.shape[1]):
        v = np.concatenate([x[:, t], h], 1)
        acc = [mac(v, w, b) for w, b, _ in q[:4]]
        acc_max = max(acc_max, max(int(np.abs(a).max()) for a in acc))
        f, i, o = (our_sigmoid_8bit(acc[k], 7 + q[k][2]) for k in range(3))
        g = tanh(acc[3], 7 + q[3][2])
        c = np.clip(((f * c + 64) >> 7) + ((i * g + 2) >> 2), -C_MAX, C_MAX)
        h = (o * tanh(c, C_FRAC) + 64) >> 7
    return mac(h, q[4][0], q[4][1]), acc_max


# ================================================================== sound -> MFCC
def make_mfcc():
    """40 ms windows every 20 ms -> 49 frames; 40 mel bands -> 10 cosine coefficients."""
    n_fft, n_mel = 1024, 40
    mel = lambda f: 2595 * np.log10(1 + f / 700)
    edges = 700 * (10 ** (np.linspace(mel(20), mel(7600), n_mel + 2) / 2595) - 1)
    freqs = np.arange(n_fft // 2 + 1) * SR / n_fft
    lo, mid, hi = edges[:-2, None], edges[1:-1, None], edges[2:, None]
    bank = np.maximum(0, np.minimum((freqs - lo) / (mid - lo), (hi - freqs) / (hi - mid)))
    dct = np.cos(np.pi / n_mel * (np.arange(n_mel) + 0.5) * np.arange(N_MFCC)[:, None]) * np.sqrt(2 / n_mel)
    bank, dct = (torch.tensor(a, dtype=torch.float32, device=DEV) for a in (bank, dct))
    window = torch.hann_window(640, device=DEV)

    def mfcc(wave):                              # (N, 16000) in -1..1 -> (N, 49, 10)
        frames = wave.unfold(1, 640, 320) * window
        power = torch.fft.rfft(frames, n_fft).abs() ** 2
        return torch.log(power @ bank.T + 1e-6) @ dct.T
    return mfcc


# ================================================================== data
def wav_to_int16(raw):
    """Data part of a 16 kHz mono 16-bit wav file, any length."""
    p = raw.find(b"data")
    n = int.from_bytes(raw[p + 4:p + 8], "little")
    return np.frombuffer(raw[p + 8:p + 8 + n - n % 2], dtype="<i2")


def prepare():
    """Download once, then keep only what we need: all keywords and 1 of 5 'other word' recordings."""
    os.makedirs(DATA, exist_ok=True)
    if os.path.exists(f"{DATA}/index.npz"):
        return
    tar_path = f"{DATA}/speech_commands_v0.02.tar.gz"
    if not os.path.exists(tar_path):
        print("Downloading Speech Commands (about 2.3 GB) ...", flush=True)
        urllib.request.urlretrieve(URL, tar_path + ".part")
        os.replace(tar_path + ".part", tar_path)
    print("Reading the recordings ...", flush=True)
    names, labels, noise, lists = [], [], [], {}
    with tarfile.open(tar_path, "r|gz") as tar, open(f"{DATA}/waves.bin", "wb") as out:
        for m in tar:
            name = m.name[2:] if m.name.startswith("./") else m.name
            if name in ("validation_list.txt", "testing_list.txt"):
                lists[name] = set(tar.extractfile(m).read().decode().split())
            if not name.endswith(".wav"):
                continue
            word = name.split("/")[0]
            if word != "_background_noise_" and word not in WORDS and zlib.crc32(name.encode()) % 5:
                continue
            wave = wav_to_int16(tar.extractfile(m).read())
            if word == "_background_noise_":
                noise.append(wave)
                continue
            np.pad(wave[:SR], (0, max(0, SR - len(wave)))).astype("<i2").tofile(out)
            names.append(name)
            labels.append(WORDS.index(word) if word in WORDS else UNKNOWN)
    part = [1 if n in lists["validation_list.txt"] else 2 if n in lists["testing_list.txt"] else 0 for n in names]
    np.savez(f"{DATA}/index.npz", labels=labels, part=part, noise=np.concatenate(noise),
             noise_len=[len(n) for n in noise])


def load():
    """Returns waves (N,16000 int16), labels, part (0 train, 1 validation, 2 test), noise train / held out."""
    if SYNTH:
        rng = np.random.default_rng(0)
        y = np.concatenate([np.repeat(np.arange(10), 60), np.full(60, UNKNOWN)])
        t = np.arange(SR) / SR
        f0 = np.where(y == UNKNOWN, 3000, 300 + 220 * y)
        w = 0.3 * np.sin(2 * np.pi * f0[:, None] * t) + 0.02 * rng.normal(size=(len(y), SR))
        n = rng.normal(0, 1000, 40 * SR).astype(np.int16)
        return (w * 32767).astype(np.int16), y, np.arange(len(y)) % 5 // 3 * (1 + np.arange(len(y)) % 2), \
            [n[:30 * SR]], [n[30 * SR:]]
    prepare()
    z = np.load(f"{DATA}/index.npz")
    waves = np.memmap(f"{DATA}/waves.bin", dtype="<i2", mode="r").reshape(-1, SR)
    noise = np.split(z["noise"], np.cumsum(z["noise_len"])[:-1])
    # the last 20% of every noise recording is kept away from training
    return waves, z["labels"], z["part"], [n[:int(.8 * len(n))] for n in noise], [n[int(.8 * len(n)):] for n in noise]


def noise_clips(noise, n, rng):
    out = np.empty((n, SR), dtype=np.float32)
    for k in range(n):
        src = noise[rng.integers(len(noise))]
        s = rng.integers(len(src) - SR + 1)
        out[k] = src[s:s + SR]
    return out / 32768


def eval_set(waves, labels, part, noise, which, mfcc):
    """Keywords, plus 'unknown' and 'silence' at the average size of one keyword. Always the same."""
    rng = np.random.default_rng(100 + which)
    key = np.where((part == which) & (labels < 10))[0]
    unk = np.where((part == which) & (labels == UNKNOWN))[0]
    n = len(key) // 10
    idx = np.sort(np.concatenate([key, rng.permutation(unk)[:n]]))
    sil = noise_clips(noise, n, rng) * rng.uniform(0, 1, (n, 1)).astype(np.float32)
    feats = [mfcc(torch.from_numpy(waves[idx[s:s + 500]].astype(np.float32) / 32768).to(DEV))
             for s in range(0, len(idx), 500)] + [mfcc(torch.from_numpy(sil).to(DEV))]
    return torch.cat(feats), torch.tensor(np.concatenate([labels[idx], np.full(n, SILENCE)]), device=DEV)


class TrainSet:
    def __init__(self, waves, labels, part, noise):
        self.waves, self.labels, self.noise = waves, labels, noise
        self.key = np.where((part == 0) & (labels < 10))[0]
        self.unk = np.where((part == 0) & (labels == UNKNOWN))[0]
        self.n = len(self.key) // 10
        self.rng = np.random.default_rng(SEED)
        self.batches = (len(self.key) + min(self.n, len(self.unk)) + self.n) // BATCH

    def epoch(self):
        """Every recording: random shift up to 0.1 s, random volume, background noise in 80% of them."""
        rng = self.rng
        idx = np.concatenate([self.key, rng.permutation(self.unk)[:self.n], np.full(self.n, -1)])
        idx = rng.permutation(idx)
        for s in range(0, self.batches * BATCH, BATCH):
            b = idx[s:s + BATCH]
            noise = noise_clips(self.noise, BATCH, rng)
            x = np.zeros((BATCH, SR), dtype=np.float32)
            real = np.where(b >= 0)[0]
            for k in real:
                d = rng.integers(-1600, 1601)
                w = self.waves[b[k]]
                x[k, max(0, d):SR + min(0, d)] = w[max(0, -d):SR - max(0, d)]
            x *= rng.uniform(0.7, 1.3, (BATCH, 1)) / 32768
            vol = rng.uniform(0, 0.1, (BATCH, 1)) * (rng.random((BATCH, 1)) < 0.8)
            vol[b < 0] = rng.uniform(0, 1, (int((b < 0).sum()), 1))
            x = np.clip(x + noise * vol, -1, 1).astype(np.float32)
            y = np.where(b < 0, SILENCE, self.labels[b])
            yield torch.from_numpy(x).to(DEV), torch.from_numpy(y).long().to(DEV)


# ================================================================== training
@torch.no_grad()
def predict(net, X):
    net.eval()
    return torch.cat([net(X[i:i + 1000]).argmax(1) for i in range(0, len(X), 1000)])


def accuracy(net, X, Y):
    return 100 * (predict(net, X) == Y).float().mean().item()


def train(net, ts, feats, Xv, Yv, epochs, lr, save):
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=epochs * ts.batches, pct_start=0.2)
    for ep in range(epochs):
        net.train()
        t0 = time.time()
        for wave, y in ts.epoch():
            loss = F_.cross_entropy(net(feats(wave)), y, label_smoothing=0.05)
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            sched.step()
        print(f"  epoch {ep + 1:>2}/{epochs}  validation {accuracy(net, Xv, Yv):.2f}%  ({time.time() - t0:.0f}s)",
              flush=True)
        torch.save(net.state_dict(), save)
    net.eval()


def main():
    waves, labels, part, noise_tr, noise_ev = load()
    mfcc = make_mfcc()
    ts = TrainSet(waves, labels, part, noise_tr)

    # Scale of the 10 coefficients, measured on training recordings only
    sample = np.sort(np.random.default_rng(1).permutation(ts.key)[:2000])
    m = mfcc(torch.from_numpy(waves[sample].astype(np.float32) / 32768).to(DEV)).reshape(-1, N_MFCC)
    mean, std = m.mean(0), m.std(0)

    def scale(f):                                # -> signed Q1.7, +-3 standard deviations fill the range
        return torch.round(torch.clamp((f - mean) / (3 * std), -1, 1) * 128) / 128

    def feats(wave):
        return scale(mfcc(wave))

    Xv, Yv = eval_set(waves, labels, part, noise_ev, 1, mfcc)
    Xt, Yt = eval_set(waves, labels, part, noise_ev, 2, mfcc)
    Xv, Xt = scale(Xv), scale(Xt)
    print(f"{ts.batches * BATCH} training, {len(Yv)} validation, {len(Yt)} test recordings, on {DEV}", flush=True)

    rows = []
    for H in SIZES:
        torch.manual_seed(SEED)
        print(f"LSTM {H}: {EPOCHS} epochs in float", flush=True)
        net = KwsLstm(H).to(DEV)
        train(net, ts, feats, Xv, Yv, EPOCHS, 5e-3, f"lstm{H}_float.pt")
        a_float = accuracy(net, Xt, Yt)
        print(f"LSTM {H}: {QAT_EPOCHS} epochs with 8 bits and our sigmoid", flush=True)
        net.quant = True
        train(net, ts, feats, Xv, Yv, QAT_EPOCHS, 1e-3, f"lstm{H}_8bit.pt")
        q = to_integers(net)
        logits, acc_max = run_int(torch.round(Xt * 128).long().cpu().numpy(), q)
        pred, y = logits.argmax(1), Yt.cpu().numpy()
        same = 100 * np.mean(pred == predict(net, Xt).cpu().numpy())
        per_class = [100 * np.mean(pred[y == k] == k) for k in range(N_CLASS)]
        bias = max(int(np.abs(b).max()) for _, b, _ in q)
        bits = lambda v: int(np.ceil(np.log2(v + 1))) + 1
        n_w = sum(w.size for w, _, _ in q)
        cycles = STEPS * (4 * (N_MFCC + H) + 3 * H) + H     # 4 gates, then c and h element by element
        rows.append((H, a_float, 100 * np.mean(pred == y), n_w / 1024, cycles))
        print(f"  integers agree with the training view on {same:.2f}% of the test set")
        print(f"  F per gate f,i,o,g,out: {[F for _, _, F in q]}, accumulator {bits(acc_max)} bits, "
              f"bias {bits(bias)} bits")
        print("  per class: " + ", ".join(f"{n} {a:.0f}%" for n, a in zip(WORDS + ["silence", "unknown"], per_class)))

    print(f"\n=== Keyword spotting, 12 classes, {len(Yt)} test recordings ===")
    print(f"{'network':<10}{'float':>9}{'8-bit + OUR sigmoid':>22}{'weights KB':>12}{'~cycles':>10}{'ms @50MHz':>11}")
    for H, af, ai, kb, cyc in rows:
        print(f"LSTM {H:<5}{af:>8.2f}%{ai:>21.2f}%{kb:>12.1f}{cyc:>10,}{cyc / 50e3:>11.2f}")
    print("Cycles are a rough estimate, assuming one NPE per LSTM unit.")


if __name__ == "__main__":
    main()
