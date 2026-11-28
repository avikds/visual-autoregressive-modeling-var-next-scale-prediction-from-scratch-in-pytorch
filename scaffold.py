"""
Visual Autoregressive Modeling (VAR): Next-Scale Prediction from Scratch in PyTorch scaffold.

Run this with: python scaffold.py
Uses functions defined in model.py.
"""

from model import *  # noqa: F401, F403 (pulls in your solution functions)

"""Visual Autoregressive Modeling (VAR): Next-Scale Prediction from Scratch in PyTorch (Tian, Jiang, Yuan, Peng and
Wang, 2024).

Story: train a multi-scale residual VQ tokenizer that turns a 16 x 16 digit into four token maps (1 x 1, 2 x 2,
4 x 4, 8 x 8) drawn from one shared codebook; train the same small transformer twice on the same tokens, once
by next-scale prediction under the block-wise causal mask (VAR) and once by next-token prediction in raster
order; compare their losses, model calls and sampling time, and read their samples with a judge; fill in and
edit masked digits by teacher forcing with no new training; and fit a power law over a ladder of three depths.
The paper trains models of 310M to 2B parameters on ImageNet for hundreds of epochs and reports FID; this
script trains models of about 18k to 500k parameters for 600 steps on one CPU and reads samples with a linear
classifier, so its numbers show the method working, not the paper's values.
"""
import copy
import math
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def load_digits16(n_train=6000, n_test=1000, seed=0):
    """A fixed random subset of MNIST shrunk to 16 x 16: each 28 x 28 digit is padded to 32 x 32 with background and
    averaged over 2 x 2 blocks. Pixels are scaled to [-1, 1] (-1 is the background, 1 is full ink).

    Returns (x_train, y_train, x_test, y_test): float32 images of shape (n, 1, 16, 16) and int64 labels 0..9.
    The same seed always gives the same subset."""
    import dml_data
    d = dml_data.load("mnist")
    rng = np.random.default_rng(seed)
    tr = rng.permutation(len(d.y_train))[:n_train]
    te = rng.permutation(len(d.y_test))[:n_test]

    def shrink(x):
        x = torch.tensor(x, dtype=torch.float32) / 255.0
        x = F.avg_pool2d(F.pad(x, (2, 2, 2, 2))[:, None], 2)
        return x * 2 - 1

    return (shrink(d.x_train[tr]), torch.tensor(d.y_train[tr], dtype=torch.long),
            shrink(d.x_test[te]), torch.tensor(d.y_test[te], dtype=torch.long))


def show_images(x, per_row=10):
    """Text picture of images x of shape (n, 1, 16, 16) in [-1, 1]: darker characters for more ink, per_row a row."""
    shades = " .:-=+*#%@"
    img = ((x.reshape(-1, 16, 16).clamp(-1, 1) + 1) / 2 * (len(shades) - 1)).round().long()
    rows = []
    for start in range(0, len(img), per_row):
        block = img[start:start + per_row]
        for line in range(16):
            rows.append("    " + "  ".join("".join(shades[v] for v in im[line].tolist()) for im in block))
        rows.append("")
    return "\n".join(rows[:-1])


SIZES = (1, 2, 4, 8)                 # side of each token map r_1..r_K; the last one is the 8 x 8 latent
V, C, HIDDEN = 128, 16, 32           # codebook size, latent channels, tokenizer width
TOK_STEPS, TOK_BATCH = 400, 64
GPT_STEPS, GPT_BATCH, LR = 600, 32, 2e-3
TOP_K = (8, 19)                      # 19 / 128 is about the paper's 600 / 4096
N_SHOW = 200                         # samples per model for the judge
PAPER_FID = {"VQGAN (raster AR, 1.4B)": 15.78, "AR baseline of the ablation (227M)": 18.65,
             "AR to VAR (VAR-d16 without AdaLN, 207M)": 5.22, "VAR-d16 (310M)": 3.30, "VAR-d30 (2.0B)": 1.92,
             "DiT-XL/2 (675M)": 2.27}
PAPER_ALPHA = {"last": -0.23, "avg": -0.20}


def section(title, t0):
    print(f"\n{title}   [{time.time() - t0:.0f}s]")


def flat(R):
    return torch.cat([r.flatten(1) for r in R], 1)


def unflat(tokens, sizes=SIZES):
    R, start = [], 0
    for s in sizes:
        R.append(tokens[:, start:start + s * s].reshape(-1, s, s))
        start += s * s
    return R


def train_judge(x, y, steps=300):
    """Not part of the paper: multinomial logistic regression on real digits, used only to read generated ones."""
    W = torch.zeros(x[0].numel(), 10, requires_grad=True)
    b = torch.zeros(10, requires_grad=True)
    opt = torch.optim.Adam([W, b], lr=0.05)
    for _ in range(steps):
        loss = F.cross_entropy(x.flatten(1) @ W + b, y)
        opt.zero_grad(); loss.backward(); opt.step()
    return lambda im: (im.flatten(1) @ W + b).argmax(1)


def train_gpt(model, x_in, R, labels, mask, steps, seed=1):
    """The paper's optimiser (AdamW, betas 0.9 / 0.95, weight decay 0.05) at a CPU-sized learning rate. Each sample's
    class is replaced by the no-class index on 10% of the rows, so the model can also run without a label."""
    opt = torch.optim.AdamW(model.parameters(), lr=LR, betas=(0.9, 0.95), weight_decay=0.05)
    g = torch.Generator().manual_seed(seed)
    for _ in range(steps):
        idx = torch.randint(len(labels), (GPT_BATCH,), generator=g)
        lab = torch.where(torch.rand(GPT_BATCH, generator=g) < 0.1, torch.full_like(labels[idx], model.n_classes), labels[idx])
        loss, _ = next_scale_loss(model(x_in[idx], lab, mask), [r[idx] for r in R])
        opt.zero_grad(); loss.backward(); opt.step()
    return model


def main():
    t0 = time.time()
    torch.set_num_threads(1)
    x_train, y_train, x_test, y_test = load_digits16()
    judge = train_judge(x_train, y_train)
    print(f"Data: {len(x_train):,} MNIST training digits and {len(x_test):,} test digits, shrunk to 16 x 16.")
    print(f"Judge (logistic regression on real pixels, not part of the paper): {100 * (judge(x_test) == y_test).float().mean():.1f}%"
          " of real test digits read as their own class. It reads generated digits below.")

    # ---- 1. The tokenizer ----
    section(f"[1] Multi-scale residual VQ tokenizer: scales {SIZES}, one shared codebook of V = {V}, {TOK_STEPS} steps of {TOK_BATCH}", t0)
    torch.manual_seed(0)
    vq = MultiScaleVQVAE(SIZES, V, C, HIDDEN)
    opt = torch.optim.Adam(vq.parameters(), lr=2e-3)
    g = torch.Generator().manual_seed(0)
    for _ in range(TOK_STEPS):
        _, loss, _ = vq(x_train[torch.randint(len(x_train), (TOK_BATCH,), generator=g)])
        opt.zero_grad(); loss.backward(); opt.step()
    with torch.no_grad():
        R_train, R_test = vq.encode(x_train), vq.encode(x_test)
        f = vq.enc(x_test[:256])
        _, resid = msvq_encode(f, vq.Z, vq.phis, vq.sizes)
        f_hat, _ = msvq_decode([r[:256] for r in R_test], vq.Z, vq.phis, vq.sizes)
        print(f"    {sum(p.numel() for p in vq.parameters()):,} parameters, of which the {len(SIZES)} convolutions phi_k: "
              f"{sum(p.numel() for p in vq.phis.parameters()):,}")
        print(f"    tokens per image: {' + '.join(str(s * s) for s in SIZES)} = {sum(s * s for s in SIZES)};"
              f" codes used on the training set: {len(flat(R_train).unique())} of {V}")
        print(f"    reconstruction identity: max |f_hat + final residual - f| = {(f_hat + resid - f).abs().max():.1e}")
        for k in range(1, len(SIZES) + 1):
            part, _ = msvq_decode([r for r in R_test[:k]], vq.Z, vq.phis, vq.sizes)
            im = vq.dec(part)
            print(f"    decoding the first {k} map{'s' if k > 1 else ' '} (up to {SIZES[k - 1]} x {SIZES[k - 1]}): pixel MSE"
                  f" {F.mse_loss(im, x_test):.4f}, judge reads the true class {100 * (judge(im) == y_test).float().mean():5.1f}%")
        recon = vq.decode(R_test)
    print("    The paper's tokenizer: V = 4096 shared by all scales, 16x downsampling, 10 scales for 256 x 256 images,")
    print("    perceptual and GAN losses on top of the two squared errors used here.")

    with torch.no_grad():
        X_train = scale_inputs(R_train, vq.Z, vq.phis, SIZES)
        X_test = scale_inputs(R_test, vq.Z, vq.phis, SIZES)
    L = sum(s * s for s in SIZES)
    vmask = block_causal_mask(SIZES)
    rmask = torch.ones(L, L, dtype=torch.bool).tril()
    E_train, E_test = vq.Z.detach()[flat(R_train)[:, :-1]], vq.Z.detach()[flat(R_test)[:, :-1]]

    def test_loss(model, x_in, mask):
        with torch.no_grad():
            avg, last = next_scale_loss(model(x_in, y_test, mask), R_test)
        return avg.item(), last.item()

    # ---- 2. VAR and the raster baseline ----
    d0 = 2
    section(f"[2] VAR (next-scale) and a raster-scan baseline (next-token) on the same tokens: depth {d0}, width {32 * d0},"
            f" {d0} heads, {GPT_STEPS} steps of {GPT_BATCH}", t0)
    models, times = {}, {}
    for name, x_in, mask in (("VAR", X_train, vmask), ("raster", E_train, rmask)):
        torch.manual_seed(0)
        t1 = time.time()
        models[name] = train_gpt(VARTransformer(d0, 32 * d0, d0, C, V, L), x_in, R_train, y_train, mask, GPT_STEPS)
        times[name] = time.time() - t1
    n_main = 18 * d0 * (32 * d0) ** 2
    print(f"    main parameter count 18 d w^2 = {n_main:,} each; {sum(p.numel() for p in models['VAR'].parameters()):,} with"
          f" embeddings and head; trained in {times['VAR']:.0f}s and {times['raster']:.0f}s")
    losses = {"VAR": test_loss(models["VAR"], X_test, vmask), "raster": test_loss(models["raster"], E_test, rmask)}
    labels = torch.arange(N_SHOW) % 10
    stats = {}
    for name in ("VAR", "raster"):
        for k in TOP_K:
            t1 = time.time()
            if name == "VAR":
                R = var_generate(models[name], vq, labels, k, torch.Generator().manual_seed(2))
            else:
                R = unflat(raster_generate(models[name], vq.Z.detach(), labels, L, k, torch.Generator().manual_seed(2)))
            dt = time.time() - t1
            with torch.no_grad():
                ims = vq.decode(R)
            stats[name, k] = (dt, (judge(ims) == labels).float().mean().item(), ims)
    calls = {"VAR": len(SIZES), "raster": L}
    cost = {"VAR": sum(sum(s * s for s in SIZES[:k + 1]) ** 2 for k in range(len(SIZES))), "raster": sum(i * i for i in range(1, L + 1))}
    print(f"    {'':8s} {'test CE avg':>11s} {'last map':>9s} {'calls/img':>9s} {'attn cost':>10s}  " +
          "  ".join(f"top-{k}: time, judge" for k in TOP_K))
    for name in ("VAR", "raster"):
        avg, last = losses[name]
        cells = "  ".join(f"{stats[name, k][0]:6.2f}s {100 * stats[name, k][1]:5.1f}%  " for k in TOP_K)
        print(f"    {name:8s} {avg:11.3f} {last:9.3f} {calls[name]:9d} {cost[name]:10,}  {cells}")
    print(f"    judge on the tokenizer's own reconstructions of test digits: {100 * (judge(recon) == y_test).float().mean():.1f}%"
          " (the ceiling for any model on these tokens)")
    print(f"    sampling {N_SHOW} images: raster takes {stats['raster', TOP_K[0]][0] / stats['VAR', TOP_K[0]][0]:.0f}x as long as VAR")
    print("    attn cost = sum over model calls of (tokens in the sequence)^2, the count the paper's complexity proof uses")
    print("    (no KV cache). Paper, 256 x 256: VQGAN raster 256 steps, relative time 19; VAR-d16 10 steps, time 0.4.")
    print("    Paper FID: " + "; ".join(f"{k} {v}" for k, v in PAPER_FID.items()))
    print("    Read: both models see the same 85 tokens. Next-token prediction conditions every token on all earlier ones,")
    print("    so on these tokens it reaches the lower cross-entropy; VAR predicts the 64 tokens of the last map at once,")
    print("    independently given the coarser maps, and pays for that in loss. It needs 4 model calls instead of 85.")

    print(f"\n    VAR, top-{TOP_K[0]}, classes 0 to 9:")
    print(show_images(stats["VAR", TOP_K[0]][2][:10]))
    print(f"\n    raster baseline, top-{TOP_K[0]}, classes 0 to 9:")
    print(show_images(stats["raster", TOP_K[0]][2][:10]))

    # ---- 3. Zero-shot ----
    section("[3] Zero-shot in-painting and out-painting by teacher forcing (no class label), and class-conditional editing", t0)
    n = N_SHOW
    xs, ys = x_test[:n], y_test[:n]
    known = [r[:n] for r in R_test]
    null = torch.full((n,), 10)
    tasks = {}
    top = torch.zeros(n, 16, 16, dtype=torch.bool); top[:, :8] = True
    box = torch.zeros(n, 16, 16, dtype=torch.bool); box[:, 4:12, 4:12] = True
    tasks["in-paint the top half from the bottom half"] = (top, null)
    tasks["in-paint the centre 8 x 8 box"] = (box, null)
    tasks["out-paint everything outside the centre box"] = (~box, null)
    tasks["edit: centre box regenerated as class (y + 1) mod 10"] = (box, (ys + 1) % 10)
    free = vq.decode(var_generate(models["VAR"], vq, null, TOP_K[0], torch.Generator().manual_seed(3)))
    print(f"    no teacher forcing (an unconditional sample): judge agrees with the test digit's class {100 * (judge(free) == ys).float().mean():5.1f}%")
    shown = []
    for name, (pmask, lab) in tasks.items():
        gm = edit_masks(pmask, SIZES)
        R = var_generate(models["VAR"], vq, lab, TOP_K[0], torch.Generator().manual_seed(3), known, gm)
        with torch.no_grad():
            ims = vq.decode(R)
        share = sum(m.float().sum().item() for m in gm) / (n * L)
        line = f"    {name}: {100 * share:4.1f}% of tokens generated; judge reads the original class {100 * (judge(ims) == ys).float().mean():5.1f}%"
        if lab is not null:
            line += f", the requested class {100 * (judge(ims) == lab).float().mean():5.1f}%"
        print(line)
        shown.append(ims[:10])
    print("\n    Top row: test digits. Then: top half in-painted, centre in-painted, out-painted, centre edited to y + 1.")
    print(show_images(torch.cat([xs[:10]] + shown)))
    print("    The raster baseline cannot do the first task without retraining: in its order every top-half token comes")
    print("    before the bottom-half tokens it would have to read. The paper shows these tasks as pictures only (no metric).")

    # ---- 4. A ladder of depths ----
    section(f"[4] A ladder of depths with our shape rule w = 32 d, h = d (the paper's is w = 64 d), {GPT_STEPS} steps each", t0)
    rows = {d0: losses["VAR"]}
    for d in (1, 3):
        torch.manual_seed(0)
        m = train_gpt(VARTransformer(d, 32 * d, d, C, V, L), X_train, R_train, y_train, vmask, GPT_STEPS)
        rows[d] = test_loss(m, X_test, vmask)
    Ns = {d: 18 * d * (32 * d) ** 2 for d in rows}
    for d in sorted(rows):
        print(f"    d = {d}: N = 18 d w^2 = {Ns[d]:>8,}   test CE: last map {rows[d][1]:.3f}, all tokens {rows[d][0]:.3f}")
    logN = np.log([Ns[d] for d in sorted(rows)])
    for j, key in ((1, "last"), (0, "avg")):
        logL = np.log([rows[d][j] for d in sorted(rows)])
        alpha, inter = np.polyfit(logN, logL, 1)
        r = np.corrcoef(logN, logL)[0, 1]
        print(f"    fit L_{key} = (beta N)^alpha: alpha = {alpha:.3f}, beta = {np.exp(inter / alpha):.3g}, Pearson r = {r:.3f}"
              f"   (paper: alpha = {PAPER_ALPHA[key]}, r near -0.998)")
    print("    Our L is the raw test cross-entropy; the paper fits a reducible loss normalised by the irreducible loss over")
    print("    12 sizes from 18.5M to 2.0B parameters trained for 200 to 350 epochs. With the irreducible part left in, a")
    print("    much flatter slope is expected; the sign and the straight line in log-log are what carry over.")

    section("What matches the paper and what does not", t0)
    print("    Matches: the multi-scale residual tokenizer reconstructs exactly what its tokens encode (f_hat + residual = f),")
    print("    VAR generates a whole token map per call (4 calls against 85), the block-wise mask lets each map read only")
    print("    its prefix, in-painting, out-painting and editing need no new training, and test loss falls with N.")
    print("    Does not match, or is not tested: (a) on the same tokens the next-token baseline reaches a lower loss; the")
    print("    paper's AR baseline uses its own single-scale VQGAN and is compared by FID, which we cannot compute here.")
    print("    (b) The judge is a linear classifier on pixels, not FID or Inception score. (c) No classifier-free guidance")
    print("    (the paper samples with ratio 2.0), no perceptual or GAN loss, 4 scales instead of 10, V = 128 instead of 4096.")
    print("    (d) The scaling exponents come from 3 tiny models and raw losses, so they are not comparable to the paper's.")
    print(f"\nTotal time {time.time() - t0:.0f}s")


main()

