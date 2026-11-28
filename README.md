# Visual Autoregressive Modeling (VAR): Next-Scale Prediction from Scratch in PyTorch

Visual Autoregressive Modeling: Scalable Image Generation via Next-Scale Prediction (Tian, Jiang, Yuan, Peng and Wang, 2024), rebuilt in PyTorch on one CPU. VAR stops generating an image one token at a time in raster order and instead generates a whole token map per step, coarse to fine. Build the multi-scale residual VQ tokenizer first: one shared codebook, the encoding and reconstruction loops with the extra convolutions phi_k, and the autoencoder that trains it on 16 x 16 handwritten digits. Then the VAR transformer: the block-wise causal mask, the inputs each scale sees, attention with normalised queries and keys, blocks with adaptive layer norm driven by the class, the start token, and the next-scale loss. Finish with generation: scale-by-scale top-k sampling, zero-shot in-painting by teacher forcing, and a raster-scan next-token baseline on the very same tokens. The final script trains the tokenizer, VAR and the raster baseline, compares their losses, model calls and sampling time, fills in masked digits, and fits a power law over a small ladder of depths, printing the paper's numbers next to ours and saying plainly where a CPU-sized run differs.

## How to run

```bash
python scaffold.py
```

## Steps

- [x] **1.** resize_map
- [x] **2.** quantize
- [x] **3.** msvq_encode
- [x] **4.** msvq_decode
- [x] **5.** MultiScaleVQVAE
- [x] **6.** block_causal_mask
- [x] **7.** scale_inputs
- [x] **8.** QKNormAttention
- [x] **9.** AdaLNBlock
- [x] **10.** VARTransformer
- [x] **11.** next_scale_loss
- [x] **12.** var_generate
- [x] **13.** edit_masks
- [x] **14.** raster_generate

---

Built on Deep-ML.
