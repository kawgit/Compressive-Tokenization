# Glossary

Names for what the joint encoder/decoder runs (train_joint_rounds.py) log, plot and stop on. Since 12-07 every
score is one objective, the compression objective, taken with a named codec on a named set of images.

## The compression objective

$$\mathrm{PSNR}_p(C, n) = \mathbb{E}_{x \sim p}\Big[\,10 \log_{10} \frac{1}{\mathrm{mse}\big(x,\ D(E(x))\big)}\Big]$$

- C = (E, D) is a codec: E maps an image to an n-bit string, D maps the string back to an image.
- p is an image distribution, in practice the empirical distribution of a named set of images.
- mse is per pixel, on [0, 1] pixels (peak 1).
- It is the mean of each image's PSNR, not the PSNR of the mean mse. Higher is better.
- Written **PSNR@n [codec | images]**, e.g. PSNR@12 [enc/cen | test100]. Differences are in dB.

## Bits and depths

- **depth k**: a cell after k splits. The root is depth 0. Splitting a depth-k cell makes V depth-(k+1) cells.
- **n bits**: with V-way splits, depth k is n = k log2 V bits (V = 8: 3 bits a depth). Plots put bits on the x axis.
- **parent / child**: a depth-k cell and the depth-(k+1) cells its split makes.

## Codecs: splitter / reconstruction

A codec is named by what splits the cells (E) and what point it returns from the final cell (D).

Splitters:
- **enc**: the trained encoder network (the weight average unless named otherwise; enc[r5]: round 5's). Its splits
  use fixed noise per cell; a score over several splits of a cell is the expectation over that noise.
- **km(dec)**: k-means on the cell's points, made as the split buffer's are: the training images in the cell, then
  fresh decoder draws up to --S (1024) points; the --kmeans-runs runs averaged. These are the encoder's targets.
- **km(real)**: k-means on the training images in the cell only ("the bar" in train_enc_shallow.py).
- **gentree**: 1055f's tree, k-means on 2048 draws per cell from the 954 flow plus the 1054d correctors.
- **1041b**: 1041b's V-way model.
- Splitters can be mixed by depth: **enc+km(dec)** is the encoder's cells down to depth k, then a k-means split
  of the decoder's draws for the last split.

Reconstructions:
- **cen**: the chosen child centroid. It costs nothing beyond the code.
- **dmeanP**: the mean of P decoder draws in the cell, e.g. dmean32. P is part of the codec: its error includes
  the cell's variance over P.
- **d1**: one decoder draw. How sharp the samples are, not their mean.
- **dstep1**: the decoder's one-step prediction from noise, projected into the cell.
- **pts**: the mean of the points the cell's split was made on (1055f's "refilled"; not saved per image, so not
  in the runs' plots).
- **1041b** reconstructs with its leaf mean.

## Image sets

- **test100**: the first 100 CIFAR-10 test images, the same in 1055f's and 1041b's baselines.
- **valN**: the first N val images (CIFAR-10's held-out 5k) of one fixed order, the same in every round, e.g.
  val256 (--signal-n), val64 (--km-signal-n).
- **trainN**: a fixed set of N training images (--val-n, default 1000) whose paths are lengthened like the val
  images'.
- **[path]**: the parent cells come from the buffered val (or training) paths, made by earlier rounds' encoders;
  only the last split is the current networks'. **[tree]**: every cell from the current encoder, coded afresh from
  the root (the test-image tree).

## What the runs report

| Quantity | Name | When |
|---|---|---|
| the tree | PSNR [enc/cen \| test100] by bits | each round |
| the decoder | PSNR [enc/dmeanP, enc/dstep1 \| test100] in the previous round's tree's cells | each decoder phase's end and each round |
| encoder stopping signal | PSNR [enc/cen \| val256] [path] | every encoder epoch |
| decoder stopping signal | PSNR [enc+km(dec)/cen \| val64] [path] | every decoder epoch |
| overfitting checks | PSNR [enc/cen \| train1000], PSNR [enc/dmeanP \| val256, train1000] | phase start and end |
| baselines | PSNR [gentree/cen \| test100], PSNR [1041b \| test100] | at startup |

The decoder's signal (the user's, 12-07) is the PSNR a perfect encoder of this decoder's k-means splits would
score: the encoder learns to copy those splits, so it is what a better decoder can give the tree.

Former names: enc-mse@k is PSNR [enc/cen]; dec-mse@k was the unbiased mse of enc/dmean∞ (pairs of draws; per
image it can go negative, so it has no PSNR); "tree child-centroid mse" is PSNR [enc/cen | test100]; 1055f's
"centroid" and "refilled" are gentree/cen and gentree/pts.

## Stopping rule

- A phase stalls when the best signal of its last max(5, 0.2 n) epochs isn't --min-delta-db (0.01 dB) above the
  best before them, n being the phase's epochs so far. It can't stall while n is no more than that window, so never
  before epoch 6. (12-06; in dB since 12-07.)
- --keep-best: a phase ends with its networks at its best signal (epoch 0 included) when its last epoch is
  --min-delta-db or more below that best; otherwise with its last epoch's. (12-07.)
- Depth by depth (the only mode since 12-09; --bands removed): round h's signals are on depth h alone, its val
  images the first --signal-n (256) of the fixed order; the decoder's signal takes the first --km-signal-n of those.
  (Before 12-09 without --bands: several depths, weights 1/(k+1), max(16, 256/(k+1)) images a depth.)

## Losses

- **enc-FM / dec-FM**: each network's flow-matching training loss. The :val versions use held-out targets or paths
  with fixed noise. enc-FM is measured on offsets scaled by sigma(depth), so it can't be compared across sigma
  choices or with dec-FM. Losses are not the compression objective and keep their log-scale plots.

## Buffers and draws

- **horizon h**: the deepest depth a round trains on. It grows by one each round.
- **round / phase**: a round is a decoder phase, then an encoder phase.
- **path buffer**: (image, path) entries the decoder trains on.
- **split buffer**: (cell, k-means splits) entries the encoder trains on.
- **real draws**: training images inside a cell, used as k-means points.
- **cached draws**: decoder draws made in an ancestor cell that land in this one.
- **fresh draws**: new decoder draws in this cell, made to top the points up to --S.
