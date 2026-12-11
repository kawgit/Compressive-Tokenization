# Compressive Tokenization

**Final project blog post:** [Compressing an Image One Choice at a Time]([docs/Compressing_an_Image_Final_Updated.docx](https://docs.google.com/document/d/1daUethADEWP7hBdFUymz6HWzojjfZ_ae/edit?usp=sharing&ouid=102968633578030750678&rtpof=true&sd=true)) .

Code for *Training flow matching models to be lossy image compressors*. This branch (`main`) holds Part 1 of the
talk: the recursive log k-means tree (binary and V-way splits, one frozen network per depth and Lloyd step), the
flow-model denoising of its decoded cells, the codec benchmark, and the priors we trained over its tokens. Part 2,
the flow matching compressor (a frozen base flow plus a cell-conditioned correction, distilled to one step and
trained depth by depth), is on the [`part-2`](../../tree/part-2) branch.

Part 1 scripts beyond the stages below:

| Script | What it does |
|---|---|
| `train_inner_vway.py` | the V-way tree (V = 8 for the best code); `--recode` saves each image's leaf mean for denoising |
| `denoise_leaves.py`, `probe_tilt.py` | denoise a leaf mean with the flow model: one-step, SDEdit, or exact tilted samples |
| `bench_codecs.py` | JPEG, WebP, JPEG 2000 and AVIF at fixed bit budgets on CIFAR-10 |
| `train_prior.py`, `train_vprior.py`, `train_halfprior.py`, `train_pixprior.py` | likelihood priors over the tokens |
| `train_remprior.py` | RemPrior, the remainder-model prior (the first that learned) |
| `train_seqgan.py`, `train_seqppo.py`, `train_depthgan.py`, `train_depthwise.py`, `train_depthstack.py` | priors trained against discriminators (REINFORCE, PPO, depth by depth) |
| `train_ratiostack.py`, `train_guide.py`, `train_distill.py`, `tune_prior_adv.py`, `resample.py`, `smc_sample.py` | discriminator ratio stacks, guidance, distillation, calibration and resampling |
| `train_discflow.py`, `train_discloop.py`, `train_rounds_k.py` | discriminator-reweighted flow matching (and its flow matching baseline, the model used for denoising) |
| `judge_prior.py`, `fid_judge.py`, `eval_gens.py`, `rejudge.py`, `sample_depthwise.py`, `show_prior_samples.py`, `mixed_codes.py` | judging and showing samples |

## Delta trees

A compressor and generative model for images (CIFAR-10, MNIST, and ImageNet at 128 x 128) whose code is a path down a binary tree. Each
token answers one yes/no question about the image: which side of a hyperplane it lies on. Every prefix of a code is
a node, and a node decodes to a predicted mean image, so a code can be cut after any token and still decode.

The model is built in stages, each a script that trains on the stage before's output and redraws a progress plot
as it goes. There are two layers of encoder and decoder. The **outer** encoder and decoder are a plain autoencoder
that squeezes pixels into a compact continuous latent, not necessarily easy to model. The **inner** encoder turns
that latent (or the pixels themselves, without an outer stage) into a discrete code that is easy to model with a
prior; its node means are the inner decoding.

| Stage | Script | What it learns |
|---|---|---|
| 1 (optional) | `train_outer.py` | the outer encoder and decoder: the most compact latent whose reconstructions meet a val mse target |
| 2 | `train_inner_components.py` (QA: `qa_inner_components.py`) | the inner encoder as frozen components: where each node splits, and each node's mean; it writes every image's code and the splits along it to its `tree/` folder |
| 3 (not built yet) | `train_inner.py` | one inner encoder distilled from the components |
| 4 | `train_prior.py --tree` | which codes are valid: p(each token's side given the ones before) |

## Motivation

Each major choice in the design follows from the one before it.

### A learned prior, after the fact

A VAE fixes the prior, usually a standard Gaussian, and trains the encoder to fit it. VQ-VAE
([van den Oord et al., 2017](https://arxiv.org/abs/1711.00937)) dropped that constraint: the encoder and decoder
train first, the latent space takes whatever shape suits them, and a separate prior learns that shape
afterwards. This model does the same. The encoder is free to build whatever space is easiest to compress into,
and the prior is fit to its codes later.

### A one-dimensional sequence of tokens

TiTok ([Yu et al., 2024](https://arxiv.org/abs/2406.07550)) showed that an image's latent can be a short,
one-dimensional sequence of discrete tokens rather than a two-dimensional grid. Here a code is such a sequence,
of binary tokens.

### One fixed order

The encoder and the prior both decide tokens one at a time, each given the tokens before it, in the same order
every time. If tokens are decided one at a time, a fixed order is the simplest choice:

- **It costs no expressiveness.** By the chain rule, any distribution over codes factors in a fixed order.
- **It narrows what the models must learn.** They only ever see the situations that one order produces.
- **It makes every prefix of a code a code in its own right.** So the same models give a compression pipeline
  alongside the generation one.

![Generation, compression and decompression pipelines](docs/pipelines.png)

- **Generation:** the prior samples every token, and the code's node mean (through the outer decoder, with one)
  is the image.
- **Compression:** the encoder writes the image's tokens, and the first $k$ are kept. With an entropy coder, each
  token costs about its bits under the prior.
- **Decompression:** the prior fills in the dropped tokens given the first $k$, and the full code decodes to an
  image consistent with all of them. (`qa_inner_components.py` decodes a $k$-token prefix as its node's predicted
  mean instead.)

### The encoder's objective: decompression loss

A node holds every image whose code begins with its prefix. Decompressing it means producing an image consistent
with it, and the error is set by how spread out the node's images are. So the loss of a node $\pi$ is the
expected distance between two of its images drawn independently:

```math
D(\pi) = \mathbb{E}_{x, y \sim \pi}\, d(x, y).
```

A decoder that samples from the node errs by exactly $D$ on average, and one that outputs the node's mean errs by
$D/2$. With $d$ the mean squared distance over the image's $n$ pixel values, $D$ is twice the node's total variance per pixel:

```math
D(\pi) = \frac{2}{n} \operatorname{tr} \operatorname{Cov}_\pi(x).
```

**At one node this is the k-means objective.** Splitting a node into $V$ children $v$ with shares $p_v$ and
means $\mu_v$, the loss after the token is the share-weighted sum of the children's losses:

```math
\sum_v p_v\, D(\pi_v) = \frac{2}{n}\, \mathbb{E}_{x \sim \pi} \lVert x - \mu_{v(x)} \rVert^2 ,
```

the within-cluster sum of squares. So the best split of a node is a k-means clustering of its images, with
$k = V$. Splitting greedily, one node at a time, keeps the problem tractable.

**With $V = 2$, each token is the side of a hyperplane.** Two-means assigns each point to the nearer of two
centroids. The boundary is the set of points equidistant from both, which is the hyperplane bisecting the
segment between them. So a binary token answers which side of a hyperplane the image lies on. Binary is the
simplest split, and any $V$-way decision can be built from binary ones.

### Predict means, not hyperplanes

The ideal encoder would output the best hyperplane for any node. But the two-means objective is not convex in
the hyperplane. It has many separate good optima, and swapping the two sides gives the same split. A network
trained to regress the best hyperplane would average between optima and land on a split that is good for none of
them.

What is well defined for any hyperplane is the mean of the images on each side. That is a conditional
expectation, smooth in the hyperplane, and regression learns it well. So the encoder predicts the two side means
for a given node and hyperplane, and Lloyd's algorithm does the search: move the hyperplane to the bisector of the
predicted means, and repeat. That is k-means' own algorithm, with the network standing in for the node's images.
So it also works at deep nodes, which hold one training image or none.

### Why a separate prior

The encoder already implies a share for every split: its $m$, with $p = m / (1 + m)$. With unlimited data and
capacity, that share and a separately trained prior would converge to the same answer. In practice both must
compromise, and they compromise differently.

**The encoder's $m$ is trained to place a mean, not to predict a share.** Its loss only asks that the common
side's predicted mean, $-m\,r$, land on the actual common-side mean $\bar c$. The best $m$ is then the projection

```math
m = -\frac{\langle \bar c, r \rangle}{\lVert r \rVert^2},
```

which equals the share ratio $p / (1 - p)$ only when $p\,r + (1 - p)\,\bar c = 0$. That holds when the node's
images really are centred on its predicted mean. Any error left by earlier tokens breaks it. For example, along
$r$'s direction, with the node's predicted mean at 0:

| side | actual share | actual mean |
|---|---|---|
| rare | 0.25 | +2.0 |
| common | 0.75 | -0.2 |

The node's images are centred at $0.25 \cdot 2 - 0.75 \cdot 0.2 = 0.35$, not 0.
- **The encoder's fit:** $r = 2$ and $m = 0.1$, which put both side means exactly right. That implies a share of
  $0.1 / 1.1 \approx 0.09$.
- **The cost to compression:** pricing the token at 0.09 costs 0.968 bits on average. The true share of 0.25,
  which a prior trained on cross-entropy learns, costs 0.811. That wastes 0.16 bits on this token.
- **The cost to sampling:** a sampler using the encoder's share picks the rare side about a third as often as
  real images go there.

Errors build up with depth, so this gap should grow with depth, and it does. On MNIST, with an earlier encoder,
at 119 tokens, the encoder's own shares cost about 1.00 bit per token at depths 65-119, while the prior's cost
0.90.

Two more differences:
- **A cap:** $m \le 1$ caps the encoder's share at one half. It can never say that the rare side holds most of a
  node's images, and the prior can.
- **The right loss:** cross-entropy is the loss whose compromise compression and sampling actually pay for.

(When the encoder merely cannot tell two situations apart, but each has its images centred on its predicted mean,
both models settle on the same pooled share. It takes error in the means to pull them apart.)

So the two predictions serve different purposes:
- **The encoder's is to produce a space with an easy-to-learn prior.**
- **The prior's is to learn which codes in that space are valid,** correcting the encoder's shares where they
  are wrong.

## How it works

### Stage 1: the outer encoder and decoder

`train_outer.py` trains a convolutional autoencoder from images to a C x h x w latent (`--downsample` 4: 8 x 8 for
CIFAR-10's 32 x 32; 8: 16 x 16 for ImageNet's 128 x 128), one per latent size in `--channels`, smallest first, on
pixel mse with early stopping on val, until each target in `--target-mse` (1e-4 by default; several, comma-separated)
has the first, most compact size whose val mse meets it. Each target's latents of every image go to
`latents_<target>.pt` (the first target's also to `latents.pt`), standardized per channel and scaled to about a pixel's spread, so the inner encoder's
settings carry over. `train_inner_components.py --outer artifacts/<outer job>` then codes those latents, and logs
each depth's pixel mse too, its reconstructions decoded by the outer decoder.

### Stage 2: the inner encoder, as frozen components

**Nodes and remainders.** Pixel values are their levels' bin centres, (level + 0.5) / 256. The root's predicted
mean is the training mean; each token adds a delta, so a node's predicted mean is the training mean plus its
deltas so far. An image's remainder at a node is the image minus that predicted mean.

**One small network per (depth, Lloyd step), frozen once trained.** Given a node's history and a hyperplane
$(n, b)$, a network predicts the mean delta $r$ of the hyperplane's rare side and the ratio $m \in [0, 1]$ of the
rare side's share to the common side's. The common side's mean delta is then $-m\,r$, so the two predicted side
means always average back to the node's own (the tower property):

```math
p\,r + (1 - p)(-m\,r) = 0 \quad\text{when}\quad m = \frac{p}{1 - p}.
```

**Lloyd's algorithm through the networks.** At each depth, step 0 asks every node about the depth's start: the
top principal direction of the training remainders there, through the node's predicted mean ($b = 0$). Step $t$
asks about the bisector of step $t - 1$'s predicted side means: normal $r / \lvert r\rvert$, bias
$\lvert r\rvert (1 - m) / 2$. After the depth's chosen number of steps each image goes to the side it lies on,
and that side's predicted delta extends its node's history. Every query depends only on the code, never on the
image, so a code alone replays the encoder's choices and maps back to its node's predicted mean image.

**Training.** The tree grows one depth at a time and each depth one Lloyd step at a time. Each step's network
trains on that step's fixed nodes (every network above it frozen), to predict the actual side means of the
training images there, and is then frozen itself. It starts from whichever of these has the lowest val mse at
its step: the most recently trained network, the previous depth's network at the same step, and with `--init`
an earlier run's network at the same (depth, step).

**Three counts, one rule.** Epochs per network, Lloyd steps per depth and depths are each chosen as the $n$
maximizing (val mse gain after $n$) $\cdot (1 - \text{discount})^n - \text{threshold} \cdot n$, giving up once $n$
passes the best by a patience (`--epoch-*`, `--lloyd-*`, `--depth-*`). By default steps and epochs are discounted
(5% and 0.5%: one more step must raise the depth's gain by over 5.3%, one more epoch the network's by over 0.5%)
and depths are not, with threshold 0, so the tree grows until val mse has gone 20 depths without a new low. A depth
tries at most as many steps as the most any of the last 100 depths chose (one more on 20% of depths, so the cap can
grow), so deep down, where one step is chosen, the steps past it are rarely trained. An epoch is
`--images-per-epoch` training images (22,528 by default, with a val measurement after each), taken from one endless
stream of shuffles of the training set that every network reads in turn, so an epoch means the same however big the
dataset is (`--flip` doubles it with mirror images).

**Speed.** A node's history is its last `--history-window` deltas plus one token for the sum of those before, so
a network's cost and the history tables stop growing with depth; the tables are 8-bit and stay on the GPU. An
L40S in bfloat16 runs a depth in about 7 s on CIFAR-10. V100s have no bfloat16: use `--fp16` there (about 1.3x
faster than float32, which is about 4x slower than the L40S).

**Reruns.** `--init RUN` reuses another run's networks as they are while every choice so far is that run's, and
trains from the first difference on. A run saves `state.pt` (every split's remainders, nodes and history tables)
every `--snapshot-every` depths and at the end, so a rerun that only lowers `--depth-threshold`, or `--resume`
after an interruption, starts from there at once instead of replaying. Reused networks and tree files are hard
links, not copies. Replays read each depth's start from its checkpoint, so other GPUs and precisions stay
close: 569's bfloat16 networks replayed in fp32 or fp16 on a V100 stay within 0.1% of its val mse at every
depth (recomputing the starts from replayed training images instead drifted 10% within 80 depths).

**What a run keeps** (in `artifacts/<job>/`): `models/dDDD_sSS.pt` (every network trained; step 0's
also holds the depth's start), `tree/<split>/dDDD.pt`
(for train, val and test, each depth's chosen split: every node's $r$, $m$ and $b$, each image's side and next
node, each next node's parent, side and key: what the prior reads), `records.json` (every network's
and depth's numbers; `kept` is the depths in the tree), `run.log` and the plot `run.png`.

`qa_inner_components.py --run artifacts/<job>` replays the kept tree from the models alone (step 0's checkpoint holds
its depth's start) on every val image and some train and test images, and writes `compress_{train,val,test}.png`
(images, then their reconstructions after a spread of code lengths), `samples.png` and `samples_by_depth.png`
(codes sampled with the encoder's own shares), `real.png`, and `mse.png` (the replay's mse by depth beside the
run's records, which the val replay matches exactly on the same GPU type). For a run from before starts were
saved, it recomputes the missing ones from every training image once and writes them into the checkpoints.

### Stage 4: the prior

`train_prior.py --tree` trains a causal transformer that reads a code's splits in order, one token per depth,
and predicts each token's side. Token $k$ sees its own split ($r$'s direction and length, and $m$), the side
taken before it and, with `--images`, the two mean images it chooses between (the node's mean plus $r$ and minus
$m\,r$), read by a small convolutional net.

Causal attention lets token $k$ see everything before it but not its own side, so one pass over a code trains
every depth. Depths need different amounts of training, so early stopping runs separately in `--bands` bands of
depths: each band keeps the weights of its own best val epoch, and the kept prior answers each depth with its
band's weights.

## Results so far (CIFAR-10)

The encoder, by the val mse of a code cut after its last kept token (test is within 1% of val throughout):

| run | what | tokens | val mse | GPU hours |
|---|---|---|---|---|
| 510 | one shared network for every node (the earlier design) | 120 | 0.0146 | 11 (V100/L40S) |
| 520 | frozen components, full history | 120 | 0.0116 | 1.36 |
| 535 | + history window 16, 8-bit tables, epoch patience 1 | 120 | 0.0116 | 0.36 |
| 543b | 535 rerun with the depth threshold / 4 | 256 | 0.0076 | 0.23 |
| 569 | 543b rerun with depth threshold 1e-6 | 1162+ (running) | 0.0023 | 3.2 |

- **Depth is what buys mse.** Lower step and epoch thresholds buy only about 0.25% at equal depth, and width,
  learning rate, dropout and an L2 anchor to the warm start change less than 0.4% (the anchor hurt).
- **Mirror images (`--flip`)** lower val mse by about 2% at 60 tokens and 3.6% at 409, but cost 1.4x the time per
  depth: worth it per token, not per GPU hour.
- **The prior** cannot yet beat the best constant share per depth on these codes (119.971 bits against 119.966 for
  120 tokens), so the codes look close to incompressible as they are.

Earlier results on MNIST, with the shared-network encoder, are in `git show 7de2210:README.md`.

## Running it

```bash
source .venv/bin/activate   # torch, torchvision, matplotlib; the datasets download to data/ on first run
```

The device is picked automatically (CUDA, then Apple's MPS, then the CPU); `--device` overrides it. Each run's
files go to `artifacts/<job>/`, named by `$DVAE_JOB` or else by the script and the time.

```bash
python train_outer.py --dataset cifar10 --tf32 --bf16     # (optional)
python prepare_imagenet128.py   # (for --dataset imagenet128: data/imagenet128/raw/download.sh's parquet files -> caches)
python train_inner_components.py --dataset cifar10 --tf32 --bf16 --layers 4 --history-window 16 [--outer artifacts/<outer job>]
python qa_inner_components.py --run artifacts/<inner job>
python train_prior.py --tree artifacts/<inner job> --images --tf32
```

Type checking (pyright's basic mode) must end with 0 errors and 0 warnings:

```bash
npx --yes pyright
```

## On BU's SCC

The repo lives at `/projectnb/cs599bg/kawgit56/Decoupled-VAE`, with the venv beside it. GPUs are held by
*holders* (`scc/hold.sh`), jobs that each keep one GPU and run experiments from a queue folder as they arrive.
GPUs there are exclusive-process: a holder runs one experiment at a time.

- `scc/sync.sh` copies the repo (uncommitted edits and new files included) to SCC.
- An experiment is a file of shell commands in `../queue/pending` (or `../queue/pools/<pool>` for the holders
  started with `POOL=<pool>`), run from the repo with `$PY` the venv's python and `$DVAE_JOB` the file's name.
  Its files, a copy of its commands, its stdout, stderr and exit code go to `artifacts/<name>/`.
- `qsub scc/hold.sh` holds a V100 for 48 hours; `qsub -N hold-l40s -l gpu_type=L40S -v POOL=<pool> scc/hold.sh`
  holds an L40S for that pool.
- `scc/gpus.sh` shows every holder, what it runs or how long it has been idle, and what waits;
  `scc/cancel.sh <name>` stops an experiment; `scc/watch.sh` watches runs and exits on trouble (no log, a CPU
  device, a stale log, an early exit) or when each matches a pattern; `scc/ssh.sh` opens a shell there,
  `scc/vscode.sh` VS Code.

## Repository

| | |
|---|---|
| `dvae/components.py` | the encoder's per-step network, groups of nodes and their history tables, splits and descents |
| `dvae/deltatree.py` | the history-reading network the encoder's components build on, pixel values, node keys |
| `dvae/codes.py` | reading an encoder run's `tree/` as codes, and their bits under the encoder's own shares |
| `dvae/prior.py` | the prior's network, banded priors, and code costs under a prior |
| `dvae/outer.py` | the outer encoder and decoder, and decoding latents to images |
| `dvae/plots.py` | each stage's progress plot |
| `dvae/stopping.py`, `dvae/data.py`, `dvae/artifacts.py`, `dvae/logs.py`, `dvae/viz.py` | early stopping, data, output folders, logs, image grids |
| `scc/` | holders, the queue and helpers for BU's SCC |

Earlier designs and their READMEs are in the history: `git show 7de2210:README.md` (one shared encoder network,
on MNIST), `git show c61b6eb:README.md` (a density-based plan that was never built) and
`git show 0579b1b:README.md` (a selector over a bank of learned questions).
