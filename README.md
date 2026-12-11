# Compressive Tokenization, Part 2: flow matching models as lossy compressors

Code for Part 2 of *Training flow matching models to be lossy image compressors* (Part 1, the k-means trees and
token priors, is on `main`).

A code is a path down a recursive log k-means tree: at each depth the current cell is split into V = 8 children
and the encoder sends which child holds the image (3 bits). Splits are not computed from training images, which
deep cells barely have; both sides draw 2,048 images from inside the current cell with a generator, noise seeded by
the cell, and run the same seeded log k-means on them, so the decoder rebuilds every centroid from the code alone.
Its output is the last chosen centroid.

- **The decoder's network** samples within a cell: a frozen base flow matching UNet plus a small correction network
  (`dvae/cellflow.py`'s `Corrector`) that reads the cell as one token per bisector wall on its path and adds a
  velocity correction. Its output layer starts at zero, so untrained it is exactly the base. 32 Euler steps, then
  projection into the cell.
- **The one-step decoder's network** (`dvae/cellenc.py`) is distilled from it: same noise in, the 32-step draw out,
  in one pass. It makes every split's draws, at train and test time.
- **Training is depth by depth**: for d = 0, 1, ..., warm-started from depth d - 1, train the correction by flow
  matching on the training images in their depth-d cells (early stop on val), distill the one-step network (early
  stop on val), then encode the training set one depth further to get the depth-(d + 1) cells.

| Script | What it does |
|---|---|
| `train_base.py` | the base flow matching UNet on CIFAR-10 (run 1085a) |
| `train_depths.py` | the depth-by-depth loop above, multi-GPU; `--deep-test N` encodes test images to depth N with the last encoder, `--deep-qa` draws decoder samples at chosen depths |
| `build_gentree.py` | the generator-driven k-means tree baseline (gentree 1055f) the results are compared against |
| `train_joint.py` | earlier joint training; `train_depths.py` imports its `project_sets` |

Every score is PSNR@n: the mean over test images of each image's PSNR at n bits (see `GLOSSARY.md`).
`build_gentree.py --tree` and `train_joint.py --tree` (comparisons against an older stored tree) need
`train_cellflow.py`, which is not on this branch.

Launch helpers: `vast/` (setup, run, fetch on vast.ai machines) and `scc/` (BU's SCC). Type checking: `npx --yes pyright`.

Result (run 1088d, 8x RTX 5090, 20 depths): 19.45 dB at 60 bits on test100 vs 19.26 for gentree, ahead by
0.16-0.26 dB at every depth from 7 on.
