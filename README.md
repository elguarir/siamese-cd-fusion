# Does attention-based fusion make Siamese change detection more robust to new datasets and misaligned images?

Code and results of the article by Mohamed EL GUARIR, Abdelmoughit Mouradi and Khalid Laghribi
(Group 18, module *Tendance et Evolution IT*, ENSIASD, Université Ibn Zohr).

We train one Siamese network on LEVIR-CD and change **only the block that combines the two dates**. Each version is trained
with three seeds and tested on LEVIR-CD, on WHU-CD (never used for training) and on images shifted by a few pixels.

![The network and the fusion blocks](figures/fig_method.png)

| Name in the code | Fusion block | Study |
|---|---|---|
| `concat` | `conv3x3([f1, f2])` | main |
| `diff` | `conv3x3(abs(f1 - f2))` | main |
| `attn` | `conv3x3([f1, A(f1, f2)])`, `A` = attention over a 7 x 7 window of date 2 | main |
| `diffattn` | `conv3x3(abs(f1 - A(f1, f2)))` | follow-up, added after the main study |

## Results

F1-score of the change class (%), mean ± standard deviation over 3 seeds. `diffattn` was added after the main study.

| Test | `concat` | `diff` | `attn` | `diffattn` |
|---|---|---|---|---|
| LEVIR-CD | 87.72 ± 0.06 | 87.05 ± 0.17 | 82.84 ± 0.32 | 81.71 ± 0.28 |
| LEVIR-CD, second image shifted by 2 px | 83.40 ± 0.07 | 83.17 ± 0.03 | 80.91 ± 0.12 | 80.05 ± 0.32 |
| LEVIR-CD, second image shifted by 5 px | 71.76 ± 0.07 | 71.83 ± 0.15 | 72.46 ± 0.31 | 72.21 ± 0.39 |
| WHU-CD (never used for training) | 66.34 ± 2.89 | 75.12 ± 1.40 | 59.60 ± 1.87 | 58.91 ± 5.21 |
| WHU-CD, best threshold of each model* | 74.22 ± 0.95 | 75.49 ± 1.82 | 70.59 ± 0.62 | 71.34 ± 0.25 |

\* The best thresholds were found with the WHU-CD labels: they show what is possible, not what a user would obtain.

- **New dataset:** attention does not help. Subtraction is the best with the usual threshold of 0.5.
- **Misaligned images:** attention is slightly better only with a 5-pixel shift (+0.70 points over concatenation).
- **Threshold:** most of the gap between subtraction and concatenation on WHU-CD comes from the threshold (8.78 points at 0.5, 1.27 with the best thresholds).
- **Follow-up:** subtracting after the attention step is worse than plain subtraction.

![F1-score against the shift](figures/fig_shift.png)
![Examples of change maps](figures/fig_examples.png)

## Rebuild the tables and figures (no GPU, no data)

The result file of every run is in `results/`, so this works on any laptop:

```bash
pip install -r requirements.txt
python -m cdfusion.aggregate results/main                                       # tables of the main study
python -m cdfusion.decide results/main/summary.json                             # decision rule
python -m cdfusion.aggregate results/main results/followup --out results/all    # with the follow-up block
python -m cdfusion.report                                                       # thresholds, false alarms, cost
python -m cdfusion.figures --out figures
```

The figure with the example maps also needs the original image patches. We only show four of them in the figure and do not
redistribute the datasets. It is skipped when they
are missing. `cdfusion/analyze.py` gives the names of the patches.

## Train again

1. Download [LEVIR-CD](https://justchenhao.github.io/LEVIR/) and the change detection part of the
   [WHU Building Dataset](http://gpcv.whu.edu.cn/data/building_dataset.html). We do not redistribute them.
2. Cut them into 256 x 256 patches:
   ```python
   from cdfusion.prepare import prepare_levir, prepare_whu
   prepare_levir("raw/LEVIR-CD", "data/LEVIR-CD-256")                # 7120 / 1024 / 2048 patches
   prepare_whu("data/WHU-CD-256", before="raw/2012_test.tif", after="raw/2016_test.tif",
               label="raw/change_label.tif", scale=0.4, all_to="test")   # official test area, 0.2 m -> 0.5 m, 391 patches
   ```
3. Run one training (about 7 minutes for `concat` and `diff` and 16 minutes for the two attention blocks on a Tesla T4,
   plus the tests):
   ```bash
   python -m cdfusion.train --fusion diff --seed 0
   ```

`notebooks/followup_colab.ipynb` is the notebook used on Google Colab for the follow-up runs and the extra analyses.

## Protocol

- Same encoder (ResNet-18, ImageNet weights), decoder, loss (BCE + Dice), optimizer (AdamW) and data for every block.
- Short training budget: 10 epochs on a fixed subset of 1780 of the 7120 training patches. **Do not compare our scores with
  fully trained models from other papers.**
- The epoch is chosen on the LEVIR-CD validation set only.
- Decision rule, fixed before the main runs: attention is *better* on a test only if, against both other methods, the mean
  paired F1 difference is positive, larger than its standard deviation, and attention wins with every seed. The tests are
  WHU-CD and LEVIR-CD shifted by 5 pixels.

## Files

```
cdfusion/model.py       encoder, fusion blocks, decoder
cdfusion/data.py        dataset reader, augmentation, shift of the second image
cdfusion/train.py       one run: train, choose the epoch, test
cdfusion/metrics.py     precision, recall, F1, IoU from one confusion matrix
cdfusion/prepare.py     cuts the original datasets into patches
cdfusion/aggregate.py   mean and standard deviation tables, paired differences
cdfusion/decide.py      the decision rule
cdfusion/analyze.py     extra analyses on the trained models (identical pairs, thresholds, speed, examples)
cdfusion/report.py      prints the other numbers of the article
cdfusion/figures.py     figures of the article
results/                one JSON file per run, tables, extra analyses
figures/                figures of the article
```

The code is under the MIT license. The datasets have their own terms of use (LEVIR-CD: academic use only).
