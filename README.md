# CaReOR

CaReOR predicts odor descriptors using a predicted olfactory receptor (OR) activity spectrum as an intermediate representation. Molecular Calibration adjusts the overall activation tendency of this spectrum using molecular descriptors. The calibrated spectrum is then encoded and integrated with molecular graph and aggregated 3D geometry representations before perceptual readout.

CaReOR obtains the following test results. Values are means ± population standard deviations over four training seeds.

| Model | Test ROC-AUC | Test PR-AUC |
| --- | ---: | ---: |
| CaReOR | 0.887162 ± 0.000403 | 0.322859 ± 0.004747 |

![Framework overview](img/framework_overview.png)

## Concept

Using measured receptor responses from M2OR, we found that molecular physicochemical properties contain predictive information about overall receptor activation propensity under chemical-cluster holdout. In a separate model incorporating interactions between molecular descriptors and receptor-pocket features, these properties were also informative about relative receptor preferences. These findings provide an empirical basis for Molecular Calibration in CaReOR.

The model is motivated by the staged organization of olfactory processing. Molecular structure and predicted receptor activity provide complementary descriptions of an odorant. CaReOR introduces an explicit processing stage between receptor activity prediction and perceptual readout, allowing molecule-level calibration and receptor-side representation learning to be examined separately from the final odor predictions.

![Biological motivation](img/biological_motivation.png)

| Component | Role |
| --- | --- |
| Molecular Calibration | Applies a shared molecule-conditioned bias fitted to M2OR receptor measurements and fixed during odor training. |
| Geometry Supplementation | Provides complementary molecular information from aggregated conformer descriptors. |
| Spectrum Reencoding | Encodes the calibrated OR spectrum and geometry, constructs their interaction, and combines them with graph features. |

Molecular Calibration operates at the molecule level: it adjusts the common response tendency while preserving receptor-logit differences and receptor ordering. Spectrum Reencoding learns the downstream representations used for perceptual prediction. The predicted OR spectrum serves as a model intermediate; it is not a direct measurement of receptor activation in vivo.

## Pipeline

Molecular Calibration adjusts the predicted receptor responses using seven molecular descriptors. Its parameters are fitted from the supplied M2OR inputs when first needed and remain fixed during odor training. Spectrum Reencoding then integrates the calibrated receptor representation, aggregated 3D geometry, and molecular graph representation into a latent representation for linear perceptual readout.

| Representation | Shape | Description |
| --- | ---: | --- |
| Molecular graph representation | `[N, 512]` | Weighted-sum and max graph readout. |
| Base OR logits | `[N, 1237]` | Fixed receptor-predictor outputs on the logit scale. |
| Molecular descriptors | `[N, 7]` | Molecular weight, logP, topological polar surface area, hydrogen-bond donor count, hydrogen-bond acceptor count, rotatable-bond count, and ring count. |
| Shared calibration bias | `[N, 1]` | One bounded scalar per molecule. |
| Aggregated geometry | `[N, 42]` | 41 numerical features and one validity flag. |
| OR and geometry codes | `[N, 64]` each | Learned by the two encoders inside Spectrum Reencoding. |
| Fusion input | `[N, 704]` | Concatenation of `g`, `u`, `v`, and `u * v`. |
| Fused representation | `[N, 404]` | Output of the Spectrum Reencoding fusion network. |
| Odor descriptor logits | `[N, 152]` | Multi-label predictions. |

## Model Details

**Molecular Calibration.** Seven molecular descriptors are standardized using M2OR statistics. The fixed molecular coefficients define a shared bias, `b = 0.5 * tanh(wᵀz)`, which is added to all receptor logits for a molecule. Calibration remains fixed during odor training.

**Geometry Supplementation.** RDKit conformers are generated with ETKDG and optimized with MMFF94s or UFF. Aggregated geometry, energy, and conformer-count statistics form 41 numerical features, with a validity flag completing the 42-dimensional input.

**Spectrum Reencoding.** Spectrum Reencoding encodes the calibrated receptor probabilities and geometry separately, constructs their element-wise interaction, and fuses them with the graph representation. A linear readout predicts the odor descriptors from the fused representation.

## Dataset And Labels

The provided preprocessed GoodScents–Leffingwell (GS-LF) dataset contains 5,862 molecules and 152 odor descriptors. Canonical SMILES are used for graph construction and feature alignment. Missing annotations are treated as unobserved entries and excluded through a binary label mask in both training and evaluation.

Experiments use fixed random and chemical-cluster partitions. Molecular descriptors use fixed M2OR normalization, while geometry normalization is fitted on training molecules with valid conformers. The OR spectrum has 1,237 channels with fixed molecule and receptor ordering.

## Experiments

For odor prediction, checkpoints are selected by validation ROC-AUC. Test ROC-AUC and trapezoidal PR-AUC are macro-averaged over evaluable labels and reported as means ± population standard deviations across four runs.

### Physicochemical Information in Receptor Responses

Physicochemical information in receptor responses was examined using 46,386 measured molecule–receptor pairs from M2OR, covering 596 molecules and 1,233 receptors. Both analyses used fivefold chemical-cluster holdout of molecules, with descriptor standardization fitted within each training fold.

**Within-receptor ranking.** This analysis asks whether molecular properties can rank responsive molecules above nonresponsive molecules for the same receptor. A regularized logistic regression used seven molecular descriptors and receptor-specific intercept terms. For each receptor in a held-out fold, the learned molecular term was used to compare every observed positive–negative molecule pair. A pair contributes 1 when the responsive molecule receives a higher score, 0 for the reverse ordering, and 0.5 for a tie. The AUC is the mean pair score. Receptor-panel AUCs were pooled across all folds with weights equal to their numbers of positive–negative pairs. The reported AUC of 0.600 therefore describes within-receptor ranking performance on these held-out pairs.

**Preference reversal.** This analysis examines changes in relative receptor responses across molecules. It uses observed crossed responses: molecule A activates receptor X but not Y, while molecule B activates Y but not X. A separate logistic regression included seven molecular descriptors, six receptor-pocket features, and their pairwise interactions. With predicted logit score s, the interaction contrast is `D = [s(A,X) - s(A,Y)] - [s(B,X) - s(B,Y)]`. The illustrated response pattern has a positive observed contrast. A matching predicted direction receives 1, the opposite direction 0, and a zero contrast 0.5. Scores were first averaged across receptor combinations within each molecule pair and then equally across 2,742 held-out molecule pairs. The reported 55.92% is the directional concordance of this interaction contrast.

Permutation controls reassigned complete seven-descriptor vectors among molecules and refitted the models across all five folds: 199 permutations for within-receptor ranking and 99 for preference reversal. Receptor-pocket features were held fixed for the preference-reversal control. The table reports one-sided empirical permutation P values.

| Analysis | Observed | Permutation mean | P value |
| --- | ---: | ---: | ---: |
| Within-receptor ranking (pair-weighted AUC) | 0.600 | 0.505 | 0.01 |
| Preference-reversal score (%) | 55.92 | 50.46 | 0.03 |

### Comparison with Other Methods

CaReOR is compared with conventional machine learning and neural odor-prediction methods on the processed GS-LF dataset using the same fixed data partition. The following table lists the reference results for the current model configuration.

| Method | Test ROC-AUC | Test PR-AUC |
| --- | ---: | ---: |
| GB | 0.8438 ± 0.0008 | 0.2898 ± 0.0012 |
| KNN | 0.6666 ± 0.0000 | 0.1534 ± 0.0000 |
| RF | 0.7956 ± 0.0029 | 0.2574 ± 0.0017 |
| SVM | 0.7985 ± 0.0011 | 0.2226 ± 0.0010 |
| MolFormer | 0.8447 ± 0.0019 | 0.2469 ± 0.0060 |
| Mol-PECO | 0.8595 ± 0.0035 | 0.2682 ± 0.0034 |
| LIFMCN | 0.8128 ± 0.0092 | 0.1905 ± 0.0050 |
| MPNN-POM | 0.8778 ± 0.0035 | 0.2729 ± 0.0027 |
| CaReOR | **0.887162 ± 0.000403** | **0.322859 ± 0.004747** |

### Component Comparison

The table compares six model configurations. CaReOR uses a pretrained frozen graph backbone; the preceding configurations optimize their graph representations jointly with downstream readouts. Molecular Calibration remains fixed wherever it is used.

| Setting | Test ROC-AUC | Test PR-AUC |
| --- | ---: | ---: |
| GCN | 0.8719 ± 0.0047 | 0.2966 ± 0.0060 |
| GCN + OR Spectrum | 0.8702 ± 0.0012 | 0.2910 ± 0.0058 |
| GCN + OR Spectrum + Molecular Calibration | 0.8726 ± 0.0024 | 0.2967 ± 0.0087 |
| GCN + OR Spectrum + Molecular Calibration + 3D | 0.8714 ± 0.0011 | 0.2974 ± 0.0076 |
| GCN + OR Spectrum + Molecular Calibration + 3D + Spectrum Reencoding | 0.8758 ± 0.0017 | 0.2860 ± 0.0051 |
| CaReOR | **0.887162 ± 0.000403** | **0.322859 ± 0.004747** |

### Generalization across Chemical Families

Generalization is evaluated on a fixed, label-blind chemical-cluster split. Molecules are represented by chirality-aware Morgan fingerprints with radius 2 and 2,048 bits. Butina clustering uses Tanimoto distance (1 − similarity) with a cutoff of 0.6 and `reordering=True`, yielding 1,227 clusters. Clusters are sorted by descending size and then by minimum molecule row index. Each whole cluster is assigned to the subset with the smallest current-count/target-count ratio, using training/validation/test targets of 80/10/10; ties follow that same subset order.

Each cluster belongs to one subset. The resulting partition is shown below; molecule indices and cluster membership are stored in `data/splits/chemical_cluster_split.json`.

| Subset | Molecules | Chemical clusters |
| --- | ---: | ---: |
| Training | 4,689 | 986 |
| Validation | 587 | 120 |
| Test | 586 | 121 |
| Total | 5,862 | 1,227 |

The tables compare CaReOR and MPNN-POM across 12 potentially overlapping chemical families. Metrics use labels with observed positive and negative samples. Overall is evaluated on all 586 test molecules and 150 evaluable labels. Each delta is CaReOR minus MPNN-POM.

**ROC-AUC across chemical families**

| Chemical family | Molecules | Evaluable labels | CaReOR ROC-AUC | MPNN-POM ROC-AUC | ΔROC |
| --- | ---: | ---: | ---: | ---: | ---: |
| Aromatic compounds | 237 | 123 | 0.8003 ± 0.0117 | 0.8088 ± 0.0045 | -0.0085 |
| Aromatic heterocycles | 37 | 67 | 0.8122 ± 0.0099 | 0.8243 ± 0.0080 | -0.0121 |
| Non-aromatic heterocycles | 61 | 73 | 0.8582 ± 0.0147 | 0.8469 ± 0.0032 | +0.0113 |
| Aliphatic alcohols | 74 | 90 | 0.8343 ± 0.0082 | 0.8339 ± 0.0103 | +0.0004 |
| Ethers | 150 | 107 | 0.8522 ± 0.0082 | 0.8533 ± 0.0033 | -0.0011 |
| Aldehydes | 30 | 51 | 0.8431 ± 0.0152 | 0.8128 ± 0.0127 | +0.0303 |
| Ketones | 70 | 87 | 0.7949 ± 0.0067 | 0.7837 ± 0.0067 | +0.0112 |
| Carboxylic acids | 22 | 28 | 0.8593 ± 0.0085 | 0.8613 ± 0.0226 | -0.0020 |
| Esters | 253 | 128 | 0.7976 ± 0.0061 | 0.8003 ± 0.0075 | -0.0027 |
| Amines | 34 | 47 | 0.8820 ± 0.0127 | 0.8538 ± 0.0224 | +0.0282 |
| Alkenes | 209 | 120 | 0.8064 ± 0.0026 | 0.7975 ± 0.0045 | +0.0089 |
| Sulfur-containing compounds | 64 | 72 | 0.7934 ± 0.0121 | 0.7741 ± 0.0135 | +0.0193 |
| **Overall** | **586** | **150** | **0.8581 ± 0.0034** | 0.8560 ± 0.0019 | **+0.0021** |

**PR-AUC across chemical families**

| Chemical family | Molecules | Evaluable labels | CaReOR PR-AUC | MPNN-POM PR-AUC | ΔPR |
| --- | ---: | ---: | ---: | ---: | ---: |
| Aromatic compounds | 237 | 123 | 0.2592 ± 0.0096 | 0.2434 ± 0.0117 | +0.0158 |
| Aromatic heterocycles | 37 | 67 | 0.3892 ± 0.0182 | 0.3931 ± 0.0184 | -0.0039 |
| Non-aromatic heterocycles | 61 | 73 | 0.3980 ± 0.0211 | 0.3830 ± 0.0440 | +0.0150 |
| Aliphatic alcohols | 74 | 90 | 0.3263 ± 0.0102 | 0.3065 ± 0.0098 | +0.0198 |
| Ethers | 150 | 107 | 0.3509 ± 0.0124 | 0.3137 ± 0.0194 | +0.0372 |
| Aldehydes | 30 | 51 | 0.4918 ± 0.0083 | 0.4596 ± 0.0087 | +0.0322 |
| Ketones | 70 | 87 | 0.3579 ± 0.0183 | 0.3363 ± 0.0186 | +0.0216 |
| Carboxylic acids | 22 | 28 | 0.4231 ± 0.0437 | 0.4506 ± 0.0288 | -0.0275 |
| Esters | 253 | 128 | 0.2668 ± 0.0045 | 0.2303 ± 0.0109 | +0.0365 |
| Amines | 34 | 47 | 0.4717 ± 0.0196 | 0.3688 ± 0.0359 | +0.1029 |
| Alkenes | 209 | 120 | 0.2918 ± 0.0138 | 0.2520 ± 0.0062 | +0.0398 |
| Sulfur-containing compounds | 64 | 72 | 0.3129 ± 0.0063 | 0.2512 ± 0.0160 | +0.0617 |
| **Overall** | **586** | **150** | **0.2919 ± 0.0051** | 0.2618 ± 0.0023 | **+0.0301** |

![Chemical-family comparison from the manuscript](img/chemical_family_delta.png)

## Code Contents

Paths below are relative to `main-code/`. The package contains full-model training and evaluation, calibration fitting, geometry construction, receptor-response analyses, chemical generalization analyses, and label-frequency evaluation.

| Item | Purpose |
| --- | --- |
| `main.py` | Full-model training and checkpoint evaluation. |
| `real/models/careor.py` | Molecular Calibration, Spectrum Reencoding, and model assembly. |
| `real/data/` | Dataset processing and fixed partitions. |
| `real/tools/` | Training, calibration fitting, feature construction, and result reporting. |
| `real/tools/receptor_response_analysis.py` | Within-receptor ranking, preference reversal, and descriptor permutation analyses. |
| `real/tools/chemical_generalization.py` | Structural similarity, family metrics, true-positive molecule counts among the top three predictions, positive-support strata, and family-level correlations. |
| `real/tools/label_frequency.py` | Evaluation across training-label frequency groups. |
| `data/configures/analyses.json` | Analysis settings and input provenance. |
| `data/configures/training.json` | Training schedules and optimization settings. |
| `data/configures/GS_LF_OR/GCN_OR_canonical.json` | Graph-backbone settings. |
| `data/splits/chemical_cluster_split.json` | Fixed chemical-cluster partition. |
| `environment.yml` | Software dependencies. |

### Getting Started

From the project root, enter `main-code/` and set up the dependencies specified in `environment.yml`.

Train CaReOR on the random split:

```bash
python main.py
```

Train CaReOR on the chemical-cluster split:

```bash
python main.py --split chemical_cluster --result-path classification_results/chemical_cluster
```

The program pretrains the graph backbone and trains CaReOR on the selected split, saving models and results in the corresponding directory under `classification_results/`. Cached receptor logits are restored automatically, and calibration parameters are fitted when first needed.

Run the receptor-response, chemical generalization, and label-frequency analyses through their respective entry points:

```bash
python -m real.tools.receptor_response_analysis
python -m real.tools.chemical_generalization
python -m real.tools.label_frequency
```

These analyses use the supplied reference data and predictions by default. Results are saved in the corresponding directories under `runs/`.

## Required Assets

The release includes the following inputs and reference files.

| Asset | Purpose |
| --- | --- |
| GS-LF percept dataset | Molecular structures and odor annotations. |
| Cached OR logits | Fixed receptor-predictor outputs. |
| Aggregated 3D feature table | Aggregated geometry and conformer information. |
| Frozen chemical-cluster split | Train, validation, and test membership. |
| M2OR calibration inputs | Numerical descriptors and measured responses used to fit calibration. |
| Receptor-analysis inputs | Fixed M2OR folds, receptor-pocket descriptors, and aligned identifiers. |
| Analysis reference predictions | Matched CaReOR and MPNN-POM predictions, and GCN per-label metrics, for the reported comparisons. |
