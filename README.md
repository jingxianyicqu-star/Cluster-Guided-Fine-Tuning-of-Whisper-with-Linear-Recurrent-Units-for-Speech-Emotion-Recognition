# Cluster-Guided Fine-Tuning of Whisper with Linear Recurrent Units for Speech Emotion Recognition

This repository contains the implementation of a speech emotion recognition (SER) framework combining **Whisper**, **Cluster-Guided Fine-Tuning (CGFT)**, and **Linear Recurrent Units (LRUs)**. The method first performs supervised fine-tuning of Whisper, then generates clustering-based pseudo-labels for further encoder fine-tuning, and finally jointly trains the adapted Whisper encoder and an LRU-based classifier.

## **Dataset**

Experiments are reported on two benchmark SER datasets: **IEMOCAP** and **SAVEE**.

| Dataset | Emotion Classes | Utterances | Reported Evaluation Protocol |
| :--- | :---: | ---: | :--- |
| IEMOCAP | 4 | 5,531 | Five-fold leave-one-session-out cross-validation |
| SAVEE | 7 | 480 | Four-fold speaker-independent cross-validation |

For **IEMOCAP**, the four classes are **angry, happy, sad, and neutral**, with *happy* and *excited* merged into the happy class. Under the reported LOSO protocol, each of the five recording sessions is used once as the held-out test session.

For **SAVEE**, all seven emotion classes are retained: **angry, disgust, fear, happy, sad, surprise, and neutral**, resulting in 480 utterances from four male English speakers. We adopt **four-fold speaker-independent cross-validation** under the leave-one-speaker-out (LOSO) protocol, where each speaker is held out once for testing and the utterances from the remaining three speakers are split into training and validation sets with an 8:2 ratio.

Audio recordings must be **prepared at 16 kHz before running the scripts**. Each stage then normalizes the waveform length to **30 seconds**: shorter utterances are zero-padded at the end, and utterances longer than 30 seconds are center-cropped. A validity mask is used to distinguish speech tokens from padding where applicable. 

Each fold has an outer `Train` partition and a held-out `Test` partition. Verify that the two partitions share no utterances or speakers. The scripts derive validation examples from `Train` internally. A separate `Val` entry in the label JSON is ignored.

Within each fold, all four stages sort the same filenames before calling PyTorch's `random_split` with the same seed. For N entries in `Train`, the first subset contains `floor(0.8 × N)` training examples and the rest form the validation subset. Stage 3 obtains those filenames from Stage 2's `all-clus.json`. Its keys must match the filenames in the outer `Train` partition. Stage 4 evaluates the selected checkpoint on `Test`.
Raw datasets and audio recordings are **not distributed** with this repository. Obtain the datasets through their authorized sources, prepare the audio files, and supply the corresponding fold-specific label files.

## **Models**

The framework is implemented in four sequential Python scripts:

| Stage | Script | Implementation |
| :--- | :--- | :--- |
| Stage 1 | [`models/Stage1.py`](models/Stage1.py) | Supervised Whisper fine-tuning using emotion labels |
| Stage 2 | [`models/Clustering.py`](models/Clustering.py) | FAISS K-means fitting and pseudo-label generation |
| Stage 3 | [`models/Stage3.py`](models/Stage3.py) | Cluster-guided fine-tuning via masked cluster prediction |
| Stage 4 | [`models/Stage4.py`](models/Stage4.py) | Joint Whisper–LRU training and emotion classification |


The upstream model is **`openai/whisper-small`**. Speech representations are extracted from **encoder Layer 11**. For the IEMOCAP experiments, **encoder Layers 8–11** are fine-tuned, while the other encoder layers remain frozen. For the SAVEE experiments, **encoder Layers 9–11** are fine-tuned, while the other encoder layers remain frozen. 


**Stage 1** pools Layer 11 representations over valid time steps and feeds the result to a two-layer MLP. Training uses class-weighted cross-entropy with label smoothing. Class weights are computed from the inner training subset.

**Stage 2** loads the selected Stage 1 checkpoint. For each utterance in the **inner training subset only**, it samples 30% of the valid Layer 11 tokens, rounded up, without replacement. CPU FAISS K-means runs for 200 iterations per cluster size with `nredo=1`, `seed=SEED` and `max_points_per_centroid=2000`. The cluster sizes are `[512, 1024, 2048]` for IEMOCAP and `[32, 64, 128]` for SAVEE. With the centroids fixed, Stage 2 assigns pseudo-labels to both training and validation utterances. The held-out test set is excluded.

**Stage 3** starts from the same Stage 1 checkpoint and replaces selected hidden states with a learnable mask embedding after encoder Layer 7. For an utterance with L valid tokens, the masking budget is `floor(r × L)`, with `r = 0.06` by default. Candidate span lengths are sampled uniformly from 5 to 14 tokens. Spans do not overlap and may be shortened to fit the remaining budget or the available interval. Three prediction heads use label-smoothed cross-entropy over masked, valid tokens. The head weights are proportional to `1 / log(K)` and sum to one. This stage uses the fixed cluster labels without direct emotion supervision.

**Stage 4** initializes Whisper from the Stage 3 checkpoint. Its downstream classifier is:

`Whisper Layer 11 → two LRU blocks → masked temporal average pooling → MLP → emotion prediction`

The two LRU blocks use a state dimension of **128**. The MLP contains LayerNorm, a hidden linear layer of dimension **128**, ReLU, dropout, and an output linear layer. Whisper and the downstream model are jointly optimized using utterance-level, class-weighted cross-entropy, with **no auxiliary frame-level loss**.

## **Operations Guide**

Run the four scripts **in order for each evaluation fold**. They are not an automated multi-fold pipeline. The Stage 1–4 scripts use **project-relative paths** for datasets, labels, checkpoints, and output directories. Before running each fold, ensure that the dataset paths and checkpoint filenames are correctly configured. Stage 2 and Stage 3 must use the same selected Stage 1 checkpoint, while Stage 4 must load the corresponding Stage 3 checkpoint. All scripts should be executed from the repository root directory.

### **1. Prepare the audio and fold labels**

Place the preprocessed **16-kHz** audio files in an accessible directory and prepare a JSON file with `Train` and `Test` mappings from audio filenames to emotion labels. For example, the scripts accept the following *illustrative* structure (filenames and labels are placeholders):

```json
{
  "Train": {"train_example.wav": "neutral"},
  "Test": {"test_example.wav": "sad"}
}
```


### **2. Stage 1 — Supervised Whisper Fine-Tuning**

```bash
python models/Stage1.py \
  --datadir dataset/Audio_16k \
  --labelpath dataset/labels_sess/label_1.json \
  --saving_path outputs/stage1_sess1 \
  --valid_split 0.8 \
  --seed 42
```

Stage 1 accepts these paths as command-line arguments and trains on the label file's `Train` partition, internally reserving approximately 20% for validation (`--valid_split 0.8`). It saves the best Lightning `.ckpt` checkpoint according to **`valid_loss`**. The default configuration uses batch size **16**, learning rates **1e-5** for Whisper and **1e-4** for the classification head, and up to **15,000 optimizer steps**.

Set `STAGE1_CKPT` to the actual Stage 1 checkpoint with the lowest `valid_loss` for this fold and seed. Replace `YOUR_BEST_STAGE1.ckpt` with its filename. Keep this variable for Stage 3.

```bash
export STAGE1_CKPT="$PWD/outputs/stage1_sess1/YOUR_BEST_STAGE1.ckpt"
IEMOCAP_SESSION_ID=1 python models/Clustering.py
```

If `STAGE1_CKPT` is unset, Stage 2 looks in `outputs/stage1_sess<SESSION_ID>/` and requires exactly one `.ckpt` file. The `IEMOCAP_SESSION_ID` variable applies to Stage 2 only.

Only the inner training subset contributes to the centroid estimates. The output covers the entire outer `Train` partition, including validation examples. Padded positions receive `-100`. For IEMOCAP Session 1, the default output directory is `outputs/stage2_sess1/` and contains the following files.

The script freezes the Stage 1-initialized Whisper model, fits CPU FAISS K-means using the valid-token samples from the **external `Train` partition only**, and assigns cluster IDs to all valid tokens in that partition. Padded positions are assigned the ignore index **`-100`**. It writes:

```text
512-clus.json
1024-clus.json
2048-clus.json
all-clus.json
```

Each entry in `all-clus.json` contains the three per-token cluster-label sequences for one audio file, in the order specified by `KS`. If `KS` is changed, the per-cluster output filenames change accordingly.

### **4. Stage 3 — Cluster-Guided Fine-Tuning**

Before running, edit these constants in `Stage3_Pseudo_Label_Prediction.py`:

- `DATADIR`: path to the audio files.
- `LABELPATH`: Stage 2's **`all-clus.json`** (not the emotion-label JSON).
- `STAGE1_CKPT_PATH`: Stage 1 checkpoint for the **same fold**.
- `SAVING_PATH`: destination for the Stage 3 checkpoints.
- `KS`: must **exactly match** Stage 2's cluster sizes and ordering.

Then run:

```bash
python Stage3_Pseudo_Label_Prediction.py
```

Stage 3 loads Stage 2 pseudo-labels and the Stage 1 Whisper weights. It performs masked cluster prediction without directly using emotion labels. The uploaded configuration uses batch size **16**, a **6%** token masking target, trainable Whisper Layers **8–11**, and up to **20,000 training steps**. It saves a best checkpoint selected by **`val_loss`**, as well as a last checkpoint, in `SAVING_PATH`.

**Important:** The Stage 2 `INIT_CKPT` and Stage 3 `STAGE1_CKPT_PATH` defaults in the uploaded files point to different locations. Set both to the **same intended Stage 1 checkpoint** before running the two stages for a fold.

### **5. Stage 4 — Joint Whisper–LRU Fine-Tuning**

Before running, edit these constants in `Stage4_Joint_Training_with_LRU.py`:

- `DATADIR`: path to the 16-kHz audio files.
- `LABELPATH`: fold-specific emotion-label JSON containing both `Train` and `Test`.
- `STAGE3_CKPT_PATH`: Stage 3 checkpoint for the same fold.
- `SESSION_ID`: identifier used in the output directory name (rename or reinterpret this for SAVEE folds).
- `BASE_SAVING_DIR`: base directory for checkpoints and metrics.

Then run:

```bash
python Stage4_Joint_Training_with_LRU.py
```

Stage 4 trains Whisper Layers 8–11 on IEMOCAP or 9-11 on SAVEE jointly with the **two-layer LRU, masked average pooling, and MLP**. The uploaded configuration uses batch size **16**, LRU state dimension **128**, learning rates **5e-6** (encoder) and **3e-4** (downstream), gradient accumulation of **2**, and up to **10,000 training steps**. It selects the best checkpoint using **`valid_loss`** and then attempts to evaluate that checkpoint on the external `Test` split.

Stage 4 reports **weighted accuracy (`test_WA`)** and **unweighted accuracy (`test_UA`)**. The best checkpoint is selected based on the minimum validation loss and evaluated on the held-out test set. The evaluation results are saved in `test_metrics.json`. The scripts do not provide a complete automatic cross-fold aggregation utility.


### **6. Dataset-specific configuration**

The provided scripts are configured primarily for **IEMOCAP Session 1**, not as separate ready-to-run IEMOCAP and SAVEE implementations. To run all folds, repeat the four stages with correctly matched data partitions, checkpoint paths, and output folders.

For **SAVEE seven-class, four-fold speaker-independent cross-validation**, prepare four external fold label files following the leave-one-speaker-out (LOSO) protocol. Each fold contains 120 utterances from one held-out speaker for testing and 360 utterances from the remaining three speakers for training and validation. The training and validation sets are split with an 8:2 ratio.
The default configuration targets IEMOCAP Session 1.

The dataset-specific experimental settings are documented in
[`configs/iemocap.yaml`](configs/iemocap.yaml) and
[`configs/savee.yaml`](configs/savee.yaml).
The current scripts require these settings to be applied manually.

| Setting | IEMOCAP | SAVEE |
| :--- | :--- | :--- |
| Evaluation protocol | Five-fold leave-one-session-out | Four-fold leave-one-speaker-out |
| Emotion classes | 4 | 7 |
| Utterances | 5,531 | 480 |
| Training / validation ratio | 8:2 | 8:2 |
| Trainable encoder layers | 8–11 | 9–11 |
| Output layer | 11 | 11 |
| Cluster sizes | [512, 1024, 2048] | [32, 64, 128] |
| Mask injection layer | 7 | 7 |
| Masking ratio | 6% | 6% |
| Random seeds | 42–46 | 42–46 |

For SAVEE, each fold contains 120 test utterances from the held-out speaker. The remaining 360 utterances are divided into 288 training and 72 validation examples.

Set `TRAIN_LAYER_START = 9` in Stages 1, 3 and 4, and set `KS = [32, 64, 128]` in Stages 2 and 3. Stages 1 and 4 automatically infer the number of emotion classes from the training labels.

**Random Seeds.** All experiments are conducted using five random seeds (42, 43, 44, 45, and 46). For each run, specify `--seed` in Stage 1 and set the same `SEED` in Stages 2, 3 and 4.

Regenerate pseudo-labels independently for each fold and seed. Use separate output directories or archive previous outputs to avoid overwriting checkpoints and pseudo-labels.
### Hardware Configuration

- **GPU used in the reported experiments:** NVIDIA A100 80 GB PCIe.

### Software Environment

The previously recorded experimental environment is summarized below. Exact dependency versions should be checked against the working environment before a reproducibility release; the Python scripts themselves do not pin library versions.

| Component | Previously Recorded Version / Requirement |
| :--- | :--- |
| Python | 3.10.19 |
| PyTorch | 2.0.1+cu118 |
| torchaudio | 2.0.2 |
| CUDA | 11.8 |
| PyTorch Lightning | 2.0.2 |

The implementation uses `WhisperModel` and `WhisperFeatureExtractor` from Hugging Face Transformers. Some encoder calls include compatibility handling for different library versions, but equivalent results are not guaranteed across untested environments.

## **Results**

The following results are reported as mean ± standard deviation across five random seeds (42–46). UA denotes unweighted average recall, and WA denotes weighted accuracy.

| Dataset | Evaluation Protocol | UA (%) | WA (%) |
| :--- | :--- | ---: | ---: |
| IEMOCAP | Four-class, five-fold session-wise cross-validation | **77.45 ± 0.31** | **78.03 ± 0.42** |
| SAVEE | Seven-class, four-fold speaker-independent cross-validation | **86.98 ± 0.46** | **87.54 ± 0.48** |

These aggregate results require the corresponding fold-specific experiment outputs for independent verification. The provided Stage 4 script evaluates a configured fold and prints/logs its metrics; it does not itself produce the above cross-validation summary table. The fold-level predictions, model weights, and full dataset-preparation code are not included in the four uploaded scripts.
