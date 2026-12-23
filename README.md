#### \### Uncertainty-Aware CSI Localization Experiments



This repository contains the main experiment scripts used in the paper "SLA-Aware Conformal Uncertainty for Trustworthy CSI Localization in 6G". The script `Trustworthy_Localization_Experiments_full_modular.py`

supports execution of the individual experiment workflows (Adaptive SCP, CQR, pooled and per-scenario experiments) in a single modular file.



###### \#### Project scope and preparation



The paper experiments focus on three main settings:

\- Pooled dynamic-scenario evaluation of Adaptive SCP with a learned scale model.

\- Pooled comparison of SCP and CQR under shared splits.

\- Per-scenario CQR evaluation for distinct dynamic scenarios.



The experiments use an AttentionDenseNet (ADN) backbone and evaluate conformal uncertainty methods on dynamic localization scenarios, with logging and artifact tracking through MLflow.

Attention Dense Net and the data preprocessing/augmentation methods are derived from: L. Schuhmacher, H. Sallouha, I. Gryech, and S. Pollin, "Data Augmentation and Attention for Massive MIMO-based Indoor Localization in Changing Environments," IEEE International Conference on Communications (ICC), 2026.



The ULA subset of the nomadic dataset from https://ieee-dataport.org/open-access/ultra-dense-indoor-mamimo-csi-dataset is used as data. Download (or extract the provided "data.rar" file) and place the `nomadic_dataset` directory under `data/` (resulting in `data/nomadic_dataset/ULA_lab_LoS`).

#### Required preparation: labels and antenna order

The dataset's `user_positions.npy` lists the 252,004 grid points of the dense dataset, and the published ADN expects a different antenna order from the raw files. Two scripts prepare the data and the models:

```bash
python prepare_kul_nomadic.py       # writes data/nomadic_dataset_prepared (the four user positions, antenna order of the ADN paper)
python fetch_corrected_models.py    # downloads the published ADN and adds the UQ heads trained on the prepared data
```

All experiment scripts read these files by default. With this setup, the published ADN gives a mean error of 66.34 mm in the changing scenarios, which is the value logged by its authors (66 mm in the paper).

Pooled results (scenarios 0 to 5, 1,728 test samples, seed 42, one run), stored in `output/corrected_labels`:

| Target | CQR coverage | CQR mean / median radius | Adaptive SCP coverage | Adaptive SCP mean / median radius |
| --- | --- | --- | --- | --- |
| 90% | 89.2% | 97 / 62 mm | 88.6% | 124 / 60 mm |
| 95% | 93.8% | 110 / 77 mm | 94.2% | 158 / 77 mm |
| 99% | 98.6% | 187 / 153 mm | 99.1% | 288 / 139 mm |

SLA breaches compared with the ADN alone, which gets a fixed circle with the mean CQR radius (`sla_breach_reduction.py`):

| Target | ADN breach | CQR breach | Reduction |
| --- | --- | --- | --- |
| 90% | 21.1% | 10.8% | 48.6% |
| 95% | 18.4% | 6.2% | 66.4% |
| 99% | 10.1% | 1.4% | 85.6% |

The dataset covers only four user positions, so these results do not show the accuracy anywhere else in the room. Results for the per-scenario experiments and for the vanilla and no-augmentation backbones are not included yet.

Create a Python 3.10–3.12 virtual environment and install the dependencies with `pip install -r requirements-portable.txt`. This installs the [trustworthy-uq](https://github.com/pmarantis/trustworthy-uq) package (pinned to a specific commit), which provides the ADN backbone (`AttentionDenseNet`) and the Nomadic datamodule (`NomadicLocalizationDataModule`) used by the scripts. `models.py` and `dataset.py` are kept as thin re-exports of the package, so `from models import AttentionDenseNet` and `from dataset import NomadicLocalizationDataModule` still work. `requirements.txt` is the full Windows conda export of the original experiment environment and is kept for reference; it contains local `file:///` paths and is not installable on other machines.

Set up MLflow tracking URI (in a separate shell):

```bash

mlflow server --host 127.0.0.1 --port 8080

```

The unified script logs runs to the experiment name `ADN-Conformal-Unified` and uses run names derived from the selected method and workflow. 



###### \#### Unified script: Trustworthy_Localization_Experiments_full_modular.py



The `Trustworthy_Localization_Experiments_full_modular.py` script allows running all the conformal uncertainty experiments used in the paper.

It supports:

\- Methods: Adaptive Split Conformal Prediction (Adaptive SCP with a learned scale model) and one-sided multi-SLA CQR on top of a frozen ADN backbone.

\- Evaluation modes: pooled dynamic scenarios (0–5) or a single dynamic scenario.

\- CQR head handling: train from scratch or reuse an existing CQR head checkpoint.

\- ADN backbone handling: reuse a pretrained backbone checkpoint or train a new backbone from static data with selectable augmentation.

\- Metrics: overall SLA coverage and uncertainty metrics on the full test set, plus optional single-sample evaluation with a per-sample prediction disk plot.



###### \##### Core configuration variables



At the top of the script, several user-configurable variables define the workflow:



\- `METHOD`: chooses the conformal method.

&#x20; - `"ASCP"`: Adaptive SCP with learned scale model.

&#x20; - `"CQR"`: one-sided multi-SLA CQR head.



\- `EVAL_MODE`: chooses the evaluation data.

&#x20; - `"pooled"`: pooled dynamic scenarios `\[0, 1, 2, 3, 4, 5]`.

&#x20; - `"single"`: one dynamic scenario; selected via `SINGLE\_SCENARIO\_ID`.



\- `SINGLE_SCENARIO_ID`: integer in `[0, 5]`, used when `EVAL_MODE == "single"`.



\- `USE_EXISTING_BACKBONE_CHECKPOINT` and `BACKBONE_CHECKPOINT_PATH`:

&#x20; - When `True`, the script loads a pretrained ADN backbone from `BACKBONE_CHECKPOINT_PATH`.

&#x20; - When `False`, the script can train a new ADN backbone from static data, controlled by `TRAIN_ADN_IF_NEEDED` and `ADN_AUGMENT_METHOD`.



\- `TRAIN_ADN_IF_NEEDED` (default `False`):

&#x20; - If `USE_EXISTING_BACKBONE_CHECKPOINT == False` and `TRAIN_ADN_IF_NEEDED == True`, the script trains a new ADN backbone on the static scenario with the selected augmentation method.



\- `ADN_AUGMENT_METHOD` (default `"random_attenuation"`):

&#x20; - `"random_attenuation"`: random attenuation augmentation (best-performing setting in the paper).

&#x20; - `"vanilla"`: vanilla antenna-blocking augmentation.

&#x20; - `"no_augmentation"`: no augmentation.



\- `USE_EXISTING_CQR_HEAD` and `CQR_HEAD_CHECKPOINT_PATH`:

&#x20; - When `True`, the script loads an existing CQR head checkpoint for the selected backbone.

&#x20; - When `False`, the script trains a new CQR head on the chosen dataset split.



\- `SLA_LEVELS`: list of target assurance levels (default `[0.90, 0.95, 0.99]`).



\- `HEAD_TRAIN_FRACTION`, `CALIBRATION_FRACTION`, `TEST_FRACTION`:

&#x20; - Fractions of the pooled or scenario-specific dataset used for head/scale training, conformal calibration, and testing, respectively (default `0.25`, `0.45`, `0.30`).



\- `ENABLE_SINGLE_SAMPLE_EVAL`, `SINGLE_SAMPLE_INDEX`, `SINGLE_SAMPLE_SLA`:

&#x20; - Control the optional per-sample evaluation workflow, where a single test sample is visualized with a prediction disk and true location.



Other variables such as `SEED`, `DATA_DIR`, `TRACKING_URI`, `EXPERIMENT_NAME`, and `RUN_NAME` configure reproducibility, data paths, and MLflow logging.



###### \##### Supported workflows

1\. \*\*Adaptive SCP on pooled dynamic scenarios\*\*

&#x20;  - Set:

&#x20;    - `METHOD = "ASCP"`

&#x20;    - `EVAL_MODE = "pooled"`

&#x20;    - Choose `USE_EXISTING_BACKBONE_CHECKPOINT` and `BACKBONE_CHECKPOINT_PATH` (or enable `TRAIN_ADN_IF_NEEDED`).

&#x20;  - Run:

&#x20;  ```bash

&#x20;  python Trustworthy_Localization_Experiments_full_modular.py

&#x20;  ```

&#x20;  The script:

&#x20;  - Loads or trains an ADN backbone.

&#x20;  - Builds a pooled dataset over scenarios 0–5.

&#x20;  - Splits into head-train, calibration, and test subsets.

&#x20;  - Trains a scale model on frozen backbone features.

&#x20;  - Calibrates adaptive radii for `SLA_LEVELS`.

&#x20;  - Logs metrics, prediction CSVs, and coverage/radius figures to `output/corrected_labels/unified_conformal_experiments/pooled_scenarios/ASCP` and MLflow.



2\. \*\*CQR on pooled dynamic scenarios (SCP vs CQR comparison)\*\*

&#x20;  - Set:

&#x20;    - `METHOD = "CQR"`

&#x20;    - `EVAL_MODE = "pooled"`

&#x20;    - Configure backbone and CQR head handling (e.g., load existing CQR head or train from scratch).

&#x20;  - Run:

&#x20;  ```bash

&#x20;  python Trustworthy_Localization_Experiments_full_modular.py

&#x20;  ```

&#x20;  The script:

&#x20;  - Loads or trains an ADN backbone.

&#x20;  - Loads or trains a multi-SLA one-sided CQR head.

&#x20;  - Splits the pooled dynamic dataset into head-train, calibration, and test subsets.

&#x20;  - Applies conformal calibration to obtain SLA-specific radii.

&#x20;  - Computes empirical coverage and mean radii per SLA.

&#x20;  - Logs metrics, prediction CSVs, and figures under `output/corrected_labels/unified_conformal_experiments/pooled_scenarios/CQR` and to MLflow.



3\. \*\*Per-scenario CQR experiments\*\*

&#x20;  - Set:

&#x20;    - `METHOD = "CQR"`

&#x20;    - `EVAL_MODE = "single"`

&#x20;    - `SINGLE_SCENARIO_ID` to the desired dynamic scenario ID (0–5).

&#x20;  - Run:

&#x20;  ```bash

&#x20;  python Trustworthy_Localization_Experiments_full_modular.py

&#x20;  ```

&#x20;  The script:

&#x20;  - Builds a dataset for the chosen scenario.

&#x20;  - Splits into head-train, calibration, and test within that scenario.

&#x20;  - Trains or loads a per-scenario CQR head.

&#x20;  - Calibrates SLA-specific radii and computes scenario-level coverage and radius metrics.

&#x20;  - Logs metrics and predictions under `output/corrected_labels/unified_conformal_experiments/single_scenario\_<id>/CQR` and MLflow.\



4\. \*\*Training a new ADN backbone with selected augmentation\*\*



&#x20;  - Set:

&#x20;    - `USE_EXISTING_BACKBONE_CHECKPOINT = False`

&#x20;    - `TRAIN_ADN_IF_NEEDED = True`

&#x20;    - `ADN_AUGMENT_METHOD` to one of `"random_attenuation"`, `"vanilla"`, or `"no_augmentation"`.

&#x20;  - Run the script with any of the above workflows.



&#x20;  The script:

&#x20;  - Trains AttentionDenseNet on the static scenario in `mode="train_static"` using the selected augmentation method.

&#x20;  - Uses early stopping and MLflow logging (run name `unified_conformal_experiments-ADN-train-<augment_method>`).

&#x20;  - Reloads the best ADN checkpoint and uses it as the backbone for the conformal experiments.\



###### \##### Single-sample uncertainty visualization



The unified script optionally supports a per-sample evaluation workflow that visualizes a single test sample’s prediction disk and true location:\



\- Controlled by:

&#x20; - `ENABLE_SINGLE_SAMPLE_EVAL` (default `True`).

&#x20; - `SINGLE_SAMPLE_INDEX`: index in the test split.

&#x20; - `SINGLE_SAMPLE_SLA`: SLA level at which to draw the prediction disk.



\- For Adaptive SCP:

&#x20; - The script reconstructs the final radii per SLA from the stored predictions, then calls `plot_single_sample_uncertainty` to generate a 2D plot.

\- For CQR:

&#x20; - The script combines base CQR radii and conformal corrections to obtain final radii per SLA, then plots the selected sample’s disk.



Plots are stored under `output/corrected\_labels/unified\_conformal\_experiments/.../figures\_single\_samples` and logged as MLflow artifacts in nested runs named `single_sample_ASCP\_\*` or `single_sample_CQR\_\*`.



###### \#### Set backbone checkpoints 



`fetch_corrected_models.py` writes the checkpoints that the scripts use by default:

```python
BACKBONE_CHECKPOINT_PATH = r"./checkpoints/corrected_labels/best_model.ckpt"        # published ADN, random attenuation
CQR_HEAD_CHECKPOINT_PATH = r"./checkpoints/corrected_labels/best_cqr_head.ckpt"     # CQR head
```

The Adaptive SCP scale model is `checkpoints/corrected_labels/best_ascp_scale.ckpt`.

To run the augmentation ablations, train no-augmentation and vanilla backbones on the prepared data (`--train-adn --adn-augment ...`).



###### \#### Recommended execution order



To reproduce the paper experiments efficiently using the unified script:



1\. Start the MLflow server.

2\. Set `DATA_DIR`, `TRACKING_URI`, and the desired ADN backbone configuration.

3\. Run `Trustworthy_Localization_Experiments_full_modular.py` with `METHOD = "ASCP"`, `EVAL_MODE = "pooled"` for pooled Adaptive SCP.

4\. Run `Trustworthy_Localization_Experiments_full_modular.py` with `METHOD = "CQR"`, `EVAL_MODE = "pooled"` for pooled CQR.

5\. Run per-scenario CQR experiments with `METHOD = "CQR"`, `EVAL_MODE = "single"`, and varying `SINGLE_SCENARIO_ID` for each dynamic scenario of interest.



\#### Scenario-specific notes



The scenario-level datasets use dynamic scenario IDs and sample construction based on: 4 users, 240 samples per user, Scenario-specific sample IDs derived from `scenario_id \* 10000 + user \* 1000 + sample_index`. The pooled workflows combine all six dynamic scenarios: SCENARIO\_IDS = \[0, 1, 2, 3, 4, 5]. The pooled experiments in the paper are designed around fixed shared splits and frozen or pretrained ADN backbones, so changing checkpoints or split fractions will change the reported metrics. For exact reproduction, keep the configured split ratios, scenario sets, SLA levels, and checkpoint selection aligned with the values used in the final experiments.



###### \#### Modular use with APIs



The loaded dataset, ADN backbone model, and CQR trained head model can all be trained from scratch or loaded via APIs as artifacts, instead of the current manual configuration.

Similarly, the output metrics and artifacts are all saved both locally and on the MLflow server, and can be retrieved via APIs as needed. Further enhancing a demo-style run, the single-test sample workflow can be used to provide uncertainty artifacts (plots and metrics) for the localization of streaming input test samples for a selected SLA target (e.g., 90, 95, or 99 % coverage). 




#### Online inference with trust radii (trustworthy-uq)

`full_workflow.py` runs the packaged workflow (`trustworthy_uq.LocalizationUQ.run_experiment`) and, with `SAVE_ENGINE = True`, saves the calibrated engine (ADN backbone, UQ head, conformal offsets and SLA levels) to `package_functional_test/engine_corrected_labels/`. The engine can then be reloaded in any process without the dataset:

```python
from trustworthy_uq import TrustedLocalizer

localizer = TrustedLocalizer.load("package_functional_test/engine_corrected_labels")
result = localizer.locate(csi)        # complex CSI in the prepared antenna order, shape (64, 100)
result.position_mm                    # predicted (x, y) in mm
result.radius(0.95)                   # 95% conformal trust radius in mm
result.meets(100.0, sla=0.95)         # True if the 95% radius is <= 100 mm
```

`online_localization.py` demonstrates this as a stream: it loads the engine (or builds it once from the ADN and CQR checkpoints written by `fetch_corrected_models.py`), replays the held-out test measurements one at a time from the raw `.npy` files, accepts or rejects each fix against an accuracy requirement, and reports running coverage and latency:

```bash
python online_localization.py --sla 0.95 --max-radius-mm 100 --output stream.jsonl
```

###### \#### Running the paper experiments on the trustworthy-uq engine

`Trustworthy_Localization_Experiments_uq_engine.py` runs the same workflows (ASCP / CQR, pooled / single scenario, load or train the ADN backbone, CQR head and ASCP scale model, single-sample plot) as a thin wrapper over `trustworthy_uq.LocalizationUQ.run_experiment`. The models, splits, conformal calibration, evaluation and CSV / JSON / plot artifacts come from the [trustworthy-uq](https://github.com/pmarantis/trustworthy-uq) package; the script only maps the configuration, seeds the run and logs to MLflow. `Trustworthy_Localization_Experiments_full_modular.py` is kept as the reference implementation.

```bash
pip install git+https://github.com/pmarantis/trustworthy-uq.git
python Trustworthy_Localization_Experiments_uq_engine.py --method CQR --eval-mode pooled
python Trustworthy_Localization_Experiments_uq_engine.py --method ASCP --eval-mode pooled
python Trustworthy_Localization_Experiments_uq_engine.py --method CQR --eval-mode single --scenario 3 --train-cqr-head
```

The package is installed from the [pmarantis/trustworthy-uq](https://github.com/pmarantis/trustworthy-uq) fork for now, since it carries the fixes this script needs (e.g. the augmentation-name fix for training the ADN from scratch). Switch the URL back to `6G-DALI/trustworthy-uq` once those changes are merged upstream.

The configuration block at the top of the script uses the same variable names and defaults as the original script, and every setting can also be overridden on the command line (`--help`). Use `--no-mlflow` to run without an MLflow server. Outputs go to `output/corrected_labels/uq_engine_experiments/<pooled_scenarios|single_scenario_<id>>/<METHOD>`; MLflow runs are named `uq_engine_experiments-<METHOD>` and use the same metric names as the original script (e.g. `cqr_0p95_true_coverage`, `adaptivescp_scale_0p95_true_coverage`).

Differences from the original script:
\- The ASCP scale model is trained with early stopping (patience 15) and the best validation checkpoint is kept, as implemented in the engine; the original script always trains 60 epochs and keeps the last weights. A trained scale model can be reused with `--ascp-checkpoint`.
\- The metrics CSV adds `breach_rate` and does not include the calibration-set error columns.
\- `ADN_AUGMENT_METHOD` names are mapped to the dataset loader's names (`random_attenuation` → `"random attenuation"`, `no_augmentation` → no augmentation) when training a new backbone.

