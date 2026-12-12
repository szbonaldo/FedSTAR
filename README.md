<div align="center">

<h1>FedSTAR</h1>

<h3>Addressing Clinical Acquisition Heterogeneity for Robust Federated Multimodal Brain Tumor Segmentation</h3>

[Zhaobin Sun](https://github.com/szbonaldo), Junling Zhang, [Xin Yang](https://sites.google.com/view/xinyang/home), and [Zengqiang Yan](https://mia2i.github.io/home/)<sup>†</sup>

School of Electronic Information and Communications, Huazhong University of Science and Technology

**Medical Image Analysis · Volume 117 · Article 104421**

[Paper](https://doi.org/10.1016/j.media.2026.104421) · [Code](https://github.com/szbonaldo/FedSTAR)

</div>

## 📅 News

- **December 11, 2026** — The [FedSTAR paper](https://doi.org/10.1016/j.media.2026.104421) is available online in *Medical Image Analysis*.

## 👇 Overview

MRI acquisition patterns differ across patients and institutions. When some modality combinations occur much less often than others, federated training can favor common combinations and leave rare ones under-optimized. FedSTAR treats each available modality combination as a segmentation subtask.

<details>
<summary>Framework and evaluation</summary>

- **Task-balanced optimization.** Clients use task-balanced sampling and validation-based adaptive gradient scaling to improve learning across acquisition patterns.
- **Task-aware regional fusion.** A lightweight hypernetwork generates voxel-wise modality weights conditioned on the available sequences.
- **Global feature alignment.** The server aggregates feature statistics to guide local feature perturbation and reduce cross-client representation drift. MRI volumes stay on the clients.

The paper evaluates the framework on BraTS2023, BraTS2020, and FeTS2022. The standard BraTS evaluation uses Dice and HD95 for whole tumor (WT), tumor core (TC), and enhancing tumor (ET) across the 15 nonempty combinations of FLAIR, T1c, T1, and T2.

</details>

## 📋 Requirements

Use Linux with an NVIDIA GPU and CUDA-enabled PyTorch. The paper used a single GeForce RTX 3090 with 24 GB of memory. The following setup uses Conda with Python 3.10.

```bash
git clone https://github.com/szbonaldo/FedSTAR.git
cd FedSTAR

conda create -n fedstar python=3.10 -y
conda activate fedstar
```

Install the CUDA build for your system using the [PyTorch installation guide](https://pytorch.org/get-started/locally/). Install the remaining dependencies and check GPU access.

```bash
python -m pip install "numpy<2" scipy pandas scikit-learn matplotlib seaborn \
  nibabel MedPy PyYAML tqdm tensorboard tensorboardX cvxpy ecos

python -c "import torch; assert torch.cuda.is_available(), 'CUDA is unavailable'; print(torch.cuda.get_device_name(0))"
```

## 📊 Dataset Preparation

The repository contains subject lists and four-client acquisition manifests for BraTS2023. Obtain the labeled adult glioma MRI volumes and segmentation masks from the [BraTS 2023 challenge](https://www.synapse.org/Synapse:syn51156910/wiki/622351).

1. Prepare one floating-point NumPy volume and one integer segmentation mask per subject. Store volumes in `vol/<case>_vol.npy` with shape `H × W × D × 4` and channels ordered **FLAIR, T1c, T1, T2**. Store the matching masks in `seg/<case>_seg.npy` with shape `H × W × D` and class IDs `0, 1, 2, 3`.
2. Use [`preprocessing/preprocess_brats.py`](preprocessing/preprocess_brats.py) as a reference for joint cropping, MRI normalization, and label conversion. Its default paths and NIfTI suffixes are for BraTS2020. For BraTS2023, set `src_path` and `tar_path` to your input and output directories, adapt the suffixes to the downloaded files, and match the exact subject IDs in [`BraTS2023/`](BraTS2023/).
3. Copy the supplied split files and client manifests into the processed dataset directory. Run the commands below from the repository root.

```bash
DATA_ROOT="$PWD/datasets/BRATS2023_Training_none_npy"
mkdir -p "$DATA_ROOT/brats_split"
cp BraTS2023/{train,val,test}.txt "$DATA_ROOT/"
cp BraTS2023/Brats2023_Client_*num4_alpha1_8531_mode*.csv "$DATA_ROOT/brats_split/"
```

```text
$DATA_ROOT/
├── vol/
│   └── <case>_vol.npy
├── seg/
│   └── <case>_seg.npy
├── brats_split/
│   └── Brats2023_Client_*num4_alpha1_8531_mode*.csv
├── train.txt
├── val.txt
└── test.txt
```

The supplied split assigns 876 training subjects to four clients, 219 per client, and holds out 125 validation subjects and 250 test subjects. Use the same mode suffix for all four manifests. The suffixes `mode8531`, `mode1358`, and `mode5555` represent modality-occurrence targets of `8:5:3:1`, `1:3:5:8`, and approximately equal proportions, in the order **T1:T1c:T2:FLAIR**.

## 🔧 Options

| Argument | BraTS2023 example | Purpose |
| --- | --- | --- |
| `--dataname` | `BRATS2023` | Dataset identifier |
| `--datapath` | `"$DATA_ROOT"` | Absolute path to the processed dataset |
| `--imbmrpath1` … `--imbmrpath4` | `brats_split/…_mode8531.csv` | Client manifests, relative to the dataset root |
| `--n_clients` | `4` | Number of participating clients |
| `--mask_type` | `idt` | Use the acquisition patterns in the manifests |
| `--sequence` | `1` | Enable sequential sampling from feasible modality subtasks |
| `--model` | `dsnet` | Segmentation backbone |
| `--dsnet_region_fusion` | `1` | Enable task-aware regional fusion |
| `--dsnet_geo_perturb` | `1` | Enable feature-statistic aggregation and geometry-guided perturbation |
| `--num_epochs` | `100` | Number of communication rounds |
| `--savepath` | `outputs/brats2023_dsnet_mode8531` | Output directory |

See [`utils/options.py`](utils/options.py) for the full argument list.

## 🚀 Running

### Training on BraTS2023

The public entry point in [`main.py`](main.py) initializes `dict_len` with counts from a 23-client experiment. For the four-client example, remove that assignment and add the following line after the loop that constructs `trainer_locals`, before federated training starts.

```python
dict_len = [len(local.dataset) for local in trainer_locals]
```

Run the four-client DSNet configuration with the `mode8531` manifests. This example uses the public `ours` aggregation branch and enables sequential sampling, regional fusion, and geometry-guided perturbation.

```bash
python -u main.py \
  --dataname BRATS2023 --datapath "$DATA_ROOT" \
  --exp FedAVG --n_clients 4 \
  --imbmrpath1 brats_split/Brats2023_Client_1num4_alpha1_8531_mode8531.csv \
  --imbmrpath2 brats_split/Brats2023_Client_2num4_alpha1_8531_mode8531.csv \
  --imbmrpath3 brats_split/Brats2023_Client_3num4_alpha1_8531_mode8531.csv \
  --imbmrpath4 brats_split/Brats2023_Client_4num4_alpha1_8531_mode8531.csv \
  --model dsnet --dsnet_compare_method ours --mask_type idt \
  --sequence 1 --dsnet_region_fusion 1 --dsnet_geo_perturb 1 \
  --batch_size 1 --num_epochs 100 --lr 2e-4 --weight_decay 1e-4 \
  --gpu 0 --vis_test 0 --savepath outputs/brats2023_dsnet_mode8531
```

### Evaluation

The training entry point saves `model_<round>.pth` and evaluates all 15 nonempty modality combinations in each of the final five rounds. Per-pattern scores are appended to `dsnet.csv` and TensorBoard logs are stored in `summary/`, both under `--savepath`.

For standalone evaluation, point `torch.load(...)` in the `elif args.test:` branch of `main.py` to the checkpoint you want to evaluate, such as `outputs/brats2023_dsnet_mode8531/model_100.pth`. Reuse the dataset, client manifests, and architecture options above. Add `--test 1` and use a separate `--savepath` to keep the evaluation CSV separate.

## 📑 Acknowledgements

We thank the BraTS and FeTS organizers for providing the datasets and benchmarks, and the authors of DSNet, [RFNet](https://github.com/dyh127/RFNet), [mmFormer](https://github.com/YaoZhang93/mmFormer), and [PASSION](https://github.com/Jun-Jie-Shi/PASSION) for making related implementations available.

## 📚 Citation

```bibtex
@article{sun2027fedstar,
  title   = {{FedSTAR}: Addressing clinical acquisition heterogeneity for robust federated multimodal brain tumor segmentation},
  author  = {Sun, Zhaobin and Zhang, Junling and Yang, Xin and Yan, Zengqiang},
  journal = {Medical Image Analysis},
  year    = {2027},
  volume  = {117},
  pages   = {104421},
  doi     = {10.1016/j.media.2026.104421}
}
```
