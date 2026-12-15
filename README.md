# Open medical AI models

Code for the DigitalSreeni YouTube series on open medical AI models. The series runs Google's **MedGemma 2** and **MedSigLIP** on real chest X-rays, looks closely at what they get right and wrong, and works through the evaluation questions that matter before any model can become part of diagnostic software.

> **Important:** MedGemma 2 and MedSigLIP are developer models released under Google's Health AI Developer Foundations (HAI-DEF) terms. Their outputs are not intended to directly inform clinical diagnosis or patient care. Nothing in this repository is clinical guidance or a validated diagnostic tool. The reporting protocol used in video 3 was written for the tutorial and is not clinical guidance.

## Videos

| # | Topic | Notebook |
|---|---|---|
| 01 | The open medical model landscape (slides only) | none |
| 02 | MedGemma 2 hands-on with chest X-rays | `video02_medgemma_hands_on.ipynb` |
| 03 | Grounding and tool calling with MedGemma 2 | `video03_grounding_tools.ipynb` |
| 04 | MedSigLIP embeddings: map, classify and search | `video04_medsiglip_embeddings.ipynb` |
| 05 | Evaluating medical AI: calibration, abstention, reference standards and evidence | `video05_evaluation.ipynb` |

Each video folder also holds its slides. Video 5 reuses saved outputs from videos 3 and 4, so run those first.

## Hardware

| Model | GPU memory | Notes |
|---|---|---|
| MedSigLIP-448 | about 4 GB | Any recent GPU, including free Colab |
| MedGemma 2 E4B, BF16 | about 16 GB of weights | 20 GB or larger GPU (tested on an RTX 4000 Ada, 20 GB) |
| MedGemma 2 E4B, 4-bit | about 10 to 14 GB | Free Colab T4 (16 GB) |

The notebooks pick BF16 or 4-bit automatically from the available GPU memory. Images are resized to 896 px before reaching MedGemma 2; on Windows, larger inputs can overflow GPU memory into system RAM and slow everything down.

## Environment

Tested with Python 3.11, PyTorch with CUDA 12.8, and transformers 5.20.

```
conda create -n medgemma-env python=3.11 -y
conda activate medgemma-env
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
pip install "transformers>=5.15.0" "huggingface_hub>=2.4,<3" accelerate bitsandbytes sentencepiece protobuf
pip install pandas matplotlib pillow ipykernel datasets google-cloud-storage scikit-learn umap-learn
```

Check the CUDA version your NVIDIA driver supports with `nvidia-smi` (top right). Use the `cu126` index instead of `cu128` if your driver reports 12.6 or 12.7.

## Models

Both models are gated on Hugging Face. Log in, open each model page and accept the HAI-DEF terms (approval is immediate):

- MedGemma 2 E4B: https://huggingface.co/google/medgemma-2-E4B-it
- MedSigLIP: https://huggingface.co/google/medsiglip-448

The notebooks load each model from a local folder if it exists, otherwise from Hugging Face. They pin the exact versions used in the videos:

| Model | Revision |
|---|---|
| google/medgemma-2-E4B-it | `394ee9f08c07a240872abc64a7b63e0bb8cbc13b` |
| google/medsiglip-448 | `9cea28a1a1195f665105faa6e8544c112fd960a4` |

To download a model once for local use:

```
hf download google/medgemma-2-E4B-it --revision 394ee9f08c07a240872abc64a7b63e0bb8cbc13b --local-dir <models folder>/medgemma-2-E4B-it
hf download google/medsiglip-448 --revision 9cea28a1a1195f665105faa6e8544c112fd960a4 --local-dir <models folder>/medsiglip-448
```

On Colab, store a Hugging Face read token as a secret named `HF_TOKEN`.

## Data: NIH ChestX-ray14

All videos use the NIH ChestX-ray14 dataset at its original 1024 x 1024 resolution. You do not need the full dataset. From https://nihcc.app.box.com/v/ChestXray-NIHCC download:

- `Data_Entry_2017_v2020.csv` (labels for every image, about 9 MB)
- `images/images_001.tar.gz` (about 2 GB, roughly 5,000 images)

Extract the archive and arrange the files like this:

```
<project folder>/
    data/
        nih_cxr_full/
            Data_Entry_2017_v2020.csv
            images/
                00000001_000.png
                ...
```

If an image the notebook needs is not found locally, it is downloaded on its own from Google's public copy of the dataset (`gs://gcs-public-data--healthcare-nih-chest-xray`).

**Attribution (required by NIH):** NIH Clinical Center is the data provider. Data available at https://nihcc.app.box.com/v/ChestXray-NIHCC. Citation: Wang X, Peng Y, Lu L, Lu Z, Bagheri M, Summers RM. ChestX-ray8: Hospital-scale Chest X-ray Database and Benchmarks on Weakly-Supervised Classification and Localization of Common Thorax Diseases. IEEE CVPR 2017, pp. 3462-3471.

The dataset labels were mined automatically from radiology report text. They cover 14 findings, contain errors, and do not record devices such as pacemakers. The videos discuss what this means for evaluation.

## Running the notebooks

1. Set `PROJECT_DIR` and `MODELS_DIR` in the first code cell of each notebook.
2. Run videos 2, 3 and 4 in any order, then video 5.
3. Results are saved to a `results` folder inside each video's folder.

## Links

- YouTube channel: https://www.youtube.com/@DigitalSreeni
- Website: https://digitalsreeni.com
