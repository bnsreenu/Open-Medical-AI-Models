# Open medical AI models

Code for the DigitalSreeni YouTube series on open medical AI models. The series runs Google's **MedGemma 2** and **MedSigLIP** on real chest X-rays and synthetic patient records, looks closely at what they get right and wrong, and works through the evaluation questions that matter before any model can become part of diagnostic software.

> **Important:** MedGemma 2 and MedSigLIP are developer models released under Google's Health AI Developer Foundations (HAI-DEF) terms. Their outputs are not intended to directly inform clinical diagnosis or patient care. Nothing in this repository is clinical guidance or a validated diagnostic tool. The reporting protocol used in video 3 was written for the tutorial and is not clinical guidance.

## Videos

| # | Topic | Notebook |
|---|---|---|
| 01 | The open medical model landscape (slides only) | none |
| 02 | MedGemma 2 hands-on with chest X-rays | `video02_medgemma_hands_on.ipynb` |
| 03 | Grounding and tool calling with MedGemma 2 | `video03_grounding_tools.ipynb` |
| 04 | MedSigLIP embeddings: map, classify and search | `video04_medsiglip_embeddings.ipynb` |
| 05 | Evaluating medical AI: calibration, abstention, reference standards and evidence | `video05_evaluation.ipynb` |
| 06 | MedGemma 2 with patient records (FHIR) | `video06_patient_records.ipynb` |
| 07 | Running MedGemma 2 on the edge with LiteRT-LM | `video07_edge_deployment.ipynb` |

Each video folder also holds its slides. Some notebooks reuse saved results from earlier ones:

- Video 5 needs the results of videos 3 and 4.
- Video 7 needs the results of video 2.

## Folder layout

Each notebook sits in its own video folder inside one project folder. The notebooks find the project folder automatically as the folder one level above themselves.

```
<project folder>/
    data/
        nih_cxr_full/
            Data_Entry_2017_v2020.csv
            images/
        fhir_sample/
    video02_medgemma_hands_on/
        video02_medgemma_hands_on.ipynb
        results/
    video03_grounding_tools/
    ...
```

Models are loaded from `MODELS_DIR`, set in the first code cell of each notebook. Change it to wherever you keep downloaded models.

## Hardware

| Model | Memory | Notes |
|---|---|---|
| MedSigLIP-448 | about 4 GB GPU | Any recent GPU |
| MedGemma 2 E4B, BF16 (transformers) | about 16 GB of weights | 20 GB or larger GPU (tested on an RTX 4000 Ada, 20 GB) |
| MedGemma 2 E4B, 4-bit (transformers) | about 10 to 14 GB GPU | Smaller GPUs, such as a 16 GB T4 |
| MedGemma 2 E4B, LiteRT-LM bundle | about 4.7 GB file | CPU or GPU, including laptops (video 7) |

The transformers notebooks pick BF16 or 4-bit automatically from the available GPU memory. Images are resized to 896 px before reaching MedGemma 2; on Windows, larger inputs can overflow GPU memory into system RAM and slow everything down.

## Environment

Tested with Python 3.11, PyTorch with CUDA 12.8, and transformers 5.20.

```
conda create -n medgemma-env python=3.11 -y
conda activate medgemma-env
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
pip install "transformers>=5.15.0" "huggingface_hub>=2.4,<3" accelerate bitsandbytes sentencepiece protobuf
pip install pandas matplotlib pillow ipykernel scikit-learn umap-learn
pip install --upgrade litert-lm psutil
```

Check the CUDA version your NVIDIA driver supports with `nvidia-smi` (top right). Use the `cu126` index instead of `cu128` if your driver reports 12.6 or 12.7.

## Models

All models are gated on Hugging Face. Log in, open each model page and accept the HAI-DEF terms (approval is immediate):

- MedGemma 2 E4B: https://huggingface.co/google/medgemma-2-E4B-it
- MedSigLIP: https://huggingface.co/google/medsiglip-448
- MedGemma 2 E4B LiteRT-LM bundle (video 7): https://huggingface.co/litert-community/medgemma-2-e4b-it-litert-lm

The notebooks pin the exact versions used in the videos:

| Model | Revision |
|---|---|
| google/medgemma-2-E4B-it | `394ee9f08c07a240872abc64a7b63e0bb8cbc13b` |
| google/medsiglip-448 | `9cea28a1a1195f665105faa6e8544c112fd960a4` |

To download a model for local use:

```
hf download google/medgemma-2-E4B-it --revision 394ee9f08c07a240872abc64a7b63e0bb8cbc13b --local-dir <models folder>/medgemma-2-E4B-it
hf download google/medsiglip-448 --revision 9cea28a1a1195f665105faa6e8544c112fd960a4 --local-dir <models folder>/medsiglip-448
```

For video 7, download `medgemma-2-e4b-it.litertlm` from the Files tab of the LiteRT-LM model page into `<models folder>/medgemma-2-e4b-it-litertlm/`.

## Data

### NIH ChestX-ray14 (videos 2 to 5 and 7)

The videos use the NIH ChestX-ray14 dataset at its original 1024 x 1024 resolution. You do not need the full dataset. From https://nihcc.app.box.com/v/ChestXray-NIHCC download:

- `Data_Entry_2017_v2020.csv` (labels for every image, about 9 MB)
- `images/images_001.tar.gz` (about 2 GB, roughly 5,000 images)

Extract the archive into `data/nih_cxr_full/images/` and put the CSV in `data/nih_cxr_full/`. The specific images used in the videos are all in this first archive.

**Attribution (required by NIH):** NIH Clinical Center is the data provider. Data available at https://nihcc.app.box.com/v/ChestXray-NIHCC. Citation: Wang X, Peng Y, Lu L, Lu Z, Bagheri M, Summers RM. ChestX-ray8: Hospital-scale Chest X-ray Database and Benchmarks on Weakly-Supervised Classification and Localization of Common Thorax Diseases. IEEE CVPR 2017, pp. 3462-3471.

The dataset labels were mined automatically from radiology report text. They cover 14 findings, contain errors, and do not record devices such as pacemakers. The videos discuss what this means for evaluation.

### Synthetic FHIR patient records (video 6)

Download the "Small" dataset (10 patients) from https://github.com/smart-on-fhir/sample-bulk-fhir-datasets and unzip it into `data/fhir_sample/`. The patients were generated by Synthea and are entirely synthetic.

## Running the notebooks

1. Set `MODELS_DIR` in the first code cell if your models are not in `C:\hf_models`.
2. Run videos 2, 3 and 4 in any order, then video 5. Run video 2 before video 7.
3. Results are saved to a `results` folder inside each video's folder.

## Links

- YouTube channel: https://www.youtube.com/@DigitalSreeni
- Website: https://digitalsreeni.com
