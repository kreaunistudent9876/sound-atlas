# Sound Atlas: do sounds that look alike sound alike?

An interactive visual explorer for 2,000 environmental sounds. Each clip becomes a spectrogram tile; you can
arrange the tiles four ways, click one to hear it, and see its nearest neighbours under four different
representations.

**Student:** Ananya Dhoke SIASUG23-0037 · Krea University · Visual AI, Visual Intelligence Studio mini project  
**Report:** [report/Visual_Data_Exploration_Report.pdf](report/Visual_Data_Exploration_Report.pdf)  
**Video:** https://youtu.be/iZfBDfKE2oA

![Similarity map](assets/grid_map_yamnet.png)

## Headline findings

| Representation | Same category at rank 1 | Precision@5 |
|---|---|---|
| YAMNet (audio CNN) | 85.0% | 80.2% |
| ResNet-18 (ImageNet, on spectrogram) | 56.2% | 46.8% |
| MFCC statistics | 41.2% | 31.1% |
| HOG (spectrogram shape) | 29.6% | 23.4% |

Chance is about 2%. Clips cut from the same original recording are excluded.

![One query under four representations](assets/one_query.png)

*This query was chosen on purpose as the laughing clip where YAMNet and ResNet-18 differ most.*

| Gradio | Streamlit |
|---|---|
| ![Gradio app](assets/app_gradio_click.png) | ![Streamlit app](assets/app_streamlit_click.png) |

## Dataset

- **Name:** ESC-50, Dataset for Environmental Sound Classification (K. J. Piczak, 2015)
- **Source:** https://github.com/karolpiczak/ESC-50 (downloaded 21 December 2026)
- **Used:** the full set, 2,000 five-second WAV clips, 50 categories in 5 groups, 40 clips each
- **Licence:** CC BY-NC 3.0 (the ESC-10 subset is CC BY). Per-clip attribution is in the dataset's `LICENSE` file.
  Non-commercial, educational use. Audio is **not** redistributed in this repository.
- **Citation:** K. J. Piczak, "ESC: Dataset for Environmental Sound Classification", ACM Multimedia 2015.
  https://doi.org/10.1145/2733373.2806390

## Setup

Python **3.13** (developed and tested on 3.13; package availability checked for Apple Silicon Macs).

```bash
git clone <this-repo-url> sound-atlas && cd sound-atlas
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
git clone --depth 1 https://github.com/karolpiczak/ESC-50.git data/ESC-50   # about 1.4 GB on disk
python prepare_dataset.py          # metadata and thumbnails, under a minute
```

Features are already cached in `features/`, so the apps can run straight away.

## Run

```bash
python app_gradio.py               # http://127.0.0.1:7860
streamlit run app_streamlit.py     # http://localhost:8501
```

Native Python:

```bash
python visual_analysis.py --item 1-100032-A-0 --features yamnet -k 8
python grid_generator.py --arrangement map --features yamnet --item 1-100032-A-0 --out grid.png
python run_experiments.py          # rebuilds results/ and the figures in assets/
python extract_features.py         # optional: recompute features (downloads models, a few minutes)
```

## Method

| Stage | What happens |
|---|---|
| Visual representation | 128-band log-mel spectrogram, 20 Hz to 20 kHz, fixed -80 to 0 dB scale |
| MFCC | mean and spread of 20 MFCCs and their frame-to-frame change (80 numbers) |
| HOG | 9 orientations, 16 px cells on a 128 px grayscale spectrogram (1,764 numbers) |
| ResNet-18 | ImageNet weights, layer before the classifier (512 numbers) |
| YAMNet | AudioSet weights, 1,024-number embedding averaged over 0.975 s windows |
| Similarity | cosine, after centring each dimension (also z-scored for MFCC and HOG) |
| Original | filename order, left to right |
| Random | shuffled with seed 42 |
| Similarity chain | greedy nearest-neighbour walk, snake layout |
| Similarity map | t-SNE (cosine, perplexity 30, seed 42), one clip per cell by optimal assignment |

## Files

`common.py` audio helpers · `prepare_dataset.py` · `extract_features.py` · `visual_analysis.py` similarity ·
`grid_generator.py` layouts · `explorer.py` shared app logic · `app_gradio.py` · `app_streamlit.py` ·
`run_experiments.py` · `metadata.csv` · `features/` · `results/` · `assets/`

## Models

- ResNet-18 v1-7 from the [ONNX Model Zoo](https://github.com/onnx/models)
- YAMNet (Google, Apache 2.0), TFLite weights taken from the npm package `@apocaliss92/scrypted-yamnet` 0.0.3,
  a third-party repackaging. `extract_features.py` verifies a SHA-256 checksum.

## AI use disclosure

| Tool | How it was used | What was checked or modified |
|---|---|---|
| Claude (Anthropic) | Chose the question and dataset, wrote the code, ran the experiments, drafted this README, the report and the video script | By Claude: scripts run end to end, app controls exercised automatically, figures inspected. By me: [describe what you ran, listened to, and changed] |

## Collaboration

[State "None" or list collaborators, disciplines and contributions.]
