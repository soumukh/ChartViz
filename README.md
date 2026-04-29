# ChartViz

ChartViz is an interactive dashboard for chart question answering and attention-based model diagnosis. It lets a user load a local vision-language model, upload or select a chart image, ask a natural-language question, and inspect where the model attends while generating an answer.

The project is designed for local/offline use with downloaded models and datasets. Large model weights, datasets, logs, caches, and generated outputs are intentionally not tracked in this repository.

## Features

- Chart question answering with locally stored models.
- Support for UniChart, UniChart ChartQA, LLaVA, LLaVA-NeXT, Qwen2.5-VL, MatCha, DePlot, and ChartGemma configurations.
- Attention heatmap overlays for visual focus inspection.
- Token, layer, head, entropy, sparsity, and region-level attention analysis.
- Dataset browsing for local ChartQA-style datasets.
- Export utilities for saving analysis results.

## Project Structure

```text
ChartViz/
  app.py                    # Dash application entry point
  config.py                 # Model, dataset, UI, and path configuration
  download_models.py        # Helper for downloading supported models
  download_datasets.py      # Helper for downloading supported datasets
  assets/                   # CSS and static app assets
  components/               # Dashboard UI and analysis components
  models/                   # Model wrappers and model manager
  popup/                    # Help and attention-analysis modals
  utils/                    # Dataset/model scanning and export helpers
```

## Setup

Create a Python environment and install the dependencies:

```bash
pip install -r requirements.txt
```

Download or place model weights under `LocalModels/`. The helper script can be used for supported models:

```bash
python download_models.py
```

Datasets can be placed under `LocalDatasets/`, or downloaded with:

```bash
python download_datasets.py
```

Run the dashboard:

```bash
python app.py
```

The app starts on the host and port configured in `config.py`. By default, open `http://localhost:8051` in a browser.

## Notes

- Model weights and datasets can be very large and are ignored by git.
- The app sets Hugging Face and Transformers offline flags in `app.py`; download models before running offline.
- GPU execution is recommended for large vision-language models.
- Generated outputs, logs, caches, and local environment files should stay outside version control.
