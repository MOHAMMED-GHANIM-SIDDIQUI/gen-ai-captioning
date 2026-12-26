<picture><source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/MOHAMMED-GHANIM-SIDDIQUI/MOHAMMED-GHANIM-SIDDIQUI/main/assets/gencap-dark.svg"><img src="https://raw.githubusercontent.com/MOHAMMED-GHANIM-SIDDIQUI/MOHAMMED-GHANIM-SIDDIQUI/main/assets/gencap-light.svg" width="100%" alt="Image Captioning. An early CNN and LSTM captioning model."></picture>

# Image Captioning with CNN and LSTM

A Streamlit app that generates a caption for an uploaded image. It uses a CNN to extract image features and an LSTM decoder to generate the text, trained on the Flickr8k dataset. The trained model files are included.

This is one of my earlier deep learning projects. A newer version that uses BLIP is available in [AI Caption Studio](https://github.com/MOHAMMED-GHANIM-SIDDIQUI/real-time-img-caption-gen-BLIP).

## How it works

```mermaid
flowchart LR
    A["Uploaded image"] --> B["Image resize and normalization"]
    B --> C["Feature extractor"]
    C --> D["Caption decoder"]
    E["Tokenizer"] --> D
    D --> F["Generated caption"]
    F --> G["Streamlit result"]
```

## Setup

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run main.py
```

To run the tests, set `PYTHONPATH=src` and run `pytest -q`.

## Project structure

```text
gen-ai-captioning/
|-- main.py                  # Streamlit entrypoint
|-- requirements.txt
|-- README.md
|-- .gitignore
|-- models/
    |-- model.keras
    |-- feature_extractor.keras
    `-- tokenizer.pkl
|-- notebooks/
|   `-- flickr8k_image_captioning_cnn_lstm.ipynb
|-- src/
|   `-- image_captioning/
|       |-- app.py           # UI orchestration
|       |-- captioner.py     # artifact loading and decoding logic
|       `-- config.py        # artifact paths and decoding settings
|-- tests/
|   `-- test_artifacts.py
`-- .github/workflows/ci.yml
```
