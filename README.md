# NutriScan

**Deep Learning-Based Intelligent Food Label Analysis and Personalized Nutritional Assessment System**

NutriScan is a modular Streamlit web application powered by a fine-tuned DistilBERT multi-label text classifier (`NethraRathinam/nutriscan-distilbert`). Given an ingredient list from a food label, NutriScan predicts the **technological functional categories** of food additives across 14 classes and visualizes per-category confidence scores.

> **Important Scope Notice:** Predicted categories describe the *technological functional role* of additives in food formulation (such as `preservative`, `emulsifier`, or `acidity_regulator`). They do **not** indicate whether an additive or food product is harmful or safe.

---

## Model Specifications

| Property | Value |
| --- | --- |
| **Hugging Face Repository** | [`NethraRathinam/nutriscan-distilbert`](https://huggingface.co/NethraRathinam/nutriscan-distilbert) |
| **Base Architecture** | Fine-tuned DistilBERT |
| **Tokenizer** | `distilbert-base-uncased` |
| **Maximum Sequence Length** | `256` |
| **Task** | Multi-label classification (14 categories) |
| **Output Activation** | Sigmoid |
| **Prediction Threshold** | `0.50` |

### Independent Test Performance

| Metric | Score |
| --- | --- |
| **Macro F1** | `83.07%` |
| **Micro F1** | `86.42%` |
| **Precision** | `80.48%` |
| **Recall** | `93.30%` |

### Supported Functional Categories (Exact Model Label Order)

1. `acidity_regulator`
2. `anti_caking_agent`
3. `antioxidant`
4. `colour`
5. `emulsifier`
6. `flavour_enhancer`
7. `gelling_agent`
8. `humectant`
9. `preservative`
10. `raising_agent`
11. `stabilizer`
12. `sweetener`
13. `thickener`
14. `firming_agent`

---

## Project Structure

```text
nutriscan/
├── app.py              # Streamlit dashboard UI, caching, and visualizations
├── predictor.py        # Decoupled Hugging Face model loading & inference logic
├── requirements.txt    # Python dependencies
├── .gitignore          # Git ignore rules
└── README.md           # Project documentation
```

### Architecture Highlights

- **Separation of Concerns:** `predictor.py` contains no Streamlit dependency, keeping model loading, tokenization (`distilbert-base-uncased`, `max_length=256`), sigmoid scoring, and error handling independent of the presentation layer.
- **Cached Model Loading:** `app.py` caches the loaded model and tokenizer via `@st.cache_resource` so weights are downloaded from Hugging Face once and reused across interactions.
- **Resilient Error Handling:** Gracefully handles empty/whitespace inputs, Hugging Face download issues, and inference exceptions without crashing the interface.

---

## Running Locally

### 1. Create and activate a virtual environment

**Windows (PowerShell):**

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

**macOS / Linux:**

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 2. Install dependencies

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

### 3. Launch the Streamlit application

```bash
streamlit run app.py
```

The app will open in your default browser (typically at `http://localhost:8501`). On the first analysis run, the application downloads the model weights (`NethraRathinam/nutriscan-distilbert`) and tokenizer (`distilbert-base-uncased`) from Hugging Face and caches them locally.
