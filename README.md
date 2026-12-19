# NutriScan

**Deep Learning-Based Intelligent Food Label Analysis and Personalized Nutritional Assessment System**

NutriScan is a modular, multi-user Streamlit application combining **PaddleOCR** food-label extraction, a fine-tuned **DistilBERT** multi-label additive classifier (`NethraRathinam/nutriscan-distilbert`), **SQLite + SQLAlchemy** user persistence, and a transparent **rule-based personalized assessment engine**.

> **Important Scope Notice:** AI predictions identify the *technological functional roles* of food additives (such as `preservative`, `emulsifier`, or `acidity_regulator`) and do **not** determine whether an additive or food product is harmful or safe. Rule-based personalized assessments evaluate ingredients, allergen declarations, and confirmed Nutrition Facts against the signed-in user's saved profile and explicitly flag missing or uncertain information.

---

## Key Capabilities

1. **Multi-User Authentication & Profiles (`database.py`, `authentication.py`):**
   - User registration and login with `bcrypt` password hashing and case-insensitive unique email validation.
   - SQLite persistence via SQLAlchemy (`users`, `user_profiles`, `user_allergies`, `user_restrictions`, `analysis_history`).
   - Individual profile management (date of birth, dietary preference, nutritional goal) and full add/edit/delete CRUD for allergies (with severity) and dietary restrictions, strictly isolated per user.
2. **Product Name & Brand Lookup (Open Food Facts India Dataset — `product_lookup.py`):**
   - Search packaged food products by **Product Name**, **Brand Name**, or **Barcode** across 23,000 India-tagged records in `data/nutriscan_india_products_complete.csv` using case-insensitive, punctuation-normalized exact matching first, partial/token matching second, and secondary fuzzy similarity matching.
   - Select from matching products/variants and click **Confirm Selected Product** before loading retrieved ingredients and per-100g nutrition facts (`Source: Dataset`) into the existing DistilBERT, personalized assessment, and consumption recommendation pipeline.
3. **Food-Label Image Upload + PaddleOCR (`ocr_processor.py`, `nutrition_extractor.py`):**
   - Upload `JPG`, `JPEG`, or `PNG` photos of food packaging with blur/resolution validation.
   - Spatial bounding-box layout analysis separates multi-column labels (e.g., Nutrition Facts beside Ingredients), isolates the **Ingredients** list, separates `CONTAINS:` allergen declarations, and extracts structured **Nutrition Facts** (`serving_size`, `calories`, `total_fat`, `saturated_fat`, `trans_fat`, `cholesterol`, `sodium`, `total_carbohydrates`, `dietary_fiber`, `total_sugars`, `added_sugars`, `protein`) without fabricating missing values.
   - Editable ingredient and Nutrition Facts interfaces allow users to review and confirm OCR output before or after inference.
   - Manual text input remains available as an alternative workflow using the exact same DistilBERT predictor.
4. **A. AI Model Predictions (`predictor.py`):**
   - Fine-tuned DistilBERT (`NethraRathinam/nutriscan-distilbert`, `distilbert-base-uncased`, `max_length=256`, sigmoid threshold `0.50`) predicting 14 additive functional categories with interactive confidence charts.
5. **B. Rule-Based Personalized Assessment & Consumption Recommendation (`assessment.py`, `consumption_recommender.py`):**
   - Evaluates extracted/confirmed ingredients, allergen declarations, DistilBERT additive categories, and confirmed Nutrition Facts against the user's registered allergies, dietary restrictions, dietary preference, and nutritional goal.
   - Produces explainable suitability (`Suitable`, `Caution`, `Potential Conflict`, `Insufficient Information`) plus personalized consumption guidance (`Suitable for Consumption`, `Suitable with Portion Caution`, `Potential Conflict — Avoid Until Verified`, `Insufficient Information`) and portion context.
6. **Analysis History:**
   - Saves product name, input type, original and confirmed ingredient text, allergen declaration, additive predictions, extracted and confirmed Nutrition Facts, personalized assessment, and timestamp per user for full inspection.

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
├── app.py                     # Streamlit UI, auth pages, dashboard, analyzer, and history viewer
├── authentication.py          # bcrypt password hashing, registration/login validation, session isolation
├── database.py                # SQLAlchemy ORM models and user-scoped SQLite persistence
├── product_lookup.py          # Open Food Facts India dataset loader, normalized/exact/fuzzy lookup
├── product_dataset.py         # Backwards-compatible re-export wrapper around product_lookup.py
├── ocr_processor.py           # PaddleOCR initialization, image validation, and spatial ingredient extraction
├── nutrition_extractor.py     # Spatial Nutrition Facts parser reusing OCR lines
├── predictor.py               # Decoupled Hugging Face DistilBERT model loading & inference
├── assessment.py              # Rule-based allergy, dietary, and nutritional goal assessment engine
├── consumption_recommender.py # Personalized consumption suitability & portion recommendation engine
├── data/
│   └── nutriscan_india_products_complete.csv  # Open Food Facts India product dataset (23,000 records)
├── tests/
│   ├── test_assessment.py     # Personalized assessment & user isolation tests
│   ├── test_consumption.py    # Consumption decision & portion guidance tests
│   ├── test_e2e_workflow.py   # End-to-end user registration-to-history tests
│   ├── test_nutrition.py      # Nutrition Facts extraction & goal evaluation tests
│   ├── test_ocr_improvements.py # OCR layout, preprocessing, caching & safety block tests
│   ├── test_product_dataset.py  # Open Food Facts product search, selection & fallback tests
│   └── test_product_lookup.py   # Task 5.3 lookup tiers, confirmation gate & dashboard nav tests
├── requirements.txt           # Python dependencies
├── packages.txt               # System packages for Streamlit Community Cloud
├── .gitignore                 # Excludes DB files, caches, secrets, and local model weights
└── README.md                  # Project documentation
```

---

## Running & Testing Locally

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

### 3. Run automated tests

```bash
python -m unittest discover -s tests -v
```

### 4. Launch the Streamlit application

```bash
streamlit run app.py
```

Open `http://localhost:8501` in your browser and follow the complete workflow:

1. **Register & Sign In** on the Login/Register screen.
2. **Set Up Profile** under **Profile, Allergies & Restrictions** (dietary preference, nutritional goal, allergies, restrictions).
3. **Analyze a Food Label** under **Analyze Food Label** using **Search Product by Name / Brand**, **Upload Food Label Image (OCR)**, or **Manual Text Input**.
4. **Confirm & Review:** When using **Search Product by Name / Brand**, click **Confirm Selected Product** after selecting a matching item, review/edit ingredients and Nutrition Facts (`Dataset` or `Uploaded Label OCR`), click **Confirm Nutrition Values**, and run **Analyze Ingredients**.
5. **Inspect Results** across **A. AI Model Predictions**, **B. Rule-Based Personalized Assessment**, and **PERSONALIZED CONSUMPTION RECOMMENDATION**, then revisit saved records anytime in **Analysis History**.
