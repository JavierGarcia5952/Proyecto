# CLAUDE.md - AI Assistant Guide for Project Risk Prediction System

**Last Updated:** 2025-11-23
**Project:** Sistema de Predicción de Riesgo de Tiempo en Proyectos
**Organization:** Constructora Hidráulica del Sur S.A.

---

## Table of Contents
1. [Project Overview](#project-overview)
2. [Repository Structure](#repository-structure)
3. [Technical Architecture](#technical-architecture)
4. [Dependencies & Requirements](#dependencies--requirements)
5. [Development Workflow](#development-workflow)
6. [Code Conventions](#code-conventions)
7. [Running the Application](#running-the-application)
8. [AI Assistant Guidelines](#ai-assistant-guidelines)
9. [Known Issues & Missing Files](#known-issues--missing-files)

---

## Project Overview

### Purpose
This is a **Streamlit web application** that predicts the risk of time delays in construction projects for Constructora Hidráulica del Sur S.A., a hydraulic construction company.

### Key Features
- Interactive web dashboard for project risk assessment
- Machine Learning model (Random Forest Classifier) for delay prediction
- Real-time prediction based on 7 project characteristics
- Model performance metrics and visualization
- Feature importance analysis

### Business Context
- **Target Domain:** Hydraulic construction projects (design, civil construction, equipment installation, pipeline installation, testing)
- **Prediction Target:** Binary classification - will a project experience time delays?
- **Input Features:** Activity type, estimated duration/cost, number of contractors, complexity, PM experience, historical delay patterns

---

## Repository Structure

```
/home/user/Proyecto/
├── app_riesgos.py          # Main Streamlit application (220 lines)
├── README.md               # Currently contains duplicate of app_riesgos.py code
└── .git/                   # Git repository metadata
```

### File Descriptions

#### `app_riesgos.py` (PRIMARY APPLICATION FILE)
**Lines:** 220
**Purpose:** Complete Streamlit application with data generation, model training, and prediction UI

**Key Sections:**
- **Lines 1-14:** Imports and library setup
- **Lines 16-24:** Streamlit page configuration and title
- **Lines 33-88:** `load_and_preprocess_data()` function (cached)
  - Generates 100 simulated project records
  - Creates feature engineering pipeline
  - Trains Random Forest model
  - Returns trained model and preprocessor
- **Lines 96-155:** User input interface for new project predictions
- **Lines 161-188:** Model evaluation metrics display (accuracy, precision, recall, F1, confusion matrix)
- **Lines 193-215:** Feature importance visualization

---

## Technical Architecture

### Machine Learning Pipeline

```
User Input → DataFrame Creation → Preprocessing → Model Prediction → Results Display
                                       ↓
                            ColumnTransformer
                                ↓
                    ┌──────────────────────┐
                    │  StandardScaler      │
                    │  (numeric features)  │
                    └──────────────────────┘
                    ┌──────────────────────┐
                    │  OneHotEncoder       │
                    │  (categorical)       │
                    └──────────────────────┘
                                ↓
                    RandomForestClassifier
```

### Data Schema

#### Input Features (7 total)
1. **Tipo_Actividad** (categorical): 'Diseño', 'Construccion_Civil', 'Montaje_Equipos', 'Instalacion_Tuberias', 'Pruebas'
2. **Duracion_Estimada** (numeric): 30-200 days
3. **Costo_Estimado** (numeric): 100,000-1,000,000 USD
4. **N_Contratistas** (numeric): 1-5 contractors
5. **Complejidad** (numeric): 1 (low), 2 (medium), 3 (high)
6. **Experiencia_PM** (numeric): 2-20 years
7. **Historial_Retrasos** (categorical): 0 (no), 1 (yes)

#### Target Variable
- **Riesgo_Tiempo** (binary): 0 = No delay risk, 1 = Delay risk
- Calculated as: `(Duracion_Real - Duracion_Estimada) > 0`

#### Generated Features (for model training)
- **Duracion_Real**: Actual duration with variance based on complexity and history
- **Costo_Real**: Actual cost with variance
- **Desviacion_Tiempo**: Time deviation from estimate
- **Desviacion_Presupuesto**: Budget deviation from estimate
- **Riesgo_Presupuesto**: Budget risk flag (currently generated but not used)

### Model Details
- **Algorithm:** RandomForestClassifier (sklearn)
- **Random State:** 42 (for reproducibility)
- **Train/Test Split:** 80/20 with stratification
- **Preprocessing:**
  - Numeric features: StandardScaler
  - Categorical features: OneHotEncoder with `handle_unknown='ignore'`

### Caching Strategy
- `@st.cache_data` decorator on `load_and_preprocess_data()` (line 32)
- Prevents model retraining on every user interaction
- Data and model persist across reruns

---

## Dependencies & Requirements

### Required Python Packages
```python
streamlit          # Web application framework
pandas             # Data manipulation
numpy              # Numerical operations
scikit-learn       # Machine learning
  ├── model_selection (train_test_split)
  ├── preprocessing (StandardScaler, OneHotEncoder)
  ├── compose (ColumnTransformer)
  ├── ensemble (RandomForestClassifier)
  └── metrics (accuracy_score, precision_score, recall_score, f1_score, confusion_matrix)
```

### Missing Files
⚠️ **CRITICAL:** The following files are missing and should be created:

1. **requirements.txt** - Package dependencies
2. **.gitignore** - Git exclusions
3. **config.py or .env** - Configuration settings
4. **tests/** directory - Unit tests
5. **data/** directory - For persistent data storage

---

## Development Workflow

### Current State
- **Single file application** - All code in `app_riesgos.py`
- **No version control workflow** - Basic git commits only
- **No testing framework** - No automated tests
- **No CI/CD** - Manual deployment assumed

### Git Workflow
- **Main Branch:** Not specified in repository
- **Current Branch:** `claude/claude-md-mibj4v4c4tsd2sh8-01JuCcTa23EBFZtD3JfRGuLU`
- **Recent Commits:**
  - `137b929` - Add files via upload
  - `1115874` - Update README.md
  - `f295b26` - Initial commit

### Running Tests
Currently no test framework exists. When implementing tests, use:
```bash
pytest tests/
```

---

## Code Conventions

### Language & Comments
- **Primary Language:** Spanish
- **Comments:** Spanish with clear section headers using `#` decorators
- **Variable Names:** Spanish (snake_case)
- **Function Names:** English/Spanish mix

### Code Style Patterns

#### Section Headers
```python
# ==============================================================================
# Section Name - Description
# ==============================================================================
```

#### Streamlit Patterns
- Page config at top (lines 16-20)
- Caching for expensive operations (`@st.cache_data`)
- Two-column layout for forms: `st.columns(2)`
- Markdown separators: `st.markdown("---")`

#### Variable Naming
- DataFrames: `df_` prefix (e.g., `df_simulado`, `df_cm`)
- Models: `model_` prefix + algorithm (e.g., `model_rf_tiempo`)
- Features: descriptive Spanish names with underscores
- User inputs: match feature names exactly

#### Data Processing Pattern
```python
# 1. Load/generate data
# 2. Define features and target
# 3. Create preprocessor
# 4. Split train/test
# 5. Fit preprocessor on train
# 6. Transform both sets
# 7. Train model
# 8. Return artifacts
```

### Code Quality Notes

#### Issues to Address
1. **Line 168-171:** Missing imports for `accuracy_score`, `precision_score`, `recall_score`, `f1_score` from sklearn.metrics
2. **Line 180:** Missing import for `confusion_matrix` from sklearn.metrics
3. **README.md:** Contains Python code instead of documentation
4. **No error handling:** Application will crash on invalid inputs
5. **Hardcoded values:** Magic numbers throughout (seed=42, num_proyectos=100, etc.)
6. **No input validation:** User inputs not sanitized
7. **Model not persisted:** Retrains on every app start (cached, but not saved to disk)

---

## Running the Application

### Prerequisites
```bash
# Ensure Python 3.8+ is installed
python --version

# Install dependencies (after creating requirements.txt)
pip install -r requirements.txt
```

### Starting the Application
```bash
streamlit run app_riesgos.py
```

### Expected Behavior
1. Browser opens at `http://localhost:8501`
2. Model trains on startup (takes 1-2 seconds)
3. User can input project characteristics via widgets
4. Click "Predecir Riesgo de Tiempo" button for prediction
5. Results show risk level and probability
6. Model metrics displayed below

### Configuration Options
Streamlit can be configured via `.streamlit/config.toml`:
```toml
[theme]
primaryColor = "#0066cc"
backgroundColor = "#ffffff"

[server]
port = 8501
headless = false
```

---

## AI Assistant Guidelines

### When Making Changes

#### DO:
✅ Preserve Spanish comments and variable names
✅ Maintain the section header style (`# ====...====`)
✅ Keep the `@st.cache_data` decorator on data loading
✅ Test that preprocessor transforms match training data schema
✅ Ensure new features are added to both `features` list and `numeric_features`/`categorical_features`
✅ Update confusion matrix labels if changing prediction classes
✅ Verify button click handler logic (lines 120-155)
✅ Add missing sklearn.metrics imports before using metrics functions

#### DON'T:
❌ Remove or modify the random seed (42) without discussion
❌ Change feature names without updating all references
❌ Modify the preprocessing pipeline without retraining
❌ Break the cached data function - it's critical for performance
❌ Add dependencies without documenting in requirements.txt
❌ Change the Streamlit layout drastically without approval
❌ Remove Spanish language elements - this is for a Spanish-speaking organization

### Common Tasks

#### Adding a New Feature
1. Add to `data` dict in `load_and_preprocess_data()` (line 36)
2. Add to `features` list (line 57)
3. Classify as numeric or categorical (lines 65-66)
4. Add UI widget in appropriate column (lines 100-117)
5. Add to `new_project_data` DataFrame (lines 122-130)

#### Fixing the Missing Imports
Add to top of file (after line 13):
```python
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
```

#### Creating requirements.txt
```txt
streamlit>=1.28.0
pandas>=2.0.0
numpy>=1.24.0
scikit-learn>=1.3.0
```

#### Improving Model Persistence
Replace in-memory training with:
```python
import joblib

# Save model
joblib.dump(model_rf, 'model/model_rf_tiempo.pkl')
joblib.dump(preprocessor, 'model/preprocessor.pkl')

# Load model
model_rf = joblib.load('model/model_rf_tiempo.pkl')
preprocessor = joblib.load('model/preprocessor.pkl')
```

### Testing Checklist
Before committing changes:
- [ ] Application starts without errors
- [ ] All imports resolve correctly
- [ ] Prediction button works
- [ ] Metrics display correctly
- [ ] Feature importance chart renders
- [ ] No console errors in Streamlit
- [ ] Spanish text remains intact
- [ ] Caching still works (no performance degradation)

### Security Considerations
- No authentication/authorization implemented
- No data encryption
- No input sanitization
- Production deployment should add:
  - HTTPS/SSL
  - User authentication
  - Input validation
  - Rate limiting
  - Logging and monitoring

---

## Known Issues & Missing Files

### Critical Issues
1. **Missing sklearn.metrics imports** (lines 168-180) - Will cause runtime error
2. **README.md contains code** - Should contain project documentation
3. **No requirements.txt** - Dependencies undocumented
4. **No .gitignore** - All files tracked by git
5. **No tests** - Zero test coverage
6. **No configuration management** - Hardcoded values

### Recommended Additions

#### File: `requirements.txt`
```txt
streamlit>=1.28.0
pandas>=2.0.0
numpy>=1.24.0
scikit-learn>=1.3.0
```

#### File: `.gitignore`
```
__pycache__/
*.py[cod]
*$py.class
*.so
.Python
env/
venv/
.streamlit/secrets.toml
.env
*.pkl
*.joblib
.DS_Store
```

#### File: `config.py`
```python
# Model configuration
RANDOM_STATE = 42
NUM_PROJECTS = 100
TEST_SIZE = 0.2

# Feature definitions
ACTIVITY_TYPES = ['Diseño', 'Construccion_Civil', 'Montaje_Equipos',
                  'Instalacion_Tuberias', 'Pruebas']
COMPLEXITY_LEVELS = [1, 2, 3]

# Model paths
MODEL_PATH = 'model/model_rf_tiempo.pkl'
PREPROCESSOR_PATH = 'model/preprocessor.pkl'
```

#### File Structure Recommendation
```
/home/user/Proyecto/
├── app_riesgos.py
├── config.py
├── requirements.txt
├── README.md (proper documentation)
├── .gitignore
├── .streamlit/
│   └── config.toml
├── model/
│   ├── model_rf_tiempo.pkl
│   └── preprocessor.pkl
├── data/
│   └── proyectos_historicos.csv
├── tests/
│   ├── test_model.py
│   ├── test_preprocessing.py
│   └── test_app.py
└── docs/
    └── technical_specification.md
```

---

## Quick Reference

### Key Functions
- `load_and_preprocess_data()` (line 33) - Main data/model pipeline
- Prediction logic (lines 120-155) - Button click handler

### Important Variables
- `df_simulado` - Simulated training dataset (100 projects)
- `preprocessor` - ColumnTransformer for feature preprocessing
- `model_rf_tiempo` - Trained RandomForest model
- `features_list` - List of 7 input features

### Streamlit Components
- `st.selectbox` - Activity type dropdown
- `st.slider` - Numeric range inputs
- `st.number_input` - Cost input
- `st.radio` - Binary/multiple choice
- `st.button` - Trigger prediction
- `st.metric` - Display KPIs
- `st.bar_chart` - Feature importance
- `st.dataframe` - Confusion matrix

### Model Evaluation Metrics
- **Accuracy:** Overall correctness
- **Precision:** Of predicted risks, how many are real
- **Recall:** Of real risks, how many are detected
- **F1-Score:** Harmonic mean of precision and recall

---

## Support & Resources

### Streamlit Documentation
- https://docs.streamlit.io/
- https://docs.streamlit.io/library/api-reference

### Scikit-learn Documentation
- RandomForestClassifier: https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.RandomForestClassifier.html
- ColumnTransformer: https://scikit-learn.org/stable/modules/generated/sklearn.compose.ColumnTransformer.html

### Git Best Practices
- Commit messages in Spanish or English
- Use descriptive commit messages
- Test before pushing to remote

---

**End of CLAUDE.md**
