# 🎯 PyTorch Experiment Dashboard

Have you ever struggled to understand or organize your machine learning code after completing a project because you could no longer remember exactly how it worked?

**PyTorch Experiment Dashboard** is a tool that automatically analyzes **PyTorch-based machine learning scripts** and provides visual summaries of **model architectures**, **training configurations**, **parameter statistics**, and **experimental results**.

It was developed to help users compare different experiments more easily and quickly understand model structures without manually reviewing every line of code.

> **Note**
> This application is designed to run locally.
> Since no hosted version is currently available, please follow the instructions below to run it on your own machine.

---

## 🚀 Getting Started

This application uses **FastAPI (backend)** and **Streamlit (frontend)**.

Follow the steps below to run the dashboard locally.

### 1. Clone the Repository

```bash
git clone https://github.com/goatyeon03/ML_Code_Insight.git
cd ML_Code_Insight
```

### 2. Set Up the Environment

> Python 3.11 or later is required.
> We recommend creating a virtual environment before installing dependencies.

```bash
python3.11 -m venv venv
source venv/bin/activate      # macOS/Linux
venv\Scripts\activate         # Windows
```

Some features use the **Gemini API provided through Google AI Studio**.

To enable these features, generate a free API key and configure it as an environment variable.

**Generate an API key:**

https://aistudio.google.com/app/apikey

**Set the environment variable:**

macOS / Linux:

```bash
export GOOGLE_API_KEY="YOUR_API_KEY"
```

Windows PowerShell:

```powershell
setx GOOGLE_API_KEY "YOUR_API_KEY"
```

### 3. Run the Backend (FastAPI)

```bash
cd backend
pip install -r requirements.txt
uvicorn main:app --reload
```

Access the FastAPI documentation at:

```text
http://127.0.0.1:8000/docs
```

### 4. Run the Frontend (Streamlit)

Open a new terminal, navigate to the repository root, activate the virtual environment, and run:

```bash
cd frontend
pip install -r requirements.txt
streamlit run app.py
```

Access the Streamlit interface at:

```text
http://localhost:8501
```

---

## 📌 Key Features

PyTorch Experiment Dashboard provides the following features:

- 🔍 **Code Parsing:** Automatically extracts model architectures, training configurations, and parameter information from Python training scripts (`.py`).
- 🎨 **Model Visualization:** Visualizes parsed model architectures as Graphviz-based diagrams.
- 📊 **Training Summary:** Automatically identifies key training settings, including optimizers, epochs, and batch sizes.
- ➗ **Parameter Counting:** Estimates model parameter counts using AST-based parsing and an isolated worker process.
- 📈 **Result Visualization:** Automatically visualizes training logs stored in JSON format, supporting loss, classification, and regression metrics.
- 🗂️ **Project-Based Comparison:** Organizes experiment files by project and enables comparisons across different experiments.

<p align="center">
  <img src="photos/oss_main.png" width="600">
</p>

<p align="center">
  <img src="photos/oss_project.png" width="600">
</p>

🎥 **[Watch the Demo Video](https://youtu.be/lYL9gcHs83A)**

---

## 📄 User Guide

The dashboard can be used through the following workflow.

### ① Login & Project Selection

1. Create an account or log in to an existing account.
2. Select an existing project from the sidebar or create a new one.
3. When a new project is created, the application automatically navigates to its project page.

### ② Upload Training Scripts

- Upload a Python training script (`.py`) after selecting a project.
- Uploaded files are automatically analyzed.
- Select the file you want to inspect using the file selection menu at the top.
- When uploading a file with an existing filename, choose one of the following options:
  1. **Overwrite:** Replace the existing file.
  2. **Create a New Version:** Save the file as a new version (`v1`, `v2`, etc.) if its contents differ.
  3. **Cancel:** Cancel the upload.

### ③ Explore Code Analysis Results

Once a file has been uploaded, the following analysis panels become available:

- **Training Information:** Model architecture, architecture visualization, parameter counts, and training configurations.
- **Result Visualization:** Training curves generated from JSON log files.
- **Final Performance:** Summary tables of test performance for each experiment.

Each panel is linked to the uploaded file list, allowing users to compare multiple experiments.

### ④ Upload Result Files (JSON)

- Upload a JSON log file with the same filename prefix as its corresponding training script.
- The dashboard automatically categorizes metrics into loss, classification, and regression results.
- Hover over graphs to view detailed metric values at individual training steps or epochs.

### ⑤ Manage Projects and Files

- **Delete Files:** Remove files from the sidebar. Associated JSON result files are also deleted.
- **Delete Projects:** Delete a project and all its associated files.
- **Delete Accounts:** Permanently delete an account and its associated user data.

---

## 🛠️ Detailed Features

This section provides a technical overview of the application's main components and functionality.

### 1. User Authentication & Data Management

- User registration and login.

  <img src="photos/oss_login.png" width="200">

- SQLite-based storage for users, projects, and files.
- Automatic database synchronization when files are uploaded or deleted.
- Persistent page state across browser refreshes.

### 2. Project & File Management

| Project Selection | Create a New Project |
|---|---|
| <img src="photos/project_toggle.png" width="200"> | <img src="photos/create_project.png" width="200"> |

- Create, select, and delete projects.

  <img src="photos/delete.png" width="200">

- Upload files and handle duplicate filenames through overwriting, version creation, or cancellation.

  <img src="photos/duplicate.png" width="200">

- Display upload progress.
- Automatically delete associated JSON result files when their corresponding training scripts are removed.

### 3. Training Information — Code & Model Analysis

#### Model Architecture Analysis

- AST-based model parsing using `model_parser`.
- Optional LLM-assisted analysis using Gemini.
- Graphviz-based visualization of model architecture nodes.

  <img src="photos/model_structure.png" width="500">

- Provides an overview of PyTorch model architectures without requiring users to manually inspect the entire training script.

#### Parameter Counting

<img src="photos/parameters.png" width="300">

- Uses an isolated worker process (`param_worker`) for parameter calculations.
- Supports model loading with a `mock_torch`-based approach.
- Displays an expandable section when parameter counting fails.

  <img src="photos/fail_count.png" width="200">

- Provides an option to attempt additional parameter estimation using an LLM.

#### Hyperparameter Extraction

<img src="photos/param_info.png" width="300">

- Automatically identifies training hyperparameters such as epochs, batch sizes, and optimizers.
- Categorizes training stages into **pretraining**, **training**, and **fine-tuning**.

#### Caching

- Caches model architectures, parameter information, and training summaries.
- Reuses cached analysis results when the same file is loaded again, reducing redundant computation.

### 4. Result Visualization

#### JSON Log Parsing

<img src="photos/plot.png" width="500">

- Automatically categorizes metrics into loss, classification, and regression results.
- Separately visualizes training and validation metrics.
- Supports comparisons across multiple experiment files using interactive toggles.

#### Interactive Graphs

- Displays detailed metric values on hover.
- Allows users to visually compare training trends and experimental outcomes.

### 5. Final Performance

<img src="photos/oss_final.png" width="500">

- Extracts test performance metrics from JSON logs.
- Sorts experimental results by performance.
- Provides a consolidated, project-level summary of experiment results.

### 6. Additional Features

| Empty Project View | Help Guide |
|---|---|
| <img src="photos/no_file_main.png" width="200"> | <img src="photos/help.png" width="200"> |

- Provides sample training scripts and result files when a project contains no uploaded files.
- Includes a help icon (`?`) at the bottom of the interface with brief instructions for using the dashboard.

---

## 📁 Project Structure

```text
Pytorch_Experiment_Dashboard/
│
├── backend/
│   ├── api.py                   # FastAPI entry point
│   ├── requirements.txt         # Backend dependencies
│   │
│   ├── llm/                     # LLM-assisted analysis modules
│   │   ├── gemini.py            # Gemini API wrapper
│   │   ├── model_name_extractor.py
│   │   ├── param_estimator.py
│   │   └── refine_summary.py
│   │
│   ├── parsers/                 # AST-based code parsers
│   │   ├── code_parser.py       # Training configurations and hyperparameters
│   │   ├── model_parser.py      # Model architecture parser
│   │   ├── module_collector.py  # Model component collector
│   │   ├── param_counter.py     # AST-based parameter counter
│   │   └── param_worker.py      # Isolated parameter calculation worker
│   │
│   ├── routes/                  # FastAPI routes and endpoints
│   │   └── ...                  # e.g., upload, delete, query
│   │
│   ├── uploads/                 # Uploaded file storage
│   └── __init__.py
│
├── frontend/
│   ├── app.py                   # Main Streamlit application
│   ├── requirements.txt         # Frontend dependencies
│   │
│   ├── modules/
│   │   ├── diff_utils.py        # Code difference analysis
│   │   ├── manage_account.py    # Account management
│   │   ├── manage_files.py      # File management
│   │   ├── model_blocks.py      # Model architecture visualization
│   │   └── project_dashboard.py # Main project dashboard
│   │
│   ├── utils/
│   │   ├── auth.py              # Authentication utilities
│   │   ├── db.py                # SQLite database access
│   │   ├── file_ops.py          # File operation utilities
│   │   └── match_utils.py       # File matching logic
│   │
│   └── __init__.py
│
└── README.md
```

---

## 🛣️ Future Roadmap

- [ ] Support projects consisting of multiple interconnected Python scripts.
- [ ] Improve the accuracy and reliability of parameter counting.
- [ ] Enhance automatic matching between training scripts and result files.
- [ ] Deploy a hosted version of the application.

---

## 📜 License

This project is released under the **MIT License**.

See the `LICENSE` file in the repository for more information.

---

## 👤 Author

**Yang Soyeon (양소연)**

- GitHub: https://github.com/goatyeon03
- Email: uaua1595@seoultech.ac.kr
