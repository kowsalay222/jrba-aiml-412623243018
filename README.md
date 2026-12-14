
# Malligai Fibernet – AI/ML Developer Project

## Project Overview

This project is developed as part of the JRBA Section 2 AI/ML Developer practical assessment.

It focuses on customer data cleaning, churn prediction, support ticket classification, and debugging machine learning helper functions.

## Technologies Used

- Python
- Pandas
- Scikit-learn
- Matplotlib
- Pytest
- Git and GitHub

## Project Tasks

### Task 1 – Customer Data Cleaning and EDA
Cleaned customer data using Pandas, handled missing and duplicate values, calculated churn rates, and generated visualizations.

### Task 2 – Customer Churn Prediction
Built and compared four machine learning models, performed cross-validation, checked data leakage, and evaluated fairness across rural and urban customers.

### Task 3 – NLP Ticket Classification
Developed a text classification system using TF-IDF and Multinomial Naive Bayes to categorize customer complaints and route uncertain predictions to human agents.

### Task 4 – Debugging and Testing
Fixes six bugs in the provided ML helper module and validates the solutions using automated tests.

## Installation

Clone the repository:

```bash
git clone <your-github-repository-url>
cd <your-repository-folder>
```

Create and activate a virtual environment:

```bash
python -m venv .venv
```

Windows PowerShell:

```powershell
.venv\Scripts\activate
```

Install the required libraries:

```bash
python -m pip install -r requirements.txt
```

## How to Run the Project

| Program | Command | Purpose |
|---|---|---|
| Data Cleaning and EDA | `python prep.py` | Cleans customer data and generates charts |
| Churn Prediction | `python train.py` | Trains and evaluates churn prediction models |
| Ticket Classification | `python tickets.py "Net not working since morning"` | Classifies a customer support ticket |

## Run Automated Tests

```bash
python -m pytest -v
```

## Project Structure

```text
jrba-aiml-project/
│
├── data/
│   ├── customers.csv
│   └── tickets.csv
│
├── tests/
│   └── test_ml.py
│
├── .github/
│   └── workflows/
│       └── tests.yml
│
├── prep.py
├── train.py
├── tickets.py
├── ml_utils.py
├── requirements.txt
├── MODEL_CARD.md
├── BUGS.md
├── README.md
└── .gitignore
```

## Important Note

Generated files and virtual environment folders are excluded from Git using `.gitignore`.

The project is developed for educational and practical assessment purposes.
