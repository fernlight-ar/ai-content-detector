# AI Content Detector

An experimental web application that analyzes source code and predicts whether it resembles AI-generated or human-written code.

## Features

- Paste source code for analysis
- Upload code files or folders
- Select a programming language
- View AI and human classifier scores
- Analyze multiple files individually

## Supported Languages

- Python
- JavaScript
- Java
- C
- C++

## Tech Stack

- Frontend: React, Vite, CSS
- Backend: Python, FastAPI
- Machine Learning: Character TF-IDF and logistic regression

## Project Structure

```text
ai_content_detector/
├── backend/
│   ├── app/
│   ├── models/
│   └── main.py
├── frontend/
│   ├── src/
│   └── package.json
└── README.md
```

## How to Run

### 1. Start the Backend

From the project root, activate the backend virtual environment and run:

```powershell
python -m uvicorn main:app --app-dir backend --reload
```

Backend API: http://127.0.0.1:8000

API documentation: http://127.0.0.1:8000/docs

### 2. Start the Frontend

Open a separate terminal from the project root:

```powershell
cd frontend
npm install
npm run dev
```

Open http://localhost:5173 in your browser.

## How to Use

1. Select a language or upload supported code files.
2. Click **Analyze Code**.
3. View the prediction and classifier scores.

## Limitations

The models are experimental. Scores reflect patterns learned from training data and do not prove who wrote the code. Short snippets and unfamiliar coding styles may produce unreliable results.

## Project Status

Working prototype.