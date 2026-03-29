# MSME Match AI

An AI-powered credit matching platform that helps Micro, Small, and Medium Enterprises (MSMEs) find the most suitable lenders for their business loan needs. The system analyzes uploaded bank statements using an ensemble of three independent scoring engines -- a deterministic rules engine, a machine learning similarity model, and a large language model evaluator -- then ranks and recommends lenders with transparent, explainable scores.

---

## Table of Contents

1. [Problem Statement](#problem-statement)
2. [How It Works (High-Level)](#how-it-works-high-level)
3. [Architecture Overview](#architecture-overview)
4. [The Ensemble Scoring Engine](#the-ensemble-scoring-engine)
5. [Project Structure](#project-structure)
6. [Detailed Code Walkthrough](#detailed-code-walkthrough)
   - [Backend](#backend)
   - [Frontend](#frontend)
7. [Lender Database](#lender-database)
8. [Historical Data and ML Training](#historical-data-and-ml-training)
9. [Prerequisites](#prerequisites)
10. [Setup and Installation](#setup-and-installation)
11. [Running the Application](#running-the-application)
12. [API Reference](#api-reference)
13. [Sample Data](#sample-data)
14. [Environment Variables](#environment-variables)
15. [Contributing](#contributing)
16. [License](#license)

---

## Problem Statement

MSMEs in India often struggle to identify which lender is the best fit for their specific financial profile. Different lenders have vastly different requirements around minimum income, income stability, risk tolerance, and sector focus. A small shopkeeper with irregular income has very different options compared to a well-established manufacturer with consistent cash flow. Manually comparing lenders is tedious, opaque, and error-prone.

MSME Match AI solves this by automating the entire process: a business owner uploads their bank statement (PDF or CSV), the system extracts a financial profile using AI, and then matches that profile against a curated database of Indian lenders using three independent scoring methods that are combined into one final ranked recommendation.

---

## How It Works (High-Level)

1. **Upload**: The user uploads a bank statement file (PDF or CSV) through the web interface.
2. **Text Extraction**: The backend extracts raw text from the uploaded file. PDFs are parsed page-by-page using pdfplumber. CSVs are loaded into a pandas DataFrame and converted to a string representation.
3. **Profile Extraction (LLM)**: The extracted text is sent to a large language model (via OpenRouter API) with a carefully engineered prompt. The LLM analyzes the financial data and returns a structured JSON object containing: estimated monthly income, income stability rating (high/medium/low), seasonality pattern (yes/no), and a list of risk flags (such as "low balance" or "irregular deposits").
4. **Ensemble Matching**: The extracted borrower profile is evaluated against every lender in the database using three independent scoring methods. Each method produces a score from 0 to 100 for each lender. The three scores are combined using a weighted average to produce a final match score.
5. **Results Display**: The frontend displays the borrower's extracted profile and a ranked list of all lenders, each showing their individual scores from all three engines, the final combined score, and an AI-generated narrative explanation of why the lender is or is not a good fit.

---

## Architecture Overview

The application follows a standard client-server architecture:

```
                                   +------------------+
                                   |   OpenRouter API  |
                                   |  (LLM Provider)   |
                                   +--------+---------+
                                            |
                                            | HTTP (API calls for
                                            | profile extraction
                                            | and lender evaluation)
                                            |
+-------------------+    HTTP     +--------+---------+     SQLite
|                   | <---------> |                   | <----------->  msme_historical.db
|  React Frontend   |   POST      |  FastAPI Backend  |               (1000 synthetic
|  (Vite + JSX)     |  /api/      |  (Python)         |                loan records)
|                   | analyze     |                   |
+-------------------+             +-------------------+
                                            |
                                            | File I/O
                                            |
                                   +--------+---------+
                                   |   lenders.json    |
                                   |  (10 Indian       |
                                   |   lender configs) |
                                   +------------------+
```

**Frontend**: A single-page React application built with Vite. It provides the file upload interface and renders the analysis results. Communication with the backend happens through a single POST request to `/api/analyze`.

**Backend**: A Python FastAPI application that handles file parsing, LLM communication, machine learning inference, and rule-based scoring. It exposes one API endpoint and manages a SQLite database of synthetic historical loan data.

**LLM Provider**: The application uses OpenRouter as a gateway to access large language models. The specific model used is `openai/gpt-oss-120b`. The LLM is called twice per analysis: once to extract the borrower profile from raw financial text, and once to generate qualitative evaluations of each lender-borrower pairing.

---

## The Ensemble Scoring Engine

The core innovation of this project is the ensemble approach to credit matching. Instead of relying on a single method, three independent scoring engines each contribute to the final score. This produces more robust and reliable recommendations than any single method alone.

### 1. Rules-Based Engine (Weight: 40%)

This is a deterministic scoring system that compares the borrower's financial metrics directly against each lender's documented requirements. It awards points across three categories:

- **Income Match (up to 40 points)**: Full 40 points if the borrower's monthly income meets or exceeds the lender's minimum income threshold. 20 points if the income is at least 80% of the threshold. Zero otherwise.
- **Stability Match (up to 30 points)**: Income stability is mapped to a numeric scale (high=3, medium=2, low=1). Full 30 points if the borrower's stability meets or exceeds the lender's preferred stability. 15 points if it falls one level short.
- **Risk Assessment (up to 30 points)**: Points are awarded based on the number of risk flags detected, scaled by the lender's risk tolerance. A high-tolerance lender deducts only 5 points per flag. A medium-tolerance lender deducts 10 points per flag. A low-tolerance lender deducts 15 points per flag. The score floors at zero.

The maximum possible rules-based score is 100.

### 2. Machine Learning Engine (Weight: 30%)

This engine uses a k-Nearest Neighbors (KNN) model trained on historical loan approval data. The idea is that if past borrowers with similar financial profiles were successfully approved by a particular lender, then the current borrower is also likely a good match for that lender.

How it works:

- On startup, the system loads 1000 synthetic historical loan records from an SQLite database.
- For each lender, it filters the historical records to find only those loans that were approved by that specific lender.
- A separate KNN model (with k=1, meaning it finds the single nearest neighbor) is trained for each lender using only that lender's approved borrowers.
- The feature vector consists of three dimensions: monthly income, income stability score, and risk flag count. These features are standardized using scikit-learn's StandardScaler (zero mean, unit variance).
- When evaluating a new borrower, the system finds the distance to the nearest historical borrower in each lender's trained model. A shorter distance means a more similar past borrower was approved, yielding a higher score.
- The distance is converted to a score using the formula: `score = max(0, 100 - distance * 12)`, capped at 100. This creates a smooth decay curve where very similar borrowers score near 100 and dissimilar ones trend toward 0.

### 3. LLM Engine (Weight: 30%)

This engine sends the complete borrower profile and all lender configurations to a large language model in a single API call. The LLM is prompted to act as an expert loan advisor and asked to:

- Assign a numerical score (0-100) for each lender-borrower pairing.
- Generate a structured explanation broken into three bullet points: Strengths (why the match works), Concerns (risks or issues), and Verdict (final recommendation).

The LLM returns a JSON array with one evaluation object per lender. If the LLM call fails for any reason, each lender receives a default score of 50 and a fallback explanation.

### Final Score Calculation

```
final_score = (rule_score * 0.4) + (ml_score * 0.3) + (llm_score * 0.3)
```

Lenders are then sorted by final score in descending order and presented to the user as a ranked list.

---

## Project Structure

```
et-hackathon/
  .gitignore
  README.md
  msme-match-ai/
    .env                          # Your API key (not committed to git)
    .env.example                  # Template showing required env vars
    sample_statement.csv          # Sample bank statement for testing
    backend/
      main.py                    # Entry point: imports the FastAPI app
      lenders.json               # Lender database (10 Indian lenders)
      msme_historical.db         # SQLite DB with synthetic loan history
      requirements.txt           # Python dependencies
      app/
        __init__.py
        main.py                  # FastAPI app setup, CORS, startup events
        api/
          __init__.py
          routers.py             # API endpoint: POST /api/analyze
        db/
          __init__.py
          database.py            # SQLite init, seed data, queries
        models/
          __init__.py
          schemas.py             # Pydantic models for request/response
        services/
          __init__.py
          extractor.py           # File parsing + LLM profile extraction
          matcher.py             # Ensemble scoring engine (rules, ML, LLM)
    frontend/
      index.html                 # HTML entry point
      package.json               # Node.js dependencies and scripts
      vite.config.js             # Vite bundler configuration
      src/
        main.jsx                 # React DOM render entry point
        index.css                # Global CSS variables and resets
        App.jsx                  # Main React component (UI logic)
        App.css                  # Component styles (upload, results, cards)
      public/
        favicon.svg              # Browser tab icon
        icons.svg                # SVG icon sprite
```

---

## Detailed Code Walkthrough

### Backend

#### `backend/main.py`

This is the outermost entry point. It simply imports the FastAPI application object from `app.main`. When you run `uvicorn main:app`, this file is what uvicorn loads. Having this as a thin wrapper allows the actual app configuration to live inside the `app/` package.

#### `backend/app/main.py`

This file creates and configures the FastAPI application instance:

- **FastAPI App**: Creates the app with the title "MSME Match AI".
- **CORS Middleware**: Adds Cross-Origin Resource Sharing middleware that allows requests from any origin. This is necessary because the React frontend (running on a different port during development) needs to make API calls to the backend.
- **Startup Event**: When the server starts, two things happen in sequence. First, `init_db()` is called to ensure the SQLite database exists and is seeded with historical data. Second, `train_models()` is called to pre-train the KNN models for each lender, so they are ready before the first request arrives.
- **Router Registration**: The API router (containing the `/analyze` endpoint) is mounted under the `/api` prefix.

#### `backend/app/api/routers.py`

This file defines the single API endpoint that the frontend calls:

- **Environment Setup**: The file locates and loads the `.env` file from the project root using `python-dotenv`. It then initializes an OpenAI client configured to use OpenRouter's API base URL (`https://openrouter.ai/api/v1`) with the API key from the environment variable `OPENROUTER_API_KEY`. The OpenAI Python SDK is used because OpenRouter's API is compatible with the OpenAI chat completions format.
- **POST `/api/analyze`**: This endpoint accepts a file upload (PDF or CSV). The handler does the following in order:
  1. Checks that the OpenRouter client is properly initialized and the API key is present.
  2. Writes the uploaded file to a temporary location on disk (required by pdfplumber for PDF parsing).
  3. Calls `extract_text()` to parse the file into raw text.
  4. Deletes the temporary file.
  5. Calls `extract_profile_from_text()` to send the text to the LLM and get back a structured `BorrowerProfile`.
  6. Calls `perform_matching()` to run the ensemble engine and get ranked `MatchResult` objects.
  7. Returns an `AnalyzeResponse` containing both the profile and the matches.

Each step is wrapped in try/except blocks with appropriate HTTP error codes (400 for bad files, 500 for LLM or matching failures).

#### `backend/app/models/schemas.py`

This file defines the Pydantic data models used throughout the application:

- **BorrowerProfile**: Represents the extracted financial profile of the business. Fields: `monthly_income` (float), `income_stability` (string: "high"/"medium"/"low"), `seasonality` (string: "yes"/"no"), `risk_flags` (list of strings describing detected risks).
- **MatchResult**: Represents one lender's evaluation. Fields: `name` (lender name), `interest_rate` (string like "12-18%"), `rule_score`, `ml_score`, `llm_score`, `match_score` (all floats from 0-100), and `explanation` (AI-generated text).
- **AnalyzeResponse**: The top-level API response containing one `BorrowerProfile` and a list of `MatchResult` objects.

#### `backend/app/db/database.py`

This file manages the SQLite database that stores synthetic historical loan data:

- **init_db()**: Creates the `historical_loans` table if it does not already exist. If the table is empty, it generates 1000 synthetic loan records to seed it. The seed data is generated using a deterministic random seed (42) so the same data is produced every time.

  For each synthetic record, a lender is chosen at random, and then a borrower profile is generated that typically fits that lender's requirements (80% of the time). The remaining 20% are "edge case" records with parameters slightly outside the lender's normal range. Each record includes: monthly income, income stability score (1-3), risk flag count, lender name, and an approval flag (always 1, since we only model approved loans).

- **get_historical_data()**: Queries the database for all approved loans and returns them as a list of tuples (monthly_income, income_stability_score, risk_flags_count, lender_name).

#### `backend/app/services/extractor.py`

This file handles two responsibilities: parsing uploaded files into text, and extracting structured financial profiles using an LLM.

- **extract_text(file_path, filename)**: Determines the file type by extension. For PDFs, it uses pdfplumber to open the file and extract text from every page, concatenating them with newlines. For CSVs, it reads the file into a pandas DataFrame and converts it to a string representation using `to_string()`. The output is truncated to 10,000 characters to stay within LLM context limits. Raises a ValueError for unsupported file types.

- **extract_profile_from_text(text, client)**: Sends the extracted text to the LLM with a detailed prompt that instructs the model to analyze the financial data and return a JSON object with four fields: `monthly_income`, `income_stability`, `seasonality`, and `risk_flags`. The response is cleaned of any markdown formatting (the LLM sometimes wraps JSON in code blocks), parsed as JSON, and used to construct a `BorrowerProfile` Pydantic model.

#### `backend/app/services/matcher.py`

This is the most complex file in the codebase. It implements all three scoring engines and orchestrates the ensemble.

- **Module-Level Initialization**: On import, it loads the lender database from `lenders.json`. It also initializes global variables for the StandardScaler, training data arrays, and a dictionary mapping lender names to their trained KNN models.

- **train_models()**: Called once at startup. Fetches all historical loan records, extracts the feature matrix (income, stability score, risk flag count), fits the StandardScaler on the full training set, then trains a separate 1-nearest-neighbor model for each lender using only that lender's approved loans. The trained models are stored in the `lender_models` dictionary.

- **get_ml_score(profile_vector, lender_name)**: Takes a standardized feature vector for the current borrower and a lender name. Looks up the lender's trained KNN model, computes the distance to the nearest historical borrower, and converts it to a 0-100 score. Returns 50.0 (neutral) if no model exists for the lender.

- **get_rule_score(profile, lender)**: Implements the deterministic rules-based scoring described above. Compares income, stability, and risk flags against lender requirements. Returns a score from 0 to 100.

- **get_llm_evaluations(profile, lenders, client)**: Constructs a detailed prompt containing the full borrower profile and all lender configurations. Sends it to the LLM and expects back a JSON array of evaluation objects, one per lender, each with an `llm_score` and an `explanation`. Includes error handling with a fallback to neutral 50-point scores if the LLM call fails.

- **perform_matching(profile, client)**: The main orchestration function. It calls `train_models()` if models have not been trained yet, computes the standardized feature vector for the current borrower, calls `get_llm_evaluations()` for all lenders at once, then loops through each lender computing all three scores and the weighted final score. Results are sorted by final score descending and returned.

#### `backend/lenders.json`

A static JSON file containing the configuration for 10 Indian lenders. Each lender object has: `name`, `min_income` (minimum monthly income in rupees), `preferred_stability` ("high"/"medium"/"low"), `risk_tolerance` ("high"/"medium"/"low"), `sector` (focus area), and `interest_rate` (displayed as a range string). The lenders included are: Bajaj Finance, Shriram Finance, HDFC Bank, Lendingkart, Tata Capital, Kotak Mahindra Bank, FlexiLoans, Piramal Capital, IDFC First Bank, and U GRO Capital.

### Frontend

#### `frontend/src/main.jsx`

The React entry point. It renders the `App` component inside React's StrictMode into the DOM element with id "root".

#### `frontend/src/index.css`

Defines CSS custom properties (design tokens) used throughout the application: primary color (indigo), hover state, background color, text colors, border color, and semantic colors for success, danger, and warning states. Also sets the global font to Inter with system font fallbacks and applies a CSS reset.

#### `frontend/src/App.jsx`

The main (and only) React component. It manages four pieces of state: the selected file, a loading flag, the analysis results, and any error message.

The component has two views:

1. **Upload View** (shown when there are no results): Displays a dashed-border upload area with a cloud icon, a hidden file input (styled through a label element), and a submit button. The file input accepts only `.pdf` and `.csv` files. When the user clicks "Analyze and Match Lenders", the file is uploaded to the backend via an axios POST request as multipart form data. During the upload and analysis, a spinner animation is shown alongside the text "Running Ensemble AI...".

2. **Results View** (shown after successful analysis): Displays in two sections:
   - **Borrower Profile**: A grid of stat cards showing estimated monthly income (formatted with the rupee symbol and locale-specific number formatting), income stability, and risk flags. Risk flags are shown as amber-colored list items with warning triangle icons. If no risk flags are detected, a green checkmark with "No major risks" is shown.
   - **Lender Matches**: A vertical list of match cards, ranked by final score. Each card shows the lender's rank number, name, interest rate, final score, and a breakdown of all three sub-scores (rules-based, ML similarity, and LLM assessment), each with its own icon (book for rules, activity chart for ML, brain for LLM). Below the scores, an AI-generated narrative explanation is rendered as HTML (bold text and line breaks are supported through the `formatExplanation` helper function).

A "Start Over" button resets the state back to the upload view.

#### `frontend/src/App.css`

Contains 437 lines of CSS styling the application. Notable design choices include:

- Cards with rounded corners, subtle shadows, and hover-lift animations.
- A colored left border accent on match cards using a CSS pseudo-element.
- Responsive grid layout for the profile stat cards using `auto-fit` and `minmax`.
- Keyframe animations for page entry (fadeIn, fadeInDown, slideUp) and the loading spinner.
- A clear visual hierarchy using font sizes, weights, and color contrast.

---

## Lender Database

The following 10 lenders are configured in the system:

| Lender              | Min Income | Stability Required | Risk Tolerance | Sector        | Interest Rate |
|----------------------|-----------:|-------------------:|:--------------:|:--------------|:-------------:|
| Bajaj Finance        | 20,000     | Medium             | High           | General       | 12-18%        |
| Shriram Finance      | 15,000     | Low                | High           | Transport     | 14-22%        |
| HDFC Bank            | 50,000     | High               | Low            | General       | 9-11%         |
| Lendingkart          | 10,000     | Low                | High           | General       | 18-24%        |
| Tata Capital         | 30,000     | Medium             | Medium         | General       | 11-15%        |
| Kotak Mahindra Bank  | 45,000     | High               | Low            | General       | 10-12%        |
| FlexiLoans           | 12,000     | Low                | High           | E-commerce    | 16-24%        |
| Piramal Capital      | 25,000     | Medium             | Medium         | Retail        | 12-16%        |
| IDFC First Bank      | 40,000     | High               | Medium         | General       | 10-14%        |
| U GRO Capital        | 20,000     | Medium             | High           | Manufacturing | 14-20%        |

These configurations can be modified by editing `msme-match-ai/backend/lenders.json`.

---

## Historical Data and ML Training

The SQLite database (`msme_historical.db`) is automatically created and seeded on the first application startup. It contains 1000 synthetic historical loan records representing past successful loan approvals. Each record associates a borrower's financial profile (income, stability, risk flags) with the lender that approved their loan.

The synthetic data is generated deterministically (using random seed 42), meaning every fresh initialization produces identical training data. This ensures reproducible ML model behavior across different machines and deployments.

The KNN models are trained once at server startup and remain in memory for the lifetime of the process. They do not need to be retrained unless the historical data changes.

---

## Prerequisites

- **Python 3.9 or higher**
- **Node.js 18 or higher** (with npm)
- **An OpenRouter API key** (sign up at https://openrouter.ai/)

---

## Setup and Installation

### 1. Clone the Repository

```bash
git clone https://github.com/Danish1323/et-hackathon-project.git
cd et-hackathon-project
```

### 2. Configure Environment Variables

```bash
cp msme-match-ai/.env.example msme-match-ai/.env
```

Open `msme-match-ai/.env` in a text editor and replace the placeholder with your actual OpenRouter API key:

```
OPENROUTER_API_KEY=sk-or-v1-your-actual-key-here
```

### 3. Install Backend Dependencies

```bash
cd msme-match-ai/backend
pip install -r requirements.txt
```

This installs: FastAPI, Uvicorn (ASGI server), python-multipart (file upload handling), pandas (CSV parsing), pdfplumber (PDF parsing), openai (OpenRouter SDK compatibility), pydantic (data validation), python-dotenv (environment variable loading), and scikit-learn (KNN and StandardScaler).

### 4. Install Frontend Dependencies

```bash
cd ../frontend
npm install
```

This installs: React 19, React DOM, Vite (build tool), axios (HTTP client), and lucide-react (icon library).

---

## Running the Application

You need two terminal windows -- one for the backend and one for the frontend.

### Terminal 1: Start the Backend

```bash
cd msme-match-ai/backend
uvicorn main:app --reload --host 127.0.0.1 --port 8000
```

The `--reload` flag enables automatic reloading when you edit Python files. On first start, you will see the database being initialized and the ML models being trained. The backend will be available at `http://127.0.0.1:8000`.

### Terminal 2: Start the Frontend

```bash
cd msme-match-ai/frontend
npm run dev
```

Vite will start a development server, typically at `http://localhost:5173`. Open this URL in your browser to use the application.

### Using the Application

1. Open the frontend URL in your browser.
2. Click "Select File" and choose a bank statement (PDF or CSV).
3. Click "Analyze and Match Lenders".
4. Wait for the ensemble analysis to complete (this involves two LLM API calls and may take 10-30 seconds depending on the model's response time).
5. Review your extracted borrower profile and the ranked lender recommendations.
6. Click "Start Over" to analyze a different statement.

---

## API Reference

### POST `/api/analyze`

Accepts a file upload and returns a complete credit analysis.

**Request:**
- Content-Type: `multipart/form-data`
- Body: A single file field named `file` containing a PDF or CSV bank statement.

**Response (200 OK):**

```json
{
  "profile": {
    "monthly_income": 45000.0,
    "income_stability": "medium",
    "seasonality": "no",
    "risk_flags": ["irregular deposits"]
  },
  "matches": [
    {
      "name": "Bajaj Finance",
      "interest_rate": "12-18%",
      "rule_score": 70.0,
      "ml_score": 85.2,
      "llm_score": 78.0,
      "match_score": 77.6,
      "explanation": "- **Strengths:** Income meets...\n- **Concerns:** Some irregularity...\n- **Verdict:** Good candidate..."
    }
  ]
}
```

**Error Responses:**
- `400 Bad Request`: The uploaded file could not be parsed (unsupported format, corrupted file).
- `500 Internal Server Error`: OpenRouter API key not configured, LLM call failed, or matching engine error.

---

## Sample Data

A sample bank statement CSV file is included at `msme-match-ai/sample_statement.csv`. It contains 112 transactions spanning January through June 2023 for a fictional small business. The data includes:

- Regular income from multiple clients (TechCorp Inc., Local Vendor A/B, Retail Solutions, Global Logistics LLC, E-commerce Payout)
- Recurring expenses (office rent, payroll, software subscriptions, marketing, raw materials, hosting, utilities, legal fees)
- Monthly incidental charges
- Tax withholdings

This file is useful for testing the application without needing a real bank statement.

---

## Environment Variables

| Variable             | Required | Description                                                     |
|----------------------|:--------:|-----------------------------------------------------------------|
| `OPENROUTER_API_KEY` | Yes      | Your API key from OpenRouter (https://openrouter.ai/). Used to access the LLM for profile extraction and lender evaluation. |

The `.env` file should be placed at `msme-match-ai/.env`. It is excluded from version control by `.gitignore` to prevent accidental API key exposure.

---

## Contributing

1. Fork the repository.
2. Create a feature branch: `git checkout -b feature/your-feature-name`.
3. Make your changes.
4. Ensure the backend starts without errors: `uvicorn main:app --reload`.
5. Ensure the frontend builds without errors: `npm run build`.
6. Commit your changes: `git commit -m "Add your feature description"`.
7. Push to your fork: `git push origin feature/your-feature-name`.
8. Open a pull request with a clear description of what you changed and why.

Important notes for contributors:

- Never commit `.env` files or API keys. The `.gitignore` already prevents this, but double-check before pushing.
- If you add a new lender, add its entry to `lenders.json` and also add a corresponding configuration to the `lenders_config` dictionary inside `database.py` so that appropriate synthetic training data is generated for it.
- If you modify the borrower profile schema in `schemas.py`, you must also update the LLM prompts in both `extractor.py` and `matcher.py` to reflect the new fields.

---

## License

This project was built for the ET Hackathon. License terms to be determined.
