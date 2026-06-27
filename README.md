# Fact Check Agent

A Streamlit web application that automatically verifies factual claims from uploaded PDF documents using Groq LLM and live web search.

## Features

- Upload PDF documents
- Extract factual claims
- Search the live web
- Verify claims using Groq LLM
- Classify claims as:
  - Verified
  - Inaccurate
  - False
- Download results as CSV

## Tech Stack

- Python
- Streamlit
- Groq API
- PyMuPDF
- DuckDuckGo Search
- BeautifulSoup
- Pandas

## Installation

Clone the repository.

```bash
git clone <your_repository_url>
```

Install dependencies.

```bash
pip install -r requirements.txt
```

Create a `.env` file.

```env
GROQ_API_KEY=your_api_key
```

Run the application.

```bash
streamlit run app.py
```

## Project Structure

```
fact-check-agent/
│
├── app.py
├── requirements.txt
├── README.md
├── .env.example
└── .gitignore
```

## Working

1. Upload a PDF.
2. The application extracts factual claims.
3. Each claim is searched on the live web.
4. Groq compares the claim with the collected evidence.
5. A verification report is generated.

## Output

The application provides:

- Claim
- Category
- Status
- Confidence Score
- Reason
- Correct Fact
- Source URLs
