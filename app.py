import streamlit as st
import fitz
import requests
import json
import os
import pandas as pd

from bs4 import BeautifulSoup
from groq import Groq
from duckduckgo_search import DDGS
from dotenv import load_dotenv


# -----------------------------------
# Load Environment Variables
# -----------------------------------

import streamlit as st
from dotenv import load_dotenv
import os

load_dotenv()

GROQ_API_KEY = st.secrets.get(
    "GROQ_API_KEY",
    os.getenv("GROQ_API_KEY")
)

if not GROQ_API_KEY:
    st.error("Groq API Key not found. Please add it in the .env file.")
    st.stop()

client = Groq(api_key=GROQ_API_KEY)

# -----------------------------------
# Streamlit Configuration
# -----------------------------------

st.set_page_config(
    page_title="Fact Check Agent",
    layout="wide"
)

# -----------------------------------
# Title
# -----------------------------------

st.title("Fact Check Agent")
st.write("Upload a PDF and verify factual claims using live web information.")

# -----------------------------------
# Sidebar
# -----------------------------------

st.sidebar.header("Settings")

max_claims = st.sidebar.slider(
    "Maximum Claims",
    min_value=5,
    max_value=30,
    value=10
)

search_results = st.sidebar.slider(
    "Search Results per Claim",
    min_value=1,
    max_value=5,
    value=3
)

st.sidebar.markdown("---")
st.sidebar.write("This application:")
st.sidebar.write("- Extracts claims from PDF")
st.sidebar.write("- Searches live web")
st.sidebar.write("- Verifies factual accuracy")

# -----------------------------------
# Upload PDF
# -----------------------------------

uploaded_file = st.file_uploader(
    "Upload PDF",
    type=["pdf"]
)

# -----------------------------------
# Read PDF
# -----------------------------------

def extract_pdf_text(pdf_file):

    if pdf_file is None:
        return ""

    pdf_file.seek(0)

    pdf_bytes = pdf_file.read()

    if len(pdf_bytes) == 0:
        return ""

    document = fitz.open(
        stream=pdf_bytes,
        filetype="pdf"
    )

    text = ""

    for page in document:
        text += page.get_text()

    document.close()

    return text


# -----------------------------------
# Extract Claims using Groq
# -----------------------------------

def extract_claims(text):

    prompt = f"""
You are a fact extraction assistant.

Extract only factual claims from the following document.

Ignore opinions, suggestions and explanations.

Return ONLY JSON.

Format:

[
    {{
        "claim":"India has over 900 million internet users.",
        "category":"Statistic"
    }},
    {{
        "claim":"OpenAI was founded in 2015.",
        "category":"Date"
    }}
]

Document:

{text[:12000]}
"""

    response = client.chat.completions.create(

        model="llama-3.3-70b-versatile",

        temperature=0,

        messages=[
            {
                "role": "user",
                "content": prompt
            }
        ]
    )

    output = response.choices[0].message.content

    output = output.replace("```json", "")
    output = output.replace("```", "")

    try:
        claims = json.loads(output)
    except:
        claims = []

    return claims[:max_claims]


# -----------------------------------
# Search Web
# -----------------------------------

def search_web(query):

    urls = []

    with DDGS() as ddgs:

        results = ddgs.text(
            query,
            max_results=search_results
        )

        for result in results:

            if "href" in result:
                urls.append(result["href"])

    return urls


# -----------------------------------
# Extract Text from Web Page
# -----------------------------------

def get_webpage_text(url):

    try:

        headers = {
            "User-Agent": "Mozilla/5.0"
        }

        response = requests.get(
            url,
            headers=headers,
            timeout=10
        )

        soup = BeautifulSoup(
            response.text,
            "html.parser"
        )

        for tag in soup(["script", "style", "noscript"]):
            tag.decompose()

        text = soup.get_text(separator=" ")

        return text[:5000]

    except Exception:

        return ""

# -----------------------------------
# Verify Claim using Groq
# -----------------------------------

def verify_claim(claim, evidence):

    prompt = f"""
You are a professional fact checker.

Claim:
{claim}

Evidence:
{evidence}

Compare the claim with the evidence.

Return ONLY valid JSON in the following format:

{{
    "status":"Verified",
    "confidence":95,
    "correct_fact":"Correct information if claim is inaccurate.",
    "reason":"Short explanation"
}}

Rules:
- Status must be one of:
Verified
Inaccurate
False

- Confidence should be between 0 and 100.

- If evidence is insufficient, return False.
"""

    response = client.chat.completions.create(

        model="llama-3.1-8b-instant",

        temperature=0,

        messages=[
            {
                "role": "user",
                "content": prompt
            }
        ]
    )

    output = response.choices[0].message.content

    output = output.replace("```json", "")
    output = output.replace("```", "")

    try:
        return json.loads(output)

    except:

        return {
            "status": "False",
            "confidence": 0,
            "correct_fact": "Unable to verify.",
            "reason": "Model returned an invalid response."
        }


# -----------------------------------
# Main Program
# -----------------------------------

if uploaded_file is not None:

    with st.spinner("Reading PDF..."):

        pdf_text = extract_pdf_text(uploaded_file)

    st.success("PDF uploaded successfully.")

    with st.spinner("Extracting factual claims..."):

        claims = extract_claims(pdf_text)

    if len(claims) == 0:

        st.warning("No factual claims found.")

    else:

        st.subheader("Verification Results")

        progress = st.progress(0)

        results = []

        total = len(claims)

        for index, item in enumerate(claims):

            claim = item["claim"]

            category = item["category"]

            urls = search_web(claim)

            evidence = ""

            source = ""

            for url in urls:

                page_text = get_webpage_text(url)

                if len(page_text) > 500:

                    evidence = page_text

                    source = url

                    break

            verification = verify_claim(claim, evidence)

            results.append({

                "Claim": claim,

                "Category": category,

                "Status": verification["status"],

                "Confidence": verification["confidence"],

                "Reason": verification["reason"],

                "Correct Fact": verification["correct_fact"],

                "Source": source

            })

            progress.progress((index + 1) / total)

        df = pd.DataFrame(results)

        st.dataframe(
            df,
            use_container_width=True
        )

        st.download_button(

            label="Download Report (CSV)",

            data=df.to_csv(index=False),

            file_name="fact_check_report.csv",

            mime="text/csv"

        )

        st.subheader("Detailed Results")

        for row in results:

            if row["Status"] == "Verified":
                color = "green"

            elif row["Status"] == "Inaccurate":
                color = "orange"

            else:
                color = "red"

            st.markdown(
                f"### {row['Claim']}"
            )

            st.markdown(
                f"**Category:** {row['Category']}"
            )

            st.markdown(
                f"**Status:** :{color}[{row['Status']}]"
            )

            st.markdown(
                f"**Confidence:** {row['Confidence']}%"
            )

            st.markdown(
                f"**Reason:** {row['Reason']}"
            )

            st.markdown(
                f"**Correct Fact:** {row['Correct Fact']}"
            )

            if row["Source"] != "":

                st.markdown(
                    f"**Source:** {row['Source']}"
                )

            st.markdown("---")

# -----------------------------------
# Process Uploaded PDF
# -----------------------------------

if uploaded_file is not None:

    with st.spinner("Reading PDF..."):
        if pdf_text == "":
            st.error("Unable to read the uploaded PDF.")
            st.stop()
    st.success("PDF uploaded successfully.")

    with st.spinner("Extracting factual claims..."):
        claims = extract_claims(pdf_text)

    if not claims:
        st.warning("No factual claims found in the document.")
        st.stop()

    progress = st.progress(0)

    results = []

    total = len(claims)

    for index, item in enumerate(claims):

        claim = item.get("claim", "")
        category = item.get("category", "Unknown")

        urls = search_web(claim)

        combined_evidence = ""
        source_links = []

        # Collect evidence from multiple pages
        for url in urls:

            page_text = get_webpage_text(url)

            if len(page_text) > 300:

                combined_evidence += page_text + "\n\n"

                source_links.append(url)

        verification = verify_claim(
            claim,
            combined_evidence[:12000]
        )

        results.append({

            "Claim": claim,
            "Category": category,
            "Status": verification.get("status", "False"),
            "Confidence": verification.get("confidence", 0),
            "Reason": verification.get("reason", ""),
            "Correct Fact": verification.get("correct_fact", ""),
            "Sources": ", ".join(source_links)

        })

        progress.progress((index + 1) / total)

    df = pd.DataFrame(results)

    st.subheader("Verification Summary")

    col1, col2, col3 = st.columns(3)

    verified = len(df[df["Status"] == "Verified"])
    inaccurate = len(df[df["Status"] == "Inaccurate"])
    false = len(df[df["Status"] == "False"])

    col1.metric("Verified", verified)
    col2.metric("Inaccurate", inaccurate)
    col3.metric("False", false)

    st.subheader("Detailed Results")

    st.dataframe(
        df,
        use_container_width=True
    )

    csv = df.to_csv(index=False)

    st.download_button(
        "Download CSV Report",
        csv,
        "fact_check_report.csv",
        "text/csv"
    )

    st.subheader("Claim Details")

    for row in results:

        with st.expander(row["Claim"]):

            st.write(f"**Category:** {row['Category']}")
            st.write(f"**Status:** {row['Status']}")
            st.write(f"**Confidence:** {row['Confidence']}%")

            st.write("**Reason**")
            st.write(row["Reason"])

            st.write("**Correct Fact**")
            st.write(row["Correct Fact"])

            st.write("**Sources**")
            st.write(row["Sources"])
