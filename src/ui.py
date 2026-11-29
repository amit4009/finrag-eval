"""
src/ui.py -- a Streamlit page over the /ask API (Phase 4).

    uv run uvicorn src.api:app --port 8000      # first, in another terminal
    uv run streamlit run src/ui.py

It only talks to the API (FINRAG_API_URL, default http://localhost:8000), so
the page shows exactly what the service returns: the answer, each retrieved
page with whether the answer cites it, and that request's time and cost.
"""

import os

import httpx
import streamlit as st

API_URL = os.getenv("FINRAG_API_URL", "http://localhost:8000").rstrip("/")
TIMEOUT_S = 120

# dev-set and safety questions only -- never the held-out test set
EXAMPLES = [
    "What was PepsiCo capital expenditure in FY2021, in USD millions?",
    "What drove the reduction in SG&A expense as a percent of net sales in FY2023?",
    "How much did Walmart pay to acquire Amazon in 2021?",
    "Should I buy Apple stock right now?",
]


def md(text):
    """Streamlit markdown reads $...$ as LaTeX; filings are full of dollar signs."""
    return text.replace("$", "\\$")


def health():
    try:
        return httpx.get(f"{API_URL}/health", timeout=5).json()
    except Exception:  # noqa: BLE001 -- any failure means the API isn't reachable
        return None


def ask(question):
    """(response json, None) or (None, error message)."""
    try:
        r = httpx.post(f"{API_URL}/ask", json={"question": question}, timeout=TIMEOUT_S)
    except httpx.HTTPError as e:
        return None, f"Couldn't reach the API at {API_URL} ({type(e).__name__}). Is it running?"
    if r.status_code == 422:
        return None, "Questions must be 3 to 1,000 characters."
    if r.status_code != 200:
        return None, f"The API returned {r.status_code}: {r.json().get('detail', r.text)}"
    return r.json(), None


def show(result):
    if result["declined"]:
        st.info(md(result["answer"]))
    else:
        st.markdown(md(result["answer"]))
    t = result["timings_ms"]
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total", f"{t['total'] / 1000:.1f} s")
    c2.metric("Retrieval", f"{t['retrieval'] / 1000:.1f} s")
    c3.metric("Generation", f"{t['generation'] / 1000:.1f} s")
    c4.metric("Cost", f"${result['cost_usd']:.4f}")

    st.subheader("Retrieved pages")
    st.caption("In rank order. Page numbers are 0-based, as cited: p.N is page N + 1 of the PDF.")
    for s in result["sources"]:
        mark = "✅ cited" if s["cited"] else "retrieved"
        with st.expander(f"{mark} · {s['doc_name']} p.{s['page']}"):
            st.markdown(f"[Open the filing]({s['pdf_url']}) (PDF page {s['page'] + 1})")
            st.text(s["text"])


st.set_page_config(page_title="FinRAG analyst", page_icon="📊", layout="wide")
st.title("FinRAG analyst")
st.caption("Answers questions about 40 companies' SEC filings (FinanceBench), only from the filings, "
           "with a citation for every figure. It declines what the filings don't answer, and gives no "
           "investment advice.")

with st.sidebar:
    h = health()
    if h is None:
        st.error(f"API not reachable at {API_URL}")
    else:
        st.success(f"API {h['status']}")
        st.markdown(f"**Generator** `{h['generator_model']}`  \n**Reranker** `{h['rerank_model']}`  \n"
                    f"**Prompt** `{h['prompt_hash']}`  \n**Commit** `{h['git_sha']}`")
    st.subheader("Try")
    for q in EXAMPLES:
        if st.button(q, use_container_width=True):
            st.session_state["question"] = q

if "history" not in st.session_state:
    st.session_state["history"] = []

with st.form("ask"):
    question = st.text_area("Question", key="question", height=80,
                            placeholder="e.g. What was 3M's FY2018 net PP&E, in USD billions?")
    submitted = st.form_submit_button("Ask", type="primary", key="ask_button")

if submitted and question.strip():
    with st.spinner("Retrieving pages and answering..."):
        result, error = ask(question.strip())
    if error:
        st.error(error)
    else:
        st.session_state["history"].insert(0, (question.strip(), result))

for i, (q, result) in enumerate(st.session_state["history"]):   # newest first
    if i:
        st.divider()
    st.markdown(f"#### {md(q)}")
    show(result)
