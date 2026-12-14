import streamlit as st
from dotenv import load_dotenv

load_dotenv()
from src.rag_pipeline import profile_answer
from src.operations import limiter, observe
from src.claims_analysis import get_claim_details, calculate_kpis, load_claims_data

st.set_page_config(
    page_title="Healthcare Claims RAG Assistant",
    layout="wide"
)

# Require a demo password when hosting the UI outside the local machine.
import hmac
import os

if os.getenv("REQUIRE_UI_PASSWORD", "0") == "1":
    expected = os.getenv("UI_DEMO_PASSWORD", "")
    if not expected:
        st.error("Demo access has not been configured.")
        st.stop()
    if not st.session_state.get("demo_authenticated", False):
        supplied = st.text_input("Demo access password", type="password")
        if st.button("Unlock demo"):
            if hmac.compare_digest(supplied.encode(), expected.encode()):
                st.session_state["demo_authenticated"] = True
                st.rerun()
            else:
                st.error("Incorrect password.")
        st.stop()

st.title("Healthcare Claims Policy RAG Assistant")

st.write(
    "Ask questions about healthcare claims, denial reasons, reimbursement rules, and billing policies."
)

tab1, tab2, tab3, tab4 = st.tabs(
    ["RAG Chatbot", "Claim Lookup", "KPI Dashboard", "Claims Data"]
)

with tab1:
    st.subheader("Ask a Claims Policy Question")

    st.caption("Synthetic data only. Do not enter real patient or customer information.")
    question = st.text_input(
        "Example: What are common claim denial reasons?"
    )

    if st.button("Get Answer"):
        if question:
            if not limiter.allow():
                st.warning("Request rate exceeded. Try again later.")
                st.stop()
            result, stages = profile_answer(question)
            observe(result.mode, stages)

            st.subheader("Policy Response")
            st.caption(f"Mode: {result.mode}")
            st.write(result.text)
            if result.mode != "llm":
                st.info("No generated answer was returned. Review the status above.")

            st.subheader("Retrieval Rank Score")
            st.write(f"{result.retrieval_score:.3f}")
            st.caption("Rank fusion score, not probability of answer correctness.")

            st.subheader("Sources Used")
            for source in result.sources:
                st.write(source)

            with st.expander("View Retrieved Context"):
                st.write(result.context)
        else:
            st.warning("Please enter a question.")

with tab2:
    st.subheader("Claim Lookup")

    claim_id = st.text_input(
        "Enter Claim ID",
        placeholder="Example: CLM1002"
    )

    if st.button("Search Claim"):
        if claim_id:
            claim = get_claim_details(claim_id)

            if claim:
                st.success("Claim found.")
                st.json(claim)
            else:
                st.error("Claim not found.")
        else:
            st.warning("Please enter a claim ID.")

with tab3:
    st.subheader("Operational KPI Dashboard")

    kpis = calculate_kpis()

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("Total Claims", kpis["total_claims"])
    col2.metric("Approval Rate", f'{kpis["approval_rate"]}%')
    col3.metric("Denial Rate", f'{kpis["denial_rate"]}%')
    col4.metric("Pending Rate", f'{kpis["pending_rate"]}%')

    col5, col6, col7 = st.columns(3)

    col5.metric("Total Billed", f'${kpis["total_billed"]}')
    col6.metric("Total Approved", f'${kpis["total_approved"]}')
    col7.metric("Reimbursement Variance", f'${kpis["reimbursement_variance"]}')

with tab4:
    st.subheader("Synthetic Claims Dataset")
    df = load_claims_data()
    st.dataframe(df)