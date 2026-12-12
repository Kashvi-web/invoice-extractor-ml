"""Streamlit UI for OpenCV document preprocessing, extraction, and SQL analytics."""

import cv2
import numpy as np
import streamlit as st

from src.config import DEFAULT_DB_PATH, DEFAULT_LINE_MODEL_PATH
from src.database import DocumentRepository
from src.extractor import DocumentExtractor
from src.preprocessing import preprocess_document

st.set_page_config(page_title="Invoice & Prescription Extractor", layout="wide")
st.title("Structured Invoice & Prescription Extractor")
st.caption("OpenCV Preprocessing • PyTorch Line-Role Classifier • SQLite Analytics")


@st.cache_resource
def get_extractor() -> DocumentExtractor:
    return DocumentExtractor.from_checkpoint(DEFAULT_LINE_MODEL_PATH)


repo = DocumentRepository(DEFAULT_DB_PATH)
extractor = get_extractor()

tab_extract, tab_records = st.tabs(["Extract Document", "Saved SQL Records & Analytics"])

with tab_extract:
    col_left, col_right = st.columns(2)

    with col_left:
        uploaded = st.file_uploader(
            "Upload Invoice or Prescription Image (optional)",
            type=["png", "jpg", "jpeg"],
        )
        sample_text = st.text_area(
            "Document Text / OCR Input",
            value=(
                "Apollo Pharmacy & Diagnostics\n"
                "Rx No: RX-2026-4821 Date: 2026-12-10\n"
                "Paracetamol 500mg Strip x2 Rs 90.00\n"
                "Vitamin D3 60k IU x1 Rs 195.00\n"
                "Subtotal: Rs 285.00\n"
                "GST (5%): Rs 14.25\n"
                "Grand Total: Rs 299.25"
            ),
            height=210,
        )
        save_to_sql = st.checkbox("Save extracted record to SQLite database", value=True)
        run_btn = st.button("Extract Structured Fields", type="primary")

    with col_right:
        if uploaded is not None:
            arr = np.frombuffer(uploaded.read(), dtype=np.uint8)
            img_bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
            if img_bgr is not None:
                prep = preprocess_document(img_bgr)
                st.image(
                    prep.binary,
                    caption=f"Preprocessed & Deskewed (angle: {prep.skew_angle_deg:.2f}°, {len(prep.line_boxes)} regions)",
                    use_container_width=True,
                )

        if run_btn:
            try:
                if uploaded is not None and img_bgr is not None:
                    extracted, _ = extractor.extract_from_image(
                        img_bgr, fallback_text=sample_text
                    )
                else:
                    extracted = extractor.extract_from_text(sample_text)

                if save_to_sql:
                    doc_id = repo.insert_document(extracted)
                    st.success(f"Saved to SQLite (Document ID #{doc_id})")

                st.json(extracted.to_dict())
            except ValueError as exc:
                st.error(str(exc))

with tab_records:
    summary = repo.get_analytics_summary()
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Documents", summary["document_count"])
    m2.metric("Total Spend", f"₹{summary['total_amount']:,.2f}")
    m3.metric("Average Total", f"₹{summary['avg_amount']:,.2f}")
    m4.metric("Total Tax", f"₹{summary['total_tax']:,.2f}")

    vendor_filter = st.text_input("Filter by vendor")
    docs = repo.list_documents(vendor=vendor_filter or None)
    st.dataframe(docs, use_container_width=True)
