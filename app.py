# app.py
import streamlit as st
import easyocr
import cv2
import numpy as np
import re
import json
import pandas as pd

# -----------------------------
# Initialize EasyOCR (CPU only, offline)
# -----------------------------
reader = easyocr.Reader(
    ['en'],
    gpu=False,
    download_enabled=False,
    model_storage_directory=r"C:\Users\precc\.EasyOCR\model"
)

# -----------------------------
# Streamlit UI
# -----------------------------
st.set_page_config(page_title="Product Extractor", layout="wide")
st.title("🧾 Product Extractor (OCR)")

uploaded_file = st.file_uploader(
    "Upload a receipt / shelf / product image",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file:
    # -----------------------------
    # Read image
    # -----------------------------
    file_bytes = np.frombuffer(uploaded_file.read(), np.uint8)
    img = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
    st.image(img, caption="Uploaded Image", use_container_width=True)

    # -----------------------------
    # Preprocess image
    # -----------------------------
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # -----------------------------
    # Run OCR
    # -----------------------------
    with st.spinner("Running OCR..."):
        results = reader.readtext(gray)

    # -----------------------------
    # Flatten OCR results (high confidence only)
    # -----------------------------
    ocr_text = [
        text.strip()
        for _, text, conf in results
        if conf > 0.5 and len(text.strip()) > 1
    ]

    # -----------------------------
    # Extract prices indices and normalize prices
    # -----------------------------
    price_pattern = re.compile(r'\$?\s?\d+(?:[.,]\d+)?')
    prices = []

    for i, text in enumerate(ocr_text):
        matches = price_pattern.findall(text)
        for price in matches:
            # Normalize to float
            clean_price = float(price.replace('$', '').replace(',', ''))
            prices.append((i, clean_price))

    # -----------------------------
    # Extract product names near prices
    # -----------------------------
    products_raw = []

    last_idx = 0
    for idx, price in prices:
        # Grab text from last price (or start) to current price
        raw_product = " ".join(ocr_text[last_idx:idx])
        last_idx = idx + 1

        # Clean: remove numbers, keep letters, &, spaces
        clean_product = re.sub(r'[^A-Za-z &]', ' ', raw_product)
        clean_product = re.sub(r'\s+', ' ', clean_product).strip()

        if clean_product:
            products_raw.append((clean_product, price))

    # -----------------------------
    # Merge very short fragments if needed
    # -----------------------------
    products_final = []
    for name, price in products_raw:
        if not products_final:
            products_final.append((name, price))
        else:
            # If new product is very short (<3 letters), merge with previous
            if len(name) < 3:
                prev_name, prev_price = products_final[-1]
                products_final[-1] = (prev_name + " " + name, prev_price)
            else:
                products_final.append((name, price))

    # Remove duplicates (keep first occurrence)
    seen = set()
    products_cleaned = []
    for name, price in products_final:
        if name not in seen:
            seen.add(name)
            products_cleaned.append((name, price))

    # Convert to DataFrame
    df_products = pd.DataFrame(products_cleaned, columns=['Product', 'Price'])

    # -----------------------------
    # Display results
    # -----------------------------
    if not df_products.empty:
        st.subheader("📊 Extracted Products with Prices")
        st.dataframe(df_products, use_container_width=True)

        # -----------------------------
        # Download JSON
        # -----------------------------
        st.subheader("⬇️ Download Products JSON")
        json_data = json.dumps([{"product": p, "price": pr} for p, pr in products_cleaned], indent=4)
        st.download_button(
            label="Download JSON",
            data=json_data,
            file_name="products.json",
            mime="application/json"
        )
    else:
        st.warning("No products detected. Try a clearer image.")
