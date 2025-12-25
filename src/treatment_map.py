# src/treatment_map.py
# mapping keys should match the model label strings after lowercasing/strip
TREATMENT_MAP = {
    "tomato_early_blight": "Apply copper-based fungicides. Improve air circulation. Remove infected leaves.",
    "tomato_late_blight": "Use chlorothalonil or copper fungicides. Destroy affected plants immediately. Rotate crops.",
    "tomato_leaf_curl_virus": "No chemical cure. Remove infected plants. Control whiteflies using neem oil or sticky traps.",
    "potato_early_blight": "Apply mancozeb or chlorothalonil. Avoid wet foliage and rotate crops.",
    "potato_late_blight": "Use protectant fungicides immediately. Destroy infected tubers. Improve drainage.",
    "grape_black_rot": "Spray myclobutanil or captan. Prune infected vines to increase sunlight and reduce humidity.",
    "apple_scab": "Apply sulfur or captan fungicides; remove fallen leaves and use resistant cultivars when possible.",
    "apple_cedar_rust": "Use myclobutanil; remove nearby cedar/juniper hosts and improve airflow.",
    "pepper_bacterial_spot": "Apply copper sprays; use certified disease-free seed and avoid overhead irrigation.",
    "corn_leaf_blight": "Plant resistant hybrids, apply early fungicide if necessary, remove crop debris."
}

def get_treatment_for_label(raw_label: str) -> str:
    """Normalize label and return treatment. raw_label may be 'tomato_early_blight' or 'Tomato Early Blight' etc."""
    if raw_label is None:
        return "No diagnosis."
    k = str(raw_label).strip().lower().replace(" ", "_")
    return TREATMENT_MAP.get(k, "No treatment available for this disease. Consult local extension services.")
