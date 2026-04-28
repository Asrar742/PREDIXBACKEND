"""
================================================================
  PREDIX — Flask Backend
  Deploy on Render.com (free tier)
  Endpoints:
    GET  /             → health check
    POST /predict      → diabetes risk prediction (real RF model)
    POST /analyze      → lab report AI explanation
    POST /iot/update   → IoT device pushes sensor reading
    GET  /iot/latest   → app fetches latest IoT reading
================================================================
"""

from flask import Flask, request, jsonify
from flask_cors import CORS
import joblib, os, json, numpy as np

app = Flask(__name__)
CORS(app)  # Allow requests from any origin (Predix app on phone)

# ── Load model & scaler ──────────────────────────────────────
print("Loading Predix model...")
MODEL_PATH  = os.path.join(os.path.dirname(__file__), "model", "diabetes_model.pkl")
SCALER_PATH = os.path.join(os.path.dirname(__file__), "model", "scaler.pkl")
META_PATH   = os.path.join(os.path.dirname(__file__), "model", "model_metadata.json")

model  = joblib.load(MODEL_PATH)
scaler = joblib.load(SCALER_PATH)

with open(META_PATH) as f:
    meta = json.load(f)

# Feature order — must match training exactly
FEATURE_NAMES = [
    "high_bp", "high_chol", "chol_checked", "bmi", "smoker",
    "stroke", "heart_disease", "phys_active", "eats_fruits",
    "eats_veggies", "heavy_alcohol", "has_healthcare", "no_doc_cost",
    "general_health", "mental_health_days", "physical_health_days",
    "diff_walk", "sex", "age_bracket", "education", "income",
]
CONTINUOUS    = ["bmi", "mental_health_days", "physical_health_days"]
CONT_IDX      = [FEATURE_NAMES.index(c) for c in CONTINUOUS]
BMI_CLIP      = 46.0
CLASS_NAMES   = {0: "No Diabetes", 1: "Pre-Diabetic", 2: "Diabetic"}

# In-memory IoT reading store (resets on redeploy — fine for demo)
_iot_reading  = {"connected": False, "bmi": None, "systolic": None,
                 "diastolic": None, "timestamp": None}

print(f"Model loaded. Features: {len(FEATURE_NAMES)}, Trees: {model.n_estimators}")

# ── Helpers ──────────────────────────────────────────────────
IMPORTANCE_LABELS = {
    "bmi":                  "BMI",
    "age_bracket":          "Age",
    "income":               "Income level",
    "general_health":       "General health",
    "physical_health_days": "Physical health days",
    "mental_health_days":   "Mental health days",
    "education":            "Education level",
    "high_bp":              "High blood pressure",
    "high_chol":            "High cholesterol",
    "phys_active":          "Physical activity",
    "heart_disease":        "Heart disease",
    "diff_walk":            "Difficulty walking",
    "eats_fruits":          "Eats fruits",
    "stroke":               "Stroke history",
    "smoker":               "Smoking",
    "has_healthcare":       "Has healthcare",
    "chol_checked":         "Cholesterol checked",
    "eats_veggies":         "Eats vegetables",
    "no_doc_cost":          "Skipped doctor",
    "heavy_alcohol":        "Heavy alcohol",
    "sex":                  "Sex",
}

def build_feature_vector(data):
    """Build ordered feature array from request JSON."""
    x = np.array([float(data.get(f, 0)) for f in FEATURE_NAMES])
    # Clip BMI
    x[FEATURE_NAMES.index("bmi")] = min(x[FEATURE_NAMES.index("bmi")], BMI_CLIP)
    return x

def scale_features(x):
    """Apply scaler to continuous features only."""
    x_copy = x.copy()
    cont_vals = x_copy[CONT_IDX].reshape(1, -1)
    scaled    = scaler.transform(cont_vals)[0]
    for i, idx in enumerate(CONT_IDX):
        x_copy[idx] = scaled[i]
    return x_copy

def top_factors(x_raw, n=5):
    """Return top N features by importance with the patient's value."""
    importances = model.feature_importances_
    idx_sorted  = np.argsort(importances)[::-1][:n]
    return [
        {
            "feature":    FEATURE_NAMES[i],
            "label":      IMPORTANCE_LABELS.get(FEATURE_NAMES[i], FEATURE_NAMES[i]),
            "importance": round(float(importances[i]) * 100, 2),
            "your_value": float(x_raw[i]),
        }
        for i in idx_sorted
    ]

# ════════════════════════════════════════════════════════════
#  POST /predict
# ════════════════════════════════════════════════════════════
@app.route("/predict", methods=["POST"])
def predict():
    try:
        data = request.get_json(force=True)
        if not data:
            return jsonify({"error": "No JSON body received"}), 400

        x_raw    = build_feature_vector(data)
        x_scaled = scale_features(x_raw)

        prediction    = int(model.predict([x_scaled])[0])
        probabilities = model.predict_proba([x_scaled])[0].tolist()
        confidence    = round(max(probabilities) * 100, 1)

        return jsonify({
            "success":        True,
            "prediction":     prediction,
            "class_name":     CLASS_NAMES[prediction],
            "probabilities":  {
                "no_diabetes":  round(probabilities[0] * 100, 1),
                "pre_diabetic": round(probabilities[1] * 100, 1),
                "diabetic":     round(probabilities[2] * 100, 1),
            },
            "confidence":     confidence,
            "top_factors":    top_factors(x_raw),
            "model_info": {
                "type":       meta.get("model_type", "RandomForestClassifier"),
                "n_trees":    model.n_estimators,
                "n_features": len(FEATURE_NAMES),
                "roc_auc":    meta.get("test_roc_auc"),
                "trained_on": "229,781 BRFSS 2015 health survey records",
            }
        })

    except Exception as e:
        return jsonify({"error": str(e)}), 500


# ════════════════════════════════════════════════════════════
#  POST /analyze  (lab report AI explanation)
# ════════════════════════════════════════════════════════════
@app.route("/analyze", methods=["POST"])
def analyze():
    """
    Accepts either:
      { "values": { "hba1c": 5.9, "glucose": 108, "ldl": 138 } }
      { "image":  "<base64>", "mime": "image/jpeg" }
    Returns a plain-language explanation.
    """
    try:
        data   = request.get_json(force=True)
        values = data.get("values")

        if values:
            explanation = generate_text_explanation(values)
            return jsonify({"success": True, "analysis": explanation,
                            "markers": build_marker_breakdown(values)})

        # Image path — requires ANTHROPIC_API_KEY env var on Render
        image_b64 = data.get("image")
        mime_type  = data.get("mime", "image/jpeg")
        if image_b64:
            try:
                import anthropic
                client   = anthropic.Anthropic()
                response = client.messages.create(
                    model      = "claude-opus-4-5",
                    max_tokens = 600,
                    messages   = [{
                        "role": "user",
                        "content": [
                            {"type": "image",
                             "source": {"type": "base64",
                                        "media_type": mime_type,
                                        "data": image_b64}},
                            {"type": "text",
                             "text": (
                                 "You are a health educator (not a doctor). "
                                 "Analyse this medical lab report in simple, friendly language "
                                 "(max 180 words). Focus on: HbA1c, fasting glucose, cholesterol, "
                                 "BMI if visible. Explain what each value means for diabetes risk. "
                                 "End with: 'This is educational only — consult your doctor.'"
                             )},
                        ],
                    }],
                )
                return jsonify({"success": True,
                                "analysis": response.content[0].text})
            except Exception as ai_err:
                # Fallback if API key not set
                return jsonify({"success": True,
                                "analysis": "AI image analysis requires an Anthropic API key on the server. "
                                            "Use the 'Enter values' option to analyse specific numbers instead.",
                                "ai_error": str(ai_err)})

        return jsonify({"error": "Provide either 'values' or 'image'"}), 400

    except Exception as e:
        return jsonify({"error": str(e)}), 500


def generate_text_explanation(v):
    lines = []
    hba1c   = v.get("hba1c")
    glucose = v.get("glucose")
    ldl     = v.get("ldl")
    chol    = v.get("chol")

    if hba1c:
        if   hba1c < 5.7: lines.append(f"✅ HbA1c {hba1c}% — Normal. Your 3-month average blood sugar is healthy.")
        elif hba1c < 6.5: lines.append(f"⚠️ HbA1c {hba1c}% — Pre-diabetic range (5.7–6.4%). Elevated but reversible with lifestyle changes.")
        else:              lines.append(f"❌ HbA1c {hba1c}% — Diabetic range (≥6.5%). Medical attention required promptly.")
    if glucose:
        if   glucose < 100: lines.append(f"✅ Fasting Glucose {glucose} mg/dL — Normal healthy range.")
        elif glucose < 126: lines.append(f"⚠️ Fasting Glucose {glucose} mg/dL — Pre-diabetic (100–125). Diet changes can help.")
        else:               lines.append(f"❌ Fasting Glucose {glucose} mg/dL — Diabetic range (≥126). See your doctor for follow-up.")
    if ldl:
        if   ldl < 100: lines.append(f"✅ LDL {ldl} mg/dL — Optimal for heart health.")
        elif ldl < 160: lines.append(f"⚠️ LDL {ldl} mg/dL — Borderline high. Reduce saturated fats.")
        else:           lines.append(f"❌ LDL {ldl} mg/dL — High. Combined with blood sugar issues, raises risk significantly.")
    if chol:
        if   chol < 200: lines.append(f"✅ Total Cholesterol {chol} mg/dL — Desirable.")
        elif chol < 240: lines.append(f"⚠️ Total Cholesterol {chol} mg/dL — Borderline high.")
        else:            lines.append(f"❌ Total Cholesterol {chol} mg/dL — High. Consult your doctor.")

    lines.append("This is educational only — please consult your doctor for personalised medical advice.")
    return "\n\n".join(lines)


def build_marker_breakdown(v):
    markers = []
    defs = [
        ("hba1c",   "HbA1c",             "%",     5.7,  6.5),
        ("glucose", "Fasting Glucose",   "mg/dL", 100,  126),
        ("ldl",     "LDL Cholesterol",   "mg/dL", 100,  160),
        ("chol",    "Total Cholesterol", "mg/dL", 200,  240),
    ]
    for key, label, unit, low, high in defs:
        val = v.get(key)
        if val is None: continue
        status = "normal" if val < low else "pre" if val < high else "high"
        markers.append({"key": key, "label": label, "value": val,
                        "unit": unit, "low": low, "high": high, "status": status})
    return markers


# ════════════════════════════════════════════════════════════
#  IoT endpoints
# ════════════════════════════════════════════════════════════
@app.route("/iot/update", methods=["POST"])
def iot_update():
    """Raspberry Pi calls this to push a new sensor reading."""
    global _iot_reading
    data = request.get_json(force=True)
    _iot_reading.update(data)
    _iot_reading["connected"] = True
    return jsonify({"success": True})


@app.route("/iot/latest", methods=["GET"])
def iot_latest():
    """Predix app calls this to get the latest IoT reading."""
    return jsonify(_iot_reading)


# ════════════════════════════════════════════════════════════
#  Health check
# ════════════════════════════════════════════════════════════
@app.route("/", methods=["GET"])
def health():
    return jsonify({
        "app":        "Predix Backend",
        "status":     "running",
        "model":      meta.get("model_type"),
        "n_trees":    model.n_estimators,
        "roc_auc":    meta.get("test_roc_auc"),
        "features":   len(FEATURE_NAMES),
        "trained_on": "229,781 BRFSS 2015 records",
    })


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port, debug=False)
