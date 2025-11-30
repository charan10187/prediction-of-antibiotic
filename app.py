import pandas as pd
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestClassifier
import gradio as gr
import os

# ======================
# 1) LOAD & PREPARE DATA
# ======================

df = pd.read_excel("Copy of uti data-2.xlsx", sheet_name="Sheet1")
df = df[df["AGE"].notna() & df["CATEGORY"].notna()].copy()

print("Original CATEGORY counts:\n", df["CATEGORY"].value_counts())

def is_high_end(cat):
    """1 = high-end (Carbapenem / Aminoglycoside), 0 = standard."""
    if isinstance(cat, float):
        return None
    c = str(cat).strip().upper()
    if "CARBAPEN" in c or "AMINO" in c:
        return 1
    return 0

df["HIGH_END_ABX"] = df["CATEGORY"].apply(is_high_end)

print("\nHIGH_END_ABX (1=high-end, 0=standard) counts:\n", df["HIGH_END_ABX"].value_counts())

target_col = "HIGH_END_ABX"
y = df[target_col]

drop_cols = [
    "S/no.",
    "OP /IP NO",
    "ANTIBIOTICS Rx",
    "DOSE",
    "ROA",
    "NO OF DAYS PRESCRIBED",
    "RESISTANCE",
    "SENSITIVE",
    "DIAGNOSIS",
    "CATEGORY",
    "HIGH_END_ABX"
]

X = df.drop(columns=[c for c in drop_cols if c in df.columns])

print("\nFeatures used for training:")
print(list(X.columns))

# ======================
# 2) BUILD MODEL + CV EVAL
# ======================

numeric_features = X.select_dtypes(include=["int64", "float64"]).columns.tolist()
categorical_features = [c for c in X.columns if c not in numeric_features]

print("\nNumeric features:", numeric_features)
print("Categorical features:", categorical_features)

numeric_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="median"))
])

categorical_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("onehot", OneHotEncoder(handle_unknown="ignore"))
])

preprocess = ColumnTransformer(
    transformers=[
        ("num", numeric_transformer, numeric_features),
        ("cat", categorical_transformer, categorical_features),
    ]
)

model = RandomForestClassifier(
    n_estimators=300,
    random_state=42,
    class_weight="balanced"
)

clf = Pipeline(steps=[
    ("preprocess", preprocess),
    ("model", model)
])

# Cross-validated accuracy (more stable than one tiny split)
cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)
cv_scores = cross_val_score(clf, X, y, cv=cv, scoring="accuracy")

print("\nCross-validated accuracy scores (HIGH_END_ABX):", cv_scores)
print("Mean CV accuracy (HIGH_END_ABX):", round(cv_scores.mean(), 3))

# Fit final model on ALL data
clf.fit(X, y)

# ============================
# 3) ADVANCED PREDICTION LOGIC
# ============================

def interpret_confidence_binary(p):
    if p >= 0.8:
        return "High"
    elif p >= 0.6:
        return "Moderate"
    else:
        return "Low"

def extract_risk_flags(age, comorbidities, risk_factors, complicated_uti):
    com = (comorbidities or "").upper()
    risk = (risk_factors or "").upper()
    flags = []

    if age is not None and age >= 65:
        flags.append("Elderly (≥65 years)")
    if "DM" in com or "DIABET" in com:
        flags.append("Diabetes")
    if "CKD" in com or "RENAL" in com or "CRF" in com:
        flags.append("Chronic kidney disease")
    if "HTN" in com or "HYPERTENSION" in com:
        flags.append("Hypertension")
    if "CATH" in risk:
        flags.append("Indwelling catheter")
    if "PREG" in risk:
        flags.append("Pregnancy")
    if complicated_uti and complicated_uti.upper() == "YES":
        flags.append("Complicated UTI")

    return flags

def recommend_high_end(
    age,
    gender,
    department,
    chief_complaints,
    comorbidities,
    risk_factors,
    uti_type,
    sample_type,
    organism,
    complicated_uti,
    uncomplicated_uti
):
    # Build feature dict
    patient_dict = {}
    patient_dict["AGE"] = age

    if "GENDER" in X.columns:
        patient_dict["GENDER"] = gender
    if "DEPARTMENT" in X.columns:
        patient_dict["DEPARTMENT"] = department
    if "CHIEF COMPLAINTS" in X.columns:
        patient_dict["CHIEF COMPLAINTS"] = chief_complaints
    if "COMORBIDITIES" in X.columns:
        patient_dict["COMORBIDITIES"] = comorbidities
    if "RISK FACTORS" in X.columns:
        patient_dict["RISK FACTORS"] = risk_factors
    if "TYPE OF UTI" in X.columns:
        patient_dict["TYPE OF UTI"] = uti_type
    if "TYPE OF SAMPLE" in X.columns:
        patient_dict["TYPE OF SAMPLE"] = sample_type
    if "TYPE OF ORGANISM" in X.columns:
        patient_dict["TYPE OF ORGANISM"] = organism
    if "COMPLICATED UTI" in X.columns:
        patient_dict["COMPLICATED UTI"] = complicated_uti
    if "UNCOMPLICATED UTI" in X.columns:
        patient_dict["UNCOMPLICATED UTI"] = uncomplicated_uti

    new_X = pd.DataFrame([patient_dict])

    # Predict HIGH_END_ABX
    proba = clf.predict_proba(new_X)[0]
    classes = clf.classes_  # [0, 1] in some order
    proba_dict = dict(zip(classes, proba))

    p_high = proba_dict.get(1, 0.0)
    p_standard = proba_dict.get(0, 0.0)
    is_high = 1 if p_high >= p_standard else 0

    conf_level = interpret_confidence_binary(max(p_high, p_standard))
    flags = extract_risk_flags(age, comorbidities, risk_factors, complicated_uti)

    # ================== BUILD ADVANCED OUTPUT ==================
    lines = []

    # 1) Summary
    lines.append("## 🧾 AI Summary")
    lines.append(
        f"- *Age/Sex:* {age} yrs / {gender}\n"
        f"- *Department:* {department}\n"
        f"- *UTI type:* {uti_type}\n"
        f"- *Comorbidities:* {comorbidities or 'Not specified'}\n"
        f"- *Risk factors:* {risk_factors or 'Not specified'}\n"
        f"- *Sample:* {sample_type}\n"
        f"- *Organism (if known):* {organism or 'Not specified'}\n"
        f"- *Complicated UTI:* {complicated_uti} | *Uncomplicated UTI:* {uncomplicated_uti}"
    )

    # 2) Main decision
    lines.append("")
    lines.append("## 💊 High-end vs Standard Antibiotic Decision")

    if is_high == 1:
        lines.append(
            f"- *AI suggestion:* This patient is more likely to require a "
            f"*HIGH-END antibiotic* (e.g. Carbapenem / Aminoglycoside)."
        )
    else:
        lines.append(
            f"- *AI suggestion:* This patient is more likely to be managed with a "
            f"*STANDARD antibiotic class* (e.g. Cephalosporin / Betalactam)."
        )

    lines.append(
        f"- *Model confidence level:* *{conf_level}*  \n"
        f"  (High-end probability = {p_high:.2f}, Standard probability = {p_standard:.2f})"
    )

    # 3) Risk flags
    lines.append("")
    lines.append("## 🚩 Risk flags influencing escalation")
    if flags:
        for f in flags:
            lines.append(f"- {f}")
    else:
        lines.append("- No major risk flags detected from the provided information.")

    # 4) Simple guidance text
    lines.append("")
    lines.append("## 🩺 Clinical interpretation (rule-of-thumb)")

    if is_high == 1:
        lines.append(
            "- The model is leaning towards *escalation to a high-end agent*, which is usually considered in:\n"
            "  - Complicated UTI\n"
            "  - Elderly or significantly comorbid patients\n"
            "  - Suspected ESBL/MDR risk\n"
        )
        lines.append(
            "- If used, consider *de-escalation* once culture and sensitivity results become available."
        )
    else:
        lines.append(
            "- The model favours *standard-spectrum therapy*, which is often adequate for uncomplicated UTI "
            "without strong MDR risk factors."
        )
        lines.append(
            "- Narrow-spectrum cephalosporins or Betalactam combinations may be appropriate initial choices, "
            "guided by the hospital antibiogram."
        )

    if conf_level == "Low":
        lines.append(
            "- ⚠ Because the confidence is low, antibiotic selection should rely more on clinical judgement and local guidelines."
        )

    # 5) Stewardship note
    lines.append("")
    lines.append("## ⚖ Antibiotic Stewardship & Limitations")
    lines.append(
        "- This model is built on a *very small pilot dataset (~15 cases); its outputs are **not* a substitute "
        "for clinical judgement.\n"
        "- Always cross-check with *local antibiogram*, renal function, allergy status, pregnancy, and culture reports.\n"
        "- The system is intended only as a *decision-support prototype* for educational and exploratory purposes."
    )

    return "\n\n".join(lines)

# ======================
# 4) GRADIO APP UI
# ======================

with gr.Blocks() as demo:
    gr.Markdown("# 🧠 UTI Empirical Antibiotic Assistant (High-end vs Standard)\nThis tool uses your UTI dataset and a Random Forest model to estimate whether a patient is more likely to need a *high-end antibiotic* or a *standard-spectrum agent*, and explains the reasoning.")

    with gr.Row():
        with gr.Column():
            age = gr.Number(label="AGE (years)", value=65)
            gender = gr.Dropdown(choices=["M", "F"], label="GENDER", value="F")
            department = gr.Textbox(label="DEPARTMENT", value="NEPHROLOGY")
            chief_complaints = gr.Textbox(label="CHIEF COMPLAINTS", value="burning micturition, fever, flank pain")
            comorbidities = gr.Textbox(label="COMORBIDITIES", value="DM, HTN")
            risk_factors = gr.Textbox(label="RISK FACTORS", value="catheter, post-menopause")
            uti_type = gr.Textbox(label="TYPE OF UTI", value="Pyelonephritis")
            sample_type = gr.Textbox(label="TYPE OF SAMPLE", value="Urine")
            organism = gr.Textbox(label="TYPE OF ORGANISM (if known)", value="Escherichia coli")
            complicated_uti = gr.Dropdown(choices=["YES", "No"], label="COMPLICATED UTI", value="YES")
            uncomplicated_uti = gr.Dropdown(choices=["YES", "No"], label="UNCOMPLICATED UTI", value="No")

            btn = gr.Button("🔍 Get AI Antibiotic Escalation Suggestion")

        with gr.Column():
            output = gr.Markdown(label="AI Response")

    btn.click(
        recommend_high_end,
        inputs=[age, gender, department, chief_complaints, comorbidities, risk_factors,
                uti_type, sample_type, organism, complicated_uti, uncomplicated_uti],
        outputs=output
    )
    
if __name__ == "__main__":
    port = int(os.environ.get("PORT", 7860))
    demo.launch(server_name="0.0.0.0", server_port=port)
