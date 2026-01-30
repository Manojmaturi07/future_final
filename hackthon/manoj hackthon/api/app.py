import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier

# ------------------ FASTAPI APP ------------------
app = FastAPI(title="EAPCET Seat Prediction API")

# ------------------ LOAD DATA ------------------
file_path = r"C:\Users\matur\Downloads\ap_eapcet_2025_full.csv"

try:
    df = pd.read_csv(file_path)
except FileNotFoundError:
    # Fallback: create a small demo dataset so the dev server can run without the full CSV
    print(f"Dataset not found at {file_path}. Creating demo dataset for development.")
    demo = [
        {"rank": 100, "gender": "MALE", "category": "GENERAL", "region": "ANDHRA PRADESH", "college_name": "Demo Institute", "branch_name": "Computer Science"},
        {"rank": 2000, "gender": "FEMALE", "category": "OBC", "region": "ANDHRA PRADESH", "college_name": "Demo College", "branch_name": "Electronics"},
        {"rank": 8000, "gender": "MALE", "category": "SC", "region": "TELANGANA", "college_name": "Test University", "branch_name": "Mechanical"},
    ]
    df = pd.DataFrame(demo)
    # ensure types consistent
    df['rank'] = df['rank'].astype(int)

df.columns = df.columns.str.strip()

rename_map = {'college_nam': 'college_name', 'seat_categor': 'seat_category'}
df.rename(columns=rename_map, inplace=True)

required_cols = ['rank', 'gender', 'category', 'region', 'college_name', 'branch_name']
df = df.dropna(subset=required_cols)

df['prediction_target'] = df['college_name'] + " [" + df['branch_name'] + "]"

# ------------------ ENCODING ------------------
le_gender = LabelEncoder()
le_category = LabelEncoder()
le_region = LabelEncoder()
le_target = LabelEncoder()

df['gender'] = df['gender'].astype(str).str.upper().str.strip()
df['category'] = df['category'].astype(str).str.upper().str.strip()
df['region'] = df['region'].astype(str).str.upper().str.strip()

df['gender_n'] = le_gender.fit_transform(df['gender'])
df['category_n'] = le_category.fit_transform(df['category'])
df['region_n'] = le_region.fit_transform(df['region'])
df['target_n'] = le_target.fit_transform(df['prediction_target'])

# ------------------ TRAIN MODEL ------------------
X = df[['rank', 'gender_n', 'category_n', 'region_n']]
y = df['target_n']

X_train, _, y_train, _ = train_test_split(
    X, y, test_size=0.2, random_state=42
)

model = RandomForestClassifier(
    n_estimators=50,
    max_depth=20,
    min_samples_split=10,
    n_jobs=1,
    random_state=42
)

model.fit(X_train, y_train)

# ------------------ REQUEST SCHEMA ------------------
class PredictionRequest(BaseModel):
    rank: int
    gender: str
    category: str
    region: str

# ------------------ API ENDPOINT ------------------
@app.post("/predict")
def predict_seat(data: PredictionRequest):
    gender = data.gender.strip().upper()
    category = data.category.strip().upper()
    region = data.region.strip().upper()

    if gender not in le_gender.classes_:
        raise HTTPException(status_code=400, detail="Invalid gender")

    if category not in le_category.classes_:
        raise HTTPException(status_code=400, detail="Invalid category")

    if region not in le_region.classes_:
        raise HTTPException(status_code=400, detail="Invalid region")

    input_data = [[
        data.rank,
        le_gender.transform([gender])[0],
        le_category.transform([category])[0],
        le_region.transform([region])[0]
    ]]

    probs = model.predict_proba(input_data)[0]

    top_indices = sorted(
        range(len(probs)),
        key=lambda i: probs[i],
        reverse=True
    )[:3]

    results = []
    for idx in top_indices:
        confidence = probs[idx] * 100
        if confidence > 0:
            results.append({
                "college_branch": le_target.inverse_transform([idx])[0],
                "confidence": round(confidence, 2)
            })

    return {
        "rank": data.rank,
        "recommendations": results
    }


@app.get("/health")
def health():
    return {"status": "ok"}
