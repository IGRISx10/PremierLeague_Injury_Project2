import pandas as pd
import joblib  # This library saves the models
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, VotingClassifier
from sklearn.metrics import f1_score, accuracy_score

print("🚀 STARTING MODEL TRAINING PIPELINE...")

# ==========================================
# 1. TRAIN & SAVE INJURY CATEGORY MODEL
# ==========================================
print("\n[1/2] Training Category Model...")
df_cat = pd.read_csv('data/model_dataset_category_encoded.csv') # Ensure path is correct

X_cat = df_cat.drop(columns=['TARGET_INJURY_CATEGORY'])
y_cat = df_cat['TARGET_INJURY_CATEGORY']

# Split
X_train_cat, X_test_cat, y_train_cat, y_test_cat = train_test_split(X_cat, y_cat, test_size=0.2, random_state=42, stratify=y_cat)

# Define Ensemble
clf1 = LogisticRegression(random_state=42, class_weight='balanced', max_iter=1000)
clf2 = RandomForestClassifier(n_estimators=100, random_state=42, class_weight='balanced')
clf3 = GradientBoostingClassifier(n_estimators=100, random_state=42)

model_category = VotingClassifier(estimators=[('lr', clf1), ('rf', clf2), ('gb', clf3)], voting='soft')
model_category.fit(X_train_cat, y_train_cat)

# Evaluate
y_pred_cat = model_category.predict(X_test_cat)
print(f"   > Category Model Accuracy: {accuracy_score(y_test_cat, y_pred_cat):.4f}")

# SAVE THE MODEL
joblib.dump(model_category, 'models/category_model.pkl')
print("   ✅ SAVED: models/category_model.pkl")


# ==========================================
# 2. TRAIN & SAVE INJURY SEVERITY MODEL
# ==========================================
print("\n[2/2] Training Severity Model...")
df_sev = pd.read_csv('data/model_dataset_severity_encoded.csv') # Ensure path is correct

X_sev = df_sev.drop(columns=['TARGET_INJURY_SEVERITY'])
y_sev = df_sev['TARGET_INJURY_SEVERITY']

# Split
X_train_sev, X_test_sev, y_train_sev, y_test_sev = train_test_split(X_sev, y_sev, test_size=0.2, random_state=42, stratify=y_sev)

# Define Random Forest
model_severity = RandomForestClassifier(n_estimators=100, random_state=42, class_weight='balanced')
model_severity.fit(X_train_sev, y_train_sev)

# Evaluate
y_pred_sev = model_severity.predict(X_test_sev)
print(f"   > Severity Model F1-Score: {f1_score(y_test_sev, y_pred_sev, average='macro'):.4f}")

# SAVE THE MODEL
joblib.dump(model_severity, 'models/severity_model.pkl')
print("   ✅ SAVED: models/severity_model.pkl")

print("\n🚀 PIPELINE COMPLETE. MODELS ARE READY FOR THE APP.")