import pandas as pd
import joblib
import matplotlib.pyplot as plt
import numpy as np

print("🚀 STARTING EXPLAINABILITY PIPELINE...")

# ==========================================
# 1. LOAD RESOURCES
# ==========================================
print("\n[1/3] Loading Models and Data...")
model_sev = joblib.load('models/severity_model.pkl')
model_cat = joblib.load('models/category_model.pkl')

# Load column names (we need these to know which feature is which)
df_sev = pd.read_csv('data/model_dataset_severity_encoded.csv')
feature_names = df_sev.drop(columns=['TARGET_INJURY_SEVERITY']).columns

# ==========================================
# 2. EXTRACT FEATURE IMPORTANCE (SEVERITY)
# ==========================================
print("\n[2/3] Analyzing Feature Importance...")

# Get importance from Random Forest
importances = model_sev.feature_importances_

# Create a clean DataFrame
feature_importance_df = pd.DataFrame({
    'Feature': feature_names,
    'Importance': importances
})

# Sort and take Top 10
feature_importance_df = feature_importance_df.sort_values(by='Importance', ascending=False).head(10)

print("\n--- TOP 10 PREDICTIVE FEATURES ---")
print(feature_importance_df)

# Plotting (Optional - Good for Report)
plt.figure(figsize=(10, 6))
plt.barh(feature_importance_df['Feature'], feature_importance_df['Importance'], color='skyblue')
plt.xlabel('Importance Score')
plt.ylabel('Feature')
plt.title('What Drives Injury Severity Risk? (Top 10 Features)')
plt.gca().invert_yaxis() # Highest importance at top
plt.tight_layout()
plt.savefig('feature_importance_chart.png') # Saves image for your report
print("   ✅ Chart saved as 'feature_importance_chart.png'")


# ==========================================
# 3. INTERPRET PROBABILITIES (CATEGORY)
# ==========================================
print("\n[3/3] Analyzing Risk Confidence (Sample Prediction)...")

# Let's pick a random player from the dataset to test
sample_idx = 15 # Change this number to test different rows
X_sample = pd.read_csv('data/model_dataset_category_encoded.csv').drop(columns=['TARGET_INJURY_CATEGORY']).iloc[[sample_idx]]

# Get Probabilities
probs = model_cat.predict_proba(X_sample)[0]

# Mapping (Must match Phase 4 encoding)
# 0: Lower Limb, 1: Minor/Other, 2: Severe Knee, 3: Soft Tissue, 4: Upper Body
class_labels = ['Lower Limb', 'Minor / Other', 'Severe Knee', 'Soft Tissue', 'Upper Body']

# Combine into a dictionary
prob_dict = dict(zip(class_labels, probs))

# Sort
sorted_probs = dict(sorted(prob_dict.items(), key=lambda item: item[1], reverse=True))

print(f"\nSample Prediction for Row {sample_idx}:")
top_prob = 0
for injury, probability in sorted_probs.items():
    if top_prob == 0: top_prob = probability # Capture top score
    print(f"  - {injury}: {probability:.1%}")

# Apply Confidence Logic
print("\n--- RISK INTERPRETATION ---")
if top_prob >= 0.60:
    print(f"Confidence: HIGH ({top_prob:.1%}) -> UI should show RED WARNING")
elif top_prob >= 0.40:
    print(f"Confidence: MEDIUM ({top_prob:.1%}) -> UI should show YELLOW ALERT")
else:
    print(f"Confidence: LOW ({top_prob:.1%}) -> UI should show GREY/UNCERTAIN")

print("\n🚀 EXPLAINABILITY COMPLETE.")