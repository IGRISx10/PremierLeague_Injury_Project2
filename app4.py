import streamlit as st
import pandas as pd
import numpy as np
import os

# To simulate loading models if files aren't present
from sklearn.base import BaseEstimator, ClassifierMixin

# ==========================================
# 1. CONFIGURATION & STYLING
# ==========================================
st.set_page_config(
    page_title="Premier League Injury Analytics",
    page_icon="⚕️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Enhanced Custom CSS for Light & Warm Theme
st.markdown("""
    <style>
    /* Main App Background */
    .stApp {
        background-color: #F9F9F9;
    }
    
    /* Sidebar Styling */
    [data-testid="stSidebar"] {
        background-color: #FFFFFF;
        border-right: 2px solid #FFE4E1;
    }
    
    [data-testid="stSidebar"] .stRadio label {
        font-size: 16px;
        font-weight: 500;
        color: #333333;
    }
    
    /* Hero Section */
    .hero-container {
        background: linear-gradient(135deg, #E90052 0%, #FF8C00 100%);
        padding: 2.5rem;
        border-radius: 15px;
        margin-bottom: 2rem;
        box-shadow: 0 4px 6px rgba(0, 0, 0, 0.1);
    }
    
    .hero-title {
        color: #FFFFFF;
        font-size: 3rem;
        font-weight: 700;
        margin-bottom: 0.5rem;
        text-align: center;
    }
    
    .hero-subtitle {
        color: #FFF5EE;
        font-size: 1.2rem;
        text-align: center;
        font-weight: 300;
    }
    
    /* Card Containers (General) */
    .custom-card {
        background-color: #FFFFFF;
        padding: 1.5rem;
        border-radius: 12px;
        box-shadow: 0 2px 8px rgba(0, 0, 0, 0.08);
        margin-bottom: 1rem;
        border-left: 4px solid #FF8C00;
    }
    
    .prevention-card {
        background-color: #FFFFFF;
        padding: 1.5rem;
        border-radius: 12px;
        box-shadow: 0 2px 8px rgba(0, 0, 0, 0.08);
        margin-bottom: 1rem;
        border-left: 4px solid #008080;
    }

    /* --- EXPANDER STYLING (FIXED) --- */
    
    /* The clickable header */
    div[data-testid="stExpander"] details summary {
        background-color: #FFF5EE !important; /* Light Peach */
        border: 1px solid #FFE4E1 !important;
        border-radius: 8px !important;
        color: #E90052 !important; /* Pink/Red Text */
        font-weight: 600 !important;
    }

    /* Hover state for header */
    div[data-testid="stExpander"] details summary:hover {
        background-color: #FFE4E1 !important;
        color: #D60045 !important;
    }

    /* The content inside the expander */
    div[data-testid="stExpander"] details[open] {
        border-color: transparent !important;
    }
    
    div[data-testid="stExpander"] > details > div {
        background-color: #FFFFFF !important;
        border: 1px solid #FFE4E1;
        border-top: none;
        border-radius: 0 0 8px 8px;
        padding: 15px;
        color: #333333;
    }

    /* Metric Styling */
    [data-testid="stMetricValue"] {
        font-size: 2rem;
        font-weight: 700;
        color: #E90052;
    }
    
    [data-testid="stMetricLabel"] {
        font-size: 1rem;
        color: #666666;
        font-weight: 500;
    }
    
    /* Section Headers */
    .section-header {
        color: #E90052;
        font-size: 1.8rem;
        font-weight: 700;
        margin-top: 2rem;
        margin-bottom: 1rem;
        border-bottom: 3px solid #FF8C00;
        padding-bottom: 0.5rem;
    }
    
    /* Tabs Styling */
    .stTabs [data-baseweb="tab-list"] {
        gap: 8px;
        background-color: #FFFFFF;
        padding: 0.5rem;
        border-radius: 10px;
    }
    
    .stTabs [data-baseweb="tab"] {
        height: 50px;
        background-color: #F9F9F9;
        border-radius: 8px;
        color: #333333;
        font-weight: 600;
        border: 2px solid transparent;
    }
    
    .stTabs [aria-selected="true"] {
        background-color: #FF8C00 !important;
        color: #FFFFFF !important;
        border: 2px solid #E90052;
    }
    
    /* Progress Bar */
    .stProgress > div > div > div > div {
        background: linear-gradient(90deg, #008080 0%, #FF8C00 100%);
    }
    
    /* Buttons */
    .stButton > button {
        background: linear-gradient(135deg, #E90052 0%, #FF8C00 100%);
        color: white;
        border: none;
        border-radius: 8px;
        padding: 0.75rem 2rem;
        font-size: 1.1rem;
        font-weight: 600;
        box-shadow: 0 4px 6px rgba(233, 0, 82, 0.3);
        transition: all 0.3s ease;
    }
    
    .stButton > button:hover {
        box-shadow: 0 6px 12px rgba(233, 0, 82, 0.4);
        transform: translateY(-2px);
    }
    
    /* Disclaimer styling */
    .disclaimer-box {
        background-color: #FFF5E6;
        border: 2px solid #FF8C00;
        border-radius: 10px;
        padding: 1.5rem;
        margin-top: 3rem;
    }
    
    /* Typography */
    h1, h2, h3 {
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
    }
    
    p, li {
        color: #333333;
        line-height: 1.6;
    }
    </style>
    """, unsafe_allow_html=True)

DISCLAIMER = """
<div class="disclaimer-box">
<h4 style="color: #FF8C00; margin-top: 0;">⚠️ ACADEMIC DISCLAIMER</h4>
<p style="margin-bottom: 0;">This system is a decision-support prototype designed for population-level risk analysis. 
Predictions are based on historical probability patterns and <strong>do not</strong> constitute a medical diagnosis. 
Results should be used as a second-opinion screening tool only.</p>
</div>
"""

# ==========================================
# 2. DATA & MODEL LOADING (HYBRID)
# ==========================================

# --- Mock Classes for standalone running ---
class MockModel(BaseEstimator, ClassifierMixin):
    def __init__(self, classes, prob_mode=False):
        self.classes_ = classes
        self.prob_mode = prob_mode
    def predict(self, X):
        return np.random.choice(list(self.classes_.keys()), size=len(X))
    def predict_proba(self, X):
        # Generate random probabilities that sum to 1
        probs = np.random.dirichlet(np.ones(len(self.classes_)), size=1)
        return probs

@st.cache_resource
def load_resources():
    """
    Tries to load real models. If files are missing, generates synthetic data
    so the UI can still be tested.
    """
    
    # MAPPINGS
    cat_mapping = {
        0: 'Lower Limb', 1: 'Minor / Other', 2: 'Severe Knee', 
        3: 'Soft Tissue', 4: 'Upper Body'
    }
    sev_mapping = {0: 'Low', 1: 'Medium', 2: 'High'}
    
    # Check if files exist (Adjust paths as needed)
    has_files = os.path.exists('models/category_model.pkl')
    
    if has_files:
        import joblib
        model_cat = joblib.load('models/category_model.pkl')
        model_sev = joblib.load('models/severity_model.pkl')
        df = pd.read_csv('data/analytics_dataset.csv')
        # Load columns structure
        df_cols = pd.read_csv('data/model_dataset_severity_encoded.csv', nrows=0)
        drop_targets = ['TARGET_INJURY_SEVERITY', 'INJURY_SEVERITY', 'TARGET_INJURY_CATEGORY', 'INJURY_CATEGORY']
        model_columns = df_cols.drop(columns=[c for c in drop_targets if c in df_cols]).columns.tolist()
        
    else:
        # --- GENERATE MOCK DATA ---
        # Mock Models
        model_cat = MockModel(cat_mapping, prob_mode=True)
        model_sev = MockModel(sev_mapping, prob_mode=False)
        
        # Mock Player Database
        names = ["Bukayo Saka", "Kevin De Bruyne", "Mohamed Salah", "Declan Rice", "Marcus Rashford", "Erling Haaland"]
        positions = ["Winger", "Central Midfield", "Winger", "Central Midfield", "Winger", "Striker"]
        df = pd.DataFrame({
            'NAME': names,
            'AGE': np.random.randint(19, 34, size=len(names)),
            'POSITION': positions,
            'SEASON': ['Winter'] * len(names)
        })
        
        # Mock Model Columns (One-Hot Encoded structure)
        model_columns = ['AGE'] + [f'POSITION_{p}' for p in positions] + ['SEASON_Winter', 'SEASON_Spring', 'SEASON_Autumn']

    df = df.dropna(subset=['NAME', 'AGE', 'POSITION', 'SEASON'])
    players = sorted(df['NAME'].unique().tolist())

    return model_cat, model_sev, df, players, model_columns, cat_mapping, sev_mapping

# Load Resources
model_cat, model_sev, df_analytics, unique_players, model_columns, cat_mapping, sev_mapping = load_resources()

# ==========================================
# 3. ADVANCED LOGIC ENGINE
# ==========================================

def prepare_input_vector(age, position, season):
    # Initialize 0-vector for all known model columns
    X_dict = {col: 0 for col in model_columns}
    
    # Numerical
    if 'AGE' in X_dict:
        X_dict['AGE'] = age
    
    # Categorical handling
    def get_age_group(a):
        if a < 23: return "Young"
        elif a <= 28: return "Prime"
        return "Veteran"

    age_col = f"AGE_GROUP_{get_age_group(age)}"
    pos_col = f"POSITION_{position}"
    seas_col = f"SEASON_{season}"
    
    for col in [age_col, pos_col, seas_col]:
        if col in X_dict:
            X_dict[col] = 1
            
    return pd.DataFrame([X_dict])

def get_detailed_risk_profile(age, position, season, severity):
    """
    Returns a dictionary of deep analytical insights based on sports science literature.
    """
    # --- 1. AGE PROFILE (Biological & Physiological Context) ---
    if age < 22:
        age_title = "**Young Players (Under 22) – 'Skeletal Maturation Phase'**"
        age_mechanism = (
            "**Mechanism:** Rapid skeletal growth often outpaces muscular adaptation, leading to temporary "
            "flexibility deficits and 'tight' posterior chains. The growth plates (apophyses) at the knee and "
            "heel are not yet fully fused, making them structural weak points under high tension."
        )
        age_risk = (
            "**Key Risk:** High susceptibility to traction apophysitis (e.g., Osgood-Schlatter disease) and "
            "non-contact ligament injuries due to temporary declines in neuromuscular coordination during growth spurts."
        )
        age_image = "osgood_schlatter"
    elif age <= 29:
        age_title = "**Prime Players (22–29) – 'Peak Output Zone'**"
        age_mechanism = (
            "**Mechanism:** These athletes possess maximal neuromuscular efficiency and power output, allowing them to "
            "generate massive forces. However, this ability to produce extreme force (torque) places the muscle-tendon "
            "units under near-maximal tension during sprinting and shooting."
        )
        age_risk = (
            "**Key Risk:** 'High-Horsepower' injuries, specifically Grade 2+ tears in the Hamstrings and Rectus Femoris, "
            "which occur when the muscle force exceeds the tendon's tensile strength during eccentric contractions."
        )
        age_image = "hamstring"
    else:
        age_title = "**Veteran Players (30+) – 'Tissue Elasticity Decline'**"
        age_mechanism = (
            "**Mechanism:** As collagen turnover slows, tendons (specifically the Achilles and Patellar) lose compliance "
            "and increase in stiffness, reducing their ability to store and release energy efficiently. Furthermore, "
            "recovery from micro-trauma takes 30-40% longer, meaning 'standard' training loads can accumulate into "
            "chronic fatigue faster."
        )
        age_risk = (
            "**Key Risk:** Degenerative tendinopathies (Achilles/Patellar) and recurrent calf strains (Soleus/Gastrocnemius) "
            "due to the tissue's reduced capacity to absorb shock and vibration."
        )
        age_image = "achilles"

    # --- 2. POSITIONAL LOAD (Biomechanical & Tactical Context) ---
    pos_data = {
        "Winger": {
            "title": "**Wingers & Wide Forwards**",
            "mechanism": (
                "**Mechanism:** This role requires the highest volume of High-Speed Running (HSR > 5.5 m/s) and frequent "
                "'braking' maneuvers. The hamstring is most vulnerable during the 'late swing phase' of sprinting, where "
                "it must eccentrically contract to decelerate the lower leg before foot strike."
            ),
            "risk": (
                "**Key Risk:** Distal Biceps Femoris tears from sprinting and Ankle Syndesmosis (High Ankle Sprains) from "
                "cutting inside at high velocity against defensive blocks."
            )
        },
        "Central Midfield": {
            "title": "**Central Midfielders (Box-to-Box)**",
            "mechanism": (
                "**Mechanism:** Characterized by high-volume endurance (11km+ per game) combined with constant multi-directional "
                "changing of direction (360° turns). This creates a 'grinding' load on the pelvic girdle and requires constant "
                "stabilization from the adductor complex."
            ),
            "risk": (
                "**Key Risk:** Chronic groin pain (Osteitis Pubis) and sports hernia due to pelvic instability, alongside "
                "overuse stress fractures in the metatarsals from high mileage."
            )
        },
        "Full Back": {
            "title": "**Full Backs / Wing Backs**",
            "mechanism": (
                "**Mechanism:** A hybrid demand of high aerobic capacity and Repeated Sprint Ability (RSA). They perform long "
                "recovery runs (tracking back) immediately followed by explosive overlapping runs, causing rapid fluctuation in "
                "heart rate and accumulating metabolic byproducts (lactate) that impair muscle coordination."
            ),
            "risk": (
                "**Key Risk:** Adductor Longus strains from cross-body defensive movements and Rectus Femoris fatigue from "
                "repetitive acceleration/deceleration cycles."
            )
        },
        "Defender": {
            "title": "**Defenders (Center Backs)**",
            "mechanism": (
                "**Mechanism:** Movement is often reactionary rather than proactive, involving sudden pivots, aerial duels, and "
                "blocking shots. Landing from headers involves high Ground Reaction Forces (GRF), and blocking shots places the "
                "knee in vulnerable valgus positions."
            ),
            "risk": (
                "**Key Risk:** ACL/MCL injuries from 'valgus collapse' (knee caving inward) during landing or pivoting, and "
                "impact trauma (contusions/concussions) from aerial challenges."
            )
        },
        "Striker": {
            "title": "**Strikers**",
            "mechanism": (
                "**Mechanism:** Relies on 'zero-to-hundred' explosive bursts from static positions to beat the offside trap. "
                "This requires massive concentric drive from the calf complex. Additionally, shooting mechanics place immense "
                "hyperextension loads on the kicking leg's hip flexors."
            ),
            "risk": (
                "**Key Risk:** 'Tennis Leg' (medial gastrocnemius tear) from explosive take-offs and hip flexor strains from "
                "repetitive shooting practice."
            )
        }
    }
    
    pos_info = pos_data.get(position, {
        "title": "**General Position**",
        "mechanism": "**Mechanism:** Balanced aerobic and anaerobic demands with varied movement patterns.",
        "risk": "**Key Risk:** General overuse and acute injury risks based on training load."
    })

    # --- 3. SEASONAL FACTORS (Environmental & Schedule Context) ---
    if season == "Winter":
        seas_title = "**Winter – 'The Congestion Phase'**"
        seas_mechanism = (
            "**Mechanism:** Fixture congestion (e.g., 3 games in 7 days) makes full glycogen replenishment physiologically "
            "impossible (needs ~72 hours). Additionally, colder ambient temperatures reduce muscle viscosity (making them "
            "stiffer), and softer, wet pitches increase the energy cost of running by up to 20%."
        )
        seas_risk = (
            "**Key Risk:** Fatigue-induced soft tissue strains (the muscle runs out of fuel and fails) and groin strains "
            "from slipping on unstable, wet surfaces."
        )
    elif season == "Pre-Season" or season == "Autumn":
        seas_title = "**Pre-Season / Autumn – 'The Spike Phase'**"
        seas_mechanism = (
            "**Mechanism:** The transition from off-season rest to high-intensity training often violates the "
            "'Acute:Chronic Workload Ratio.' If acute load (this week) is >1.5x the chronic load (last 4 weeks), "
            "tissues fail because they haven't conditioned to the stress yet."
        )
        seas_risk = (
            "**Key Risk:** 'Training Error' injuries—Shin Splints (MTSS) and stress fractures caused by a sudden "
            "increase in volume on often harder, dry summer pitches."
        )
    else: 
        seas_title = "**Spring / End of Season – 'The Burnout Phase'**"
        seas_mechanism = (
            "**Mechanism:** Cumulative mental and Central Nervous System (CNS) fatigue sets in after 30+ matches. "
            "Neural fatigue slows down signal transmission to muscles, impairing proprioception (balance) and reaction "
            "times (the brain realizes it needs to protect the ankle too late)."
        )
        seas_risk = (
            "**Key Risk:** Severe ligament ruptures (ACL/Ankle) due to 'lapse in concentration' or poor landing "
            "mechanics caused by neural fatigue, rather than lack of fitness."
        )

    return {
        "age_title": age_title,
        "age_mechanism": age_mechanism,
        "age_risk": age_risk,
        "age_image": age_image,
        "pos_title": pos_info["title"],
        "pos_mechanism": pos_info["mechanism"],
        "pos_risk": pos_info["risk"],
        "seas_title": seas_title,
        "seas_mechanism": seas_mechanism,
        "seas_risk": seas_risk
    }

def get_advanced_protocols(injury_type, severity, position):
    """
    Returns structured, tiered prevention protocols with scientific rationale
    and DIRECT YouTube video links.
    """
    protocols = {
        "Gym/Strength": {
            "exercises": [],
            "rationale": []
        },
        "Field/Load": {
            "protocols": [],
            "rationale": []
        },
        "Clinical": {
            "tests": [],
            "thresholds": []
        }
    }

    # ==========================================================
    # SOFT TISSUE / LOWER LIMB
    # ==========================================================
    if injury_type in ["Soft Tissue", "Lower Limb"]:

        protocols["Gym/Strength"]["exercises"].append({
            "name": "Nordic Hamstring Curls & Copenhagen Adductor Planks",
            "type": "Eccentric Lengthening",
            "videos": [
                {
                    "title": "Nordic Hamstring Curl Guide (Physiotutors)",
                    "url": "https://www.youtube.com/watch?v=3-4pKUhkzoQ"  # Direct Watch Link
                },
                {
                    "title": "Copenhagen Plank Guide (Physiotutors)",
                    "url": "https://www.youtube.com/watch?v=lBIcQzr-cQs"  # Direct Watch Link
                }
            ]
        })

        protocols["Gym/Strength"]["rationale"].append(
            "**Scientific Rationale:** Most soft-tissue injuries occur during eccentric loading. "
            "Nordic curls and Copenhagen planks increase fascicle length and tensile tolerance, "
            "significantly reducing hamstring and groin injury rates in footballers."
        )

        protocols["Gym/Strength"]["exercises"].append({
            "name": "Seated Soleus Raises & Isometric Calf Holds",
            "type": "Achilles & Calf Load Tolerance",
            "videos": [
                {
                    "title": "Seated Soleus Calf Raise (E3 Rehab)",
                    "url": "https://www.youtube.com/watch?v=uJ7QH7pExh0"
                }
            ]
        })

        protocols["Gym/Strength"]["rationale"].append(
            "**Scientific Rationale:** The soleus absorbs high ground reaction forces during running. "
            "Targeted bent-knee calf loading protects the Achilles tendon and reduces overuse injuries."
        )

    # ==========================================================
    # SEVERE KNEE / ACL
    # ==========================================================
    elif injury_type == "Severe Knee":

        protocols["Gym/Strength"]["exercises"].append({
            "name": "Neuromuscular & Proprioceptive Training",
            "type": "ACL Injury Prevention",
            "videos": [
                {
                    "title": "FIFA 11+ Injury Prevention Program (E3 Rehab)",
                    "url": "https://www.youtube.com/watch?v=X5YyunLZzBc"
                }
            ]
        })

        protocols["Gym/Strength"]["rationale"].append(
            "**Scientific Rationale:** ACL injuries often result from valgus collapse and poor landing mechanics. "
            "Neuromuscular training improves joint awareness, hip control, and knee alignment."
        )

    # ==========================================================
    # UPPER BODY
    # ==========================================================
    elif injury_type == "Upper Body":

        protocols["Gym/Strength"]["exercises"].append({
            "name": "Rotator Cuff & Neck Isometric Strengthening",
            "type": "Impact & Contact Protection",
            "videos": [
                {
                    "title": "Rotator Cuff Strengthening (AskDoctorJo)",
                    "url": "https://www.youtube.com/watch?v=6u8QpNmQy_g"
                }
            ]
        })

        protocols["Gym/Strength"]["rationale"].append(
            "**Scientific Rationale:** Strong posterior shoulder and neck musculature improves force dissipation "
            "during falls and aerial contact, reducing shoulder and concussion risk."
        )

    # ==========================================================
    # FIELD & LOAD MANAGEMENT (GLOBAL)
    # ==========================================================
    protocols["Field/Load"]["protocols"].append(
        "**Acute:Chronic Workload Ratio (ACWR):** Maintain weekly load between 0.8–1.3× chronic average."
    )

    protocols["Field/Load"]["rationale"].append(
        "**Evidence:** Injury risk increases exponentially when ACWR exceeds 1.5. "
        "Gradual load progression is the single most effective injury prevention strategy."
    )

    # ==========================================================
    # POSITIONAL MODIFIERS
    # ==========================================================
    if position in ["Winger", "Full Back"]:
        protocols["Field/Load"]["protocols"].append(
            "**High-Speed Running Management:** Cap sprint volume but maintain weekly max-velocity exposure."
        )

    if position == "Central Midfield":
        protocols["Field/Load"]["protocols"].append(
            "**Deceleration Control:** Reduce high-frequency cutting drills during fatigue phases."
        )

    # ==========================================================
    # CLINICAL GATES
    # ==========================================================
    protocols["Clinical"]["tests"].append({
        "name": "Daily Wellness & Soreness Screening",
        "method": "Subjective soreness, sleep, fatigue scoring pre-session",
        "for": "All Players"
    })

    protocols["Clinical"]["thresholds"].append(
        "**Threshold:** Any metric declining >20% from baseline requires training modification or medical review."
    )

    return protocols

# ==========================================
# 4. SESSION STATE MANAGEMENT
# ==========================================
if 'analysis_mode' not in st.session_state:
    st.session_state.analysis_mode = "Player Search (Historical)"
if 'sim_age' not in st.session_state: st.session_state.sim_age = 24
if 'sim_pos' not in st.session_state: st.session_state.sim_pos = "Central Midfield"
if 'sim_season' not in st.session_state: st.session_state.sim_season = "Winter"
if 'trigger_simulation' not in st.session_state: st.session_state.trigger_simulation = False
if 'auto_run_analysis' not in st.session_state: st.session_state.auto_run_analysis = False

def switch_to_simulation(age, pos, season):
    """Prepare simulation parameters and trigger mode switch"""
    st.session_state.sim_age = int(age)
    st.session_state.sim_pos = pos
    st.session_state.sim_season = season
    st.session_state.trigger_simulation = True
    st.session_state.auto_run_analysis = True

def on_mode_change():
    """Callback for mode selection"""
    st.session_state.trigger_simulation = False
    st.session_state.auto_run_analysis = False

# ==========================================
# 5. UI IMPLEMENTATION
# ==========================================

# Handle mode switching before rendering sidebar
if st.session_state.trigger_simulation:
    st.session_state.analysis_mode = "Scenario Simulation (Manual)"
    st.session_state.trigger_simulation = False

# Sidebar
with st.sidebar:
    st.markdown("### ⚙️ Configuration")
    st.markdown("---")
    
    modes = ["Player Search (Historical)", "Scenario Simulation (Manual)"]
    default_index = modes.index(st.session_state.analysis_mode) if st.session_state.analysis_mode in modes else 0
    
    selected_mode = st.radio(
        "**Analysis Mode**",
        modes,
        index=default_index,
        on_change=on_mode_change,
        key="mode_selector"
    )
    
    # Update the analysis mode based on selection
    st.session_state.analysis_mode = selected_mode
    
    st.markdown("---")
    st.info("💡 **Tip:** Use 'Player Search' to load baseline stats, then tweak them in 'Simulation'.")
    
    st.markdown("---")
    st.markdown("### 📊 About")
    st.markdown("""
    This tool combines:
    - **Machine Learning** models
    - **Sports Science** research
    - **Medical** best practices
    
    To provide evidence-based injury risk assessments.
    """)

# Hero Section
st.markdown("""
<div class="hero-container">
    <h1 class="hero-title">⚕️ Premier League Injury Risk Profiler</h1>
    <p class="hero-subtitle">Advanced AI-Powered Risk Assessment & Prevention System</p>
</div>
""", unsafe_allow_html=True)

# --- MODE 1: SEARCH ---
if st.session_state.analysis_mode == "Player Search (Historical)":
    st.markdown("### 🔎 Player Database Search")
    st.markdown("Select a player from our database to view their injury risk profile based on historical data.")
    
    player = st.selectbox("Select Player", unique_players, index=None, placeholder="🔍 Type to search...")

    if player:
        row = df_analytics[df_analytics['NAME'] == player].iloc[-1]
        
        st.markdown("---")
        
        # Player Info Card
        st.markdown('<div class="custom-card">', unsafe_allow_html=True)
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("👤 Player", player.split()[0])
        c2.metric("🎂 Age", int(row['AGE']))
        c3.metric("⚽ Position", row['POSITION'])
        c4.metric("📅 Season", row['SEASON'])
        st.markdown('</div>', unsafe_allow_html=True)
        
        st.markdown(f"**📈 Historical Context:** Analysis based on {player}'s performance metrics and injury history.")
        
        st.markdown("")
        if st.button("🧪 Analyze Risk in Simulation", type="primary", use_container_width=True):
            switch_to_simulation(row['AGE'], row['POSITION'], row['SEASON'])
            st.rerun()

# --- MODE 2: SIMULATION ---
else:
    st.markdown("### 🧪 Scenario Simulation")
    st.markdown("Customize player parameters to generate a personalized injury risk assessment.")
    
    # Dynamic Dropdowns
    avail_pos = sorted(list(set([c.replace("POSITION_", "") for c in model_columns if "POSITION_" in c] + ["Central Midfield", "Winger", "Defender", "Striker", "Full Back"])))
    avail_seas = sorted(list(set([c.replace("SEASON_", "") for c in model_columns if "SEASON_" in c] + ["Winter", "Spring", "Autumn"])))

    # Input Form
    st.markdown('<div class="custom-card">', unsafe_allow_html=True)
    c1, c2, c3 = st.columns(3)
    with c1:
        selected_age = st.number_input("🎂 Age", 16, 40, st.session_state.sim_age)
    with c2:
        try:
            pos_index = avail_pos.index(st.session_state.sim_pos)
        except ValueError: pos_index = 0
        selected_position = st.selectbox("⚽ Position", avail_pos, index=pos_index)
    with c3:
        try:
            seas_index = avail_seas.index(st.session_state.sim_season)
        except ValueError: seas_index = 0
        selected_season = st.selectbox("📅 Season", avail_seas, index=seas_index)
    st.markdown('</div>', unsafe_allow_html=True)

    st.markdown("")
    
    # Auto-run analysis if triggered from player search
    run_analysis = False
    if st.button("Generate Risk Assessment", type="primary", use_container_width=True):
        run_analysis = True
        st.session_state.auto_run_analysis = False
    
    # Or auto-run if coming from player search
    if st.session_state.auto_run_analysis:
        run_analysis = True
        st.session_state.auto_run_analysis = False
        st.info("📊 Auto-generating risk analysis for selected player...")
    
    if run_analysis:
        
        with st.spinner("🔄 Running Inference Models..."):
            # 1. Prepare Data
            X = prepare_input_vector(selected_age, selected_position, selected_season)

            # 2. Predict
            sev_pred = model_sev.predict(X)[0]
            sev_label = sev_mapping.get(sev_pred, "Medium") 
            
            probs = model_cat.predict_proba(X)[0]
            
            # 3. Process Results
            prob_df = pd.DataFrame({
                "Injury Category": list(cat_mapping.values()),
                "Probability": probs
            }).sort_values("Probability", ascending=False)
            
            top_cat = prob_df.iloc[0]['Injury Category']
            top_prob = prob_df.iloc[0]['Probability']
            
            # 4. Fetch Deep Insights
            risk_data = get_detailed_risk_profile(selected_age, selected_position, selected_season, sev_label)
            prevention_data = get_advanced_protocols(top_cat, sev_label, selected_position)

        # ================= RESULTS DASHBOARD =================
        st.markdown("---")
        st.markdown('<h2 class="section-header">📊 Comprehensive Risk Analysis</h2>', unsafe_allow_html=True)
        
        # --- TOP LEVEL SUMMARY ---
        st.markdown('<div class="custom-card">', unsafe_allow_html=True)
        k1, k2, k3 = st.columns([2, 1, 1])
        with k1:
            st.markdown(f"### 🎯 Primary Risk: {top_cat}")
            st.markdown(f"**Predicted Severity:** {sev_label} Impact")
            sev_score = {"Low": 0.30, "Medium": 0.60, "High": 0.90}
            st.progress(sev_score.get(sev_label, 0.50))
            
        with k2:
            st.metric("📈 Risk Confidence", f"{top_prob:.1%}")
        with k3:
            rtp = "~2-4 Weeks" if sev_label == "Medium" else ("<1 Week" if sev_label == "Low" else "4+ Weeks")
            st.metric("⏱️ Est. Return to Play", rtp)
        st.markdown('</div>', unsafe_allow_html=True)

        # --- SECTION A: KEY RISK DRIVERS (FIXED) ---
        st.markdown("")
        st.markdown('<h2 class="section-header">🧠 Key Physiological & Environmental Drivers</h2>', unsafe_allow_html=True)
        
        c_driver1, c_driver2 = st.columns(2)
        
        with c_driver1:
            # DIRECT EXPANDER (No Wrapper)
            with st.expander("👤 **Biological & Physiological Profile (Age Factors)**", expanded=True):
                st.markdown(risk_data['age_title'])
                st.markdown(risk_data['age_mechanism'])
                st.markdown("")
                st.markdown(risk_data['age_risk'])
            
            # DIRECT EXPANDER (No Wrapper)
            with st.expander("⚡ **Biomechanical & Tactical Load (Positional Factors)**", expanded=True):
                st.markdown(risk_data['pos_title'])
                st.markdown(risk_data['pos_mechanism'])
                st.markdown("")
                st.markdown(risk_data['pos_risk'])
                
        with c_driver2:
            # DIRECT EXPANDER (No Wrapper)
            with st.expander("🌦️ **Environmental & Schedule Context (Seasonal Factors)**", expanded=True):
                st.markdown(risk_data['seas_title'])
                st.markdown(risk_data['seas_mechanism'])
                st.markdown("")
                st.markdown(risk_data['seas_risk'])
            
            # DIRECT EXPANDER (No Wrapper)
            with st.expander("📉 **Severity Forecast Logic**", expanded=True):
                severity_explanation = (
                    "structural damage (grade 2+ tear) requiring medical intervention and likely 4+ weeks recovery." if sev_label == "High" 
                    else ("moderate tissue disruption (grade 1+ strain) with 2-4 weeks expected recovery." if sev_label == "Medium"
                          else "minor functional overreaching or grade 1 strain with <1 week recovery expected.")
                )
                st.info(f"The model predicts a **{sev_label}** severity. This implies {severity_explanation}")

        # --- SECTION B: PREVENTION ---
        st.markdown("")
        st.markdown('<h2 class="section-header">🛡️ Preventive Measures & Risk Mitigation</h2>', unsafe_allow_html=True)
        
        tab1, tab2, tab3 = st.tabs(["🏋️ Gym & Rehab Protocols", "⚡ Field & Load Management", "🩺 Clinical & Medical Gates"])
        
        with tab1:
            st.markdown("### Strength & Conditioning Interventions")
            st.markdown("**Focus:** Structural adaptation and tissue tolerance")
            st.markdown("")
            
            for i, exercise in enumerate(prevention_data["Gym/Strength"]["exercises"]):
                st.markdown('<div class="prevention-card">', unsafe_allow_html=True)
                st.markdown(f"#### 💪 Intervention {i+1}: {exercise['type']}")
                st.success(f"**Exercise:** {exercise['name']}")
                
                # Display rationale if available
                if i < len(prevention_data["Gym/Strength"]["rationale"]):
                    st.markdown(prevention_data["Gym/Strength"]["rationale"][i])
                
                # Display videos (Restored to Embedded Player)
                if exercise.get('videos'):
                    st.markdown("##### 🎥 Exercise Demonstrations")
                    for video in exercise['videos']:
                        # Display the title
                        st.markdown(f"**{video['title']}**")
                        # Play video directly on page
                        st.video(video['url'])
            
            if not prevention_data["Gym/Strength"]["exercises"]:
                st.info("Standard strength and conditioning protocols apply.")

        with tab2:
            st.markdown("### Load Management & GPS Monitoring")
            st.markdown("**Focus:** Managing fatigue and mechanical stress")
            st.markdown("")
            
            # Display Global Rule First
            st.markdown('<div class="prevention-card">', unsafe_allow_html=True)
            st.markdown("#### 📊 Global Rule: Acute:Chronic Workload Ratio")
            for i, protocol in enumerate(prevention_data["Field/Load"]["protocols"][:2]):
                if "ACWR" in protocol or "Golden Rule" in protocol:
                    st.warning(protocol)
            
            # Visualization of ACWR
            st.markdown("##### ACWR Safety Zones")
            acwr_data = pd.DataFrame({
                'Ratio': ['0.5-0.8\nUnderload', '0.8-1.3\nSweet Spot', '1.3-1.5\nCaution', '>1.5\nDanger'],
                'Risk Level': [40, 10, 60, 180]
            })
            st.bar_chart(acwr_data.set_index('Ratio'), color="#FF8C00")
            st.caption("*Relative injury risk by workload ratio (10 = baseline)*")
            st.markdown('</div>', unsafe_allow_html=True)
            
            # Display remaining protocols
            st.markdown("#### Position & Injury-Specific Modifications")
            for protocol in prevention_data["Field/Load"]["protocols"][2:]:
                st.info(f"✓ {protocol}")
            
            # Display rationale
            if len(prevention_data["Field/Load"]["rationale"]) > 1:
                with st.expander("📖 View Detailed Rationale"):
                    for rationale in prevention_data["Field/Load"]["rationale"][1:]:
                        st.markdown(f"• {rationale}")
            
            # Tapering Strategy
            st.markdown('<div class="prevention-card">', unsafe_allow_html=True)
            st.markdown("#### Recommended Weekly Tapering Strategy")
            chart_data = pd.DataFrame({
                'Day': ['M-4', 'M-3', 'M-2', 'M-1', 'Match'],
                'Load (AU)': [60, 80, 40, 20, 100]
            })
            st.bar_chart(chart_data.set_index('Day'), color="#008080")
            st.caption("*Arbitrary Units (AU) - typical progressive taper before match day*")
            st.markdown('</div>', unsafe_allow_html=True)

        with tab3:
            st.markdown("### Clinical Monitoring & Screening Gates")
            st.markdown("**Focus:** Daily screening to catch problems before they escalate")
            st.markdown("")
            
            if prevention_data["Clinical"]["tests"]:
                for i, test in enumerate(prevention_data["Clinical"]["tests"]):
                    st.markdown('<div class="prevention-card">', unsafe_allow_html=True)
                    st.markdown(f"#### 🩺 Gate {i+1}: {test['name']}")
                    st.info(f"**For:** {test['for']}")
                    st.markdown(f"**Protocol:** {test['method']}")
                    
                    # Display threshold
                    if i < len(prevention_data["Clinical"]["thresholds"]):
                        st.markdown(prevention_data["Clinical"]["thresholds"][i])
                    st.markdown('</div>', unsafe_allow_html=True)
                
                # Severity Warning
                if sev_label == "High":
                    st.error("⚠️ **HIGH SEVERITY ALERT:** Daily pre-training screening is MANDATORY before any field activity.")
            else:
                st.markdown('<div class="prevention-card">', unsafe_allow_html=True)
                st.markdown("**Standard Protocol:** Daily wellness questionnaires monitoring:")
                st.markdown("""
                - Sleep quality (hours + subjective rating)
                - Muscle soreness (scale 1-10)
                - Mood/motivation (scale 1-10)
                - Previous day's training load perception
                """)
                st.caption("Any score declining >20% from baseline triggers medical review.")
                st.markdown('</div>', unsafe_allow_html=True)

st.markdown(DISCLAIMER, unsafe_allow_html=True)