# ⚕️ Premier League Injury Analytics & Risk Profiler

An advanced AI-powered decision support system designed to assess injury risks in professional football (soccer) players. This application combines machine learning concepts with sports science literature to provide detailed risk profiles, recovery estimates, and prevention protocols.

## 🚀 Features

* **Hybrid Data Engine:**
    * **Historical Mode:** Search for existing players to view baseline risk stats.
    * **Simulation Mode:** Manually tweak parameters (Age, Position, Season) to run "What-If" scenarios.
* **Deep Physiological Insights:** Generates risk context based on biological factors (skeletal maturation vs. tissue elasticity), tactical demands, and environmental conditions.
* **Video-Guided Prevention:** Provides specific strength and conditioning protocols (Nordic Curls, Copenhagen Planks, etc.) with embedded YouTube demonstrations.
* **Workload Management:** Visualizes Acute:Chronic Workload Ratios (ACWR) and tapering strategies.
* **Standalone Capability:** Includes a "Mock Mode" that generates synthetic data and models if real trained model files (`.pkl`) are not present, ensuring the app runs immediately after cloning.

## 🛠️ Installation

1.  **Clone the repository (or download the files):**
    ```bash
    git clone <repository-url>
    cd <repository-folder>
    ```

2.  **Create a virtual environment (Recommended):**
    ```bash
    # Windows
    python -m venv venv
    venv\Scripts\activate

    # Mac/Linux
    python3 -m venv venv
    source venv/bin/activate
    ```

3.  **Install dependencies:**
    ```bash
    pip install -r requirements.txt
    ```

## ▶️ Usage

Run the Streamlit application:

```bash
streamlit run app4.py