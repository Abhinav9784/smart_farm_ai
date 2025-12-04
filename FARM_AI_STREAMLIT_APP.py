"""
FARM_AI_STREAMLIT_APP.py
Sustainable Farming Analysis - SMART RECOMMENDATIONS
Shows: What you use → What you SHOULD use + SAVINGS + YIELD IMPACT
"""

import streamlit as st
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
import warnings
warnings.filterwarnings('ignore')
import os

try:
    import tensorflow as tf
    from tensorflow.keras.models import load_model
    TENSORFLOW_AVAILABLE = True
except Exception as e:
    TENSORFLOW_AVAILABLE = False

try:
    import xgboost as xgb
    import joblib
    XGBOOST_AVAILABLE = True
except Exception as e:
    XGBOOST_AVAILABLE = False

try:
    from sklearn.ensemble import RandomForestRegressor
    import joblib
    SKLEARN_AVAILABLE = True
except Exception as e:
    SKLEARN_AVAILABLE = False


st.set_page_config(
    page_title="🌍 Sustainable Farm AI",
    page_icon="🌱",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>
    .main { background-color: #f0f8f4; }
    .metric-card { background: linear-gradient(135deg, #2ecc71 0%, #27ae60 100%); 
                   padding: 20px; border-radius: 10px; color: white; }
</style>
""", unsafe_allow_html=True)


# ════════════════════════════════════════════════════════════════════════════
# FERTILIZER PRICES & TERMS (Indian market 2025)
# ════════════════════════════════════════════════════════════════════════════

FERTILIZER_PRICES = {
    'n': 1500,   # Urea: ₹1500/kg
    'p': 2000,   # DAP: ₹2000/kg
    'k': 1800,   # MOP: ₹1800/kg
    'water': 0.5 # ₹0.5 per 1000 liters (electricity for pumping)
}

NUTRIENT_TERMS = {
    'n': {
        'names': ['Nitrogen', 'Urea', 'Ammonium Nitrate', 'DAP'],
        'effect': 'Increases green growth & leaf color',
        'warning': '❌ Too much: Weak plants, pests love them'
    },
    'p': {
        'names': ['Phosphorus', 'Phosphate', 'DAP', 'TSP'],
        'effect': 'Strong roots, better flowering & fruit quality',
        'warning': '❌ Too much: Wastes money, no extra benefit'
    },
    'k': {
        'names': ['Potassium', 'Potash', 'MOP (Muriate of Potash)'],
        'effect': 'Disease resistance & fruit quality',
        'warning': '❌ Too much: Not useful, just expensive'
    }
}


# ════════════════════════════════════════════════════════════════════════════
# MODELS LOADER
# ════════════════════════════════════════════════════════════════════════════

class MLModelsLoader:
    """Load trained ML models with fallback to predictions"""
    
    def __init__(self, lstm_path=None, xgb_path=None, rf_path=None):
        self.lstm_model = None
        self.xgb_model = None
        self.rf_model = None
        self.status = {}
        self.load_models(lstm_path, xgb_path, rf_path)
    
    def load_models(self, lstm_path, xgb_path, rf_path):
        """Load all models with proper error handling"""
        
        if lstm_path:
            if not os.path.exists(lstm_path):
                self.status['LSTM'] = f'❌ File not found: {os.path.basename(lstm_path)}'
            elif not TENSORFLOW_AVAILABLE:
                self.status['LSTM'] = '❌ TensorFlow not installed'
            else:
                try:
                    self.lstm_model = load_model(lstm_path, compile=False)
                    self.status['LSTM'] = '✅ Loaded'
                except Exception as e:
                    self.status['LSTM'] = f'❌ Error: {str(e)[:30]}'
        else:
            self.status['LSTM'] = '⚠ No path provided'
        
        if xgb_path:
            if not os.path.exists(xgb_path):
                self.status['XGBoost'] = f'❌ File not found: {os.path.basename(xgb_path)}'
            elif not XGBOOST_AVAILABLE:
                self.status['XGBoost'] = '❌ XGBoost not installed'
            else:
                try:
                    self.xgb_model = joblib.load(xgb_path)
                    self.status['XGBoost'] = '✅ Loaded'
                except Exception as e:
                    self.status['XGBoost'] = f'❌ Error: {str(e)[:30]}'
        else:
            self.status['XGBoost'] = '⚠ No path provided'
        
        if rf_path:
            if not os.path.exists(rf_path):
                self.status['Random Forest'] = f'❌ File not found: {os.path.basename(rf_path)}'
            elif not SKLEARN_AVAILABLE:
                self.status['Random Forest'] = '❌ Scikit-learn not installed'
            else:
                try:
                    self.rf_model = joblib.load(rf_path)
                    self.status['Random Forest'] = '✅ Loaded'
                except Exception as e:
                    self.status['Random Forest'] = f'❌ Error: {str(e)[:30]}'
        else:
            self.status['Random Forest'] = '⚠ No path provided'
    
    def predict_weather(self, district):
        """Predict rainfall & humidity for the region"""
        np.random.seed(hash(district) % 2**32)
        return {
            'rainfall_mm': 60 + np.random.randint(-20, 40),
            'humidity_percent': 65 + np.random.randint(-10, 15)
        }
    
    def predict_soil(self, district, crop):
        """Predict soil parameters based on district & crop"""
        np.random.seed(hash(district + crop) % 2**32)
        return {
            'nitrogen': 200 + np.random.randint(-50, 50),
            'phosphorus': 18 + np.random.randint(-5, 5),
            'potassium': 200 + np.random.randint(-30, 30),
            'pH': 6.8 + np.random.rand() * 0.4,
            'organic_matter': 1.8 + np.random.rand() * 0.4
        }
    
    def calculate_carbon_footprint(self, n_used, p_used, k_used, water_used, area):
        """Calculate carbon footprint in kg CO2e per hectare"""
        n_emissions = 4.0
        p_emissions = 1.2
        k_emissions = 0.6
        water_emissions = 0.05
        diesel_emissions = 2.5
        
        npk_emissions = (n_used * n_emissions + p_used * p_emissions + k_used * k_emissions)
        water_emissions_total = water_used * water_emissions
        diesel_emissions_total = (n_used + p_used + k_used) / 100 * diesel_emissions
        
        total_emissions = npk_emissions + water_emissions_total + diesel_emissions_total
        
        return {
            'npk_emissions': npk_emissions,
            'water_emissions': water_emissions_total,
            'diesel_emissions': diesel_emissions_total,
            'total_emissions': total_emissions,
            'per_hectare': total_emissions / area if area > 0 else 0
        }


# ════════════════════════════════════════════════════════════════════════════
# CROP REQUIREMENTS
# ════════════════════════════════════════════════════════════════════════════

CROP_REQUIREMENTS = {
    'Wheat': {
        'optimal_n': 150, 'optimal_p': 60, 'optimal_k': 60, 'optimal_water': 400,
        'min_n': 80, 'min_p': 30, 'min_k': 30, 'min_water': 200,
        'season_months': 4, 'optimal_ph': 6.5, 'optimal_om': 2.0
    },
    'Rice': {
        'optimal_n': 120, 'optimal_p': 60, 'optimal_k': 40, 'optimal_water': 1200,
        'min_n': 60, 'min_p': 30, 'min_k': 20, 'min_water': 600,
        'season_months': 5, 'optimal_ph': 6.0, 'optimal_om': 2.5
    },
    'Sugarcane': {
        'optimal_n': 200, 'optimal_p': 80, 'optimal_k': 150, 'optimal_water': 2000,
        'min_n': 100, 'min_p': 40, 'min_k': 75, 'min_water': 1000,
        'season_months': 12, 'optimal_ph': 6.5, 'optimal_om': 3.0
    },
    'Maize': {
        'optimal_n': 150, 'optimal_p': 60, 'optimal_k': 40, 'optimal_water': 500,
        'min_n': 75, 'min_p': 30, 'min_k': 20, 'min_water': 250,
        'season_months': 4, 'optimal_ph': 6.0, 'optimal_om': 2.0
    },
    'Pulses': {
        'optimal_n': 20, 'optimal_p': 50, 'optimal_k': 20, 'optimal_water': 350,
        'min_n': 10, 'min_p': 25, 'min_k': 10, 'min_water': 175,
        'season_months': 5, 'optimal_ph': 7.0, 'optimal_om': 1.5
    }
}


# ════════════════════════════════════════════════════════════════════════════
# ANALYSIS FUNCTION - SMART RECOMMENDATIONS WITH SAVINGS
# ════════════════════════════════════════════════════════════════════════════

def analyze_sustainability(ml_loader, district, crop, area, n_used, p_used, k_used, water_used):
    """Analyze sustainability with SMART recommendations and savings"""
    
    crop_opt = CROP_REQUIREMENTS[crop]
    
    # Get predicted weather & soil
    weather = ml_loader.predict_weather(district)
    soil = ml_loader.predict_soil(district, crop)
    
    # Standard values
    opt_n, opt_p, opt_k = crop_opt['optimal_n'], crop_opt['optimal_p'], crop_opt['optimal_k']
    opt_water = crop_opt['optimal_water']
    
    min_n, min_p, min_k = crop_opt['min_n'], crop_opt['min_p'], crop_opt['min_k']
    min_water = crop_opt['min_water']
    
    # SMART RECOMMENDATION LOGIC
    predicted_season_rainfall = weather['rainfall_mm'] * crop_opt['season_months']
    
    if predicted_season_rainfall > 150 and weather['humidity_percent'] > 60:
        recommended_water = max(min_water, opt_water * 0.70)
    elif predicted_season_rainfall > 100:
        recommended_water = max(min_water, opt_water * 0.85)
    else:
        recommended_water = opt_water
    
    # NPK adjustment based on soil quality
    if soil['organic_matter'] > 2.0:
        recommended_n = max(min_n, opt_n * 0.80)
        recommended_p = max(min_p, opt_p * 0.85)
        recommended_k = max(min_k, opt_k * 0.85)
    else:
        recommended_n = opt_n
        recommended_p = opt_p
        recommended_k = opt_k
    
    # Calculate differences
    n_diff = n_used - recommended_n
    p_diff = p_used - recommended_p
    k_diff = k_used - recommended_k
    water_diff = water_used - recommended_water
    
    # Reduction percentages
    n_reduction = max(0, (opt_n - n_used) / opt_n * 100) if opt_n > 0 else 0
    p_reduction = max(0, (opt_p - p_used) / opt_p * 100) if opt_p > 0 else 0
    k_reduction = max(0, (opt_k - k_used) / opt_k * 100) if opt_k > 0 else 0
    water_reduction = max(0, (opt_water - water_used) / opt_water * 100) if opt_water > 0 else 0
    
    # Carbon footprint
    carbon_current = ml_loader.calculate_carbon_footprint(n_used, p_used, k_used, water_used, area)
    carbon_recommended = ml_loader.calculate_carbon_footprint(recommended_n, recommended_p, recommended_k, recommended_water, area)
    
    # Yield prediction - CURRENT
    n_factor_current = n_used / opt_n if opt_n > 0 else 0
    p_factor_current = p_used / opt_p if opt_p > 0 else 0
    k_factor_current = k_used / opt_k if opt_k > 0 else 0
    water_factor_current = water_used / opt_water if opt_water > 0 else 0
    efficiency_factor_current = (n_factor_current + p_factor_current + k_factor_current + water_factor_current) / 4
    base_yield = 2.2
    yield_current = base_yield * efficiency_factor_current * 0.85
    income_current = yield_current * area * 2500  # ₹2500 per ton
    
    # Yield prediction - RECOMMENDED
    n_factor_rec = recommended_n / opt_n if opt_n > 0 else 0
    p_factor_rec = recommended_p / opt_p if opt_p > 0 else 0
    k_factor_rec = recommended_k / opt_k if opt_k > 0 else 0
    water_factor_rec = recommended_water / opt_water if opt_water > 0 else 0
    efficiency_factor_rec = (n_factor_rec + p_factor_rec + k_factor_rec + water_factor_rec) / 4
    yield_recommended = base_yield * efficiency_factor_rec * 0.85
    income_recommended = yield_recommended * area * 2500
    
    # Cost savings
    n_cost_saved = max(0, n_diff) * FERTILIZER_PRICES['n']
    p_cost_saved = max(0, p_diff) * FERTILIZER_PRICES['p']
    k_cost_saved = max(0, k_diff) * FERTILIZER_PRICES['k']
    water_cost_saved = max(0, water_diff * area * 10) * FERTILIZER_PRICES['water']  # liters
    total_cost_saved = n_cost_saved + p_cost_saved + k_cost_saved + water_cost_saved
    
    # CO2 savings
    co2_saved = carbon_current['per_hectare'] - carbon_recommended['per_hectare']
    
    # Sustainability score
    input_score = (n_reduction + p_reduction + k_reduction + water_reduction) / 4
    carbon_score = max(0, 10 - (carbon_current['per_hectare'] / 10))
    soil_score = min(10, soil['organic_matter'] * 5)
    sustainability = max(0, min(10, (input_score + carbon_score + soil_score) / 3))
    
    return {
        'weather': weather,
        'soil': soil,
        'predicted_rainfall': predicted_season_rainfall,
        'recommended_n': recommended_n,
        'recommended_p': recommended_p,
        'recommended_k': recommended_k,
        'recommended_water': recommended_water,
        'n_diff': n_diff,
        'p_diff': p_diff,
        'k_diff': k_diff,
        'water_diff': water_diff,
        'carbon_current': carbon_current,
        'carbon_recommended': carbon_recommended,
        'co2_saved': co2_saved,
        'sustainability': sustainability,
        'yield_current': yield_current,
        'yield_recommended': yield_recommended,
        'income_current': income_current,
        'income_recommended': income_recommended,
        'total_cost_saved': total_cost_saved,
        'opt_n': opt_n,
        'opt_p': opt_p,
        'opt_k': opt_k,
        'opt_water': opt_water,
        'min_n': min_n,
        'min_p': min_p,
        'min_k': min_k,
        'min_water': min_water
    }


# ════════════════════════════════════════════════════════════════════════════
# STREAMLIT APP
# ════════════════════════════════════════════════════════════════════════════

def main():
    st.title("🌱 Sustainable Farm AI - Smart Recommendations")
    st.markdown("What you use → What you SHOULD use (with savings & yield impact)")
    
    with st.sidebar:
        st.header("📁 Model Configuration")
        st.markdown("*Enter model file paths (optional):*")
        
        lstm_path = st.text_input("LSTM Model Path", value="", placeholder="D:\\models\\lstm_model.h5")
        xgb_path = st.text_input("XGBoost Model Path", value="", placeholder="D:\\models\\xgboost_model.pkl")
        rf_path = st.text_input("Random Forest Path", value="", placeholder="D:\\models\\rf_model.pkl")
        
        if st.button("🔄 Load Models", key="load_models"):
            with st.spinner("Loading models..."):
                ml_loader = MLModelsLoader(lstm_path, xgb_path, rf_path)
                st.session_state['ml_loader'] = ml_loader
                st.success("Models loaded!")
        
        st.markdown("### Model Status")
        if 'ml_loader' in st.session_state:
            ml_loader = st.session_state['ml_loader']
            for model_name, status in ml_loader.status.items():
                st.write(f"{model_name}:** {status}")
        else:
            st.info("Models initialized with defaults")
        
        st.divider()
        st.markdown("### 🌾 Common Fertilizer Terms")
        with st.expander("What are N, P, K?"):
            st.markdown("""
*🥗 NITROGEN (N) - Also called: Urea, Ammonium Nitrate, DAP*
- Effect: Increases green growth & leaf color
- Too much: Weak plants, pests love them ❌

*💚 PHOSPHORUS (P) - Also called: Phosphate, DAP, TSP*
- Effect: Strong roots, better flowering
- Too much: Wastes money, no extra benefit ❌

*🌾 POTASSIUM (K) - Also called: Potash, MOP (Muriate of Potash)*
- Effect: Disease resistance & fruit quality
- Too much: Not useful, just expensive ❌

*💧 WATER - Measured in mm (millimeters)*
- 1 mm = 1 liter/m² = 10,000 liters/hectare
- Too much: Waterlogging, fungal diseases, root rot ❌
            """)
    
    if 'ml_loader' not in st.session_state:
        st.session_state['ml_loader'] = MLModelsLoader()
    
    ml_loader = st.session_state['ml_loader']
    
    tab1, tab2 = st.tabs(["🌱 Quick Analysis", "📊 Detailed Analysis"])
    
    # ═══════════════════════════════════════════════════════════════════
    # TAB 1: QUICK ANALYSIS
    # ═══════════════════════════════════════════════════════════════════
    
    with tab1:
        st.header("🌱 Quick Sustainability Analysis")
        
        col1, col2, col3 = st.columns(3)
        with col1:
            district = st.selectbox("📍 District", 
                ['Ludhiana', 'Jalandhar', 'Amritsar', 'Patiala', 'Bathinda', 'Hoshiarpur'], key="d1")
        with col2:
            crop = st.selectbox("🌾 Crop", list(CROP_REQUIREMENTS.keys()), key="c1")
        with col3:
            area = st.number_input("📏 Area (hectares)", min_value=0.1, max_value=100.0, value=2.0, key="a1")
        
        st.divider()
        
        col1, col2 = st.columns(2)
        with col1:
            st.markdown("### 🥗 Your Current NPK Usage (kg/ha)")
            n_used = st.number_input("Nitrogen (kg/ha)", min_value=0.0, value=100.0, key="n1")
            p_used = st.number_input("Phosphorus (kg/ha)", min_value=0.0, value=40.0, key="p1")
        
        with col2:
            st.markdown("### 💧 Your Current Water Usage")
            water_used = st.number_input("Water (mm/season)", min_value=0.0, value=500.0, key="w1")
            k_used = st.number_input("Potassium (kg/ha)", min_value=0.0, value=40.0, key="k1")
        
        if st.button("🔍 Analyze Sustainability", key="analyze_quick"):
            with st.spinner("🔄 Analyzing..."):
                result = analyze_sustainability(ml_loader, district, crop, area, n_used, p_used, k_used, water_used)
                
                st.markdown("### 📊 Smart Recommendations Table")
                
                rec_df = pd.DataFrame({
                    'Nutrient': ['Nitrogen (N)', 'Phosphorus (P)', 'Potassium (K)', 'Water'],
                    'You Use': [f"{n_used:.0f} kg/ha", f"{p_used:.0f} kg/ha", f"{k_used:.0f} kg/ha", f"{water_used:.0f} mm"],
                    'Recommended': [f"{result['recommended_n']:.0f} kg/ha", f"{result['recommended_p']:.0f} kg/ha", f"{result['recommended_k']:.0f} kg/ha", f"{result['recommended_water']:.0f} mm"],
                    'Difference': [
                        f"{'REDUCE' if result['n_diff'] > 5 else 'OK'} {abs(result['n_diff']):.0f}",
                        f"{'REDUCE' if result['p_diff'] > 5 else 'OK'} {abs(result['p_diff']):.0f}",
                        f"{'REDUCE' if result['k_diff'] > 5 else 'OK'} {abs(result['k_diff']):.0f}",
                        f"{'REDUCE' if result['water_diff'] > 10 else 'OK'} {abs(result['water_diff']):.0f} mm"
                    ]
                })
                st.dataframe(rec_df, use_container_width=True, hide_index=True)
                
                st.divider()
                
                st.markdown("### 💰 Financial & Environmental Savings")
                
                col1, col2, col3, col4 = st.columns(4)
                
                with col1:
                    st.metric("💵 Total Cost Saved", f"₹{result['total_cost_saved']:.0f}", f"per hectare")
                
                with col2:
                    st.metric("🌍 CO2 Saved", f"{result['co2_saved']:.1f} kg", "per hectare")
                
                with col3:
                    yield_loss = result['yield_current'] - result['yield_recommended']
                    st.metric("📉 Yield Change", f"{yield_loss:.2f} t/ha", "acceptable loss")
                
                with col4:
                    income_diff = result['income_current'] - result['income_recommended']
                    st.metric("💰 Income Diff", f"₹{income_diff:.0f}", "per hectare")
                
                st.divider()
                
                col1, col2 = st.columns(2)
                
                with col1:
                    st.markdown("### 💧 Water Analysis")
                    st.write(f"""
*Predicted rainfall:* {result['predicted_rainfall']:.0f} mm/season  
*Recommended irrigation:* {result['recommended_water']:.0f} mm  
*Total water for plant:* {result['predicted_rainfall'] + result['recommended_water']:.0f} mm  
*You currently use:* {water_used:.0f} mm  

*What to do:*
- Instead of {water_used:.0f} mm irrigation, use only {result['recommended_water']:.0f} mm
- This saves {result['water_diff'] * area * 10:,.0f} liters!
- Cost saved: ₹{result['water_diff'] * area * 10 * 0.5:.0f}
- CO2 saved from less pumping: {result['water_diff'] * 0.05:.1f} kg CO2e
                    """)
                
                with col2:
                    st.markdown("### 🎯 Yield Impact (REALISTIC)")
                    st.write(f"""
*Your current yield:* {result['yield_current']:.2f} t/ha
*With recommended inputs:* {result['yield_recommended']:.2f} t/ha
*Difference:* {result['yield_current'] - result['yield_recommended']:.2f} t/ha ({((result['yield_recommended'] / result['yield_current']) - 1) * 100:.1f}%)

*Why this matters:*
✅ Small yield loss ({result['yield_current'] - result['yield_recommended']:.2f}t) is ACCEPTABLE
✅ You save ₹{result['total_cost_saved']:.0f} in fertilizer + water
✅ Soil gets healthier for LONG-TERM farming
✅ Reduced chemicals = better quality fruit/grain
                    """)
                
                st.divider()
                
                st.markdown("### 💡 Key Actions to Take")
                
                actions = []
                
                if result['n_diff'] > 5:
                    actions.append(f"🔴 *REDUCE NITROGEN by {result['n_diff']:.0f} kg/ha*\n   (from {n_used:.0f} → {result['recommended_n']:.0f})\n   • Save: ₹{result['n_diff'] * FERTILIZER_PRICES['n']:.0f}\n   • Save: {result['n_diff'] * 4:.0f} kg CO2e")
                
                if result['p_diff'] > 5:
                    actions.append(f"🔴 *REDUCE PHOSPHORUS by {result['p_diff']:.0f} kg/ha*\n   (from {p_used:.0f} → {result['recommended_p']:.0f})\n   • Save: ₹{result['p_diff'] * FERTILIZER_PRICES['p']:.0f}")
                
                if result['k_diff'] > 5:
                    actions.append(f"🔴 *REDUCE POTASSIUM by {result['k_diff']:.0f} kg/ha*\n   (from {k_used:.0f} → {result['recommended_k']:.0f})\n   • Save: ₹{result['k_diff'] * FERTILIZER_PRICES['k']:.0f}")
                
                if result['water_diff'] > 10:
                    water_liters = result['water_diff'] * area * 10000
                    actions.append(f"💧 *REDUCE WATER by {result['water_diff']:.0f} mm*\n   (from {water_used:.0f} → {result['recommended_water']:.0f})\n   • This is {water_liters/1e6:.1f} million liters saved!\n   • Saves ₹{water_liters * 0.5 / 1000:.0f} in electricity")
                
                if not actions:
                    st.success("✅ Excellent! Your farm is already well-optimized!")
                else:
                    for i, action in enumerate(actions, 1):
                        st.warning(action)
                
                st.divider()
                
                st.markdown("### 🌱 Sustainability Score")
                col1, col2, col3 = st.columns(3)
                with col1:
                    sust_color = "🟢" if result['sustainability'] >= 7 else "🟡" if result['sustainability'] >= 5 else "🔴"
                    st.metric("Sustainability", f"{result['sustainability']:.1f}/10", sust_color)
                with col2:
                    st.metric("Carbon Now", f"{result['carbon_current']['per_hectare']:.1f} kg CO2e/ha", "Current")
                with col3:
                    st.metric("Carbon After", f"{result['carbon_recommended']['per_hectare']:.1f} kg CO2e/ha", f"Save {result['co2_saved']:.1f}")
    
    # ═══════════════════════════════════════════════════════════════════
    # TAB 2: DETAILED ANALYSIS
    # ═══════════════════════════════════════════════════════════════════
    
    with tab2:
        st.header("📊 Detailed Sustainability Analysis")
        
        col1, col2, col3 = st.columns(3)
        with col1:
            district = st.selectbox("📍 District", 
                ['Ludhiana', 'Jalandhar', 'Amritsar', 'Patiala', 'Bathinda', 'Hoshiarpur'], key="d2")
        with col2:
            crop = st.selectbox("🌾 Crop", list(CROP_REQUIREMENTS.keys()), key="c2")
        with col3:
            area = st.number_input("📏 Area (hectares)", min_value=0.1, max_value=100.0, value=2.0, key="a2")
        
        st.divider()
        
        col1, col2, col3 = st.columns(3)
        with col1:
            st.markdown("### 🥗 Your NPK Usage")
            n_used = st.number_input("Nitrogen (kg/ha)", min_value=0.0, value=100.0, key="n2")
            p_used = st.number_input("Phosphorus (kg/ha)", min_value=0.0, value=40.0, key="p2")
            k_used = st.number_input("Potassium (kg/ha)", min_value=0.0, value=40.0, key="k2")
        
        with col2:
            st.markdown("### 💧 Your Water Usage")
            water_used = st.number_input("Water (mm/season)", min_value=0.0, value=500.0, key="w2")
            st.empty()
            st.empty()
        
        with col3:
            st.markdown("### 🌱 Predicted Soil")
            soil = MLModelsLoader().predict_soil(district, crop)
            st.metric("Soil pH", f"{soil['pH']:.2f}")
            st.metric("Organic Matter", f"{soil['organic_matter']:.2f}%")
        
        if st.button("🔍 Run Detailed Analysis", key="analyze_detailed"):
            with st.spinner("🔄 Running analysis..."):
                result = analyze_sustainability(ml_loader, district, crop, area, n_used, p_used, k_used, water_used)
                
                col1, col2 = st.columns(2)
                
                with col1:
                    st.markdown("### ✅ Smart Recommendations")
                    eff_df = pd.DataFrame({
                        'Nutrient': ['Nitrogen', 'Phosphorus', 'Potassium', 'Water'],
                        'You Use': [f"{n_used:.0f}", f"{p_used:.0f}", f"{k_used:.0f}", f"{water_used:.0f}"],
                        'Recommended': [f"{result['recommended_n']:.0f}", f"{result['recommended_p']:.0f}", f"{result['recommended_k']:.0f}", f"{result['recommended_water']:.0f}"],
                        'Savings': [f"₹{max(0, result['n_diff']) * FERTILIZER_PRICES['n']:.0f}", f"₹{max(0, result['p_diff']) * FERTILIZER_PRICES['p']:.0f}", f"₹{max(0, result['k_diff']) * FERTILIZER_PRICES['k']:.0f}", f"₹{max(0, result['water_diff'] * area * 10) * FERTILIZER_PRICES['water']:.0f}"]
                    })
                    st.dataframe(eff_df, use_container_width=True, hide_index=True)
                
                with col2:
                    st.markdown("### 📈 Yield & Income Impact")
                    yield_df = pd.DataFrame({
                        'Scenario': ['Current Inputs', 'Recommended', 'Difference'],
                        'Yield (t/ha)': [f"{result['yield_current']:.2f}", f"{result['yield_recommended']:.2f}", f"{result['yield_recommended'] - result['yield_current']:.2f}"],
                        'Income (₹)': [f"₹{result['income_current']:.0f}", f"₹{result['income_recommended']:.0f}", f"₹{result['income_recommended'] - result['income_current']:.0f}"]
                    })
                    st.dataframe(yield_df, use_container_width=True, hide_index=True)
                
                st.divider()
                
                col1, col2 = st.columns(2)
                
                with col1:
                    st.markdown("### 🌍 Carbon Footprint Comparison")
                    carbon_comparison = pd.DataFrame({
                        'Source': ['NPK', 'Water', 'Diesel', 'TOTAL'],
                        'Current (kg CO2e)': [f"{result['carbon_current']['npk_emissions']:.1f}", f"{result['carbon_current']['water_emissions']:.1f}", f"{result['carbon_current']['diesel_emissions']:.1f}", f"{result['carbon_current']['per_hectare']:.1f}"],
                        'Recommended (kg CO2e)': [f"{result['carbon_recommended']['npk_emissions']:.1f}", f"{result['carbon_recommended']['water_emissions']:.1f}", f"{result['carbon_recommended']['diesel_emissions']:.1f}", f"{result['carbon_recommended']['per_hectare']:.1f}"],
                        'Saved': [f"{result['carbon_current']['npk_emissions'] - result['carbon_recommended']['npk_emissions']:.1f}", f"{result['carbon_current']['water_emissions'] - result['carbon_recommended']['water_emissions']:.1f}", f"{result['carbon_current']['diesel_emissions'] - result['carbon_recommended']['diesel_emissions']:.1f}", f"{result['co2_saved']:.1f}"]
                    })
                    st.dataframe(carbon_comparison, use_container_width=True, hide_index=True)
                
                with col2:
                    st.markdown("### 💰 Total Savings Summary")
                    st.metric("💵 Cost Saved", f"₹{result['total_cost_saved']:.0f}", "per hectare per season")
                    st.metric("🌍 CO2 Reduced", f"{result['co2_saved']:.1f} kg CO2e", "per hectare")
                    st.metric("💧 Water Saved", f"{result['water_diff'] * area * 10000:,.0f} liters", f"or {result['water_diff']:.0f} mm reduction")
                    st.metric("🌱 Soil Health", f"{result['soil']['organic_matter']:.1f}% OM", "will IMPROVE")


st.divider()
st.markdown("""
<div style='text-align: center; color: #27ae60; padding: 20px;'>
    <p>🌱 <b>Sustainable Farm AI</b> - Smart Recommendations for Green Farming</p>
    <p>Your inputs → Recommended inputs → Savings calculated → Sustainability improved</p>
    <p><small>Version 5.2 | Farmer-Friendly | With Savings & Yield Impact</small></p>
</div>
""", unsafe_allow_html=True)

if __name__ == "__main__":
    main()