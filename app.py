import joblib
import pandas as pd
import streamlit as st

st.set_page_config(
    page_title="AutoValuate PK — AI Car Price Estimator",
    page_icon="🚘",
    layout="wide",
    initial_sidebar_state="collapsed"
)

st.markdown("""
<style>
    .block-container {
        padding-top: 2rem;
        padding-bottom: 2rem;
        max-width: 1180px;
    }
    .hero-box {
        background: linear-gradient(135deg, #1E3A8A 0%, #0F172A 100%);
        border: 1px solid #334155;
        border-radius: 16px;
        padding: 1.75rem 2rem;
        margin-bottom: 1.5rem;
    }
    .hero-title {
        font-size: 2rem;
        font-weight: 800;
        color: #FFFFFF;
        margin: 0;
        letter-spacing: -0.5px;
    }
    .hero-sub {
        color: #CBD5E1;
        font-size: 1rem;
        margin-top: 0.4rem;
        margin-bottom: 0;
    }
    .badge {
        display: inline-block;
        background: rgba(37, 99, 235, 0.25);
        color: #93C5FD;
        border: 1px solid #3B82F6;
        padding: 0.2rem 0.65rem;
        border-radius: 999px;
        font-size: 0.78rem;
        font-weight: 600;
        margin-right: 0.5rem;
        margin-top: 0.8rem;
    }
    .price-card {
        background: linear-gradient(145deg, #1E293B 0%, #0F172A 100%);
        border: 1px solid #3B82F6;
        border-radius: 16px;
        padding: 1.6rem;
        text-align: center;
        box-shadow: 0 10px 25px -5px rgba(37, 99, 235, 0.2);
        margin-bottom: 1rem;
    }
    .price-label {
        color: #94A3B8;
        font-size: 0.82rem;
        text-transform: uppercase;
        letter-spacing: 1.2px;
        font-weight: 600;
    }
    .price-value {
        color: #38BDF8;
        font-size: 2.4rem;
        font-weight: 800;
        margin: 0.25rem 0;
    }
    .price-lacs {
        color: #E2E8F0;
        font-size: 1rem;
        font-weight: 500;
    }
    .stat-card {
        background-color: #1E293B;
        border: 1px solid #334155;
        border-radius: 12px;
        padding: 1rem 1.1rem;
        margin-bottom: 0.85rem;
    }
    .stat-label {
        color: #94A3B8;
        font-size: 0.8rem;
        font-weight: 600;
        margin-bottom: 0.25rem;
    }
    .stat-value {
        color: #F8FAFC;
        font-size: 1.35rem;
        font-weight: 700;
        white-space: nowrap;
    }
    .stat-sub {
        color: #94A3B8;
        font-size: 0.82rem;
        margin-top: 0.2rem;
    }
    .delta-pos {
        display: inline-block;
        background: rgba(16, 185, 129, 0.15);
        color: #34D399;
        padding: 0.15rem 0.5rem;
        border-radius: 999px;
        font-size: 0.78rem;
        font-weight: 600;
        margin-top: 0.35rem;
    }
    .delta-neg {
        display: inline-block;
        background: rgba(244, 63, 94, 0.15);
        color: #FB7185;
        padding: 0.15rem 0.5rem;
        border-radius: 999px;
        font-size: 0.78rem;
        font-weight: 600;
        margin-top: 0.35rem;
    }
</style>
""", unsafe_allow_html=True)

@st.cache_resource
def load_model():
    return joblib.load("car_price_pipeline.joblib")

@st.cache_data
def load_data():
    df = pd.read_csv("data/used_cars.csv")
    brand_models = (
        df.dropna(subset=["brand", "model"])
        .groupby("brand")["model"]
        .unique()
        .apply(sorted)
        .to_dict()
    )
    options = {
        "brands": sorted(df["brand"].dropna().unique().tolist()),
        "brand_models": brand_models,
        "fuel_types": sorted(df["fuel_type"].dropna().unique().tolist()),
        "transmissions": sorted(df["transmission"].dropna().unique().tolist()),
        "cities": sorted(df["city"].dropna().unique().tolist()),
    }
    return df, options

model = load_model()
df, options = load_data()

# Hero Header
st.markdown("""
<div class="hero-box">
    <p class="hero-title">🚘 AutoValuate PK — Used Car Price Estimator</p>
    <p class="hero-sub">Instant fair-market valuation powered by an end-to-end tuned scikit-learn Random Forest pipeline.</p>
    <div>
        <span class="badge">Test R²: 0.9512</span>
        <span class="badge">5-Fold CV Tuned</span>
        <span class="badge">7,852 Listings Trained</span>
    </div>
</div>
""", unsafe_allow_html=True)

left_col, right_col = st.columns([1.1, 1], gap="large")

with left_col:
    with st.container(border=True):
        st.subheader("1. Vehicle Specifications")

        r1c1, r1c2 = st.columns(2)
        with r1c1:
            default_brand_idx = options["brands"].index("Toyota") if "Toyota" in options["brands"] else 0
            brand = st.selectbox("Brand / Make", options["brands"], index=default_brand_idx)
        with r1c2:
            available_models = options["brand_models"].get(brand, ["Other"])
            default_model_idx = available_models.index("Corolla") if "Corolla" in available_models else 0
            car_model = st.selectbox("Model", available_models, index=default_model_idx)

        r2c1, r2c2 = st.columns(2)
        with r2c1:
            year = st.slider("Manufacturing Year", min_value=1990, max_value=2026, value=2021)
        with r2c2:
            engine_cc = st.number_input("Engine Capacity (cc)", min_value=600, max_value=6000, value=1600, step=100)

        mileage = st.slider("Odometer Mileage (km)", min_value=0, max_value=350000, value=50000, step=2500)

        r3c1, r3c2, r3c3 = st.columns(3)
        with r3c1:
            default_fuel_idx = options["fuel_types"].index("Petrol") if "Petrol" in options["fuel_types"] else 0
            fuel_type = st.selectbox("Fuel Type", options["fuel_types"], index=default_fuel_idx)
        with r3c2:
            transmission = st.selectbox("Transmission", options["transmissions"])
        with r3c3:
            default_city_idx = options["cities"].index("Lahore") if "Lahore" in options["cities"] else 0
            city = st.selectbox("City", options["cities"], index=default_city_idx)

with right_col:
    input_df = pd.DataFrame([{
        "year": year,
        "mileage_km": mileage,
        "engine_cc": engine_cc,
        "brand": brand,
        "model": car_model,
        "fuel_type": fuel_type,
        "transmission": transmission,
        "city": city
    }])

    predicted_price = model.predict(input_df)[0]
    low_est = predicted_price * 0.93
    high_est = predicted_price * 1.07
    price_in_lacs = predicted_price / 100000

    st.markdown(f"""
    <div class="price-card">
        <div class="price-label">Estimated Fair Market Value</div>
        <div class="price-value">PKR {predicted_price:,.0f}</div>
        <div class="price-lacs">≈ {price_in_lacs:.2f} Lacs</div>
    </div>
    """, unsafe_allow_html=True)

    m1, m2 = st.columns(2)
    with m1:
        st.markdown(f"""
        <div class="stat-card">
            <div class="stat-label">Buyer Target (-7%)</div>
            <div class="stat-value">PKR {low_est:,.0f}</div>
            <div class="stat-sub">≈ {low_est / 100000:.2f} Lacs</div>
        </div>
        """, unsafe_allow_html=True)
    with m2:
        st.markdown(f"""
        <div class="stat-card">
            <div class="stat-label">Seller Ask (+7%)</div>
            <div class="stat-value">PKR {high_est:,.0f}</div>
            <div class="stat-sub">≈ {high_est / 100000:.2f} Lacs</div>
        </div>
        """, unsafe_allow_html=True)

    similar_cars = df[(df["brand"] == brand) & (df["model"] == car_model)]
    with st.container(border=True):
        st.markdown(f"**📊 Market Context: {brand} {car_model}**")
        if len(similar_cars) > 0:
            avg_market = similar_cars["price_pkr"].mean()
            diff_pct = ((predicted_price - avg_market) / avg_market) * 100
            delta_class = "delta-pos" if diff_pct >= 0 else "delta-neg"
            arrow = "↑" if diff_pct >= 0 else "↓"

            c1, c2 = st.columns([0.85, 1.15])
            with c1:
                st.markdown(f"""
                <div class="stat-card" style="margin-bottom:0;">
                    <div class="stat-label">Listings in Dataset</div>
                    <div class="stat-value">{len(similar_cars):,}</div>
                    <div class="stat-sub">Historical ads</div>
                </div>
                """, unsafe_allow_html=True)
            with c2:
                st.markdown(f"""
                <div class="stat-card" style="margin-bottom:0;">
                    <div class="stat-label">Model Avg Price</div>
                    <div class="stat-value">PKR {avg_market:,.0f}</div>
                    <div class="{delta_class}">{arrow} {diff_pct:+.1f}% vs model avg</div>
                </div>
                """, unsafe_allow_html=True)
        else:
            st.caption("No historical listings found for comparison.")