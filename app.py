import streamlit as st
import pandas as pd
import numpy as np
import joblib
import plotly.express as px

st.set_page_config(
    page_title= "Planetary Defense Analytics",
    page_icon="☄️",
    layout="wide",
    initial_sidebar_state="collapsed"
)
if "shared_H" not in st.session_state:
    st.session_state["shared_H"] = 17.5
def update_diameter_H():
    st.session_state["shared_H"] = st.session_state["diameter_H"]
def update_pha_H():
    st.session_state["shared_H"] = st.session_state["pha_H"]
page = st.radio(
    "Select a page",
    ["Home", "PHA Classification", "Diameter Prediction", "Exit"],
    horizontal=True
)

@st.cache_resource
def load_models():
    diameter_model = joblib.load("diameter_model.pkl")
    pha_model = joblib.load("pha_model.pkl")
    return diameter_model, pha_model

diameter_model, pha_model = load_models()

if page == "Home":
    st.title("☄️ Planetary Defense Analytics")
    st.subheader("Welcome to Planetary Defense Analytics")
    st.divider()
    st.header("About the Project")
    st.write("Planetary Defense Analytics is a machine learning application designed to estimate asteroid diameters and classify potentially hazardous asteroids based on their physical and orbital properties.")
    st.header("Project Objectives")
    st.markdown("""
    - Predict asteroid diameters using physical properties.
    - Classify potentially hazardous asteroids using orbital properties.
    - Compare and evaluate machine learning models.
    - Handle class imbalance using SMOTE.
    - Provide an interactive application for asteroid analysis.
    """)
    st.divider()
    st.header("Machine Learning Models")
    col1, col2 = st.columns(2)
    with col1:
        st.subheader("PHA Classification")
        st.write("SMOTE Random Forest Classifier")
        st.write("Classifies potentially hazardous asteroids using orbital properties.")
        st.metric(label="Recall", value="87.42%")
        st.metric(label="Hazardous Asteroids Identified", value="271/310")
    with col2:
        st.subheader("Diameter Prediction")
        st.write("Tuned Random Forest Regressor")
        st.write("Predicts asteroid diameters using physical properties.")
        st.metric(label="R² Score", value="93.13%")
        st.metric(label="MAE", value="0.51 km")
        st.metric(label="RMSE", value="2.80 km")

elif page == "Diameter Prediction":
    st.title("☄️ Asteroid Diameter Prediction")
    st.write("Enter the asteroid properties below to predict its estimated diameter in kilometres.")
    H = st.number_input(
        label="Absolute Magnitude (H)",
        min_value=-1.1,
        max_value=33.2,
        value=st.session_state["shared_H"],
        key="diameter_H",
        on_change=update_diameter_H,
        step=0.1,
        help="Enter the absolute magnitude of the asteroid."
    )
    albedo = st.number_input(
        label="Albedo (Surface Reflectivity)",
        min_value=0.001,
        max_value=1.0,
        value=0.15,
        step=0.001,
        format="%.3f",
        help="Enter the surface reflectivity of the asteroid."
    )   
    if st.button("Predict Diameter"):
        diameter_input = pd.DataFrame({
            "H": [H],
            "albedo": [albedo]
        })
        diameter_prediction = diameter_model.predict(diameter_input)
        predicted_diameter = diameter_prediction[0]
        st.metric(
            label="Estimated Asteroid Diameter",
            value=f"{predicted_diameter:.2f} km"
        )
        diameter_metres = predicted_diameter * 1000

        st.metric(
            label="Diameter in Metres",
            value=f"{diameter_metres:.2f} m"
        )
        st.info("The predicted diameter is an estimate based on the trained machine learning model. Actual asteroid diameter may vary.")
        H_range = np.linspace(-1.1, 33.2, 100)
        albedo_range = np.full(100, albedo)
        diameter_range_df = pd.DataFrame({
            "H": H_range,
            "albedo": albedo_range
        })
        diameter_range_pred = diameter_model.predict(diameter_range_df)
        fig = px.line(
            x=H_range,
            y=diameter_range_pred,
            title="Absolute Magnitude vs Predicted Diameter",
            labels={
                "x": "Absolute Magnitude (H)",
                "y": "Predicted Diameter (km)"
            }
        )
        fig.add_scatter(
            x=[H],
            y=[predicted_diameter],
            mode="markers",
            name="Your Prediction",
            marker=dict(color="red", size=12)
        )
        st.plotly_chart(fig, width="stretch")
        st.caption("This chart shows how the predicted asteroid diameter changes with absolute magnitude while keeping albedo constant at the user-entered value. The red marker represents your individual prediction.")
elif page == "PHA Classification":
    st.title("Potentially Hazardous Asteroid Classification")
    st.write("Enter the asteroid's orbital properties to predict whether it is potentially hazardous or not.")

    H = st.number_input(
        label="Absolute Magnitude (H)",
        min_value=-1.1,
        max_value=33.2,
        value=st.session_state["shared_H"],
        key="pha_H",
        on_change=update_pha_H,
        step=0.1,
        help="Enter the absolute magnitude of the asteroid."
    )

    e = st.number_input(
        label="Orbital Eccentricity (e)",
        min_value=0.0,
        max_value=1.855356,
        value=0.25,
        step=0.001,
        format="%.6f",
        help="Enter the orbital eccentricity of the asteroid."
    )

    a = st.number_input(
        label="Semi-major Axis (a)",
        min_value=-14702.447872,
        max_value=33488.895955,
        value=2.5,
        step=0.001,
        format="%.6f",
        help="Enter the semi-major axis in Astronomical Units (AU)."
    )

    i = st.number_input(
        label="Orbital Inclination (i)",
        min_value=0.007744,
        max_value=175.082901,
        value=10.0,
        step=0.001,
        format="%.6f",
        help="Enter the orbital inclination in degrees."
    )

    om = st.number_input(
        label="Longitude of Ascending Node (om)",
        min_value=0.000025,
        max_value=359.999793,
        value=120.0,
        step=0.001,
        format="%.6f",
        help="Enter the longitude of ascending node in degrees."
    )

    w = st.number_input(
        label="Argument of Perihelion (w)",
        min_value=0.000130,
        max_value=359.999646,
        value=90.0,
        step=0.001,
        format="%.6f",
        help="Enter the argument of perihelion in degrees."
    )

    if st.button("Predict Hazard Status"):
        if (e < 1 and a <= 0) or (e > 1 and a >= 0) or e == 1:
            st.error("Invalid combination of eccentricity and semi-major axis.")
        else:
            om_sin = np.sin(np.deg2rad(om))
            om_cos = np.cos(np.deg2rad(om))
            w_sin = np.sin(np.deg2rad(w))
            w_cos = np.cos(np.deg2rad(w))

            pha_input = pd.DataFrame({
                "H": [H],
                "e": [e],
                "a": [a],
                "i": [i],
                "om_sin": [om_sin],
                "om_cos": [om_cos],
                "w_sin": [w_sin],
                "w_cos": [w_cos]
            })

            pha_prediction = pha_model.predict(pha_input)
            predicted_pha = pha_prediction[0]

            if predicted_pha == 1:
                st.warning("Potentially Hazardous Asteroid")
            else:
                st.success("Not Potentially Hazardous")

            pha_probability = pha_model.predict_proba(pha_input)
            hazardous_probability = pha_probability[0, 1] * 100

            st.metric(
                label="Estimated PHA Classification Probability",
                value=f"{hazardous_probability:.2f}%"
            )

            non_hazardous_probability = pha_probability[0, 0] * 100

            st.metric(
                label="Estimated Non-PHA Classification Probability",
                value=f"{non_hazardous_probability:.2f}%"
            )

            st.info("This classification is based on a trained machine learning model. The displayed probabilities are uncalibrated model estimates and do not represent the probability of an asteroid colliding with Earth.")

            probability_df = pd.DataFrame({
                "Category": ["Potentially Hazardous", "Not Potentially Hazardous"],
                "Probability": [hazardous_probability, non_hazardous_probability]
            })

            fig = px.pie(
                data_frame=probability_df,
                names="Category",
                values="Probability",
                title="PHA Classification Probability Distribution",
                hole=0.4
            )

            st.plotly_chart(fig, width="stretch")
elif page == "Exit":
    st.title("👋 Thank You for Visiting!")
    st.write("Thank you for exploring Planetary Defense Analytics.")
    st.success("You have successfully completed your asteroid analysis session.")
    st.info("You can safely close this browser tab or select Home to continue exploring.")