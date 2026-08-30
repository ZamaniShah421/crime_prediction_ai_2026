import streamlit as st
import pandas as pd
import joblib
from collections import Counter


# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="Malaysian Crime Category Predictor",
    page_icon="🇲🇾",
    layout="centered"
)


# --------------------------------------------------
# LOAD MODELS
# --------------------------------------------------

@st.cache_resource
def load_models():
    knn_model = joblib.load("models/knn_model.pkl")
    dt_model = joblib.load("models/decision_tree_model.pkl")
    svm_model = joblib.load("models/svm_model.pkl")

    return knn_model, dt_model, svm_model


# --------------------------------------------------
# LOAD AND PREPARE DATA
# --------------------------------------------------

@st.cache_data
def load_data():

    df = pd.read_csv("data/crime_district.csv")

    # Convert date into year
    df["date"] = pd.to_datetime(df["date"])
    df["year"] = df["date"].dt.year

    return df

# --------------------------------------------------
# CALCULATE HISTORICAL FEATURES
# --------------------------------------------------

def calculate_historical_features(
    df,
    selected_state,
    selected_district,
    selected_year,
    selected_crimes
):

    # ----------------------------------------------
    # Filter selected district
    # ----------------------------------------------

    location_data = df[
        (df["state"] == selected_state) &
        (df["district"] == selected_district)
    ].copy()


    # ----------------------------------------------
    # Previous year's total crime count
    # ----------------------------------------------

    previous_year_data = location_data[
        location_data["year"] == selected_year - 1
    ]

    if len(previous_year_data) > 0:

        previous_year_crimes = (
            previous_year_data["crimes"].sum()
        )

    else:

        previous_year_crimes = 0


    # ----------------------------------------------
    # Historical district average
    # ----------------------------------------------

    historical_district_data = location_data[
        location_data["year"] < selected_year
    ]

    if len(historical_district_data) > 0:

        district_avg_crimes = (
            historical_district_data
            .groupby("year")["crimes"]
            .sum()
            .mean()
        )

    else:

        district_avg_crimes = 0


    # ----------------------------------------------
    # Crime change
    # ----------------------------------------------

    crime_change = (
        selected_crimes -
        previous_year_crimes
    )


    # ----------------------------------------------
    # Crime growth rate
    # ----------------------------------------------

    if previous_year_crimes != 0:

        crime_growth_rate = (
            crime_change /
            previous_year_crimes
        )

    else:

        crime_growth_rate = 0


    # ----------------------------------------------
    # Crime vs district average
    # ----------------------------------------------

    crime_vs_district_avg = (
        selected_crimes -
        district_avg_crimes
    )


    # ----------------------------------------------
    # Historical state average
    # ----------------------------------------------

    state_data_historical = df[
        (df["state"] == selected_state) &
        (df["year"] < selected_year)
    ]

    if len(state_data_historical) > 0:

        state_avg_crimes = (
            state_data_historical
            .groupby("year")["crimes"]
            .sum()
            .mean()
        )

    else:

        state_avg_crimes = 0


    # ----------------------------------------------
    # Crime vs state average
    # ----------------------------------------------

    crime_vs_state_avg = (
        selected_crimes -
        state_avg_crimes
    )


    # ----------------------------------------------
    # Return all historical features
    # ----------------------------------------------

    return {
        "previous_year_crimes": previous_year_crimes,
        "crime_change": crime_change,
        "crime_growth_rate": crime_growth_rate,
        "district_avg_crimes": district_avg_crimes,
        "crime_vs_district_avg": crime_vs_district_avg,
        "state_avg_crimes": state_avg_crimes,
        "crime_vs_state_avg": crime_vs_state_avg
    }

# --------------------------------------------------
# LOAD EVERYTHING
# --------------------------------------------------

try:

    knn_model, dt_model, svm_model = load_models()
    df = load_data()

except Exception as e:

    st.error("Unable to load the application resources.")
    st.exception(e)
    st.stop()


# --------------------------------------------------
# HEADER
# --------------------------------------------------

st.title("🇲🇾 Malaysian Crime Category Predictor")

st.write(
    "This application uses supervised machine learning to predict "
    "crime categories based on historical Malaysian crime statistics."
)

st.divider()


# --------------------------------------------------
# USER INPUT
# --------------------------------------------------

st.subheader("Enter Crime Information")

states = sorted(
    df["state"].dropna().unique()
)

selected_state = st.selectbox(
    "State",
    states
)


# Only show districts belonging to selected state
districts = sorted(
    df[df["state"] == selected_state]["district"]
    .dropna()
    .unique()
)

selected_district = st.selectbox(
    "District",
    districts
)

minimum_year = int(df["year"].min())

years = sorted(
    df[
        (df["state"] == selected_state) &
        (df["district"] == selected_district) &
        (df["year"] > minimum_year)
    ]["year"]
    .dropna()
    .unique()
)

selected_year = st.selectbox(
    "Year",
    years
)


crime_count = st.number_input(
    "Number of Reported Crimes",
    min_value=0,
    step=1
)


# --------------------------------------------------
# PREDICTION
# --------------------------------------------------

# --------------------------------------------------
# PREDICTION
# --------------------------------------------------

if st.button(
    "Predict Crime Category",
    type="primary"
):

    try:

        # ----------------------------------------------
        # Calculate historical features
        # ----------------------------------------------

        historical_features = calculate_historical_features(
            df,
            selected_state,
            selected_district,
            selected_year,
            crime_count
        )


        # ----------------------------------------------
        # Create model input
        # ----------------------------------------------

        user_input = pd.DataFrame({
            "state": [selected_state],
            "district": [selected_district],
            "year": [selected_year],
            "crimes": [crime_count],

            "previous_year_crimes": [
                historical_features["previous_year_crimes"]
            ],

            "crime_change": [
                historical_features["crime_change"]
            ],

            "crime_growth_rate": [
                historical_features["crime_growth_rate"]
            ],

            "district_avg_crimes": [
                historical_features["district_avg_crimes"]
            ],

            "crime_vs_district_avg": [
                historical_features["crime_vs_district_avg"]
            ],

            "state_avg_crimes": [
                historical_features["state_avg_crimes"]
            ],

            "crime_vs_state_avg": [
                historical_features["crime_vs_state_avg"]
            ]
        })


        # ----------------------------------------------
        # Individual model predictions
        # ----------------------------------------------

        knn_prediction = knn_model.predict(
            user_input
        )[0]

        dt_prediction = dt_model.predict(
            user_input
        )[0]

        svm_prediction = svm_model.predict(
            user_input
        )[0]


        predictions = [
            knn_prediction,
            dt_prediction,
            svm_prediction
        ]


        # ----------------------------------------------
        # Majority voting
        # ----------------------------------------------

        final_prediction = (
            Counter(predictions)
            .most_common(1)[0][0]
        )

        agreement = predictions.count(
            final_prediction
        )


                # ----------------------------------------------
        # Display historical context
        # ----------------------------------------------

        st.divider()

        st.subheader("Historical Crime Context")

        st.caption(
            f"Historical statistics for "
            f"{selected_district}, {selected_state}."
        )


        # ----------------------------------------------
        # Year-over-Year Change
        # ----------------------------------------------

        st.markdown("#### Year-over-Year Change")

        yoy_col1, yoy_col2, yoy_col3 = st.columns(3)

        with yoy_col1:

            st.metric(
                "Previous Year Crimes",
                f"{historical_features['previous_year_crimes']:,.0f}"
            )

        with yoy_col2:

            st.metric(
                "Crime Change",
                f"{historical_features['crime_change']:+,.0f}"
            )

        with yoy_col3:

            st.metric(
                "Crime Growth Rate",
                f"{historical_features['crime_growth_rate']:+.2%}"
            )


        # ----------------------------------------------
        # Historical Comparison
        # ----------------------------------------------

        st.markdown("#### Historical Comparison")

        comparison_col1, comparison_col2 = st.columns(2)

        with comparison_col1:

            st.metric(
                "District Historical Average",
                f"{historical_features['district_avg_crimes']:,.0f}"
            )

            st.metric(
                "Crime vs District Average",
                f"{historical_features['crime_vs_district_avg']:+,.0f}"
            )

        with comparison_col2:

            st.metric(
                "State Historical Average",
                f"{historical_features['state_avg_crimes']:,.0f}"
            )

            st.metric(
                "Crime vs State Average",
                f"{historical_features['crime_vs_state_avg']:+,.0f}"
            )




        # ----------------------------------------------
        # Display prediction results
        # ----------------------------------------------

        st.divider()

        st.subheader("Prediction Results")

        col1, col2, col3 = st.columns(3)

        with col1:

            st.metric(
                "KNN",
                str(knn_prediction).title()
            )

        with col2:

            st.metric(
                "Decision Tree",
                str(dt_prediction).title()
            )

        with col3:

            st.metric(
                "SVM",
                str(svm_prediction).title()
            )


        st.divider()

        # ----------------------------------------------
        # Final Prediction Highlight
        # ----------------------------------------------

        st.markdown(
            "### Final Predicted Crime Category"
        )

        st.success(
            f"#### {str(final_prediction).title()}"
        )

        st.info(
            f"Model Agreement: **{agreement} out of 3** "
            f"models predicted the same category."
        )

                # ----------------------------------------------
        # LIKELY CRIME TYPE BREAKDOWN
        # ----------------------------------------------

        st.divider()

        st.subheader("Likely Crime Type Breakdown")
        f"Based on historical recorded crimes matching the selected location, year, and predicted category."

        # Filter historical records according to:
        # selected location, year, and predicted category

        crime_context = df[
            (df["state"] == selected_state) &
            (df["district"] == selected_district) &
            (df["year"] == selected_year) &
            (df["category"] == final_prediction) &
            (df["type"].astype(str).str.strip().str.lower() != "all")
        ].copy()


        if len(crime_context) > 0:

            # Calculate total crimes for each specific type

            type_breakdown = (
                crime_context
                .groupby("type")["crimes"]
                .sum()
                .sort_values(ascending=False)
            )


            # Calculate percentage distribution

            type_percentages = (
                type_breakdown /
                type_breakdown.sum()
                * 100
            )


            # ------------------------------------------
            # Show top 3 crime types
            # ------------------------------------------

            top_types = type_percentages.head(3).copy()

            top_types.index = [
                str(crime_type)
                .replace("_", " ")
                .title()
                for crime_type in top_types.index
            ]

            display_data = pd.DataFrame({
                "Crime Type": [
                    str(crime_type)
                    .replace("_", " ")
                    .title()
                    for crime_type in top_types.index
                ],
                "Share of Recorded Crimes": [
                    f"{percentage:.2f}%"
                    for percentage in top_types.values
                ]
            })


            st.dataframe(
                display_data,
                hide_index=True,
                use_container_width=True
            )

                        # ------------------------------------------
            # Crime Type Visualization
            # ------------------------------------------

            st.bar_chart(
                top_types,
                height=250
            )


            # ------------------------------------------
            # Other category
            # ------------------------------------------

            other_percentage = (
                100 - top_types.sum()
            )

            if other_percentage > 0:

                st.caption(
                    f"Other crime types: "
                    f"{other_percentage:.2f}%"
                )


            st.caption(
                f"Based on recorded "
                f"{str(final_prediction).title()} crimes "
                f"in {selected_district}, "
                f"{selected_state} during {selected_year}."
            )

            # --------------------------------------------------
            # ABOUT THE PREDICTION
            # --------------------------------------------------

            st.divider()

            with st.expander("How This Prediction Works"):

                st.markdown(
                    """
                    ### Machine Learning Prediction

                    This application uses three supervised machine learning
                    classifiers to predict the broad crime category:

                    - **K-Nearest Neighbors (KNN)**
                    - **Decision Tree**
                    - **Support Vector Machine (SVM)**

                    Each model independently predicts whether the input is
                    classified as **Assault** or **Property**.

                    The final prediction is determined using majority voting
                    among the three models.


                    ### Historical Crime Context

                    The historical crime statistics provide additional context
                    for the prediction. These include previous-year crime counts,
                    crime changes, growth rates, and comparisons with historical
                    district and state averages.

                    These statistics are calculated from recorded historical
                    crime data and are not additional machine learning predictions.


                    ### Crime Type Breakdown

                    The Likely Crime Type Breakdown shows the most common specific
                    crime types recorded for the selected location, year, and
                    predicted crime category.

                    It is intended to provide historical context rather than
                    predict an individual crime type.
                    """
                )


        else:

            st.info(
                "No historical crime-type records were found "
                "for the selected location, year, and predicted category."
            )


    except Exception as e:

        st.error(
            "An error occurred while generating the prediction."
        )

        st.exception(e)