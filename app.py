
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.figure_factory as ff
import joblib
import io
import warnings

from sklearn.model_selection import (
    train_test_split,
    GridSearchCV
)

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

from sklearn.preprocessing import (
    StandardScaler,
    MinMaxScaler,
    OneHotEncoder,
    LabelEncoder
)

from sklearn.impute import SimpleImputer
from sklearn.feature_selection import SelectKBest, f_classif, f_regression

from sklearn.linear_model import (
    LogisticRegression,
    LinearRegression,
    Ridge,
    Lasso
)

from sklearn.tree import (
    DecisionTreeClassifier,
    DecisionTreeRegressor
)

from sklearn.ensemble import (
    RandomForestClassifier,
    RandomForestRegressor,
    GradientBoostingClassifier,
    GradientBoostingRegressor
)

from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.naive_bayes import GaussianNB

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

warnings.filterwarnings("ignore")


# =====================================================
# 1. PAGE CONFIGURATION
# =====================================================

st.set_page_config(
    page_title="ML AutoPilot",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded"
)


# =====================================================
# 2. EMERALD DASHBOARD DESIGN
# =====================================================

st.markdown("""
<style>

@import url(
'https://fonts.googleapis.com/css2?family=Poppins:wght@300;400;500;600;700;800&display=swap'
);

html, body, [class*="css"], .stApp {
    font-family: 'Poppins', sans-serif;
}

.stApp {
    background-color: #101815;
    color: #F2F7F4;
}

[data-testid="stSidebar"] {
    background-color: #17231E;
    border-right: 1px solid #315343;
}

[data-testid="stSidebar"] * {
    color: #F2F7F4;
}

h1, h2, h3, h4 {
    color: #F4FFF7 !important;
}

p, label, .stMarkdown {
    color: #D7E7DC;
}

div[data-testid="stMetric"] {
    background-color: #1B2922;
    border: 1px solid #315343;
    padding: 18px;
    border-radius: 14px;
}

div[data-testid="stMetricValue"] {
    color: #70E0A0 !important;
}

div[data-testid="stMetricLabel"] {
    color: #D7E7DC !important;
}

.stButton > button {
    background-color: #087A4B;
    color: white;
    border-radius: 10px;
    border: none;
    font-weight: 600;
}

.stButton > button:hover {
    background-color: #0A9660;
    color: white;
}

.hero {
    background: linear-gradient(
        115deg,
        #173D2C,
        #1B2922
    );
    border: 1px solid #37664D;
    border-radius: 18px;
    padding: 25px;
    margin-bottom: 25px;
}

.hero-title {
    font-size: 30px;
    font-weight: 800;
    color: #F4FFF7;
}

.hero-subtitle {
    color: #B8D6C4;
    font-size: 14px;
}

.section-card {
    background: #1B2922;
    padding: 18px;
    border-radius: 12px;
    border: 1px solid #315343;
}

</style>
""", unsafe_allow_html=True)


# =====================================================
# 3. SESSION STATE
# =====================================================

defaults = {
    "df": None,
    "original_df": None,
    "X_train": None,
    "X_test": None,
    "y_train": None,
    "y_test": None,
    "model": None,
    "predictions": None,
    "metrics": None,
    "task": None,
    "target": None,
    "best_params": None,
    "selected_features": None,
    "test_size": 0.2
}

for key, value in defaults.items():
    if key not in st.session_state:
        st.session_state[key] = value


# =====================================================
# 4. HELPER FUNCTIONS
# =====================================================

def get_numeric_columns(df):
    return df.select_dtypes(
        include=np.number
    ).columns.tolist()


def get_categorical_columns(df):
    return df.select_dtypes(
        exclude=np.number
    ).columns.tolist()


def get_task_models(task):

    if task == "Classification":

        return {
            "Logistic Regression": LogisticRegression(
                max_iter=1000
            ),
            "Decision Tree": DecisionTreeClassifier(
                random_state=42
            ),
            "Random Forest": RandomForestClassifier(
                random_state=42
            ),
            "KNN": KNeighborsClassifier(),
            "Naive Bayes": GaussianNB(),
            "Gradient Boosting": GradientBoostingClassifier(
                random_state=42
            )
        }

    return {
        "Linear Regression": LinearRegression(),
        "Ridge Regression": Ridge(),
        "Lasso Regression": Lasso(),
        "Decision Tree": DecisionTreeRegressor(
            random_state=42
        ),
        "Random Forest": RandomForestRegressor(
            random_state=42
        ),
        "KNN": KNeighborsRegressor(),
        "Gradient Boosting": GradientBoostingRegressor(
            random_state=42
        )
    }


def build_pipeline(X, scaler_name, feature_selection, task):

    numeric_features = get_numeric_columns(X)
    categorical_features = get_categorical_columns(X)

    if scaler_name == "StandardScaler":
        scaler = StandardScaler()
    else:
        scaler = MinMaxScaler()

    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", scaler)
    ])

    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(
            handle_unknown="ignore"
        ))
    ])

    transformers = []

    if numeric_features:
        transformers.append(
            ("num", numeric_pipeline, numeric_features)
        )

    if categorical_features:
        transformers.append(
            ("cat", categorical_pipeline, categorical_features)
        )

    preprocessor = ColumnTransformer(
        transformers=transformers,
        remainder="drop"
    )

    steps = [
        ("preprocessor", preprocessor)
    ]

    if feature_selection:
        score_function = (
            f_classif
            if task == "Classification"
            else f_regression
        )

        steps.append(
            ("feature_selection",
             SelectKBest(
                 score_func=score_function,
                 k=feature_selection
             ))
        )

    return steps


def get_metrics(y_true, y_pred, task):

    if task == "Classification":

        return {
            "Accuracy": round(
                accuracy_score(y_true, y_pred), 4
            ),
            "Precision": round(
                precision_score(
                    y_true,
                    y_pred,
                    average="weighted",
                    zero_division=0
                ), 4
            ),
            "Recall": round(
                recall_score(
                    y_true,
                    y_pred,
                    average="weighted",
                    zero_division=0
                ), 4
            ),
            "F1 Score": round(
                f1_score(
                    y_true,
                    y_pred,
                    average="weighted",
                    zero_division=0
                ), 4
            )
        }

    return {
        "MAE": round(
            mean_absolute_error(y_true, y_pred), 4
        ),
        "MSE": round(
            mean_squared_error(y_true, y_pred), 4
        ),
        "RMSE": round(
            np.sqrt(mean_squared_error(y_true, y_pred)), 4
        ),
        "R2 Score": round(
            r2_score(y_true, y_pred), 4
        )
    }


# =====================================================
# 5. SIDEBAR NAVIGATION
# =====================================================

st.sidebar.title("🤖 ML AutoPilot")

st.sidebar.caption(
    "Machine Learning Automation Platform"
)

st.sidebar.markdown("---")

pages = [
    "Dashboard",
    "Dataset Upload",
    "Data Overview",
    "EDA",
    "Data Cleaning",
    "Preprocessing",
    "Train-Test Split",
    "Model Selection",
    "Optimization",
    "Results & Export"
]

selected_page = st.sidebar.radio(
    "NAVIGATION",
    pages
)

st.sidebar.markdown("---")

st.sidebar.caption("Built with Python & Streamlit")


# =====================================================
# 6. MAIN HEADER
# =====================================================

st.markdown("""
<div class="hero">

<div class="hero-title">
    Machine Learning Automation
</div>

<div class="hero-subtitle">
    Explore data. Clean data. Build models.
    Optimize performance.
</div>

</div>
""", unsafe_allow_html=True)


# =====================================================
# 7. DASHBOARD
# =====================================================

if selected_page == "Dashboard":

    st.subheader("📊 Project Dashboard")

    df = st.session_state["df"]

    if df is None:

        records = 0
        features = 0
        missing = 0

    else:

        records = len(df)
        features = df.shape[1]
        missing = int(df.isnull().sum().sum())

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("Total Records", f"{records:,}")
    col2.metric("Features", features)
    col3.metric("Missing Values", missing)

    model_status = (
        "Trained"
        if st.session_state["model"] is not None
        else "Pending"
    )

    col4.metric("Model Status", model_status)

    st.markdown("---")

    st.subheader("Welcome to ML AutoPilot")

    st.write("""
    ML AutoPilot is an end-to-end machine learning
    automation application.

    Upload your dataset, explore data, perform cleaning,
    preprocess features, train machine learning models,
    optimize parameters and evaluate results.
    """)

    st.markdown("### Project Workflow")

    col1, col2, col3 = st.columns(3)

    with col1:
        st.markdown(
            '<div class="section-card">'
            '**01. Data Preparation**'
            '<p>Upload, explore and clean datasets.</p>'
            '</div>',
            unsafe_allow_html=True
        )

    with col2:
        st.markdown(
            '<div class="section-card">'
            '**02. Model Development**'
            '<p>Preprocess and train ML models.</p>'
            '</div>',
            unsafe_allow_html=True
        )

    with col3:
        st.markdown(
            '<div class="section-card">'
            '**03. Model Evaluation**'
            '<p>Optimize, evaluate and export models.</p>'
            '</div>',
            unsafe_allow_html=True
        )


# =====================================================
# 8. DATASET UPLOAD
# =====================================================

elif selected_page == "Dataset Upload":

    st.subheader("📂 Upload Your Dataset")

    uploaded_file = st.file_uploader(
        "Choose a CSV dataset",
        type=["csv"]
    )

    if uploaded_file is not None:

        try:

            df = pd.read_csv(uploaded_file)

            st.session_state["df"] = df.copy()
            st.session_state["original_df"] = df.copy()

            # RESET DOWNSTREAM RESULTS
            for key in [
                "X_train", "X_test", "y_train", "y_test",
                "model", "predictions", "metrics",
                "task", "target", "best_params"
            ]:
                st.session_state[key] = None

            st.success("Dataset uploaded successfully!")

            col1, col2, col3 = st.columns(3)

            col1.metric("Total Records", f"{len(df):,}")
            col2.metric("Total Features", df.shape[1])
            col3.metric(
                "Missing Values",
                int(df.isnull().sum().sum())
            )

            st.markdown("### Dataset Preview")

            st.dataframe(
                df.head(20),
                width="stretch"
            )

            st.markdown("### Column Information")

            info = pd.DataFrame({
                "Column": df.columns,
                "Data Type": df.dtypes.astype(str).values,
                "Missing Values": df.isnull().sum().values,
                "Unique Values": df.nunique().values
            })

            st.dataframe(info, width="stretch")

        except Exception as e:

            st.error(f"Dataset error: {e}")


# =====================================================
# 9. DATA OVERVIEW
# =====================================================

elif selected_page == "Data Overview":

    st.subheader("📊 Dataset Overview")

    if st.session_state["df"] is None:

        st.warning("Upload a dataset first.")

    else:

        df = st.session_state["df"]

        col1, col2, col3, col4 = st.columns(4)

        col1.metric("Rows", f"{len(df):,}")
        col2.metric("Columns", len(df.columns))
        col3.metric(
            "Missing Values",
            int(df.isnull().sum().sum())
        )
        col4.metric(
            "Duplicates",
            int(df.duplicated().sum())
        )

        tab1, tab2, tab3, tab4, tab5 = st.tabs([
            "Preview",
            "Data Types",
            "Statistics",
            "Missing Values",
            "Unique Values"
        ])

        with tab1:

            st.dataframe(
                df.head(30),
                width="stretch"
            )

        with tab2:

            dtype_df = pd.DataFrame({
                "Column": df.columns,
                "Data Type": df.dtypes.astype(str).values
            })

            st.dataframe(dtype_df, width="stretch")

        with tab3:

            st.dataframe(
                df.describe(include="all").T,
                width="stretch"
            )

        with tab4:

            missing_df = pd.DataFrame({
                "Column": df.columns,
                "Missing Values": df.isnull().sum().values,
                "Percentage": (
                    df.isnull().mean().values * 100
                ).round(2)
            })

            st.dataframe(missing_df, width="stretch")

        with tab5:

            unique_df = pd.DataFrame({
                "Column": df.columns,
                "Unique Values": [
                    df[col].nunique()
                    for col in df.columns
                ]
            })

            st.dataframe(unique_df, width="stretch")


# =====================================================
# 10. EXPLORATORY DATA ANALYSIS
# =====================================================

elif selected_page == "EDA":

    st.subheader("🔎 Exploratory Data Analysis")

    if st.session_state["df"] is None:

        st.warning("Upload a dataset first.")

    else:

        df = st.session_state["df"]

        numeric_cols = get_numeric_columns(df)
        categorical_cols = get_categorical_columns(df)

        tab1, tab2, tab3, tab4 = st.tabs([
            "Numerical Analysis",
            "Categorical Analysis",
            "Correlation Analysis",
            "Relationship Analysis"
        ])

        with tab1:

            if numeric_cols:

                selected = st.selectbox(
                    "Select numerical feature",
                    numeric_cols
                )

                fig = px.histogram(
                    df,
                    x=selected,
                    marginal="box",
                    title=f"Distribution of {selected}",
                    color_discrete_sequence=["#16A36A"]
                )

                st.plotly_chart(fig, width="stretch")

                fig2 = px.box(
                    df,
                    y=selected,
                    title=f"Outlier Analysis: {selected}",
                    color_discrete_sequence=["#70E0A0"]
                )

                st.plotly_chart(fig2, width="stretch")

            else:

                st.info("No numerical columns available.")

        with tab2:

            if categorical_cols:

                selected = st.selectbox(
                    "Select categorical feature",
                    categorical_cols
                )

                counts = (
                    df[selected]
                    .fillna("Missing")
                    .astype(str)
                    .value_counts()
                    .head(20)
                    .reset_index()
                )

                counts.columns = [selected, "Count"]

                fig = px.bar(
                    counts,
                    x=selected,
                    y="Count",
                    title=f"Distribution of {selected}",
                    color_discrete_sequence=["#16A36A"]
                )

                st.plotly_chart(fig, width="stretch")

            else:

                st.info("No categorical columns available.")

        with tab3:

            if len(numeric_cols) >= 2:

                corr = df[numeric_cols].corr()

                fig = px.imshow(
                    corr,
                    text_auto=".2f",
                    color_continuous_scale="Teal",
                    title="Correlation Heatmap"
                )

                st.plotly_chart(fig, width="stretch")

            else:

                st.info("At least two numerical features required.")

        with tab4:

            if len(numeric_cols) >= 2:

                x_col = st.selectbox(
                    "Select X-axis",
                    numeric_cols
                )

                y_options = [
                    c for c in numeric_cols
                    if c != x_col
                ]

                y_col = st.selectbox(
                    "Select Y-axis",
                    y_options
                )

                fig = px.scatter(
                    df,
                    x=x_col,
                    y=y_col,
                    title=f"{y_col} vs {x_col}",
                    color_discrete_sequence=["#70E0A0"]
                )

                st.plotly_chart(fig, width="stretch")

            else:

                st.info("At least two numerical features required.")


# =====================================================
# 11. DATA CLEANING
# =====================================================

elif selected_page == "Data Cleaning":

    st.subheader("🧹 Data Cleaning Studio")

    if st.session_state["df"] is None:

        st.warning("Upload a dataset first.")

    else:

        df = st.session_state["df"].copy()

        col1, col2, col3, col4 = st.columns(4)

        col1.metric("Rows", len(df))
        col2.metric("Columns", len(df.columns))
        col3.metric(
            "Missing Values",
            int(df.isnull().sum().sum())
        )
        col4.metric(
            "Duplicates",
            int(df.duplicated().sum())
        )

        remove_duplicates = st.checkbox(
            "Remove duplicate records",
            value=True
        )

        missing_option = st.selectbox(
            "Missing Value Treatment",
            [
                "Keep Missing Values",
                "Drop Rows",
                "Fill with Median and Mode"
            ]
        )

        outlier_option = st.selectbox(
            "Outlier Treatment",
            [
                "No Treatment",
                "Cap using IQR"
            ]
        )

        columns_to_drop = st.multiselect(
            "Columns to remove",
            df.columns.tolist()
        )

        if st.button("Apply Data Cleaning"):

            cleaned = df.copy()

            original_rows = len(cleaned)

            if remove_duplicates:
                cleaned = cleaned.drop_duplicates()

            if missing_option == "Drop Rows":
                cleaned = cleaned.dropna()

            elif missing_option == "Fill with Median and Mode":

                for col in cleaned.columns:

                    if cleaned[col].isnull().any():

                        if pd.api.types.is_numeric_dtype(cleaned[col]):

                            median = cleaned[col].median()

                            if pd.notna(median):
                                cleaned[col] = cleaned[col].fillna(median)

                        else:

                            mode = cleaned[col].mode()

                            if not mode.empty:
                                cleaned[col] = cleaned[col].fillna(
                                    mode.iloc[0]
                                )

            if outlier_option == "Cap using IQR":

                numeric_cols = [
                    c for c in get_numeric_columns(cleaned)
                    if c.lower() != "id"
                    and not c.lower().endswith("_id")
                ]

                for col in numeric_cols:

                    q1 = cleaned[col].quantile(0.25)
                    q3 = cleaned[col].quantile(0.75)
                    iqr = q3 - q1

                    if pd.notna(iqr) and iqr > 0:

                        lower = q1 - 1.5 * iqr
                        upper = q3 + 1.5 * iqr

                        cleaned[col] = cleaned[col].clip(
                            lower, upper
                        )

            if columns_to_drop:

                cleaned = cleaned.drop(columns=columns_to_drop)

            if cleaned.empty or cleaned.shape[1] == 0:

                st.error("Cleaning produced an empty dataset.")

            else:

                st.session_state["df"] = cleaned

                # Invalidate previous ML results
                for key in [
                    "X_train", "X_test", "y_train", "y_test",
                    "model", "predictions", "metrics",
                    "task", "target", "best_params"
                ]:
                    st.session_state[key] = None

                st.success("Cleaning completed!")

                col1, col2, col3 = st.columns(3)

                col1.metric("Original Rows", original_rows)
                col2.metric("Cleaned Rows", len(cleaned))
                col3.metric(
                    "Rows Removed",
                    original_rows - len(cleaned)
                )

                st.dataframe(
                    cleaned.head(20),
                    width="stretch"
                )

                st.download_button(
                    "Download Cleaned Dataset",
                    cleaned.to_csv(index=False).encode("utf-8"),
                    "cleaned_dataset.csv",
                    "text/csv"
                )


# =====================================================
# 12. PREPROCESSING
# =====================================================

elif selected_page == "Preprocessing":

    st.subheader("⚙️ Data Preprocessing")

    if st.session_state["df"] is None:

        st.warning("Upload a dataset first.")

    else:

        df = st.session_state["df"]

        numeric_cols = get_numeric_columns(df)
        categorical_cols = get_categorical_columns(df)

        st.write("Numerical Features:", numeric_cols)
        st.write("Categorical Features:", categorical_cols)

        scaler_option = st.selectbox(
            "Numerical Scaling",
            ["StandardScaler", "MinMaxScaler"]
        )

        encoding_option = st.selectbox(
            "Categorical Encoding",
            ["One-Hot Encoding", "Label Encoding"]
        )

        if st.button("Generate Preprocessed Dataset"):

            processed = df.copy()

            # Missing values
            for col in numeric_cols:

                median = processed[col].median()

                if pd.notna(median):
                    processed[col] = processed[col].fillna(median)

            for col in categorical_cols:

                mode = processed[col].mode()

                if not mode.empty:
                    processed[col] = processed[col].fillna(
                        mode.iloc[0]
                    )

            # Encoding
            if encoding_option == "Label Encoding":

                for col in categorical_cols:

                    encoder = LabelEncoder()

                    processed[col] = encoder.fit_transform(
                        processed[col].astype(str)
                    )

            elif categorical_cols:

                processed = pd.get_dummies(
                    processed,
                    columns=categorical_cols,
                    dtype=int
                )

            # Scaling
            if numeric_cols:

                scaler = (
                    StandardScaler()
                    if scaler_option == "StandardScaler"
                    else MinMaxScaler()
                )

                processed[numeric_cols] = scaler.fit_transform(
                    processed[numeric_cols]
                )

            st.session_state["preprocessed_df"] = processed

            st.success("Preprocessing completed!")

            st.dataframe(
                processed.head(20),
                width="stretch"
            )

            st.download_button(
                "Download Preprocessed Dataset",
                processed.to_csv(index=False).encode("utf-8"),
                "preprocessed_dataset.csv",
                "text/csv"
            )


# =====================================================
# 13. TRAIN TEST SPLIT
# =====================================================

elif selected_page == "Train-Test Split":

    st.subheader("✂️ Train-Test Split")

    if st.session_state["df"] is None:

        st.warning("Upload a dataset first.")

    else:

        df = st.session_state["df"]

        target = st.selectbox(
            "Select Target Column",
            df.columns.tolist()
        )

        task = st.selectbox(
            "Problem Type",
            ["Classification", "Regression"]
        )

        test_size = st.slider(
            "Test Data Percentage",
            10,
            40,
            20
        )

        random_state = st.number_input(
            "Random State",
            min_value=0,
            value=42
        )

        if st.button("Perform Train-Test Split"):

            try:

                if df[target].isnull().any():
                    raise ValueError(
                        "Target contains missing values. "
                        "Clean the target column first."
                    )

                X = df.drop(columns=[target])
                y = df[target]

                if X.shape[1] == 0:
                    raise ValueError(
                        "At least one feature column is required."
                    )

                if task == "Classification" and y.nunique() < 2:
                    raise ValueError(
                        "Classification requires at least two classes."
                    )

                if task == "Classification":

                    stratify = (
                        y
                        if y.value_counts().min() >= 2
                        else None
                    )

                else:

                    stratify = None

                X_train, X_test, y_train, y_test = train_test_split(
                    X,
                    y,
                    test_size=test_size / 100,
                    random_state=int(random_state),
                    stratify=stratify
                )

                st.session_state["X_train"] = X_train
                st.session_state["X_test"] = X_test
                st.session_state["y_train"] = y_train
                st.session_state["y_test"] = y_test
                st.session_state["target"] = target
                st.session_state["task"] = task
                st.session_state["test_size"] = test_size

                st.session_state["model"] = None
                st.session_state["metrics"] = None
                st.session_state["predictions"] = None

                st.success("Train-Test Split Completed!")

                col1, col2, col3 = st.columns(3)

                col1.metric("Training Rows", len(X_train))
                col2.metric("Testing Rows", len(X_test))
                col3.metric("Features", X.shape[1])

                st.write("Training Features")
                st.dataframe(X_train.head(), width="stretch")

                st.write("Testing Features")
                st.dataframe(X_test.head(), width="stretch")

            except Exception as e:

                st.error(str(e))


# =====================================================
# 14. MODEL SELECTION
# =====================================================

elif selected_page == "Model Selection":

    st.subheader("🤖 Machine Learning Model Selection")

    if st.session_state["X_train"] is None:

        st.warning(
            "Complete Train-Test Split before model selection."
        )

    else:

        task = st.session_state["task"]

        models = get_task_models(task)

        model_name = st.selectbox(
            "Select Machine Learning Algorithm",
            list(models.keys())
        )

        st.write("Problem Type:", task)

        if st.button("Train Selected Model"):

            try:

                X_train = st.session_state["X_train"]
                X_test = st.session_state["X_test"]
                y_train = st.session_state["y_train"]
                y_test = st.session_state["y_test"]

                model = models[model_name]

                steps = build_pipeline(
                    X_train,
                    "StandardScaler",
                    None,
                    task
                )

                pipeline = Pipeline(
                    steps + [("model", model)]
                )

                with st.spinner("Training model..."):

                    pipeline.fit(X_train, y_train)

                    predictions = pipeline.predict(X_test)

                metrics = get_metrics(
                    y_test,
                    predictions,
                    task
                )

                st.session_state["model"] = pipeline
                st.session_state["predictions"] = predictions
                st.session_state["metrics"] = metrics
                st.session_state["model_name"] = model_name
                st.session_state["best_params"] = None

                st.success("Model trained successfully!")

                st.markdown("### Model Performance")

                cols = st.columns(len(metrics))

                for col, (name, value) in zip(
                    cols, metrics.items()
                ):

                    col.metric(name, value)

            except Exception as e:

                st.error(f"Training error: {e}")


# =====================================================
# 15. MODEL OPTIMIZATION
# =====================================================

elif selected_page == "Optimization":

    st.subheader("🚀 Hyperparameter Optimization")

    if st.session_state["X_train"] is None:

        st.warning("Complete Train-Test Split first.")

    else:

        task = st.session_state["task"]

        model_options = get_task_models(task)

        model_name = st.selectbox(
            "Choose Model for Optimization",
            list(model_options.keys())
        )

        model = model_options[model_name]

        parameter_grids = {

            "Logistic Regression": {
                "model__C": [0.1, 1, 10]
            },

            "Decision Tree": {
                "model__max_depth": [3, 5, 10, None]
            },

            "Random Forest": {
                "model__n_estimators": [50, 100],
                "model__max_depth": [5, 10, None]
            },

            "KNN": {
                "model__n_neighbors": [3, 5, 7]
            },

            "Naive Bayes": {
                "model__var_smoothing": [1e-9, 1e-8]
            },

            "Gradient Boosting": {
                "model__n_estimators": [50, 100],
                "model__learning_rate": [0.05, 0.1]
            },

            "Linear Regression": {
                "model__fit_intercept": [True, False]
            },

            "Ridge Regression": {
                "model__alpha": [0.1, 1, 10]
            },

            "Lasso Regression": {
                "model__alpha": [0.01, 0.1, 1]
            }
        }

        if st.button("Start Hyperparameter Tuning"):

            try:

                X_train = st.session_state["X_train"]
                X_test = st.session_state["X_test"]
                y_train = st.session_state["y_train"]
                y_test = st.session_state["y_test"]

                steps = build_pipeline(
                    X_train,
                    "StandardScaler",
                    None,
                    task
                )

                pipeline = Pipeline(
                    steps + [("model", model)]
                )

                cv = min(
                    5,
                    int(y_train.value_counts().min())
                    if task == "Classification"
                    else 5
                )

                if cv < 2:
                    raise ValueError(
                        "Not enough training examples for cross-validation."
                    )

                scoring = (
                    "f1_weighted"
                    if task == "Classification"
                    else "r2"
                )

                search = GridSearchCV(
                    pipeline,
                    parameter_grids[model_name],
                    cv=cv,
                    scoring=scoring,
                    n_jobs=-1
                )

                with st.spinner("Optimizing model..."):

                    search.fit(X_train, y_train)

                best_model = search.best_estimator_

                predictions = best_model.predict(X_test)

                metrics = get_metrics(
                    y_test,
                    predictions,
                    task
                )

                st.session_state["model"] = best_model
                st.session_state["predictions"] = predictions
                st.session_state["metrics"] = metrics
                st.session_state["model_name"] = model_name
                st.session_state["best_params"] = search.best_params_

                st.success("Optimization completed!")

                st.write("Best Parameters")
                st.json(search.best_params_)

                st.write(
                    "Best Cross Validation Score:",
                    round(search.best_score_, 4)
                )

                st.write("Test Performance")

                st.json(metrics)

            except Exception as e:

                st.error(f"Optimization error: {e}")


# =====================================================
# 16. RESULTS AND EXPORT
# =====================================================

elif selected_page == "Results & Export":

    st.subheader("📈 Model Results & Export")

    model = st.session_state["model"]
    metrics = st.session_state["metrics"]

    if model is None or metrics is None:

        st.warning(
            "Train or optimize a model before viewing results."
        )

    else:

        task = st.session_state["task"]

        y_test = st.session_state["y_test"]
        predictions = st.session_state["predictions"]

        st.markdown("### Model Information")

        st.write(
            "Selected Algorithm:",
            st.session_state["model_name"]
        )

        st.write(
            "Problem Type:",
            task
        )

        # PERFORMANCE METRICS

        st.markdown("### Evaluation Metrics")

        cols = st.columns(len(metrics))

        for col, (name, value) in zip(
            cols, metrics.items()
        ):

            col.metric(name, value)

        st.markdown("---")

        # CLASSIFICATION RESULTS

        if task == "Classification":

            st.markdown("### Confusion Matrix")

            labels = np.unique(
                np.concatenate([
                    np.asarray(y_test),
                    np.asarray(predictions)
                ])
            )

            cm = confusion_matrix(
                y_test,
                predictions,
                labels=labels
            )

            fig = px.imshow(
                cm,
                x=[str(x) for x in labels],
                y=[str(x) for x in labels],
                text_auto=True,
                color_continuous_scale="Greens",
                title="Confusion Matrix"
            )

            st.plotly_chart(fig, width="stretch")

            st.markdown("### Classification Report")

            report = classification_report(
                y_test,
                predictions,
                output_dict=True,
                zero_division=0
            )

            report_df = pd.DataFrame(report).T

            st.dataframe(
                report_df,
                width="stretch"
            )

        # REGRESSION RESULTS

        else:

            results_df = pd.DataFrame({
                "Actual": np.asarray(y_test),
                "Predicted": predictions
            })

            fig = px.scatter(
                results_df,
                x="Actual",
                y="Predicted",
                title="Actual vs Predicted",
                color_discrete_sequence=["#70E0A0"]
            )

            st.plotly_chart(fig, width="stretch")

            results_df["Residual"] = (
                results_df["Actual"] -
                results_df["Predicted"]
            )

            fig2 = px.histogram(
                results_df,
                x="Residual",
                title="Residual Distribution",
                color_discrete_sequence=["#16A36A"]
            )

            st.plotly_chart(fig2, width="stretch")

        # BEST PARAMETERS

        if st.session_state["best_params"]:

            st.markdown("### Optimized Parameters")

            st.json(st.session_state["best_params"])

        # PREDICTION RESULTS

        st.markdown("### Prediction Results")

        result_df = pd.DataFrame({
            "Actual": np.asarray(y_test),
            "Predicted": predictions
        })

        st.dataframe(
            result_df.head(100),
            width="stretch"
        )

        # EXPORT SECTION

        st.markdown("---")

        st.markdown("### Export Your Project")

        col1, col2 = st.columns(2)

        with col1:

            csv_data = result_df.to_csv(
                index=False
            ).encode("utf-8")

            st.download_button(
                "Download Predictions",
                csv_data,
                "model_predictions.csv",
                "text/csv"
            )

            metrics_df = pd.DataFrame(
                list(metrics.items()),
                columns=["Metric", "Value"]
            )

            st.download_button(
                "Download Evaluation Metrics",
                metrics_df.to_csv(
                    index=False
                ).encode("utf-8"),
                "evaluation_metrics.csv",
                "text/csv"
            )

        with col2:

            if st.session_state["df"] is not None:

                st.download_button(
                    "Download Current Dataset",
                    st.session_state["df"].to_csv(
                        index=False
                    ).encode("utf-8"),
                    "processed_dataset.csv",
                    "text/csv"
                )

            model_bytes = io.BytesIO()

            joblib.dump(
                model,
                model_bytes
            )

            st.download_button(
                "Download Trained Model",
                model_bytes.getvalue(),
                "trained_model.joblib",
                "application/octet-stream"
            )

        st.success(
            "Your model evaluation and export are ready!"
        )


# =====================================================
# 17. FOOTER
# =====================================================

st.markdown("---")

st.markdown(
    """
    <div style="text-align:center; color:#70E0A0;">
        ML AutoPilot | Machine Learning Automation
        <br>
        Built with Python, Pandas, Scikit-learn and Streamlit
    </div>
    """,
    unsafe_allow_html=True
)
