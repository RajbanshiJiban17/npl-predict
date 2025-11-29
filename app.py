# --------------------- IMPORTS ------------------------
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, f1_score

# --------------------- PAGE CONFIG ------------------------
st.set_page_config(
    page_title="NPL Economy Predictor",
    layout="wide",
    initial_sidebar_state="expanded"
)

# --------------------- CUSTOM CSS ------------------------
st.markdown("""
<style>
/* Sidebar Gradient */
[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #4B8BBE 0%, #306998 100%);
    color: white;
    font-weight: bold;
}
/* Sidebar headers */
[data-testid="stSidebar"] .css-1d391kg {
    color: white;
    font-size: 20px;
}
/* Hover effect for dataframe */
.stDataFrame div.row_widget.stCheckbox > div {
    transition: all 0.3s ease;
}
.stDataFrame div.row_widget.stCheckbox > div:hover {
    background-color: #f0f8ff;
}
/* Main header */
h1 { color: #FFD700; text-align: center; }
/* Subheaders */
h2 { color: #FF4500; }
</style>
""", unsafe_allow_html=True)

# --------------------- HEADER ------------------------
st.markdown("<h1>🏏 NPL Cricket Economy Predictor</h1>", unsafe_allow_html=True)
st.markdown("<p style='text-align:center; color: #333333;'>Predict future match economy class with probability & risk level</p>", unsafe_allow_html=True)

# --------------------- LOAD DATA ------------------------
@st.cache_data
def load_data():
    df = pd.read_csv(r"C:\\Users\User\Desktop\python data science\npl\npl.csv")
    num_cols = ['conceded', 'balls', 'wickets', 'economy_rate']
    df[num_cols] = df[num_cols].apply(pd.to_numeric, errors='coerce')
    df = df.dropna(subset=num_cols)
    df['class'] = pd.cut(df['economy_rate'], bins=[0,7,9,50], labels=[0,1,2]).astype(int)
    return df

df = load_data()
X = df[['conceded','balls','wickets']]
y = df['class']

# --------------------- TRAIN MODEL ------------------------
@st.cache_data
def train_model(X, y):
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    model = LogisticRegression(random_state=42, multi_class='ovr', max_iter=500)
    model.fit(X_train_scaled, y_train)
    return model, scaler, X_test_scaled, y_test

model, scaler, X_test_scaled, y_test = train_model(X, y)

# --------------------- SIDEBAR NAVIGATION ------------------------
menu = st.sidebar.selectbox("Navigation", ["🏠 Home", "📊 Model Performance", "🎯 Future Prediction", "📖 Documentation"])

# --------------------- HOME ------------------------
if menu == "🏠 Home":
    st.markdown("""
    <div style='background-color:#FFD700; padding:15px; border-radius:10px; text-align:center;'>
    <h2>Welcome to NPL Economy Rate Predictor</h2>
    <p>Predict economy rate class (Low/Medium/High) for future matches using Logistic Regression.</p>
    </div>
    """, unsafe_allow_html=True)
    st.image(r"C:\Users\User\Desktop\python data science\npl\cricket.jpg", use_container_width=True)

# --------------------- MODEL PERFORMANCE ------------------------
elif menu == "📊 Model Performance":
    st.subheader("Model Performance Metrics")
    y_pred = model.predict(X_test_scaled)
    acc = accuracy_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred, average='weighted')
    
    col1, col2 = st.columns(2)
    col1.metric("Accuracy", f"{acc:.4f}")
    col2.metric("F1 Score", f"{f1:.4f}")
    
    st.text("Classification Report:")
    st.text(classification_report(y_test, y_pred))
    
    cm = confusion_matrix(y_test, y_pred)
    fig, ax = plt.subplots(figsize=(6,4))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax)
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.title("Confusion Matrix")
    st.pyplot(fig)

# --------------------- FUTURE PREDICTION ------------------------
elif menu == "🎯 Future Prediction":
    st.subheader("Predict Future Matches")
    n_matches = st.slider("Select number of future matches", 1, 20, 3)
    future_rows = []

    for i in range(n_matches):
        st.markdown(f"**Match {i+1}**")
        c = st.number_input(f"Conceded Runs", min_value=0, step=1, key=f'c{i}')
        b = st.number_input(f"Balls Bowled", min_value=0, step=1, key=f'b{i}')
        w = st.number_input(f"Wickets Taken", min_value=0, step=1, key=f'w{i}')
        future_rows.append({'conceded': c, 'balls': b, 'wickets': w})
    
    if st.button("Predict & Download CSV"):
        future_data = pd.DataFrame(future_rows)
        future_scaled = scaler.transform(future_data)
        future_class = model.predict(future_scaled)
        future_prob = model.predict_proba(future_scaled)
        
        results = future_data.copy()
        results['Predicted_Class'] = future_class
        results['Prob_Class_0'] = future_prob[:,0]
        results['Prob_Class_1'] = future_prob[:,1]
        results['Prob_Class_2'] = future_prob[:,2]
        
        # Risk Level Color
        def risk_color(cls):
            if cls == 0: return 'Green'
            elif cls == 1: return 'Yellow'
            else: return 'Red'
        results['Risk_Level'] = results['Predicted_Class'].apply(risk_color)
        st.dataframe(results.style.applymap(lambda x: f'background-color: {x}' if x in ['Green','Yellow','Red'] else '', subset=['Risk_Level']))
        
        # Download CSV
        csv = results.to_csv(index=False).encode()
        st.download_button("📥 Download Prediction CSV", csv, "prediction_results.csv", "text/csv")
        
        # Bar Chart
        fig, ax = plt.subplots(figsize=(10,5))
        for i, row in results.iterrows():
            ax.bar(i-0.2, row['Prob_Class_0'], width=0.2, color='green', label='Low' if i==0 else "")
            ax.bar(i, row['Prob_Class_1'], width=0.2, color='yellow', label='Medium' if i==0 else "")
            ax.bar(i+0.2, row['Prob_Class_2'], width=0.2, color='red', label='High' if i==0 else "")
        ax.set_xticks(range(len(results)))
        ax.set_xticklabels([f"Match {i+1}" for i in range(len(results))])
        ax.set_ylabel("Prediction Probability")
        ax.set_title("Future Match Probability")
        ax.legend()
        st.pyplot(fig)

# --------------------- DOCUMENTATION ------------------------
elif menu == "📖 Documentation":
    st.subheader("Project Documentation")
    st.markdown("""
    **Dataset:** NPL cricket stats (`conceded`, `balls`, `wickets`, `economy_rate`)  
    **Target:** Economy Rate Class (0=Low, 1=Medium, 2=High)  
    **Model:** Logistic Regression (linear, interpretable, fast, high accuracy)  
    **Features:** Scaled using StandardScaler  
    **Future Prediction:** Interactive input, predicts class + probability + Risk_Level  
    **Risk Level:** Green=Low, Yellow=Medium, Red=High  
    **Visualization:** Bar chart, styled dataframe  
    **Additional Features:** Slider input, CSV download  
    **Limitations:** Linear assumption, small dataset; retrain recommended with new data  
    """)
