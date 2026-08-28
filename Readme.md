# 🎓 Student Placement Predictor

A beginner-friendly, end-to-end Machine Learning classification project that predicts whether a student gets placed based on their **CGPA** and **IQ** scores.

---

## 📌 Project Overview
This project demonstrates the complete lifecycle of a simple machine learning classification pipeline:
1. **Data Preprocessing & EDA:** Exploring relationships with scatter plots and cleaning unneeded columns.
2. **Feature Scaling:** Standardizing features using `StandardScaler`.
3. **Train-Test Split:** Splitting dataset into training ($90\%$) and testing ($10\%$) sets.
4. **Model Training:** Training a `LogisticRegression` classifier.
5. **Model Evaluation:** Measuring model accuracy on unseen test data.
6. **Model Serialization:** Exporting the trained model using `pickle` (`model.pkl`) for deployment.

---

## 📊 Dataset Details
The dataset consists of $100$ records with the following attributes:

| Feature | Type | Description |
| :--- | :--- | :--- |
| `cgpa` | Float | Cumulative Grade Point Average |
| `iq` | Integer / Float | Student's IQ score |
| `placement` | Binary (0 / 1) | **Target variable** (`1` = Placed, `0` = Not Placed) |

---

## 🛠️ Tech Stack & Libraries
* **Python 3**
* **Pandas** – Data manipulation and analysis
* **Matplotlib / Seaborn** – Data visualization and decision boundary plotting
* **Scikit-Learn (`sklearn`)** – Feature scaling, model training (`LogisticRegression`), and evaluation
* **Pickle** – Model serialization

---

## 🚀 How to Run Locally

### 1. Clone the repository
```bash
git clone https://github.com/<your-username>/<your-repo-name>.git
cd <your-repo-name>
```

### 2. Install dependencies
```bash
pip install pandas scikit-learn matplotlib
```

### 3. Run the Notebook
Open `firstML.ipynb` in Google Colab or Jupyter Notebook:
```bash
jupyter notebook firstML.ipynb
```

---

## 📦 Using the Saved Model
```python
import pickle
import numpy as np

# Load the trained model
with open('model.pkl', 'rb') as f:
    model = pickle.load(f)

# Sample input: [scaled_cgpa, scaled_iq]
sample_input = np.array([[0.5, 1.2]])
prediction = model.predict(sample_input)

print("Placed" if prediction[0] == 1 else "Not Placed")
```

---

## 👤 Author
* **First ML Project** – Built as part of learning the fundamentals of Machine Learning.