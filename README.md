# 🌸 Iris Flower Classification 

A machine learning web application that classifies iris flowers into **Setosa**, **Versicolor**, or **Virginica** based on flower measurements.  
The model is trained using the **Iris dataset** and deployed with **Streamlit** using a modern **black & pink UI**.

---

## 📌 Project Overview

This project demonstrates the complete machine learning workflow:
- Data preprocessing
- Model training and evaluation
- Visualization (confusion matrix & scatter plot)
- Model persistence
- Web deployment using Streamlit

The application allows users to input flower measurements using sliders and instantly receive predictions with confidence scores.

---

## 🧠 Machine Learning Details

- **Dataset:** Iris Dataset (scikit-learn)
- **Algorithm:** Logistic Regression
- **Features Used:**
  - Sepal Length
  - Sepal Width
  - Petal Length
  - Petal Width
- **Evaluation Metrics:**
  - Accuracy
  - Precision
  - Recall
  - F1-score
  - Confusion Matrix
- **Accuracy Achieved:** ~98%

---

## 🖥️ Web App Features

- 🌸 Interactive sliders for input
- 🎨 Black & Pink modern UI
- 📊 Prediction confidence display
- 💾 Saved trained model (`iris_model.pkl`)
- ⚡ Real-time predictions

---

IrisFlower/
├── data/
│ ├── irisflower.py # Model training & evaluation
│ ├── iris_model.pkl # Saved ML model
│
├── app.py # Streamlit web app



## 📁 Project Structure

