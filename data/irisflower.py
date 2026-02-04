from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score,classification_report,confusion_matrix
import seaborn as sns
import matplotlib.pyplot as plt
import joblib
import os

iris = load_iris()

X = iris['data']
y = iris['target']

X_train, X_test, y_train,y_test = train_test_split(X, y , test_size = 0.3, random_state = 1)

model = LogisticRegression(max_iter=200)
model.fit(X_train,y_train)
pred = model.predict(X_test)
acc = accuracy_score(y_test,pred)
report = classification_report(y_test,pred)

cm = confusion_matrix(y_test,pred)

sns.heatmap(cm, annot= True, fmt='d', cmap='Blues')
plt.xlabel('Predicted')
plt.ylabel('Actual')
plt.title('Confusion Matrix')
plt.show()

sns.scatterplot(x = X_test[:,0], y = X_test[:,1], hue = pred, palette = 'coolwarm')
plt.xlabel(iris['feature_names'][0])
plt.ylabel(iris['feature_names'][1])
plt.title('Iris Flower Predictions')
plt.show()

print(f'Accuracy: {acc}')
print(f'Classification Report:{report}')


BASE_DIR = os.path.dirname(os.path.abspath(__file__))
model_path = os.path.join(BASE_DIR, 'iris_model.pkl')

joblib.dump(model ,model_path)

print("\nmodel saved as iris_model.pkl")