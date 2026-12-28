from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
from sklearn.linear_model import LogisticRegression
import joblib

def train_model():
    iris = load_iris()
    x_train,x_test,y_train,y_test = train_test_split(
        iris.data,
        iris.target,
        test_size=0.2,
        random_state=42,
        stratify=iris.target
    )
    
    model = LogisticRegression(max_iter=200)
    model.fit(x_train,y_train)
    
    pred = model.predict(x_test)
    accuracy = accuracy_score(y_test,pred)
    
    joblib.dump(model,"iris_model.joblib")
    print("Model training completed.")
    print(f"Test Accuracy: {accuracy:.2f}")
    print("Saved model : iris_model.joblib")
    return accuracy

if __name__=="__main__":
    train_model()