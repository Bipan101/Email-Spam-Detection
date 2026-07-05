from flask import Flask, render_template, request
import pickle
import numpy as np

tokenizer = pickle.load(open("./models/cv.pkl", "rb"))
model = pickle.load(open("./models/clf.pkl", "rb"))

app = Flask(__name__)

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    if request.method == "POST":
        email = request.form.get('content', '')
        
        if not email.strip():
            return render_template("index.html", prediction="Error", confidence="0.00%", email=email)

        tokenized_email = tokenizer.transform([email])
        probabilities = model.predict_proba(tokenized_email)[0]
        
        prediction_index = np.argmax(probabilities)
        confidence = probabilities[prediction_index] * 100
        predicted_class = model.classes_[prediction_index]
        
        label = "Spam" if predicted_class == 1 else "Not Spam (Ham)"
        confidence_text = f"{confidence:.2f}%"
        
        return render_template(
            "index.html", 
            prediction=label, 
            confidence=confidence_text, 
            email=email
        )

if __name__ == "__main__":
    app.run(debug=True, host='0.0.0.0', port=5000)