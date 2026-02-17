from flask import Flask, render_template, request
import pickle
import numpy as np

app = Flask(__name__)
model = pickle.load(open("model.pkl", "rb"))

@app.route("/", methods=["GET","POST"])
def index():
    prediction = None
    if request.method == "POST":
        funding = float(request.form["funding"])
        employees = int(request.form["employees"])
        age = int(request.form["age"])

        data = np.array([[funding, employees, age]])
        result = model.predict(data)[0]

        prediction = "Success" if result == 1 else "Failure"

    return render_template("index.html", prediction=prediction)

if __name__ == "__main__":
    app.run(debug=True)
