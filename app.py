from flask import Flask, render_template, request
import pickle

app = Flask(__name__)

model = pickle.load(open("student_model.pkl", "rb"))

@app.route("/", methods=["GET", "POST"])
def home():
    prediction = ""
    if request.method == "POST":
        hours = float(request.form["hours"])
        attendance = float(request.form["attendance"])
        result = model.predict([[hours, attendance]])
        prediction = "PASS" if result[0] == 1 else "FAIL"

    return render_template("index.html", prediction=prediction)

app.run(debug=True)
