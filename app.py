from flask import Flask, render_template, request
from src.predict import predict_sms
import threading
import webbrowser

app = Flask(__name__)


# ---------------- AUTO BROWSER ----------------
def open_browser():
    webbrowser.open_new("http://127.0.0.1:5000")


# ---------------- HOME ROUTE ----------------
@app.route("/", methods=["GET", "POST"])
def index():
    result = None
    confidence = None
    sms = ""

    if request.method == "POST":
        sms = request.form.get("sms", "").strip()

        if sms == "":
            result = "Please enter SMS text"
            confidence = 0
        else:
            try:
                result, confidence = predict_sms(sms)
            except Exception as e:
                result = f"Error: {str(e)}"
                confidence = 0

    return render_template(
        "index.html",
        result=result,
        confidence=confidence,
        sms=sms
    )


# ---------------- RUN APP ----------------
if __name__ == "__main__":
    threading.Timer(1.0, open_browser).start()
    app.run(debug=True)