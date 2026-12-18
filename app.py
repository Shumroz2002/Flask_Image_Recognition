"""Flask web application that predicts hand-sign digits from uploaded images."""
from flask import Flask, render_template, request
from PIL import UnidentifiedImageError

from model import preprocess_img, predict_result

app = Flask(__name__)


@app.route("/")
def main():
    """Show the image upload page."""
    return render_template("index.html")


@app.route("/prediction", methods=["POST"])
def predict_image_file():
    """Predict the digit in the uploaded image and show the result page."""
    uploaded_file = request.files.get("file")
    if uploaded_file is None or uploaded_file.filename == "":
        return render_template("result.html", err="No file was uploaded."), 400

    try:
        img_array = preprocess_img(uploaded_file.stream)
    except (UnidentifiedImageError, OSError, ValueError):
        return render_template("result.html", err="File cannot be processed."), 400

    prediction = predict_result(img_array)
    return render_template("result.html", predictions=str(prediction))


if __name__ == "__main__":
    app.run(port=9000, debug=True)
