from flask import Flask, request, jsonify, render_template
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences
import pickle
# load model
# Load artifacts
model = load_model("language_detection_model (1).h5")
# E:\project\language detection app\language_detection_model (1).h5
with open("tokenizer.pkl", "rb") as f:
    tokenizer = pickle.load(f)
# E:\project\language detection app\tokenizer.pkl
with open("label_encoder.pkl", "rb") as f:
    label_encoder = pickle.load(f)

# constant
max_len=100 # every 100 word to take prediction
# create app
app=Flask(__name__)
# create a end point
@app.route("/", methods=["GET", "POST"])
def home():
    language = ""
    if request.method == "POST":
        text = request.form["text"]
        if text:
            seq = tokenizer.texts_to_sequences([text])
            padded = pad_sequences(seq, maxlen=100, padding='post', truncating='post')
            pred = model.predict(padded)
            lang_index = pred.argmax()
            language = label_encoder.inverse_transform([lang_index])[0]
    return render_template("index.html", language=language)

    
# run the code
if __name__=="__main__":
    app.run(debug=True)