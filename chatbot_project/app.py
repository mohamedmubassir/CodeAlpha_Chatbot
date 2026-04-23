from flask import Flask, render_template, request
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

app = Flask(__name__)

questions = ["what is ai", "what is python", "what is internship"]
answers = ["AI means Artificial Intelligence",
           "Python is a programming language",
           "Internship is practical training"]

vectorizer = TfidfVectorizer()
X = vectorizer.fit_transform(questions)

@app.route("/", methods=["GET", "POST"])
def index():
    response = ""
    if request.method == "POST":
        user_input = request.form["message"]

        user_vec = vectorizer.transform([user_input])
        similarity = cosine_similarity(user_vec, X)

        index_match = similarity.argmax()
        response = answers[index_match]

    return render_template("index.html", response=response)

if __name__ == "__main__":
    app.run(debug=True)