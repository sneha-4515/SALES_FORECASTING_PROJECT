from flask import Flask

app = Flask(__name__)

@app.route("/")
def hello_world():
    return "<p>Hello, World!</p>"

@app.route("/panda")
def panda():
    return "<p>Hello, panda</p>"

@app.route("/ping")
def ping():
    return "{message:Hello}"
