from flask import Flask, request, jsonify, render_template
from model import analyze, LANGS

# google form for feedback
FORM_URL = 'https://forms.gle/KL8FVgCgdFGWu78y5' 

app = Flask(__name__)

# render home page
@app.get('/')
def index():
    return render_template('index.html', form_url=FORM_URL)

# analyze input text, never saved
@app.post('/analyze')
def api_analyze():
    data = request.get_json()
    text = (data.get('text') or '').strip()
    lang = data.get('lang')
    if lang not in LANGS: # protect against API request
        return jsonify(error='Choose Latvian or Lithuanian.'), 400
    result = analyze(text, lang)
    if result is None:
        return jsonify(error='Please paste a longer text '
                        'with at least 20 words in it.'), 400
    return jsonify(result)

if __name__ == '__main__':
    app.run(port=7860, debug=True)
