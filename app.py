
from flask import Flask, render_template, request, jsonify
import torch
import re

from model.encoder import Encoder
from model.decoder import Decoder

app = Flask(__name__)

DEVICE = torch.device("cpu")

# LOAD TRAINED MODEL
checkpoint = torch.load(
    "model/translation_model.pth",
    map_location=DEVICE,
    weights_only=False
)

en_vocab = checkpoint["en_vocab"]
fr_vocab = checkpoint["fr_vocab"]

EMBEDDING_SIZE = checkpoint["embedding_size"]
HIDDEN_SIZE = checkpoint["hidden_size"]

encoder = Encoder(
    len(en_vocab), EMBEDDING_SIZE, HIDDEN_SIZE
)

decoder = Decoder(
    len(fr_vocab), EMBEDDING_SIZE, HIDDEN_SIZE
)

encoder.load_state_dict(checkpoint["encoder"])
decoder.load_state_dict(checkpoint["decoder"])

encoder.eval()
decoder.eval()

reverse_fr_vocab = {
    index: word for word, index in fr_vocab.items()
}

def tokenize(sentence):
    return re.findall(r"\w+|[^\w\s]", sentence.lower())

def translate(sentence):

    words = tokenize(sentence)[:13]

    source = [en_vocab["<sos>"]]
    source += [
        en_vocab.get(word, en_vocab["<unk>"])
        for word in words
    ]
    source.append(en_vocab["<eos>"])

    source_tensor = torch.tensor(
        [source], dtype=torch.long
    )

    with torch.no_grad():

        encoder_outputs, hidden = encoder(source_tensor)

        decoder_input = torch.tensor(
            [[fr_vocab["<sos>"]]]
        )

        translated_words = []
        attention_matrix = []

        for _ in range(15):

            prediction, hidden, attention = decoder(
                decoder_input, hidden, encoder_outputs
            )

            token_id = prediction.argmax(1).item()

            attention_matrix.append(
                attention[0, :len(source)].tolist()
            )

            if token_id == fr_vocab["<eos>"]:
                break

            if token_id not in [0, 1]:
                translated_words.append(
                    reverse_fr_vocab.get(token_id, "<unk>")
                )

            decoder_input = torch.tensor([[token_id]])

    return " ".join(translated_words), attention_matrix


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/translate", methods=["POST"])
def translate_text():

    sentence = request.json.get("sentence", "").strip()

    if not sentence:
        return jsonify({"error": "Please enter a sentence."}), 400

    translation, attention = translate(sentence)

    return jsonify({
        "translation": translation,
        "attention": attention,
        "source_tokens": tokenize(sentence)[:13]
    })


if __name__ == "__main__":
    app.run(debug=True)
