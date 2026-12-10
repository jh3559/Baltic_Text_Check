import re, json, threading, torch, stanza
import numpy as np
import pandas as pd
from utils import AdapterBank, Detector, features, cut, tok

LANGS = {'lv': 'Latvian',
         'lt': 'Lithuanian'}

FEATURES = json.load(open('models/chosen_features.json'))

DESCRIPS = {
    'Punctuation per Word': 
    'How many punctuation marks the text uses per word.',

    'Average Sentence Length': 
    'How many words a sentence has on average.',

    'Connective Ratio': 
    'Share of words that link ideas, like "and", "but", "because".', 

    'Adjective Ratio': 'Share of words that are adjectives.',
    'Depth of Nest': 'How deeply clauses are stacked inside each other.',
    'Average Word Length': 'How many letters a word has on average.'
}

bank = AdapterBank(768, 12) # create adapters based on XLM-R size
for lang in LANGS: # load language adapters
    bank.lang[lang].load_state_dict(
        torch.load(f'models/lang_{lang}.pt', map_location='cpu'))
det = Detector(bank).eval()

joint, stats, nlp = {}, {}, {}
for lang in LANGS:
    # trained weights
    joint[lang] = torch.load(f'models/joint_{lang}.pt', 
                             map_location='cpu')
    # get feature stats for normalization
    stats[lang] = pd.read_csv(f'models/stats_{lang}.csv', index_col=0)
    # feature extractor
    nlp[lang] = stanza.Pipeline(lang, 
                                processors='tokenize,pos,lemma,depparse', 
                                use_gpu=False, 
                                verbose=False)

lock = threading.Lock()     # one request at a time to prevent switch
MAX_CHARS = 20000           # longer texts are cut to 20000
CHUNK_LEN = 1500            # process in chunks for XLM-R input

def chunks(text):
    pieces, current = [], ''
    for sentence in re.split(r'(?<=[.!?])\s+', text):
        # if exceeeding 1500 chars, append new chunk
        if current and len(current) + len(sentence) > CHUNK_LEN:
            pieces.append(current)
            current = ''
        # otherwise just append to the current chunk
        current = (current + ' ' + sentence).strip()
    pieces.append(current)
    return pieces

def analyze(text, lang):
    # spaces and new lines are treated as one space
    text = re.sub(r'\s+', ' ', text).strip()
    truncated = len(text) > MAX_CHARS # flag for display
    text = cut(text, MAX_CHARS)

    with lock, torch.no_grad():
        f = features(nlp[lang](text))
        if not f: 
            return None # too short
        # turn selected cols into float pd
        raw = pd.Series(f)[FEATURES].astype(float)
        # standardize and handle missing
        z = ((raw - stats[lang]['mean']) / stats[lang]['std']).fillna(0)

        det.bank.active_lang = lang
        det.bank.detection.load_state_dict(joint[lang]['task'])
        det.head.load_state_dict(joint[lang]['head'])
        pieces = chunks(text)
        enc = tok(pieces, 
                  truncation=True, 
                  max_length=512, 
                  padding=True, 
                  return_tensors='pt')
        h = det.enc(enc['input_ids'], enc['attention_mask'])\
            .last_hidden_state[:, 0] # pass thru model
        logits = det.head(h) # get prediction through last layer

    w, b = joint[lang]['feat']['weight'], joint[lang]['feat']['bias']
    w = (w[1] - w[0]).numpy()
    # average over different chunks
    text_part = float((logits[:, 1] - logits[:, 0]).mean())
    contrib = w * z.values
    # combine bias, adapter score and feature score
    total = text_part + float(b[1] - b[0]) + contrib.sum()
    p_ai = 1 / (1 + np.exp(-total)) # ai score

    feats = []
    for name, value, zi, c in zip(FEATURES, raw.values, z.values, contrib):
        feats.append({'name': name,
                      'description': DESCRIPS.get(name),
                      'value': round(float(value), 3),
                      'z': round(float(zi), 2),
                      'contribution': round(float(c), 3)})
    feats.sort(key=lambda x: abs(x['contribution']), reverse=True)

    return {'p_ai': round(float(p_ai), 4),
            'text_part': round(text_part, 3),
            'features_part': round(float(contrib.sum()), 3),
            'features': feats,
            'chunks': len(pieces),
            'truncated': truncated}
