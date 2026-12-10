import os
os.environ['HF_HUB_DISABLE_PROGRESS_BARS'] = '1'
import re, json, torch, warnings
import pandas as pd
import numpy as np
import torch.nn as nn
import torch.nn.functional as F
from functools import partial
from sklearn.metrics import roc_curve, roc_auc_score
from sklearn.linear_model import LogisticRegression
from transformers import AutoTokenizer,\
                        get_linear_schedule_with_warmup,\
                        AutoModel,\
                        AutoModelForMaskedLM,\
                        DataCollatorForLanguageModeling,\
                        AutoModelForSeq2SeqLM,\
                        AutoModelForSequenceClassification,\
                        logging as log
log.set_verbosity_error()
log.disable_progress_bar()
warnings.filterwarnings('ignore', message='Detected call of')

SEED = 42
BASE = '/content/drive/MyDrive/IW_new'
XLMR = 'xlm-roberta-base'
LANGS = {'lv': 'Latvian', 'lt': 'Lithuanian'}
DEV = 'cuda' if torch.cuda.is_available() else 'cpu'

BASELINE = f'{BASE}/models/xlmr_ru_baseline_multitude'
DATA = f'{BASE}/data'
MULTI = f'{BASE}/data/multitude.csv'
FULL_CSV = f'{DATA}/full_lv_lt.csv'
PILOT_CSV = f'{DATA}/pilot_lv_lt.csv'

MODELS = f'{BASE}/models'
RES = f'{BASE}/results'
ADP = f'{BASE}/models/adapters'

tok = AutoTokenizer.from_pretrained(XLMR)

#---------------------------------------------------------------------
# DATA
# trim a sentence to 900-1500 characters while getting full sentences
def cut(text, n=1500):
    # replace consecutive spaces/newlines with one space
    text = re.sub(r'\s+', ' ', text).strip()
    if len(text) <= n:
        return text
    t = text[:n]
    # find last full sentence
    end = max(t.rfind('. '), t.rfind('! '), t.rfind('? '))
    # if long enough (> .6) return last full sentence, else original
    return t[:end + 1] if end > n * .6 else t

# load labeled Russian data from multitude
def load_multitude_ru():
    mu = pd.read_csv(MULTI)
    ru = mu[mu.language == 'ru'].copy()
    train, test = ru[ru.split == 'train'], ru[ru.split == 'test']
    human, ai = train[train.label == 0], train[train.label == 1]
    # same num of human vs ai, selected from every model equally
    num_per_model = len(human) // ai.multi_label.nunique()
    ai = ai.groupby('multi_label', group_keys=False)\
        .apply(lambda g: g.sample(num_per_model, random_state=SEED))

    # shuffle and combine
    train = pd.concat([human, ai]).sample(frac=1, random_state=SEED)
    return train[['text', 'label']].reset_index(drop=True), \
        test[['text', 'label']].reset_index(drop=True)

# ~train/test split for full Latvian and Lithuanian dataset
def load_full_dataset():
    full = pd.read_csv(FULL_CSV)
    test = {l: full[(full.lang == l) & (full.split == 'test')]\
            .reset_index(drop=True) for l in LANGS}
    # ~train, but each time only a small number is selected
    pool = {l: full[(full.lang == l) & (full.split == 'pool')]\
                .reset_index(drop=True) for l in LANGS}
    return test, pool

# for dataframe, pick half human half ai
def sample_balanced(df, n, seed=0):
    k = n // 2
    human = df[df.label == 0].sample(k, random_state=seed)
    ai = df[df.label == 1].sample(k, random_state=seed)
    return pd.concat([human, ai]).reset_index(drop=True)

# load file line by line
def read_jsonl(path):
    if not os.path.exists(path):
        return []
    with open(path) as f:
        return [json.loads(line) for line in f]

# adding a line to a file
def append_jsonl(path, newline):
    with open(path, 'a') as f: # append mode
        f.write(json.dumps(newline, ensure_ascii=False) + '\n')

#---------------------------------------------------------------------
# STATS
# True positive rate at controlled false positive rate
def tpr_at_fpr(labels, scores, target=.01):
    fpr, tpr, _ = roc_curve(labels, scores)
    # interpolate the cutoff value
    return float(np.interp(target, fpr, tpr))

# 95% confidence intervals (bootstrap) 
def auc_ci(labels, scores):
    rng = np.random.default_rng(SEED)
    labels, scores = np.asarray(labels), np.asarray(scores)
    aucs = []
    # run bootstrap tests 1000 times using current data
    for _ in range(1000):
        idx = rng.integers(0, len(labels), len(labels))
        # as long as both human and ai present, append
        if len(np.unique(labels[idx])) == 2:
            aucs.append(roc_auc_score(labels[idx], scores[idx]))
    return np.percentile(aucs, [2.5, 97.5]).round(3)

# give all metrics
def summarize(method, labels, scores, lang, n_labels=0, seed=0):
    labels, scores = np.asarray(labels), np.asarray(scores)
    lo, hi = auc_ci(labels, scores)
    return {
        'method': method,
        'lang': lang,
        # how many labeled training datapoints
        'n_labels': n_labels,
        'seed': seed,
        'n': len(labels),
        'auroc': round(roc_auc_score(labels, scores), 3),
        'auroc_lo': lo,
        'auroc_hi': hi,
        'acc@0.5': round(float(np.mean((scores > .5) == labels)), 3),
        'tpr@1%fpr': round(tpr_at_fpr(labels, scores), 3),
        'mean p(AI) human': round(float(scores[labels == 0].mean()), 3),
        'mean p(AI) AI': round(float(scores[labels == 1].mean()), 3),
    }

# Cohen's d, measuring statistical difference between two labels
def cohen_d(a, b):
    a, b = a.dropna(), b.dropna()
    sd = np.sqrt(((len(a) - 1) * a.var() + \
                    (len(b) - 1) * b.var()) /(len(a) + len(b) - 2))
    return (a.mean() - b.mean()) / sd if sd > 0 else np.nan

# evaluate difference in AUROC between two methods with CI's
def paired_auc_diff(labels, scores1, scores2):
    rng = np.random.default_rng(SEED)
    labels, scores1, scores2 = np.asarray(labels), \
        np.asarray(scores1), np.asarray(scores2)
    diffs = []
    for _ in range(1000):
        idx = rng.integers(0, len(labels), len(labels))
        # for every trial, calculate the difference in AUROC
        if len(np.unique(labels[idx])) == 2:
            diffs.append(roc_auc_score(labels[idx], scores1[idx]) \
                        - roc_auc_score(labels[idx], scores2[idx]))
    diff = roc_auc_score(labels, scores1) \
        - roc_auc_score(labels, scores2)
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    return round(diff, 3), round(lo, 3), round(hi, 3)

#---------------------------------------------------------------------
# TRAIN
# process data in batches and hand to GPU
def batches(df, size, feats_col=None):
    for i in range(0, len(df), size):
        b = df.iloc[i:i + size]
        # tokenize the text 
        enc = tok(b.text.tolist(), truncation=True, max_length=512, \
            padding=True, return_tensors='pt')
        # if there are features, parse them separately
        f = torch.tensor(b[feats_col].values, dtype=torch.float32).\
            to(DEV) if feats_col else None
        # outputs tokens, padding mask, which cols are feats, and labs
        yield enc['input_ids'].to(DEV), enc['attention_mask'].to(DEV),\
              f, torch.tensor(b.label.values).to(DEV)

# get human vs AI scores for each text, can change model
def get_logits(model, ids, mask, f=None):
    if isinstance(model, Detector):
        return model(ids, mask, f)
    return model(ids, mask).logits

# train the classifier
def train_clf(model, params, df, steps, lr, size=8, seed=0, feat_cols=None):
    torch.manual_seed(seed)
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=.01)
    # warmup to prevent bad early jumps
    sched = get_linear_schedule_with_warmup(opt, steps // 10, steps)
    # prevent vanishing gradients if underflow
    scaler = torch.amp.GradScaler('cuda')
    model.train()
    step, epoch = 0, 0
    # use fixed steps to account for small training data
    while step < steps:
        shuffled = df.sample(frac=1, random_state=seed + epoch)
        for ids, mask, f, labels in batches(shuffled, size, feat_cols):
            with torch.autocast('cuda', dtype=torch.float16):
                loss = F.cross_entropy(get_logits(model, ids, mask, f).\
                                       float(), labels)
            # compute gradients and update weights
            opt.zero_grad()
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()

            step += 1
            if step >= steps:
                break
        epoch += 1
    return model

# evaluate the p(AI) for each text
@torch.no_grad()
def score(model, df, size=32, feat_cols=None):
    model.eval()
    probs = []
    for ids, mask, f, _ in batches(df, size, feat_cols):
        with torch.autocast('cuda', dtype=torch.float16):
            logits = get_logits(model, ids, mask, f)
        # turn into probability and only score the AI score, free GPU
        probs.append(torch.softmax(logits.float(), dim=-1)[:, 1].cpu())
    # glue and turn into array
    return torch.cat(probs).numpy()

# save labels and scores for later comparison
def save_scores(name, lang, labels, scores):
    pd.DataFrame({'label': np.asarray(labels), 'score': scores}).\
        to_csv(f'{RES}/scores_{name}_{lang}.csv', index=False)

#---------------------------------------------------------------------
# ADAPTERS
# smaller layer to remember essentials, reducing complexity and
# mitigate overfitting
class Bottleneck(nn.Module):
    def __init__(self, size, r=16):
        super().__init__()
        # shrinking then expanding
        self.down = nn.Linear(size, size // r)
        self.up = nn.Linear(size // r, size)
        nn.init.zeros_(self.up.weight)
        nn.init.zeros_(self.up.bias)

    def forward(self, h):
        x = self.down(h)
        x = F.relu(x)
        x = self.up(x)
        # residual connection
        return h + x

# store the adapters and plug them into main model
class AdapterBank(nn.Module):
    def __init__(self, size, n_layers, langs=('ru', 'lv', 'lt'), r=16):
        super().__init__()
        # create one for each layer for each language
        self.lang = nn.ModuleDict({l: nn.ModuleList([Bottleneck(size,
                     r) for _ in range(n_layers)]) for l in langs})
        # detection layer only trained on Russian
        self.detection = nn.ModuleList([Bottleneck(size, r) 
                                for _ in range(n_layers)])
        self.active_lang = None
        # control if the detection layer is run
        self.use_detection = True

    # plug the layers into the model
    def install(self, model):
        # find the module that contains all layer info
        for name, module in model.named_modules():
            if name.endswith('encoder.layer'):
                layers = module
                break
    
        for i, layer in enumerate(layers):
            # get an adapter for each layer
            layer.output.register_forward_hook(partial(self.run_adapters, i))

    # run adapter based on language and whether detection
    def run_adapters(self, i, module, inputs, h):
        if self.active_lang:
            h = self.lang[self.active_lang][i](h)
        if self.use_detection:
            h = self.detection[i](h)
        return h

# a full detector using an adapter bank
class Detector(nn.Module):
    def __init__(self, bank, n_feats=0):
        super().__init__()
        # load XLM-R base, into vectors
        self.enc = AutoModel.from_pretrained(XLMR)
        # freeze all XLM-R parameters
        for p in self.enc.parameters():
            p.requires_grad = False
        self.bank = bank
        bank.install(self.enc)
        size = self.enc.config.hidden_size
        self.head = nn.Sequential(
            nn.Dropout(.1),
            nn.Linear(size, size),
            nn.Tanh(), # activation
            nn.Dropout(.1),
            nn.Linear(size, 2)
        )
        self.feat = None
        if n_feats:
            self.feat = nn.Linear(n_feats, 2)
            nn.init.zeros_(self.feat.weight)
            nn.init.zeros_(self.feat.bias)

    def forward(self, ids, mask, f=None):
        # use <s> as summary token, mask hides padding
        h = self.enc(ids, mask).last_hidden_state[:, 0]
        logits = self.head(h)
        # if features are included, combine all values
        if self.feat is not None:
            logits = logits + self.feat(f) # calculate using feat vals
        return logits

# without the detection adapters trained
def make_detector(n_feats=0):
    bank = AdapterBank(768, 12) # XLM-R architecture
    for l in ['ru', 'lv', 'lt']:
        bank.lang[l].load_state_dict(torch.load(f'{ADP}/lang_{l}.pt'))
    return Detector(bank, n_feats).to(DEV)

# get detection adapter using prev data
def load_detector(n_feats=0):
  det = make_detector(n_feats)
  ck = torch.load(f'{ADP}/detector_task_ru.pt')
  det.bank.detection.load_state_dict(ck['task'])
  det.head.load_state_dict(ck['head'])
  return det

# separate training for language adapters (non-classficiation)
def train_lang_adapter(lang, steps=2000):
    path = f'{ADP}/lang_{lang}.pt'
    if os.path.exists(path): # protected in-place adapters
        return
    # create masked language model
    mlm = AutoModelForMaskedLM.from_pretrained(XLMR).to(DEV)
    for p in mlm.parameters(): # freeze XLM-R
        p.requires_grad = False
    bank = AdapterBank(768, 12).to(DEV)
    bank.install(mlm)
    bank.active_lang, bank.use_detection = lang, False
    # read Wikipedia human data
    docs = open(f'{DATA}/mlm_{lang}.txt').read().split('\n')
    ids = tok(docs, add_special_tokens=False)['input_ids']

    # into one list for chunk processing
    flat = []
    for d in ids:
        for t in d + [tok.sep_token_id]: # end marker after article
            flat.append(t)

    # cut into 256-token-long chunks with beginning and ending
    L = 254
    chunks = []
    for i in range(0, len(flat) - L, L):
        middle = flat[i:i + L]
        chunk = [tok.cls_token_id] + middle + [tok.sep_token_id]
        chunks.append(chunk)

    # hides 15% of the data to guess
    masker = DataCollatorForLanguageModeling(tok, mlm_probability=.15)
    opt = torch.optim.AdamW(bank.lang[lang].parameters(), lr=1e-4)
    scaler = torch.amp.GradScaler('cuda')
    rng = np.random.default_rng(SEED)
    mlm.train()
    for _ in range(steps):
        # select random chunks and store the token numbers
        batch = masker([{'input_ids': chunks[j]}
                         for j in rng.integers(0, len(chunks), 16)])
        ids = batch['input_ids'].to(DEV)
        labels = batch['labels'].to(DEV)
        with torch.autocast('cuda', dtype=torch.float16):
            h = mlm.roberta(ids).last_hidden_state
            m = labels != -100
            # loss only on hidden words
            loss = F.cross_entropy(mlm.lm_head(h[m]).float(), labels[m])
        # calculate gradients update weights
        opt.zero_grad()
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()
    # save work
    torch.save(bank.lang[lang].state_dict(), path)

#---------------------------------------------------------------------
# TRANSLATION
# No Language Left Behind translator setup
def load_translator():
    NLLB = 'facebook/nllb-200-distilled-600M'
    # turn text into token
    mt_tok = AutoTokenizer.from_pretrained(NLLB)
    # token translation, half the bits in each weight to speed up
    mt = AutoModelForSeq2SeqLM.from_pretrained(NLLB).half().to(DEV).eval()
    return mt_tok, mt

# use the translator to translate text
@torch.no_grad()
def translate_texts(texts, lang, mt_tok, mt, size=32):
    name = {'lv': 'lvs_Latn', 'lt': 'lit_Latn'}
    mt_tok.src_lang = name[lang]
    rus = mt_tok.convert_tokens_to_ids('rus_Cyrl')
    out = []
    for text in texts:
        # split by punctuation
        sentences = re.split(r'(?<=[.!?])\s+', text)
        ru = []
        for i in range(0, len(sentences), size):
            # tokenize the sentence with padding
            enc = mt_tok(sentences[i:i + size], return_tensors='pt',
                padding=True,truncation=True, max_length=256).to(DEV)
            # pass in to generate russian tokens, pick best out of 2
            g = mt.generate(**enc, forced_bos_token_id=rus, 
                            max_new_tokens=256, num_beams=2)
            ru += mt_tok.batch_decode(g, skip_special_tokens=True)
        out.append(' '.join(ru))
    return out

#---------------------------------------------------------------------
# LINGUISTICS
# load Stanza in the three languages
def load_stanza():
    import stanza
    # needed processes: split words, POS, dictionary form, dependency
    procs = 'tokenize,pos,lemma,depparse'
    nlp = {}
    for l in ['ru', 'lv', 'lt']:
        stanza.download(l, processors=procs, verbose=False)
        nlp[l] = stanza.Pipeline(l,
                                 processors=procs,
                                 use_gpu=True,
                                 verbose=False,
                                 tokenize_batch_size=64,
                                 pos_batch_size=3000,
                                 depparse_batch_size=3000)
    return nlp

# helper function that finds the linguistic depth of a sentence
def depth(sentence):
    # log dependency for each word
    head = {w.id: w.head for w in sentence}
    best = 0
    for w in sentence:
        h, d = w.id, 0
        # keep climbing the tree until reaching root
        while head.get(h, 0):
            h, d = head[h], d + 1
        best = max(best, d)
    return best

# helper function for features to get word order stats
def word_order(sentences):
    # number of having SV(O) and number of strict SV(O) order
    sv = sv_n = svo = svo_n = 0
    dep_len = []
    for sen in sentences:
        kids = {}
        for w in sen.words:
            if w.head:
                # dist between word and its boss
                dep_len.append(abs(w.id - w.head))
                # add word to employee list
                kids.setdefault(w.head, []).append(w)
        for v in sen.words:
            # only process verbs
            if v.upos not in ('VERB', 'AUX'):
                continue
            # for dependencies, log the subjects
            subj = [c for c in kids.get(v.id, []) 
                    if c.deprel.startswith('nsubj')]
            obj = [c for c in kids.get(v.id, []) # log objects
                   if c.deprel in ('obj', 'iobj')]
            if subj:
                sv_n += 1
                sv += subj[0].id < v.id # order check
            if subj and obj:
                svo_n += 1
                svo += subj[0].id < v.id < obj[0].id
    rate = lambda a, n: a / n if n else np.nan # handles div by 0
    return rate(sv, sv_n), rate(svo, svo_n), \
        np.mean(dep_len) if dep_len else np.nan

# extract key linguistic features
def features(doc):
    sentences = doc.sentences
    # parse words, remove punctuations
    words = []
    for s in sentences:
        for w in s.words:
            if w.upos != 'PUNCT':
                words.append(w)

    # not worth it if shorter than 20 words
    if len(words) < 20:
        return None 

    # count total number of puntuations 
    n_punct = 0
    for s in sentences:
        for w in s.words:
            n_punct += (w.upos == 'PUNCT')
    
    word_len = np.array([len(w.text) for w in words])

    # sentence length
    sen_len = []
    for s in sentences:
        count = 0
        for w in s.words:
            count += (w.upos != 'PUNCT')
        sen_len.append(count)
    sen_len = np.array(sen_len)
    # part of speech ratio
    pos = pd.Series([w.upos for w in words]).value_counts(normalize=True)

    # use grammar tags to get ratio of different cases
    feats = [w.feats or '' for w in words] # grammar tags
    case_names = []
    for f in feats:
        if 'Case=' in f:
            # get the name in the 1st parentheses
            name = re.search(r'Case=(\w+)', f).group(1)
            case_names.append(name)
    case = pd.Series(case_names, dtype=object).\
        value_counts(normalize=True)
    
    sv, svo, dep_len = word_order(sentences)
    return {
        'Average Word Length': word_len.mean(),
        'Word Length std': word_len.std(),
        'Average Sentence Length': sen_len.mean(),
        'Sentence Length std': sen_len.std(),
        'Noun Ratio': pos.get('NOUN', 0),
        'Verb Ratio': pos.get('VERB', 0),
        'Adjective Ratio': pos.get('ADJ', 0),
        'Adverb Ratio': pos.get('ADV', 0),
        'Pronoun Ratio': pos.get('PRON', 0),
        'Proper Noun Ratio': pos.get('PROPN', 0),
        'Connective Ratio': sum(pos.get(u, 0) 
                                for u in ('CCONJ', 'SCONJ')),
        'Punctuation per Word': n_punct / len(words),
        'SV': sv,
        'SVO': svo,
        'Average Dependency Length': dep_len,
        'Depth of Nest': np.mean([depth(s.words) for s in sentences]),
        'Nominative Case': case.get('Nom', 0),
        'Genitive Case': case.get('Gen', 0),
        'Number of Cases in Text': (case > 0).sum(),
        'Inflections per Word': np.mean([f.count('|') + 1 
                                         if f else 0 for f in feats])
    }

# run feature extraction on text in df
def extract_features(df, nlp, lang):
    rows = []
    for t in df.text:
        doc = nlp[lang](t)
        f = features(doc)
        rows.append(f if f else {})
    out = pd.DataFrame(rows, index=df.index)
    out['label'] = df.label.values
    return out

# get z-score to standardize with respect to each language
def normalize_per_language(feats, ref, cols):
    mean, std = ref[cols].mean(), ref[cols].std()
    return((feats[cols] - mean) / std).fillna(0)
