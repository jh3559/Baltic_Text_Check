# Baltic_Text_Check

Baltic Text Check: Few-Label AI-Text Detection for Latvian and Lithuanian

Princeton University, COS Independent Work, Fall 2026 Author: Jay Huo · Adviser: Prof. Robert Fish

Live app: [LINK TO HUGGING FACE SPACE]
Demo video: [LINK]
Paper: [LINK TO PDF, once submitted]

What this is

AI-text detectors are built mainly for English and a few large languages. This project asks whether a detector for a low-resource language can be built from only a handful of labeled examples by transferring from a related high-resource "anchor" language.

The model learns detection on Russian (MULTITuDE), then adapts to Latvian and Lithuanian:

Frozen XLM-R base with MAD-X-style adapters: one language adapter per language (RU / LV / LT) trained on unlabeled text, plus one detection adapter trained on labeled data.
Six linguistic features from Stanza (punctuation per word, average sentence length, connective ratio, adjective ratio, depth of nesting, average word length), z-scored per language.
Joint fusion: the detector head and a small feature layer are added together and fine-tuned on N labeled Latvian or Lithuanian texts.
Main results (AUROC on held-out test texts)
Labels	LV: joint fusion	LT: joint fusion
10	0.927	0.963
50	0.961	0.980
500	0.986	0.992
Features carry the model when labels are few (up to +0.13 AUROC over the adapter alone); the adapter catches up by 500 labels. Joint fusion stays within 0.01 of the best method at every label budget.
Starting from the Russian detector adds up to +0.19 AUROC with 50 or fewer labels.
Caveats: one human source (Wikipedia), one generator (Gemini, prompted for Wikipedia style), single random seed. See the paper for details.
Repository layout
notebooks/
  01_[NAME].ipynb      [what it does, e.g. build LV/LT dataset: Wikipedia + Gemini]
  02_[NAME].ipynb      [e.g. train language adapters (masked language modeling)]
  03_[NAME].ipynb      [e.g. train Russian detector on MULTITuDE]
  04_[NAME].ipynb      [e.g. extract Stanza features]
  05_[NAME].ipynb      joint fusion experiments, ablations, plots
utils.py               shared model code (adapters, detector, training, evaluation)
app/                   Flask web app (deployed on Hugging Face Spaces)
results/               result tables (fusion.csv, leave_one_out.csv, no_russian_init.csv, ...)

Run the notebooks in order in Google Colab (GPU runtime). Model weights are not stored in this repo.

Running the app locally
cd app
pip install -r requirements.txt
python app.py

Then open http://localhost:7860 [CHECK PORT]. The app expects the trained files in app/models/ (joint_lv.pt, joint_lt.pt, lang_lv.pt, lang_lt.pt, stats_lv.csv, stats_lt.csv, chosen_features.json).

Data
Russian training data: MULTITuDE (Macko et al., EMNLP 2023).
Latvian / Lithuanian human texts: Wikipedia.
Latvian / Lithuanian AI texts: generated with Google Gemini, prompted for Wikipedia-style articles.

The datasets are not redistributed here; see the notebooks for how they were built.

Acknowledgments

XLM-R (Conneau et al., 2020), MAD-X (Pfeiffer et al., 2020), Stanza (Qi et al., 2020), MULTITuDE (Macko et al., 2023), Hugging Face Transformers, PyTorch, Flask.

AI assistance: the web app (app/) was built with help from Claude (Anthropic); Claude also helped with code in the notebooks. Gemini was used to generate the AI-written texts in the dataset.
