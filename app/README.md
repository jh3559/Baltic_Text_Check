---
title: Baltic Text Check
emoji: 🔍
colorFrom: gray
colorTo: blue
sdk: docker
app_port: 7860
pinned: false
---

# Baltic Text Check

Estimates whether a Latvian or Lithuanian text was written by AI, and shows which
linguistic features drove the estimate.

Model: frozen XLM-R base with MAD-X-style language adapters, a detection adapter trained on
Russian (MULTITuDE) and fine-tuned on Latvian/Lithuanian, plus six linguistic features
(Stanza) trained jointly with it.

The score is an estimate, not proof. Texts are processed in memory and are not stored.

A Princeton University independent work project.
