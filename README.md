# Smart Room Assistant: from SHRDLU to Sentence Embeddings

A natural-language assistant for a simulated smart room, built in three stages that each replace part of the language understanding with a more modern technique. Commands look like "pick up the red book" or "put the mug next to the laptop".

| Notebook | Approach |
|---|---|
| `stage1_smart_room.ipynb` | **Symbolic, SHRDLU-style.** The room is a world model of 4 zones and 14 objects (dataclasses with colour, size, material, state, location and spatial relations). A rule-based parser handles intents, reference resolution with synonyms ("crimson" means red), ambiguity questions and world updates. |
| `stage2_ml_model.ipynb` | **Classical ML.** Intent classification with TF-IDF (unigrams and bigrams) and logistic regression, trained on 140 labelled commands (20 per intent). 96.4% accuracy on the held-out test set. |
| `stage3_huggingface.ipynb` | **Semantic model.** `all-MiniLM-L6-v2` sentence embeddings resolve object references by meaning instead of exact words ("grab" is close to "pick up"), with fallbacks to the earlier stages, and a comparison of all three approaches. |

Each notebook is self-contained: it repeats the code of the earlier stages it builds on, so any of them can be run on its own. The notebooks are committed with their outputs.

## Run

```bash
pip install -r requirements.txt
jupyter notebook
```

The first run of stage 3 downloads the MiniLM model (about 80 MB).

## Author

Armando Kumani, Department of Informatics, University of Piraeus.
