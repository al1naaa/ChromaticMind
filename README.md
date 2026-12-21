![ChromaticMind — How much can color tell us about the emotions a scene evokes?](defense/cover.jpg)

# ChromaticMind

**Alina Rabchenyuk & Kamshat Baktygerey** · KBTU · Fundamentals of AI · Fall 2026  
Instructor: Prof. Pakizar Shamoi

[Paper](report/ChromaticMind_Paper.pdf) · [Slides](defense/ChromaticMind_defense.pdf) · [PowerPoint](defense/ChromaticMind_defense.pptx) · [Executed notebook](code/ChromaticMind_Study.ipynb) · [Downloads](https://github.com/al1naaa/ChromaticMind/releases/tag/v1.0.0)

In our pilot survey, 17 of 19 viewers agreed that a frame was yellow. Eleven reported calm and eight reported fear. Viewers could choose several feelings. We wanted to know how much a model could predict from the colors alone, and how much it would gain from seeing the scene.

## Try it

- **Offline demo** · Download [ChromaticMind_demo.html](https://github.com/al1naaa/ChromaticMind/releases/download/v1.0.0/ChromaticMind_demo.html) and open it in a desktop browser. Wait for the models to load. Try the same frame in color and grayscale, change saturation, or select a local photo. The four models use the Emotion6 categories.
- **Google Colab** · Download [the notebook](https://github.com/al1naaa/ChromaticMind/releases/download/v1.0.0/ChromaticMind_Study.ipynb) and [its input ZIP](https://github.com/al1naaa/ChromaticMind/releases/download/v1.0.0/ChromaticMind_Study_Code.zip). Open the notebook in Colab, upload the unopened ZIP to **Files** on the left and choose **Runtime → Run all**. Repeat the ZIP upload in each new runtime. CPU is sufficient.
- **Defense** · [Team script](defense/ChromaticMind_Presentation_Script.pdf) · [Alina’s updated notes](defense/ChromaticMind_Alina.txt) · [Rehearsal](defense/ChromaticMind_Practice.html) · [Interactive ANFIS](defense/ChromaticMind_ANFIS.html). Download HTML files before opening them.
- **Paper** · [Editable LaTeX](report/latex/main.tex) · [BibTeX](report/latex/refs.bib) · [Light Overleaf ZIP](report/Overleaf_Light.zip). The light copy uses pre-rendered charts to reduce compilation time.

## What we found

Each model was trained separately on the two datasets. Emotion6 records vote shares across seven categories. ArtPhoto has a single label from eight classes. Near-duplicate groups stayed in the same split. The 95 pilot ratings were used for motivation only.

| Model | Emotion6 accuracy | Macro-F1 | JSD ↓ | ArtPhoto accuracy | Macro-F1 |
|---|---:|---:|---:|---:|---:|
| Color ANFIS | 38.31% | 0.245 | 0.1534 | 26.27% | 0.157 |
| ResNet-18 | 54.58% | 0.395 | 0.1047 | 25.42% | 0.256 |
| ResNet-18 + ANFIS | 54.92% | 0.395 | 0.1038 | 24.58% | 0.244 |
| Whole-frame ensemble | **55.93%** | 0.392 | **0.0950** | **29.66%** | **0.282** |

The ensemble best matched the Emotion6 vote shares. Its accuracy advantage over the center crop was uncertain, and it missed every dominant anger and surprise example in that test split. We treated results as exploratory because the test data had been inspected during development.

- **Brown pixels** · We reduced the contribution of brown to warmth and compared it with an equal average reduction across all colors. Across five seeds, targeted weighting changed accuracy by −0.27 percentage points on Emotion6 and +0.85 on ArtPhoto. We kept the original feature.
- **Grayscale** · ANFIS changed its top prediction on 18 of 30 film frames. The ensemble changed on 7. The frames have no viewer ratings, so this measures sensitivity to color.

[Metrics including precision and recall](code/results/comparison.csv) · [Brown experiment](code/results/brown_runs.csv) · [Film predictions](code/results/film_pairs.csv) · [Sources, credits and AI assistance](SOURCES.md)

## Reproduce locally

Use Python 3.12. From the repository root on macOS or Linux:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r code/requirements.txt
cd code
python verify.py
python -m jupyter lab ChromaticMind_Study.ipynb
```

The notebook uses cached features and the included ImageNet weights. Running all cells retrains the classifiers and updates the results. Run `python build_demo.py` and then `python verify.py` from `code/` to check the regenerated tables and paired film viewer. For a new image, run `python app.py` from the same directory.

| Question | Implementation |
|---|---|
| How were images grouped and split? | [Extraction](code/extract.py) · [Training and validation](code/train.py) |
| How do 27 fuzzy rules work? | [Color features and ANFIS](code/model.py) |
| What does the whole-frame ensemble see? | [Scene descriptors](code/scene_model.py) |
| How did we change color? | [Brown mask](code/brown.py) · [Film pairs](code/films.py) |
| How do we check the predictions? | [Verification and grouped bootstrap](code/verify.py) · [Browser demo](demo/) |

The splits are 1,386 / 299 / 295 for Emotion6 and 565 / 123 / 118 for ArtPhoto (train / validation / test). To rebuild the caches, download both original archives from [SOURCES.md](SOURCES.md) and run the following in `code/` before training.

```bash
python extract.py ~/Downloads/Emotion6.zip ~/Downloads/testImages_artphoto.zip
python brown.py ~/Downloads/Emotion6.zip ~/Downloads/testImages_artphoto.zip
```
