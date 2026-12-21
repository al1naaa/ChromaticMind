# Sources and use

**Team materials.** The initial ChromaticMind concept and the five-scene questionnaire motivated the question. The December 7, 2026 pilot snapshot retains consented aggregate responses only. The public data experiments and film sensitivity test are separate.

**AI assistance.** OpenAI [ChatGPT and Codex](https://openai.com/codex/) generated and revised Python, JavaScript, notebook and test code, executed experiments, produced charts, and assisted with the manuscript, slide content, speaker notes and explanations. This applies across the package. The manual ResNet implementation follows the published residual architecture and loads official weights. The primary paper references are in [report/latex/refs.bib](report/latex/refs.bib).

## Images, labels and weights

- [Emotion6](https://openaccess.thecvf.com/content_cvpr_2015/html/Peng_A_Mixed_Bag_2015_CVPR_paper.html), Peng, Chen, Sadovnik & Gallagher, CVPR 2015. [Archive mirror](https://huggingface.co/datasets/wudq/Small-Scale_VSA_Datasets/resolve/main/Emotion6.zip). SHA-256 946474a91c0b8859a9a76253593de1d1788b66746b541c730758e2a3f693753d.
- [ArtPhoto](https://imageemotion.org/), Machajdik & Hanbury, ACM Multimedia 2010. [Archive mirror](https://huggingface.co/datasets/wudq/Small-Scale_VSA_Datasets/resolve/main/testImages_artphoto.zip). SHA-256 70e261192a414ad50a02d359ec8712a3b0c5336d149aa671364ea0a74f0dae3c. File prefix sad is rendered as sadness.
- [PyTorch ResNet-18](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.resnet18.html), [ImageNet-1K V1 weights](https://download.pytorch.org/models/resnet18-f37072fd.pth). SHA-256 f37072fd47e89c5e827621c5baffa7500819f7896bbacec160b1a16c560e07ec. See He et al., CVPR 2016. Original image and model terms apply.
- The built-in Grace Hopper portrait is a US Navy photograph distributed with [Matplotlib sample data](https://matplotlib.org/stable/api/cbook_api.html#matplotlib.cbook.get_sample_data).
- Film stills were extracted at the timestamps listed in code/film_study/manifest.json, resized and compared with grayscale conversions. The presentation and offline demo reuse these stills. The demo includes all 30 pairs, with grayscale versions generated using Pillow.

| Film | Credit | Media used | License |
|---|---|---|---|
| Big Buck Bunny | © 2008 Blender Foundation / www.bigbuckbunny.org | [Full film copy](https://media.w3.org/2010/05/bunny/movie.mp4) | [CC BY 3.0](https://creativecommons.org/licenses/by/3.0/) |
| Sintel | © 2010 Blender Foundation / www.sintel.org | [Trailer](https://chrome.dev/media-session/sintel/trailer.mp4) | [CC BY 3.0](https://creativecommons.org/licenses/by/3.0/) |
| Elephants Dream | © 2006 Blender Foundation / Netherlands Media Art Institute / www.elephantsdream.org | [Teaser](https://chrome.dev/media-session/elephants-dream/teaser.mp4) | [CC BY 2.5](https://creativecommons.org/licenses/by/2.5/) |

## Tools and readings

The reference run used Python 3.12, [PyTorch](https://pytorch.org/) 2.15.0, [NumPy](https://numpy.org/) 2.5.4, [Pillow](https://python-pillow.org/) 13.0.0, [pandas](https://pandas.pydata.org/) 3.1.1 and [Matplotlib](https://matplotlib.org/) 3.11.2. The executed notebook uses [Jupyter](https://jupyter.org/) and IPython. The demo uses Python's standard HTTP server and browser JavaScript. The manuscript uses the shared IEEEtran project copy. 

- [Wang et al., 2024](https://doi.org/10.3390/s24237770) motivated the film question.
- [Muratbekova & Shamoi, 2024](https://doi.org/10.1109/ACCESS.2024.3375361) motivated fuzzy color representation.
- [Jang, 1993](https://doi.org/10.1109/21.256541) describes adaptive fuzzy inference. Our implementation uses an AdamW-trained multi-output Sugeno adaptation.
- [Lin, 1991](https://doi.org/10.1109/18.61115) describes the divergence used to compare distributions.

## Brown in paintings and photographs

[Muratbekova and Shamoi](https://doi.org/10.1109/ACCESS.2024.3375361) discuss frequent brown tones across emotions in WikiArt paintings. [Universal vs. Contextual Color-Emotion Associations](https://doi.org/10.1109/SCISISIS61014.2024.10760107) motivates checking associations in context. We tested this idea in photographs. The HSV boundaries, discount and uniform control are design choices for this project. The mask illustration uses a Sintel trailer frame credited above.


- [Muratbekova and Shamoi, SCIS&ISIS 2024](https://doi.org/10.1109/SCISISIS61014.2024.10760107) discuss the role of context.
- The browser demo uses [ONNX Runtime Web](https://onnxruntime.ai/docs/get-started/with-javascript/web.html). The team acknowledged assistance from [Claude](https://www.anthropic.com/claude) with that demo, slides and paper layout.
