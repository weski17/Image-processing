<div align="center">

<img src="docs/assets/banner.png" alt="Image Processing Lab: histograms, edges, circles and hand skeletons in Python with OpenCV and NumPy. Practical course at Bielefeld University of Applied Sciences and Arts." width="100%">

# 🖼️ Image Processing Lab

**Histograms, edge and circle detection, and hand skeletonization with Python, OpenCV and NumPy**

Practical course *Image Processing and Pattern Recognition* · Bielefeld University of Applied Sciences and Arts (HSBI) · Summer semester 2024

[![CI](https://github.com/weski17/Image-processing/actions/workflows/ci.yml/badge.svg)](https://github.com/weski17/Image-processing/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/Python-3.9%20tested-3776AB?logo=python&logoColor=white)
![OpenCV](https://img.shields.io/badge/OpenCV-4.x-5C3EE8?logo=opencv&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-1.26%20%7C%202.0-013243?logo=numpy&logoColor=white)
![License](https://img.shields.io/badge/code%20license-MIT-blue)
![Reports](https://img.shields.io/badge/lab%20reports-German-lightgrey)

[Highlights](#-highlights) · [Results](#-results) · [Quickstart](#-quickstart) · [Structure](#-structure) · [Documentation](#-documentation) · [Team](#-team) · [Contributing](#-contributing) · [License](#-license) · [Citation](#-citation)

</div>

---

## 💡 What is it about?

Three lab tasks on classic image processing, without any trained model. Most algorithms are written out
pixel by pixel to show how they work; OpenCV loads and displays the images and provides a few building
blocks.

| Lab | Task | Written in this repository | Taken from OpenCV |
|:--|:--|:--|:--|
| 1 | Histogram analysis | 1D and 2D histogram, thresholding of a selected region | colour conversion, region selection |
| 2 | Edge detection | binomial filter, Sobel, non-maximum suppression, hysteresis | |
| 2 | Circle detection | Hough transform, sine and cosine as Taylor series, non-maximum suppression | Canny edges |
| 2 | Eye detection on a webcam | | median filter, `HoughCircles` |
| 3 | Hand segmentation and skeletonization | region growing, dilation, erosion, closing, skeleton loop | erosion and dilation inside the skeleton loop |

<p align="center">
  <img src="docs/assets/image-processing-labs.png" alt="Three labs: histogram, Canny, Hough, eye detection and hand skeleton, each with its input image" width="100%">
</p>

<details>
<summary>Diagram source (Mermaid)</summary>

```mermaid
%%{init: {"flowchart": {"curve": "basis"}}}%%
flowchart LR
    I1[("beach.jpg")] --> H["<b>Lab 1</b><br/>1D and 2D histogram"] --> HS["threshold a<br/>selected region"]
    I2[("lion.jpeg")] --> C["<b>Lab 2: Canny</b><br/>binomial → Sobel →<br/>non-maximum suppression →<br/>hysteresis"]
    I2 --> G["<b>Lab 2: Hough</b><br/>Canny edges → accumulator →<br/>non-maximum suppression"]
    W[("webcam")] --> E["<b>Lab 2: eyes</b><br/>median filter →<br/>OpenCV HoughCircles"]
    I3[("hand.jpeg")] --> R["<b>Lab 3</b><br/>region growing from a click →<br/>closing → skeleton"]
    classDef data fill:#4b5563,stroke:#374151,color:#ffffff
    classDef l1 fill:#2a78d6,stroke:#1d5fb0,color:#ffffff
    classDef l2 fill:#eb6834,stroke:#c4511f,color:#ffffff
    classDef l3 fill:#1baf7a,stroke:#138a5f,color:#ffffff
    class I1,I2,I3,W data
    class H,HS l1
    class C,G,E l2
    class R l3
```

</details>

---

## ✨ Highlights

| | |
|:--|:--|
| 🧮 **Algorithms spelled out** | Histograms, [Canny steps](detection/canny_filter.py), [Hough transform](detection/hough_transform.py) and [morphology](segmentation/segmentation.py) as readable loops. |
| 🖱️ **Interactive** | Select a region in the 2D histogram, or click into the hand image to choose the seed pixel. |
| 📷 **Live demo** | [`eye_detection.py`](detection/eye_detection.py) marks circles in the webcam stream. |
| ✅ **Tested** | [`tests/`](tests) compares the results with OpenCV and with synthetic images, without a display. |
| 📝 **One report per lab** | Screenshots of the outputs at the time of submission (German). |

---

## 📊 Results

All figures below were produced by the current code from the input images in this repository
(`python tools/make_figures.py`, mouse input simulated).

**Lab 1: histograms.** Input, gray value histogram, blue/green histogram and the bins with more than 100
pixels, shown as the script displays them (blue runs downwards in the last panel). The two plots are
redrawn with OpenCV from the data the script passes to matplotlib.

<img src="docs/assets/results/lab1_histogram.png" alt="Beach photo, its 1D histogram, its 2D blue/green histogram and the thresholded histogram" width="100%">

**Lab 2: edge detector.** Thresholds 100 and 200.

<img src="docs/assets/results/lab2_canny.png" alt="Lion photo and the edges found by canny_filter.py" width="100%">

**Lab 2: Hough transform.** Radius 20 to 30 pixels, on a generated image with three circles and added
noise. All three are found. The lion photo has no clear circles of this size, so it would only show
matches in fur and rock texture.

<img src="docs/assets/results/lab2_hough.png" alt="Generated test image with three circles, all found by hough_transform.py" width="100%">

**Lab 3: hand.** Region growing from one click, closing and skeleton.

<img src="docs/assets/results/lab3_segmentation.png" alt="Hand photo, segmented mask, mask after closing and skeleton" width="100%">

### Checks

| What | Compared with | Result |
|:--|:--|:--|
| Edge detector on the lion photo | `cv.Canny` on the same gradients | over 98 % of edge pixels within one pixel of each other, in both directions (tested on a crop) |
| Hough transform | three drawn circles, with and without noise | exactly these three, within one pixel |
| Region growing on the hand photo | `cv.floodFill` with a fixed range | identical masks for two seeds |
| Histograms | `cv.calcHist` | identical counts |

### The lab reports show older output

The reports date from April to July 2024. The code was reorganized in January 2025 and errors in it
were fixed later, so their screenshots differ from what the scripts produce today.

| Lab | Report (German) | Shows |
|:--|:--|:--|
| 1 | [lab1_report.pdf](histogram/lab1_report.pdf) | 1D histogram, 2D blue/green histogram, thresholded region |
| 2 | [lab2_report.pdf](detection/lab2_report.pdf) | intermediate images of the edge detector, Hough circles, eye detection |
| 3 | [lab3_report.pdf](segmentation/lab3_report.pdf) | segmented hand, mask after closing, skeleton |

### Limitations

- The segmentation of lab 1 thresholds the selected histogram region; it does not mark the matching
  pixels in the photo.
- The vote threshold of the Hough transform has to be chosen for each kind of image.
- Eye detection marks any circle of the right size. It needs a webcam and is not covered by the tests.

---

## 🚀 Quickstart

A desktop session (the scripts open windows) and Python 3.9 or newer. Tested with Python 3.9; the pinned
NumPy has ready-made packages up to Python 3.13.

```bash
git clone https://github.com/weski17/Image-processing.git && cd Image-processing
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

The scripts load their images by file name, so run each one **from inside its folder**:

| Lab | Command | Controls |
|:--|:--|:--|
| 1 | `cd histogram && python histogram.py` | close each plot to continue, drag a region, press Enter |
| 2 | `cd detection && python canny_filter.py` | any key closes the window |
| 2 | `cd detection && python hough_transform.py` | any key closes the window |
| 2 | `cd detection && python eye_detection.py` | needs a webcam, `q` quits |
| 3 | `cd segmentation && python segmentation.py` | click into the hand, any key closes the windows |

The loops run in plain Python, so larger images take a while. Tests and figures need no display:

```bash
python -m unittest discover -s tests -v
python tools/make_figures.py
```

---

## 🐳 Docker

The image reproduces the figures of this README without a desktop and runs the tests. It is published with each
version from v1.1.0 on.

```bash
docker run --rm ghcr.io/weski17/image-processing:latest python -m unittest discover -s tests
docker run --rm -v "$PWD/out:/app/docs/assets/results" ghcr.io/weski17/image-processing:latest
```

The interactive scripts (mouse input, webcam) need windows and are run as described in the quickstart.

---

## 📁 Structure

```
Image-processing/
├── histogram/      lab 1: histogram.py, input image, report
├── detection/      lab 2: canny_filter.py, hough_transform.py, eye_detection.py, input image, report
├── segmentation/   lab 3: segmentation.py, input image, report
├── tests/          unittest, without display, webcam or matplotlib
├── tools/          make_figures.py, creates the result figures
└── docs/assets/    banner and result figures
```

---

## 📚 Documentation

| Document | Contents |
|:--|:--|
| [lab1_report.pdf](histogram/lab1_report.pdf) | Histogram analysis (German) |
| [lab2_report.pdf](detection/lab2_report.pdf) | Edge, circle and eye detection (German) |
| [lab3_report.pdf](segmentation/lab3_report.pdf) | Segmentation, closing, skeletonization (German) |
| [CONTRIBUTING.md](CONTRIBUTING.md) | Commits and code rules |

---

## 👥 Team

<table align="center">
  <tr>
    <td align="center"><a href="https://github.com/weski17"><img src="https://github.com/weski17.png" width="90" alt=""><br><b>Wael Eskeif</b></a><br><sub>HSBI</sub></td>
  </tr>
</table>

---

## 🤝 Contributing

Contributions follow [`CONTRIBUTING.md`](CONTRIBUTING.md), in short:

- **Conventional Commits** (`feat:`, `fix:`, `docs:`, `refactor:` …), small and focused.
- Names, docstrings, comments and UI strings are in English.
- Before every push: `python -m unittest discover -s tests`.
- No credentials and no personal photos in the repository.

---

## 📄 License

- **Code:** [MIT](LICENSE) © 2024-2026 Wael Eskeif
- **Images and reports:** the MIT licence does **not** cover the input images (`beach.jpg`, `lion.jpeg`,
  `hand.jpeg`), the parts of them in the result figures, or the images and logos inside the lab reports. The origin and licence of the input images
  are not recorded in this repository.

---

## 📖 Citation

Metadata in [`CITATION.cff`](CITATION.cff) (GitHub shows “Cite this repository” for it). BibTeX:

```bibtex
@software{eskeif_2024_image_processing_lab,
  author  = {Eskeif, Wael},
  title   = {Image Processing Lab: histograms, edge and circle detection, hand skeletonization},
  year    = {2024},
  url     = {https://github.com/weski17/Image-processing},
  license = {MIT}
}
```

---

## 🙏 Acknowledgements

Prof. Dr.-Ing. Jan Rexilius for the course *Image Processing and Pattern Recognition*, and the projects
behind **OpenCV**, **NumPy** and **Matplotlib**.

<div align="center">
<sub>Bielefeld University of Applied Sciences and Arts · Campus Minden · Image Processing and Pattern Recognition</sub>
</div>
