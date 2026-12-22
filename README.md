<div align="center">

<img src="docs/assets/banner.svg" alt="Image Processing Lab: histograms, edges, circles and hand skeletons in Python with OpenCV and NumPy. Practical course at Hochschule Bielefeld." width="100%">

# 🖼️ Image Processing Lab

**Histograms, edge and circle detection, and hand skeletonization with Python, OpenCV and NumPy**

Practical course *Image Processing and Pattern Recognition* · Hochschule Bielefeld (HSBI) · Summer semester 2024

[![CI](https://github.com/weski17/Image-processing/actions/workflows/ci.yml/badge.svg)](https://github.com/weski17/Image-processing/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/Python-3.10--3.12-3776AB?logo=python&logoColor=white)
![OpenCV](https://img.shields.io/badge/OpenCV-4.x-5C3EE8?logo=opencv&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-1.26-013243?logo=numpy&logoColor=white)
![License](https://img.shields.io/badge/code%20license-MIT-blue)
![Reports](https://img.shields.io/badge/lab%20reports-German-lightgrey)

[Highlights](#-highlights) · [Results](#-results) · [Known issues](#-known-issues) · [Quickstart](#-quickstart) · [Structure](#-structure) · [Documentation](#-documentation) · [Team](#-team) · [Contributing](#-contributing) · [License](#-license) · [Citation](#-citation)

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
| 2 | Circle detection | Hough transform, sine and cosine as Taylor series | Canny edges |
| 2 | Eye detection on a webcam | | median filter, `HoughCircles` |
| 3 | Hand segmentation and skeletonization | region growing, dilation, erosion, closing, skeleton loop | erosion and dilation inside the skeleton loop |

```mermaid
%%{init: {"flowchart": {"curve": "basis"}}}%%
flowchart LR
    I1[("beach.jpg")] --> H["<b>Lab 1</b><br/>1D and 2D histogram"] --> HS["threshold a<br/>selected region"]
    I2[("lion.jpeg")] --> C["<b>Lab 2: Canny</b><br/>binomial → Sobel →<br/>non-maximum suppression →<br/>hysteresis"]
    I2 --> G["<b>Lab 2: Hough</b><br/>Canny edges → accumulator →<br/>circles"]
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

---

## ✨ Highlights

| | |
|:--|:--|
| 🧮 **Algorithms spelled out** | Histograms, [Canny steps](detection/canny_filter.py), [Hough transform](detection/hough_transform.py) and [morphology](segmentation/segmentation.py) as readable loops. |
| 🖱️ **Interactive** | Select a region in the 2D histogram, or click into the hand image to choose the seed pixel. |
| 📷 **Live demo** | [`eye_detection.py`](detection/eye_detection.py) marks circles in the webcam stream. |
| 📝 **One report per lab** | Screenshots of the outputs at the time of submission (German). |
| 🐞 **Limitations written down** | [Known issues](#-known-issues) lists where the code does not do what it should. |

---

## 📊 Results

The results are documented as screenshots in the lab reports; the repository contains no quantitative
evaluation.

| Lab | Report (German) | Shows |
|:--|:--|:--|
| 1 | [lab1_report.pdf](histogram/lab1_report.pdf) | 1D histogram, 2D blue/green histogram, thresholded region |
| 2 | [lab2_report.pdf](detection/lab2_report.pdf) | intermediate images of the edge detector, Hough circles, eye detection |
| 3 | [lab3_report.pdf](segmentation/lab3_report.pdf) | segmented hand, mask after closing, skeleton |

The reports date from April to July 2024. The code was reorganized in January 2025, so the current
scripts do not reproduce every screenshot (see below).

---

## 🐞 Known issues

These were found by reading the code and are **not fixed**. Apart from the Taylor series values they
have not been confirmed by running the scripts.

| Script | Issue |
|:--|:--|
| [`canny_filter.py`](detection/canny_filter.py) | The Sobel results are stored in `uint8` arrays, so negative and large gradients wrap around, and so do their squares. The magnitude cannot exceed about 16, below the thresholds 100 and 200: **the result window is expected to be black**. |
| [`canny_filter.py`](detection/canny_filter.py) | Non-maximum suppression compares along the wrong diagonal for both diagonal directions. |
| [`canny_filter.py`](detection/canny_filter.py) | Weak edges are stored as 0, the same value as the background, so any pixel next to a strong edge becomes strong. |
| [`hough_transform.py`](detection/hough_transform.py) | Five Taylor terms are far too few for large angles (cos 340° gives 12.55 instead of 0.94), so many votes land in the wrong place. |
| [`hough_transform.py`](detection/hough_transform.py) | Every accumulator cell above 5 votes is drawn (no non-maximum suppression), and Canny is applied a second time to the edge image. |
| [`histogram.py`](histogram/histogram.py) | The axis labels of the 2D histogram are swapped: the horizontal axis is green, the vertical one blue. |
| [`histogram.py`](histogram/histogram.py) | The segmentation thresholds the selected histogram region; it does not show the matching pixels of the image. |
| [`segmentation.py`](segmentation/segmentation.py) | With NumPy 2 the gray value difference wraps around in `uint8` and region growing accepts wrong pixels. `requirements.txt` therefore keeps NumPy below 2. |

---

## 🚀 Quickstart

Python 3.10 to 3.12 and a desktop session (the scripts open windows):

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

The loops run in plain Python, so larger images take a while.

---

## 📁 Structure

```
Image-processing/
├── histogram/      lab 1: histogram.py, input image, report
├── detection/      lab 2: canny_filter.py, hough_transform.py, eye_detection.py, input image, report
├── segmentation/   lab 3: segmentation.py, input image, report
└── docs/assets/    banner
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
    <td align="center"><a href="https://github.com/weski17"><img src="https://github.com/weski17.png" width="90" alt=""><br><b>Wael Eskeif</b></a><br><sub>Hochschule Bielefeld</sub></td>
  </tr>
</table>

---

## 🤝 Contributing

Contributions follow [`CONTRIBUTING.md`](CONTRIBUTING.md), in short:

- **Conventional Commits** (`feat:`, `fix:`, `docs:`, `refactor:` …), small and focused.
- Names, docstrings, comments and UI strings are in English.
- Before every push: `python -m compileall -q detection histogram segmentation`.
- No credentials and no personal photos in the repository.

---

## 📄 License

- **Code:** [MIT](LICENSE) © 2024-2026 Wael Eskeif
- **Images and reports:** the MIT licence does **not** cover the input images (`beach.jpg`, `lion.jpeg`,
  `hand.jpeg`) or the images and logos inside the lab reports. The origin and licence of the input images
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
<sub>Hochschule Bielefeld · Campus Minden · Image Processing and Pattern Recognition</sub>
</div>
