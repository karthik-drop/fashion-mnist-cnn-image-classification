"""Builds execution screenshots, the PPT and the PDF report from the real outputs of fashion_mnist_classifier.py"""
import os, re, json
from PIL import Image, ImageDraw, ImageFont
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import PP_ALIGN
import pymupdf

BASE = os.path.dirname(os.path.abspath(__file__))
OUT = f"{BASE}/outputs"; SHOT = f"{OUT}/screenshots"; os.makedirs(SHOT, exist_ok=True)
M = json.load(open(f"{OUT}/metrics.json"))
raw = open(f"{BASE}/outputs_log.txt", errors="ignore").read()
# drop torchvision download progress noise
log = "\n".join(l for l in raw.splitlines() if not re.match(r"^[\d.%]+$", l.strip()) and "%" not in l.split("|")[0][:12] or "Epoch" in l)
log = "\n".join(l for l in log.splitlines() if not re.fullmatch(r"[\d.%]*", l.strip()) or not l.strip())

def between(a, b, incl_b=True):
    i = log.index(a); j = log.index(b, i)
    if incl_b: j = log.index("\n", j) if "\n" in log[j:] else len(log)
    return log[i:j].strip("\n")

secs = {
 "1_setup_and_data": between("PyTorch", "Image shape"),
 "2_model": between("CNN(", "Trainable parameters"),
 "3_training": between("Training for", "Training time"),
 "4_evaluation": between("TEST ACCURACY", "Most common confusions"),
 "5_prediction": between("Sample predictions", "Done."),
}
secs["1_setup_and_data"] += "\n" + [l for l in log.splitlines() if l.startswith("Training images per class")][0]

FONT = "/System/Library/Fonts/Menlo.ttc"
def terminal(name, text, title):
    f = ImageFont.truetype(FONT, 17)
    lines = []
    for l in text.splitlines():
        while len(l) > 118: lines.append(l[:118]); l = "    " + l[118:]
        lines.append(l)
    lh = 24; W = 1400; H = 60 + lh * (len(lines) + 2)
    img = Image.new("RGB", (W, H), (30, 30, 36)); d = ImageDraw.Draw(img)
    d.rectangle([0, 0, W, 38], fill=(58, 58, 66))
    for k, c in enumerate([(255, 95, 86), (255, 189, 46), (39, 201, 63)]): d.ellipse([14 + k * 26, 12, 28 + k * 26, 26], fill=c)
    d.text((W // 2 - 220, 9), title, font=ImageFont.truetype(FONT, 15), fill=(200, 200, 205))
    y = 50
    d.text((16, y), "$ python fashion_mnist_classifier.py", font=f, fill=(120, 220, 140)); y += lh
    for l in lines:
        col = (230, 230, 235)
        if "*best*" in l or "TEST ACCURACY" in l or " OK" in l[-4:]: col = (130, 230, 150)
        if l.rstrip().endswith("WRONG"): col = (255, 130, 120)
        d.text((16, y), l, font=f, fill=col); y += lh
    img.save(f"{SHOT}/{name}.png"); return f"{SHOT}/{name}.png"

shots = {
 "data": terminal("1_dataset_loading", secs["1_setup_and_data"], "Execution: setup and dataset"),
 "model": terminal("2_model_architecture", secs["2_model"] + "\nTrainable parameters: " + f"{M['params']:,}", "Execution: model architecture"),
 "train": terminal("3_training", secs["3_training"], "Execution: training"),
 "eval": terminal("4_evaluation", secs["4_evaluation"], "Execution: evaluation on test set"),
 "pred": terminal("5_prediction", secs["5_prediction"], "Execution: predictions"),
}
# per-class chart
pc = M["per_class_acc"]
names = sorted(pc, key=pc.get)
plt.figure(figsize=(8, 4.2))
bars = plt.barh(names, [pc[n] * 100 for n in names], color=["#c0392b" if pc[n] < .85 else "#2e6fb7" for n in names])
for b, n in zip(bars, names): plt.text(pc[n] * 100 + .3, b.get_y() + .25, f"{pc[n]*100:.1f}%", fontsize=9)
plt.xlim(60, 105); plt.xlabel("Per-class test accuracy (%)"); plt.title("Accuracy by class"); plt.tight_layout()
plt.savefig(f"{OUT}/06_per_class.png", dpi=130); plt.close()

TA = M["test_acc"] * 100; VA = M["best_val_acc"] * 100
worst = names[:3]; best = names[-3:][::-1]
conf_line = [l for l in log.splitlines() if l.startswith("Most common")][0]
EP = M["epochs"]; P = f"{M['params']:,}"
final_tr = M["hist"]["ta"][-1] * 100

# ---------------- PPT ----------------
NAVY, BLUE, LIGHT, GREY = RGBColor(0x1a, 0x3a, 0x6b), RGBColor(0x2e, 0x6f, 0xb7), RGBColor(0xe8, 0xf0, 0xfa), RGBColor(0x44, 0x44, 0x44)
prs = Presentation(); prs.slide_width = Inches(13.333); prs.slide_height = Inches(7.5)
blank = prs.slide_layouts[6]
def txt(sl, x, y, w, h, text, size=18, bold=False, color=GREY, align=None):
    tb = sl.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h)); tf = tb.text_frame; tf.word_wrap = True
    for i, line in enumerate(text if isinstance(text, list) else [text]):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.text = line; p.font.size = Pt(size); p.font.bold = bold; p.font.color.rgb = color; p.space_after = Pt(8)
        if align: p.alignment = align
    return tb
n = [0]
def slide(title):
    s = prs.slides.add_slide(blank); n[0] += 1
    bar = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, 0, 0, prs.slide_width, Inches(1.1)); bar.fill.solid(); bar.fill.fore_color.rgb = NAVY; bar.line.fill.background()
    txt(s, .5, .22, 12, .7, title, 30, True, RGBColor(255, 255, 255))
    txt(s, 12.2, 7.0, 1, .4, str(n[0]), 12)
    return s
def bullets(s, items, x=.6, y=1.5, w=12, size=20):
    txt(s, x, y, w, 5.5, ["•  " + i for i in items], size)
def pic(s, path, x, y, w=None, h=None):
    if w is None and h is not None:
        iw, ih = Image.open(path).size
        if h * iw / ih > 12.2: w, h = 12.2, None
    s.shapes.add_picture(path, Inches(x), Inches(y), Inches(w) if w else None, Inches(h) if h else None)

s = prs.slides.add_slide(blank); n[0] += 1
bg = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, 0, 0, prs.slide_width, prs.slide_height); bg.fill.solid(); bg.fill.fore_color.rgb = NAVY; bg.line.fill.background()
txt(s, .8, 1.7, 11.5, 1.5, "Image Classification with a Convolutional Neural Network", 42, True, RGBColor(255, 255, 255))
txt(s, .8, 3.7, 11.5, 1, "Fashion-MNIST  |  PyTorch  |  22DS52E1OJ Live Project", 24, False, RGBColor(0xc8, 0xd8, 0xf0))
txt(s, .8, 4.5, 11.5, 1, "MBA – Data Science  |  Continuous Evaluation – Project", 18, False, RGBColor(0xc8, 0xd8, 0xf0))
txt(s, .8, 5.3, 11.5, 1, ["Name: Reddy Krishna Sri Karthik Chowdary", "ID: 25924080076", "Code and outputs: https://github.com/karthik-drop/fashion-mnist-cnn-image-classification"], 20, True, RGBColor(255, 255, 255))

s = slide("Agenda"); bullets(s, ["Problem statement and objectives", "Dataset and exploration", "Preprocessing and augmentation", "Pipeline and CNN architecture", "Training setup and execution", "Evaluation: accuracy, confusion matrix, per-class results", "Predictions and error analysis", "Conclusion and future work"])
s = slide("Problem Statement and Objectives"); bullets(s, ["Problem: automatically recognise the type of clothing item in a 28×28 grayscale image.", "Use case: e-commerce catalogue tagging, inventory sorting, visual search.", "Objective 1: build an end-to-end image classification pipeline.", "Objective 2: train a CNN and reach high accuracy on unseen test images.", "Objective 3: evaluate with metrics beyond accuracy and analyse errors."])
s = slide("Dataset: Fashion-MNIST"); bullets(s, ["Public dataset released by Zalando Research; loaded through torchvision.", "70,000 grayscale images of 28×28 pixels, 10 balanced classes (7,000 per class).", "Split used: 54,000 train, 6,000 validation, 10,000 test (official test set).", "Classes: T-shirt/top, Trouser, Pullover, Dress, Coat, Sandal, Shirt, Sneaker, Bag, Ankle boot.", "Harder than digit MNIST because several classes look alike (shirt vs T-shirt vs pullover)."])
s = slide("Sample Images from Each Class"); pic(s, f"{OUT}/01_samples.png", .6, 1.8, w=12.1)
txt(s, .6, 5.6, 12, 1, "Two examples per class. Shirt, T-shirt and pullover share similar shapes, which makes them the likely hard classes.", 18)
s = slide("Preprocessing and Augmentation"); bullets(s, ["Pixels scaled to [0, 1], then normalised with mean 0.286 and std 0.353.", "Training augmentation: random horizontal flip and random rotation up to 8°.", "Augmentation reduces overfitting by showing the model slightly varied images.", "Validation and test images are only normalised, with no augmentation.", "Fixed random seed (42) for reproducibility."])
s = slide("Pipeline Overview")
steps = ["Load data", "Explore", "Preprocess\n+ augment", "Build CNN", "Train\n+ validate", "Test\nevaluation", "Predict"]
for i, t in enumerate(steps):
    b = s.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(.5 + i * 1.8), Inches(2.8), Inches(1.55), Inches(1.5)); b.fill.solid(); b.fill.fore_color.rgb = BLUE; b.line.fill.background()
    b.text_frame.text = t
    for p in b.text_frame.paragraphs: p.font.size = Pt(15); p.font.bold = True; p.font.color.rgb = RGBColor(255, 255, 255); p.alignment = PP_ALIGN.CENTER
    if i < 6: txt(s, 2.0 + i * 1.8, 3.25, .4, .5, "→", 24, True, NAVY)
txt(s, .6, 5.0, 12, 1.2, "The best checkpoint (highest validation accuracy) is saved during training and reloaded for the final test evaluation.", 18)
s = slide("CNN Architecture")
rows = [("Layer block", "Details", "Output"), ("Block 1", "2× Conv 3×3 (32) + BatchNorm + ReLU, MaxPool, Dropout 0.25", "14×14×32"), ("Block 2", "2× Conv 3×3 (64) + BatchNorm + ReLU, MaxPool, Dropout 0.25", "7×7×64"), ("Block 3", "2× Conv 3×3 (128) + BatchNorm + ReLU, MaxPool, Dropout 0.25", "3×3×128"), ("Dense", "Flatten, Linear 1152→256, ReLU, Dropout 0.4", "256"), ("Output", "Linear 256→10 (softmax in loss)", "10 classes")]
tb = s.shapes.add_table(6, 3, Inches(.6), Inches(1.6), Inches(12.1), Inches(3.6)).table
tb.columns[0].width = Inches(2); tb.columns[1].width = Inches(8); tb.columns[2].width = Inches(2.1)
for r, row in enumerate(rows):
    for c, v in enumerate(row):
        cell = tb.cell(r, c); cell.text = v; cell.text_frame.paragraphs[0].font.size = Pt(16); cell.text_frame.paragraphs[0].font.bold = r == 0
txt(s, .6, 5.6, 12, 1, f"Total trainable parameters: {P}. BatchNorm stabilises training; dropout reduces overfitting.", 18)
s = slide("Training Setup"); bullets(s, ["Framework: PyTorch, running on the Apple GPU (MPS).", "Loss: cross-entropy. Optimizer: Adam.", f"Learning rate: OneCycle schedule, peak 3e-3. Batch size 128. Epochs: {EP}.", "Model selection: best validation accuracy checkpoint.", "Evaluation: held-out 10,000 test images, never used in training."])
s = slide("Execution: Training"); pic(s, shots["train"], .6, 1.3, w=12.1)
s = slide("Training Curves"); pic(s, f"{OUT}/02_training_curves.png", 1.2, 1.4, w=10.8)
txt(s, .6, 6.2, 12, .8, f"Loss falls and accuracy rises steadily. Final training accuracy {final_tr:.1f}%, best validation accuracy {VA:.2f}%.", 17)
s = slide("Execution: Test Evaluation"); pic(s, shots["eval"], .6, 1.3, h=5.7)
s = slide("Confusion Matrix"); pic(s, f"{OUT}/03_confusion_matrix.png", .6, 1.25, h=5.9)
txt(s, 8.6, 2.0, 4.4, 4, [f"Test accuracy: {TA:.2f}%", "Strong diagonal: most images are classified correctly.", "Errors cluster among similar upper-body clothing."], 17)
s = slide("Per-Class Performance"); pic(s, f"{OUT}/06_per_class.png", .5, 1.4, w=7.6)
txt(s, 8.4, 1.8, 4.6, 5, [f"Best: {', '.join(best)}", f"Weakest: {', '.join(worst)}", "Weak classes look alike, so they are confused with each other."], 17)
s = slide("Execution: Predictions"); pic(s, shots["pred"], .6, 1.3, h=5.7)
s = slide("Prediction Examples"); pic(s, f"{OUT}/04_predictions.png", 1.8, 1.25, h=5.9)
txt(s, 9.2, 2.2, 3.8, 4, ["Green titles: correct.", "Red titles: wrong.", "Each title shows the predicted class, the confidence and the true class."], 16)
s = slide("Error Analysis"); pic(s, f"{OUT}/05_misclassified.png", .5, 1.4, w=7.4)
txt(s, 8.2, 1.6, 4.8, 5, ["First misclassified test images.", conf_line, "Many errors are visually ambiguous even for a person.", "Low resolution (28×28) removes fine texture such as collars and buttons."], 16)
s = slide("Results Summary")
rows = [("Metric", "Value"), ("Test accuracy", f"{TA:.2f}%"), ("Best validation accuracy", f"{VA:.2f}%"), ("Final training accuracy", f"{final_tr:.2f}%"), ("Parameters", P), ("Epochs", str(EP))]
tb = s.shapes.add_table(6, 2, Inches(2.5), Inches(1.8), Inches(8), Inches(3.6)).table
for r, row in enumerate(rows):
    for c, v in enumerate(row):
        cell = tb.cell(r, c); cell.text = v; cell.text_frame.paragraphs[0].font.size = Pt(20); cell.text_frame.paragraphs[0].font.bold = r == 0
txt(s, 2.5, 5.8, 8.5, 1, "A small CNN generalises well: the gap between training and test accuracy is limited.", 18)
s = slide("Conclusion and Future Work"); bullets(s, [f"A CNN trained from scratch reaches {TA:.2f}% accuracy on 10,000 unseen Fashion-MNIST images.", "Normalisation, augmentation, BatchNorm and dropout kept overfitting under control.", "Future work: deeper models such as ResNet, transfer learning, test-time augmentation.", "Future work: ensembles, hyperparameter search, and deployment as a web app or API.", "Future work: train on higher-resolution fashion images.", "GitHub (code, outputs, PPT, report): https://github.com/karthik-drop/fashion-mnist-cnn-image-classification"], size=20)
s = slide("References"); bullets(s, ["Xiao, H., Rasul, K., Vollgraf, R. (2017). Fashion-MNIST: a Novel Image Dataset for Benchmarking Machine Learning Algorithms. arXiv:1708.07747.", "Paszke et al. (2019). PyTorch: An Imperative Style, High-Performance Deep Learning Library.", "Ioffe and Szegedy (2015). Batch Normalization. Srivastava et al. (2014). Dropout.", "Smith, L. (2018). Super-convergence: OneCycle learning rate policy."], size=18)
prs.save(f"{BASE}/Image_Classification_Presentation.pptx")
print("slides:", len(prs.slides))

# ---------------- PDF report ----------------
rel = lambda p: p
css = """body{font-family:sans-serif;font-size:10.5pt;line-height:1.35}h1{font-size:19pt;color:#1a3a6b}h2{font-size:13pt;color:#1a3a6b;margin:10pt 0 3pt}
p{margin:3pt 0}li{margin:2pt 0}table{border-collapse:collapse}th{background:#dde6f3;border:1px solid #888;padding:3pt;font-size:9.5pt;text-align:left}
td{border:1px solid #888;padding:3pt;font-size:9.5pt}.c{font-size:9pt;color:#555;text-align:center}img{width:100%}"""
img = lambda p, w=100: f'<p style="text-align:center"><img src="{p}" style="width:{w}%"></p>'
html = f"""<h1>Image Classification on Fashion-MNIST using a CNN</h1>
<p>22DS52E1OJ Live Project | MBA – Data Science | Continuous Evaluation</p>
<p><b>Name:</b> Reddy Krishna Sri Karthik Chowdary &nbsp;&nbsp; <b>ID:</b> 25924080076</p>
<h2>1. Introduction</h2>
<p>Image classification assigns a label to an image. This project builds, trains, tests and presents a complete pipeline that classifies 28×28 grayscale clothing images into 10 categories using a Convolutional Neural Network (CNN) written in PyTorch. Practical uses include catalogue tagging, inventory sorting and visual search in e-commerce.</p>
<h2>2. Dataset</h2>
<p>Fashion-MNIST (Zalando Research, public) has 70,000 images, 28×28 pixels, 10 balanced classes with 7,000 images each. The data was split into <b>54,000 training</b>, <b>6,000 validation</b> and the official <b>10,000 test</b> images. The test set is used only once, for the final evaluation.</p>
{img(f"{OUT}/01_samples.png")}<p class="c">Figure 1: sample images from each class</p>
<h2>3. Methodology</h2>
<p><b>Preprocessing:</b> pixel values scaled to [0,1] and normalised (mean 0.286, std 0.353). <b>Augmentation</b> (training only): random horizontal flip and rotation up to 8°.</p>
<p><b>Model:</b> three convolutional blocks (32, 64, 128 filters; two 3×3 convolutions each with BatchNorm and ReLU, followed by max-pooling and dropout 0.25), then a dense layer of 256 units with dropout 0.4 and a 10-way output layer. The model has <b>{P}</b> trainable parameters.</p>
<p><b>Training:</b> cross-entropy loss, Adam optimiser, OneCycle learning-rate schedule (peak 3e-3), batch size 128, {EP} epochs, on the Apple GPU (MPS). The checkpoint with the best validation accuracy is kept.</p>
<h2>4. Training Execution</h2>
{img(shots['train'])}<p class="c">Figure 2: training log (screenshot of execution output)</p>
{img(f"{OUT}/02_training_curves.png", 90)}<p class="c">Figure 3: training and validation loss/accuracy</p>
<p>Loss decreases and accuracy increases steadily. Final training accuracy is {final_tr:.2f}% and best validation accuracy is {VA:.2f}%.</p>
<h2>5. Evaluation</h2>
<p>On the 10,000 unseen test images the model achieves <b>{TA:.2f}% accuracy</b>.</p>
{img(shots['eval'])}<p class="c">Figure 4: test evaluation output with precision, recall and F1 per class</p>
{img(f"{OUT}/03_confusion_matrix.png", 70)}<p class="c">Figure 5: confusion matrix</p>
{img(f"{OUT}/06_per_class.png", 75)}<p class="c">Figure 6: per-class accuracy</p>
<p>Best classes: {', '.join(best)}. Weakest classes: {', '.join(worst)}. The weak classes have similar shapes, so they are mainly confused with each other. {conf_line}.</p>
<h2>6. Prediction</h2>
{img(shots['pred'])}<p class="c">Figure 7: prediction output on 15 random test images</p>
{img(f"{OUT}/04_predictions.png", 72)}<p class="c">Figure 8: predictions (green correct, red wrong)</p>
{img(f"{OUT}/05_misclassified.png", 80)}<p class="c">Figure 9: misclassified examples; most are visually ambiguous at 28×28 resolution</p>
<h2>7. Conclusion and Future Work</h2>
<p>A CNN trained from scratch classifies Fashion-MNIST with {TA:.2f}% test accuracy. Data augmentation, batch normalisation and dropout limit overfitting. Errors are concentrated in visually similar upper-body clothing. Improvements: deeper architectures (ResNet), transfer learning, test-time augmentation, ensembles, and deployment as a web app or API.</p>
<h2>8. Code and Files</h2>
<p><b>GitHub repository:</b> <a href="https://github.com/karthik-drop/fashion-mnist-cnn-image-classification">https://github.com/karthik-drop/fashion-mnist-cnn-image-classification</a></p>
<p>Code: <i>fashion_mnist_classifier.py</i> (cells marked with # %%, usable as a notebook). Presentation: <i>Image_Classification_Presentation.pptx</i>. Execution screenshots: folder <i>outputs/screenshots</i>.</p>
<h2>References</h2>
<p>Xiao, Rasul, Vollgraf (2017) Fashion-MNIST, arXiv:1708.07747. Paszke et al. (2019) PyTorch. Ioffe and Szegedy (2015) Batch Normalization. Srivastava et al. (2014) Dropout.</p>"""
story = pymupdf.Story(html=html, user_css=css, archive=pymupdf.Archive("/"))
w = pymupdf.DocumentWriter(f"{BASE}/Live_Project_Report.pdf")
mb = pymupdf.paper_rect("a4"); where = mb + (42, 42, -42, -42); more = 1
while more:
    dev = w.begin_page(mb); more, _ = story.place(where); story.draw(dev); w.end_page()
w.close()
print("report pages:", len(pymupdf.open(f"{BASE}/Live_Project_Report.pdf")))
