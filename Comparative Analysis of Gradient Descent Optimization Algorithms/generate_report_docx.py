"""Generate PROJECT_REPORT.docx for faculty submission."""

from pathlib import Path

import pandas as pd
from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.shared import Inches, Pt, RGBColor
from docx.oxml.ns import qn
from docx.oxml import OxmlElement

BASE_DIR = Path(__file__).resolve().parent
PLOTS_DIR = BASE_DIR / "results" / "plots"
SCREENSHOTS_DIR = BASE_DIR / "results" / "Powershell commands"
OUTPUT_PATH = BASE_DIR / "PROJECT_REPORT.docx"


def set_cell_shading(cell, color_hex: str) -> None:
    shading = OxmlElement("w:shd")
    shading.set(qn("w:fill"), color_hex)
    shading.set(qn("w:val"), "clear")
    cell._tc.get_or_add_tcPr().append(shading)


def add_title_page(doc: Document) -> None:
    title = doc.add_paragraph()
    title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = title.add_run(
        "Comparative Analysis of Gradient Descent\n"
        "Optimization Algorithms for\n"
        "CNN-Based MNIST Digit Classification"
    )
    run.bold = True
    run.font.size = Pt(20)
    run.font.color.rgb = RGBColor(0, 51, 102)

    doc.add_paragraph()
    doc.add_paragraph()

    info = [
        ("Course / Subject", "(Fill in your course name)"),
        ("Submitted By", "(Your Name)"),
        ("Roll Number", "(Your Roll Number)"),
        ("Department", "(Your Department)"),
        ("Institution", "(Your College / University Name)"),
        ("Academic Year", "2025-2026"),
        ("Date of Submission", "August 30, 2026"),
    ]
    table = doc.add_table(rows=len(info), cols=2)
    table.style = "Table Grid"
    for i, (label, value) in enumerate(info):
        table.rows[i].cells[0].text = label
        table.rows[i].cells[1].text = value
        set_cell_shading(table.rows[i].cells[0], "D9E2F3")

    doc.add_page_break()


def add_certificate(doc: Document) -> None:
    doc.add_heading("Certificate / Declaration", level=1)
    doc.add_paragraph(
        "This is to certify that the project report entitled "
        '"Comparative Analysis of Gradient Descent Optimization Algorithms for '
        'CNN-Based MNIST Digit Classification" is an authentic record of work carried out by me '
        "under the guidance of my faculty supervisor. The work presented in this report has not "
        "been submitted elsewhere for the award of any other degree or diploma."
    )
    doc.add_paragraph()
    for line in [
        "Student Signature: _________________________",
        "Name: _________________________",
        "Date: _________________________",
        "",
        "Faculty Guide Signature: _________________________",
        "Name: _________________________",
        "Date: _________________________",
    ]:
        doc.add_paragraph(line)
    doc.add_page_break()


def add_heading(doc: Document, text: str, level: int = 1) -> None:
    doc.add_heading(text, level=level)


def add_para(doc: Document, text: str, bold: bool = False) -> None:
    p = doc.add_paragraph()
    run = p.add_run(text)
    run.bold = bold


def add_bullet_list(doc: Document, items: list[str]) -> None:
    for item in items:
        doc.add_paragraph(item, style="List Bullet")


def add_table(doc: Document, headers: list[str], rows: list[list[str]], header_color: str = "1F4E79") -> None:
    table = doc.add_table(rows=1 + len(rows), cols=len(headers))
    table.style = "Table Grid"
    hdr = table.rows[0].cells
    for i, h in enumerate(headers):
        hdr[i].text = h
        set_cell_shading(hdr[i], header_color)
        for p in hdr[i].paragraphs:
            for r in p.runs:
                r.bold = True
                r.font.color.rgb = RGBColor(255, 255, 255)
    for r_idx, row in enumerate(rows):
        for c_idx, val in enumerate(row):
            table.rows[r_idx + 1].cells[c_idx].text = str(val)
    doc.add_paragraph()


def add_image(doc: Document, path: Path, caption: str, width: float = 5.8) -> None:
    if path.exists():
        doc.add_picture(str(path), width=Inches(width))
        cap = doc.add_paragraph(caption)
        cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
        cap.runs[0].italic = True
        cap.runs[0].font.size = Pt(10)
        doc.add_paragraph()
    else:
        doc.add_paragraph(f"[Image not found: {path.name}]")


def build_report() -> None:
    df = pd.read_csv(BASE_DIR / "results" / "comparison_table.csv")

    doc = Document()
    style = doc.styles["Normal"]
    style.font.name = "Calibri"
    style.font.size = Pt(11)

    add_title_page(doc)
    add_certificate(doc)

    # Abstract
    add_heading(doc, "Abstract", 1)
    doc.add_paragraph(
        "Handwritten digit recognition is a fundamental problem in computer vision and pattern "
        "recognition. This project develops a Convolutional Neural Network (CNN) to classify digits "
        "from the MNIST dataset and conducts a comparative study of five gradient descent optimization "
        "algorithms: Stochastic Gradient Descent (SGD), SGD with Momentum, RMSprop, Adam, and Adagrad."
    )
    doc.add_paragraph(
        "The same CNN architecture is used for all experiments to ensure that performance differences "
        "can be attributed primarily to the choice of optimizer. Each model is trained for 10 epochs with "
        "identical hyperparameters (batch size = 128, learning rate = 0.001, validation split = 10%). "
        "Experimental results show that all optimizers achieve strong classification performance, with "
        "test accuracies ranging from 97.72% (SGD) to 99.27% (RMSprop). RMSprop emerged as the "
        "best-performing optimizer with the highest test accuracy (99.27%) and macro F1-score (0.9927)."
    )
    p = doc.add_paragraph()
    r = p.add_run("Keywords: ")
    r.bold = True
    p.add_run("MNIST, CNN, Gradient Descent, SGD, Adam, RMSprop, Adagrad, Deep Learning")
    doc.add_page_break()

    # Table of Contents placeholder
    add_heading(doc, "Table of Contents", 1)
    toc_items = [
        "1. Introduction",
        "2. Problem Statement and Objectives",
        "3. Theoretical Background",
        "4. Dataset Description",
        "5. CNN Model Architecture",
        "6. Experimental Methodology",
        "7. Implementation Details",
        "8. Results",
        "9. Visual Analysis and Plots",
        "10. Analysis and Discussion",
        "11. Conclusion",
        "12. Future Scope",
        "13. References",
        "14. Appendices",
    ]
    for item in toc_items:
        doc.add_paragraph(item)
    doc.add_page_break()

    # 1. Introduction
    add_heading(doc, "1. Introduction", 1)
    doc.add_paragraph(
        "Deep learning has revolutionized image classification tasks by automatically learning "
        "hierarchical feature representations from raw pixel data. Convolutional Neural Networks (CNNs) "
        "are particularly effective for image-based problems due to their ability to exploit spatial "
        "locality and translation invariance through convolution, pooling, and non-linear activation operations."
    )
    doc.add_paragraph(
        "The MNIST dataset is a widely used benchmark for evaluating classification algorithms on "
        "handwritten digits. A critical factor influencing neural network training is the optimization "
        "algorithm used to minimize the loss function. This project implements a fixed CNN architecture "
        "and systematically compares five popular gradient descent optimizers under identical training conditions."
    )

    # 2. Objectives
    add_heading(doc, "2. Problem Statement and Objectives", 1)
    add_heading(doc, "2.1 Problem Statement", 2)
    doc.add_paragraph(
        "Given grayscale 28x28 images of handwritten digits (0-9), design and train a CNN classifier "
        "and determine which gradient descent optimization algorithm yields the best classification "
        "performance when all other factors are held constant."
    )
    add_heading(doc, "2.2 Objectives", 2)
    add_bullet_list(doc, [
        "Develop a CNN model conforming to the specified layer configuration.",
        "Normalize MNIST pixel values to the range [0, 1].",
        "Train the same CNN using SGD, SGD+Momentum, RMSprop, Adam, and Adagrad.",
        "Record training and validation loss and accuracy for every epoch.",
        "Evaluate each model on the test dataset using accuracy, loss, precision, recall, and F1-score.",
        "Measure and compare total training time for each optimizer.",
        "Generate comparative plots and identify the best-performing optimizer.",
    ])

    # 3. Theoretical Background
    add_heading(doc, "3. Theoretical Background", 1)
    add_heading(doc, "3.1 Convolutional Neural Networks", 2)
    doc.add_paragraph(
        "CNNs consist of convolutional layers, pooling layers, and fully connected layers. "
        "Batch Normalization stabilizes training, while Dropout reduces overfitting."
    )
    add_heading(doc, "3.2 Optimization Algorithms", 2)
    add_table(doc,
        ["Optimizer", "Key Idea"],
        [
            ["SGD", "Fixed learning rate mini-batch gradient descent."],
            ["SGD + Momentum", "Accumulates velocity to reduce oscillation and speed convergence."],
            ["RMSprop", "Adapts learning rates using moving average of squared gradients."],
            ["Adam", "Combines momentum and adaptive per-parameter learning rates."],
            ["Adagrad", "Accumulates squared gradients; learning rate decays over time."],
        ],
    )

    # 4. Dataset
    add_heading(doc, "4. Dataset Description", 1)
    add_table(doc,
        ["Property", "Value"],
        [
            ["Dataset", "MNIST Handwritten Digits"],
            ["Image Size", "28 x 28 pixels (grayscale)"],
            ["Classes", "10 (digits 0-9)"],
            ["Training Samples", "60,000"],
            ["Test Samples", "10,000"],
            ["Pixel Range", "0-255 (normalized to [0, 1])"],
            ["Validation Split", "10% of training data"],
        ],
    )
    doc.add_paragraph(
        "Preprocessing: Pixel values are converted to float32 and divided by 255.0. "
        "Images are reshaped to (28, 28, 1) for Conv2D input."
    )

    # 5. Architecture
    add_heading(doc, "5. CNN Model Architecture", 1)
    doc.add_paragraph(
        "The CNN architecture is fixed and identical for all optimizer experiments "
        "(Total parameters: 241,930)."
    )
    add_table(doc,
        ["Layer", "Configuration", "Output Shape"],
        [
            ["Input", "28x28x1 grayscale", "28x28x1"],
            ["Conv2D", "32 filters, 3x3, ReLU, same", "28x28x32"],
            ["Batch Normalization", "-", "28x28x32"],
            ["MaxPooling2D", "2x2", "14x14x32"],
            ["Conv2D", "64 filters, 3x3, ReLU, same", "14x14x64"],
            ["Batch Normalization", "-", "14x14x64"],
            ["MaxPooling2D", "2x2", "7x7x64"],
            ["Conv2D", "128 filters, 3x3, ReLU, same", "7x7x128"],
            ["MaxPooling2D", "2x2", "3x3x128"],
            ["Flatten", "-", "1152"],
            ["Dense", "128 neurons, ReLU", "128"],
            ["Dropout", "0.5", "128"],
            ["Output", "10 neurons, Softmax", "10"],
        ],
    )

    # 6. Methodology
    add_heading(doc, "6. Experimental Methodology", 1)
    add_heading(doc, "6.1 Training Configuration", 2)
    add_table(doc,
        ["Hyperparameter", "Value"],
        [
            ["Framework", "TensorFlow / Keras"],
            ["Epochs", "10"],
            ["Batch Size", "128"],
            ["Learning Rate", "0.001"],
            ["Momentum (SGD+Momentum)", "0.9"],
            ["Loss Function", "Sparse Categorical Crossentropy"],
            ["Random Seed", "42"],
        ],
    )
    add_heading(doc, "6.2 Optimizer Configurations", 2)
    add_table(doc,
        ["Optimizer", "Learning Rate", "Momentum"],
        [
            ["SGD", "0.001", "-"],
            ["SGD + Momentum", "0.001", "0.9"],
            ["RMSprop", "0.001", "-"],
            ["Adam", "0.001", "-"],
            ["Adagrad", "0.001", "-"],
        ],
    )
    add_heading(doc, "6.3 Experimental Procedure", 2)
    add_bullet_list(doc, [
        "Initialize a fresh CNN with the same architecture for each optimizer.",
        "Compile with sparse categorical cross-entropy loss and accuracy metric.",
        "Train for 10 epochs; record training and validation metrics per epoch.",
        "Evaluate on the 10,000-image test set.",
        "Compute precision, recall, F1-score, and training time.",
        "Repeat for all five optimizers.",
    ])

    # 7. Implementation
    add_heading(doc, "7. Implementation Details", 1)
    add_table(doc,
        ["Component", "Technology"],
        [
            ["Language", "Python 3.13"],
            ["Framework", "TensorFlow / Keras"],
            ["Libraries", "NumPy, Pandas, Matplotlib, Seaborn, scikit-learn"],
            ["Environment", "Windows 10, PowerShell"],
        ],
    )
    doc.add_paragraph("Execution commands:")
    code = doc.add_paragraph()
    code_run = code.add_run(
        'cd "CNN-Based MNIST Digit Classification"\n'
        "pip install -r requirements.txt\n"
        "python train_compare_optimizers.py"
    )
    code_run.font.name = "Consolas"
    code_run.font.size = Pt(9)

    # 8. Results
    add_heading(doc, "8. Results", 1)
    add_heading(doc, "8.1 Final Comparison Table", 2)

    result_rows = []
    for _, row in df.iterrows():
        acc_pct = f"{row['Test Accuracy'] * 100:.2f}%"
        result_rows.append([
            row["Optimizer"],
            f"{row['Test Loss']:.4f}",
            acc_pct,
            f"{row['Precision']:.4f}",
            f"{row['Recall']:.4f}",
            f"{row['F1-Score']:.4f}",
            f"{row['Training Time (s)']:.2f} s",
        ])
    add_table(doc,
        ["Optimizer", "Test Loss", "Test Accuracy", "Precision", "Recall", "F1-Score", "Training Time"],
        result_rows,
    )

    p = doc.add_paragraph()
    r = p.add_run("Best-performing optimizer: RMSprop (Test Accuracy = 99.27%)")
    r.bold = True
    r.font.color.rgb = RGBColor(0, 100, 0)

    add_heading(doc, "8.2 Ranking by Test Accuracy", 2)
    ranked = df.sort_values("Test Accuracy", ascending=False)
    rank_rows = [[str(i), row["Optimizer"], f"{row['Test Accuracy']*100:.2f}%"]
                 for i, (_, row) in enumerate(ranked.iterrows(), 1)]
    add_table(doc, ["Rank", "Optimizer", "Test Accuracy"], rank_rows)

    add_heading(doc, "8.3 Per-Class Performance (Best Model: RMSprop)", 2)
    per_class = [
        ["0", "0.9919", "0.9949", "0.9934", "99.49%"],
        ["1", "0.9982", "0.9903", "0.9943", "99.03%"],
        ["2", "0.9923", "0.9932", "0.9927", "99.32%"],
        ["3", "0.9960", "0.9921", "0.9940", "99.21%"],
        ["4", "0.9969", "0.9908", "0.9939", "99.08%"],
        ["5", "0.9922", "0.9944", "0.9933", "99.44%"],
        ["6", "0.9886", "0.9937", "0.9912", "99.37%"],
        ["7", "0.9855", "0.9951", "0.9903", "99.51%"],
        ["8", "0.9949", "0.9959", "0.9954", "99.59%"],
        ["9", "0.9901", "0.9871", "0.9886", "98.71%"],
    ]
    add_table(doc,
        ["Digit", "Precision", "Recall", "F1-Score", "Per-Class Accuracy"],
        per_class,
    )
    doc.add_paragraph("Digit 9 had the lowest per-class accuracy (98.71%). Digit 8 achieved the highest (99.59%).")

    doc.add_page_break()

    # 9. Plots
    add_heading(doc, "9. Visual Analysis and Plots", 1)

    plot_specs = [
        ("A_training_accuracy.png", "Figure 1: Training Accuracy vs. Epoch for all five optimizers."),
        ("B_validation_accuracy.png", "Figure 2: Validation Accuracy vs. Epoch for all five optimizers."),
        ("C_training_loss.png", "Figure 3: Training Loss vs. Epoch for all five optimizers."),
        ("D_validation_loss.png", "Figure 4: Validation Loss vs. Epoch for all five optimizers."),
        ("E_test_accuracy_comparison.png", "Figure 5: Final Test Accuracy Comparison (bar chart)."),
        ("F_training_time_comparison.png", "Figure 6: Training Time Comparison (bar chart)."),
        ("G_precision_recall_f1_comparison.png", "Figure 7: Precision, Recall, and F1-Score Comparison."),
        ("H_confusion_matrix_best.png", "Figure 8: Confusion Matrix for best optimizer (RMSprop)."),
        ("I_per_class_accuracy_best.png", "Figure 9: Per-Class Accuracy for best optimizer (RMSprop)."),
    ]
    for fname, caption in plot_specs:
        add_image(doc, PLOTS_DIR / fname, caption)

    add_heading(doc, "9.10 Execution Screenshots (PowerShell)", 2)
    screenshot_descs = [
        ("Screenshot 2026-08-30 162155.png", "Screenshot 1: Project setup and dependency installation."),
        ("Screenshot 2026-08-30 162205.png", "Screenshot 2: Training script execution started."),
        ("Screenshot 2026-08-30 162214.png", "Screenshot 3: Epoch-wise training progress."),
        ("Screenshot 2026-08-30 162235.png", "Screenshot 4: Training across multiple optimizers."),
        ("Screenshot 2026-08-30 162256.png", "Screenshot 5: Final results and completion output."),
    ]
    for fname, caption in screenshot_descs:
        add_image(doc, SCREENSHOTS_DIR / fname, caption, width=5.5)

    doc.add_page_break()

    # 10. Discussion
    add_heading(doc, "10. Analysis and Discussion", 1)

    discussions = [
        ("10.1 Convergence Behavior",
         "Plain SGD achieved the lowest test accuracy (97.72%) due to fixed learning rate updates "
         "without adaptation. SGD with Momentum improved accuracy to 99.09% (+1.37%), demonstrating "
         "the benefit of accumulated gradient velocity. RMSprop achieved the best accuracy (99.27%) "
         "through per-parameter adaptive learning rates. Adam closely matched RMSprop (99.23%) with "
         "significantly faster training (243 s vs 776 s). Adagrad reached 98.15% but lagged behind "
         "adaptive momentum methods."),
        ("10.2 Accuracy vs. Training Time",
         "RMSprop delivers maximum accuracy but requires the longest training time. Adam offers the "
         "best accuracy-to-time trade-off, achieving 99.23% in approximately one-third the time of RMSprop. "
         "For practical deployments with time constraints, Adam is recommended as an efficient alternative."),
        ("10.3 Error Analysis",
         "The RMSprop model misclassified approximately 73 out of 10,000 test images (0.73% error rate). "
         "Digit 9 was the most challenging class (98.71% accuracy), likely due to visual similarity with "
         "digits 4 and 7. Digit 8 achieved the highest per-class accuracy (99.59%)."),
        ("10.4 Controlled Experiment Design",
         "By keeping the CNN architecture, hyperparameters, and dataset constant, observed performance "
         "differences can be confidently attributed to optimizer behavior rather than architectural variation."),
    ]
    for title, text in discussions:
        add_heading(doc, title, 2)
        doc.add_paragraph(text)

    # 11. Conclusion
    add_heading(doc, "11. Conclusion", 1)
    doc.add_paragraph(
        "This project successfully implemented a CNN for MNIST digit classification and conducted a "
        "rigorous comparative analysis of five gradient descent optimization algorithms."
    )
    add_bullet_list(doc, [
        "All five optimizers achieved strong performance (>97.7% test accuracy).",
        "RMSprop achieved the highest test accuracy (99.27%) and best macro F1-score (0.9927).",
        "Adam closely matched RMSprop (99.23%) with significantly less training time.",
        "SGD with Momentum improved over plain SGD by 1.37 percentage points.",
        "Digit 9 was the most challenging class for the best model.",
        "RMSprop is recommended for maximum accuracy; Adam for best accuracy-time balance.",
    ])

    # 12. Future Scope
    add_heading(doc, "12. Future Scope", 1)
    add_bullet_list(doc, [
        "Extended training for 20-50 epochs to study long-term convergence.",
        "Learning rate tuning and scheduling for each optimizer.",
        "Comparison with Nadam, AdamW, and other modern optimizers.",
        "Cross-dataset validation on Fashion-MNIST or EMNIST.",
        "GPU vs CPU training time benchmarking.",
        "Real-time digit recognition deployment via web or mobile application.",
    ])

    # 13. References
    add_heading(doc, "13. References", 1)
    refs = [
        "LeCun, Y., et al. (1998). Gradient-based learning applied to document recognition. Proceedings of the IEEE.",
        "Kingma, D. P., & Ba, J. (2015). Adam: A method for stochastic optimization. ICLR.",
        "Tieleman, T., & Hinton, G. (2012). RMSProp. COURSERA: Neural Networks for Machine Learning.",
        "Duchi, J., et al. (2011). Adaptive subgradient methods for online learning. JMLR.",
        "Sutskever, I., et al. (2013). On the importance of initialization and momentum in deep learning. ICML.",
        "Ioffe, S., & Szegedy, C. (2015). Batch normalization. ICML.",
        "TensorFlow Keras Optimizers: https://www.tensorflow.org/api_docs/python/tf/keras/optimizers",
        "MNIST Dataset: http://yann.lecun.com/exdb/mnist/",
    ]
    for i, ref in enumerate(refs, 1):
        doc.add_paragraph(f"[{i}] {ref}")

    # 14. Appendices
    add_heading(doc, "14. Appendices", 1)
    add_heading(doc, "Appendix A - Project File Structure", 2)
    add_table(doc,
        ["File", "Description"],
        [
            ["train_compare_optimizers.py", "Main training and evaluation script"],
            ["mnist_optimizer_comparison.ipynb", "Jupyter notebook version"],
            ["results/comparison_table.csv", "Final metrics table"],
            ["results/plots/", "All generated plots (A through I)"],
            ["results/best_optimizer_report.txt", "Classification report for RMSprop"],
            ["PROJECT_REPORT.docx", "This report document"],
        ],
    )

    doc.add_paragraph()
    end = doc.add_paragraph("— End of Report —")
    end.alignment = WD_ALIGN_PARAGRAPH.CENTER
    end.runs[0].bold = True

    doc.save(str(OUTPUT_PATH))
    print(f"Report saved to: {OUTPUT_PATH}")


if __name__ == "__main__":
    build_report()
