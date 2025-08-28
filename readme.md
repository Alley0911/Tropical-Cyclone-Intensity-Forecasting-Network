# Tropical Cyclone Intensity Forecasting Network (TIFNet)

This repository contains the code and workflow.
If you have any questions, feel free to open an issue or discuss in the repo.

---

## requirements
easydict                  1.13
lightning                 2.5.1
lightning-utilities       0.14.2
onnxruntime               1.21.1
torch                     2.6.0
cosine_annealing_warmup   2.0

## 📦 Data Structure

### **Input Variables**

The model input consists of five parts:

* **encoder\_X\_surface**:
  Shape: `(n_surface_var, encoder_t, 72, 72)`
  Surface variables (see below).

* **encoder\_X\_isobar**:
  Shape: `(n_isobar_var, encoder_t, 7, 72, 72)`
  Isobaric variables for seven pressure levels.

* **encoder\_X\_1d**:
  Shape: `(encoder_t, 1)`
  Historical intensity sequence (scalar per time).

* **decoder\_X\_surface**:
  Shape: `(n_surface_var, decoder_t, 72, 72)`
  Future forecasted surface fields.

* **decoder\_X\_isobar**:
  Shape: `(n_isobar_var, decoder_t, 7, 72, 72)`
  Future forecasted isobaric fields.

> **Note:**
>
> * `encoder_t` and `decoder_t` can be any positive integer (≥1), representing sequences of **consecutive 6-hourly intervals**.
> * In our experiments/paper, we use up to **encoder\_t = 5** and **decoder\_t = 20**.

---

### **Variable Description**

#### **Surface Variables (`n_surface_var`)**

* `u10` (10-m wind, m/s)
* `v10` (10-m wind, m/s)
* `2m temperature` (K)
* `mean sea level pressure` (Pa)
* `sea surface temperature` (K)
* `elevation` (m, has been min-max normalized: 6000 for positive, -9500 for negative)
* `land-sea mask` (0 to 100)

#### **Isobaric Variables (`n_isobar_var`)**

On each of the following levels: 100, 200, 300, 500, 700, 850, 950 hPa

* `u` (wind, m/s)
* `v` (wind, m/s)
* `temperature` (K)
* `relative humidity` (%)
* `geopotential` (m²/s²)

---

## 🏗️ Model Training

Example training workflow can be found in [`main_train.py`](./main_train.py).
Please refer to this script for data loading, training loop, and hyperparameter configuration.

---

## 🚀 Model Inference

ONNX runtime inference is demonstrated in [`inference_hands_on.ipynb`](./inference_hands_on.ipynb).
The notebook provides detailed, step-by-step guidance for performing inference using our fine-tuned model.

The ONNX model file can be downloaded from:
- [ECMWF_IFS_Fine_Tuned.onnx](https://github.com/Alley0911/Tropical-Cyclone-Intensity-Forecasting-Network/releases/download/v1.0/ECMWF_IFS_Fine_Tuned.onnx)

---

## ❓ Questions

If you have any questions or suggestions, please open an [issue](../../issues) or start a [discussion](../../discussions).

---

