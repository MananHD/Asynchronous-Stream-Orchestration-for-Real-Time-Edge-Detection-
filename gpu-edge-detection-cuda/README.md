# GPU Accelerated Edge Detection with CUDA Streams

This project benchmarks a Canny edge detection pipeline implemented with OpenCV and CuPy. It compares a CPU baseline with GPU-based processing and an optimized CUDA stream workflow that uses pinned memory to reduce transfer overhead.

## Project Overview

- CPU baseline using grayscale conversion, Gaussian blur, and Canny edge detection.
- Basic GPU pipeline using CuPy for Gaussian filtering.
- Optimized GPU stream pipeline using pinned host memory and non-blocking CUDA streams.
- Color-space comparison across grayscale, HSV value, LAB lightness, and YUV luma channels.
- Noise robustness analysis using speckle noise.
- Optional video demo that renders CPU and GPU edge detection side by side.

## Repository Contents

- `gpu_edge_detection_final.ipynb` - main notebook with setup, algorithms, benchmark execution, and visualizations.
- `requirements.txt` - Python package dependencies.
- `video.mp4` - sample input video for the optional demo pipeline.
- `noise_denoise_results.csv` - saved robustness results from the project run.

## Requirements

- Python 3.10+
- NVIDIA GPU with CUDA support for GPU execution
- CUDA-compatible CuPy package, such as `cupy-cuda12x`
- Jupyter Notebook or JupyterLab

Install dependencies:

```bash
pip install -r requirements.txt
```

## Dataset

The notebook is designed for the BSDS500 image dataset. Place the dataset archive in the project folder before running the notebook. The notebook will extract the archive and recursively locate the image files.

Expected project structure:

```text
gpu-edge-detection-cuda/
  gpu_edge_detection_final.ipynb
  video.mp4
  BSDS500.zip
```

## How To Run

1. Open `gpu_edge_detection_final.ipynb` in Jupyter.
2. Run the setup and import cells.
3. Place `BSDS500.zip` in the project folder if it is not already present.
4. Run the data preparation cell.
5. Run the algorithm, benchmark, visualization, and video cells.

The notebook generates CSV benchmark files, comparison charts, and an optional side-by-side video output.

## Main Technique

The optimized GPU pipeline uses pinned memory and CUDA streams:

```python
mem = cp.cuda.alloc_pinned_memory(gray.nbytes)
stream = cp.cuda.Stream(non_blocking=True)

with stream:
    d_gray = cp.asarray(src)
    d_blur = cnd.gaussian_filter(d_gray, sigma=1.2)
    h_blur = cp.asnumpy(d_blur).astype(np.uint8)

stream.synchronize()
edges = cv2.Canny(h_blur, 50, 150)
```

This structure lets the pipeline reduce blocking around host-device memory transfers while keeping the edge-detection behavior aligned with the OpenCV baseline.
