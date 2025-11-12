# Cosmos-Predict1: Autoregressive World Foundation Models

Cosmos-Predict1 is a family of high-performance, pre-trained world foundation models from NVIDIA for physics-aware video and world-state generation. These autoregressive models predict future frames from video or image inputs and can be used as building blocks for physical AI research and applications. Models are released under the NVIDIA Open Model License and are ready for commercial use.

### Model Versions

| Model                              | Inputs                                      | Output horizon                           |
|------------------------------------|---------------------------------------------|------------------------------------------|
| Cosmos-Predict1-4B                 | 9-frame video or 1 image                    | Predicts 24 frames (video), 32 frames (image) |
| Cosmos-Predict1-5B-Video2World     | Text + 9-frame video or Text + 1 image      | Predicts 24 frames (video), 32 frames (image) |
| Cosmos-Predict1-12B                | 9-frame video or 1 image                    | Predicts 24 frames (video), 32 frames (image) |
| Cosmos-Predict1-13B-Video2World    | Text + 9-frame video or Text + 1 image      | Predicts 24 frames (video), 32 frames (image) |

Notes:
- Models support video extension up to 33 frames by generating the remaining frames from either a single image or a 9-frame video input.
- Cosmos-1.0-Guardrail is the recommended safety guardrail for deployment.

### License

- License: NVIDIA Open Model License.
- Commercial use: Allowed.
- Derivative models: You may create and distribute derivative models.
- Output ownership: NVIDIA does not claim ownership of outputs from the Models or derivative models.
- Guardrail requirement: If you bypass, disable, or reduce the efficacy of the included safety guardrail without a substantially similar replacement appropriate for your use case, your rights under the license automatically terminate.
- Custom licensing: Contact cosmos-license@nvidia.com.

### Architecture

- Family: Autoregressive transformer models for world generation.
- Core blocks: Interleaved self-attention, cross-attention, and feedforward layers.
- Conditioning: Cross-attention allows persistent conditioning on input text during decoding (for Video2World models).

### Input Specifications

- Supported input types: Text+Image, Text+Video.
- Formats:
  - Text: String
  - Image: jpg, png, jpeg, webp
  - Video: mp4
- Dimensionality:
  - Text: One-dimensional (1D)
  - Image: Two-dimensional (2D)
  - Video: Three-dimensional (3D)
- Constraints and recommendations:
  - Text descriptions should be fewer than 300 words and include scene, key objects/characters, background, and actions within a 1-second duration.
  - Input image and video resolution should be 1024×640.
  - For video-conditioned generation, provide the first 9 frames as context.

### Output Specifications

- Output type: Video
- Format: mp4
- Resolution: 1024×640
- Length:
  - Text+Image input: 32-frame clip conditioned on the image as the first frame.
  - Text+Video input: 24-frame clip conditioned on the first 9 frames of the input video.
- Behavior: The generated video visualizes the input text description as a short animated scene, capturing the main elements.

### Hardware, Runtime, and OS

- Runtime: Cosmos runtime.
- NVIDIA GPU microarchitectures: Blackwell, Hopper, Ampere.
- Precision: BF16 tested for inference.
- Operating system: Linux tested (other OS not validated).

### Inference Memory Usage (Reference)

| Offloading strategy                                            | 5B Video2World | 13B Video2World |
|----------------------------------------------------------------|----------------|-----------------|
| No offloading                                                  | 66.2 GB        | > 80 GB         |
| Guardrails                                                     | 58.7 GB        | 76.6 GB         |
| Guardrails & T5 encoder                                        | 41.3 GB        | 58.0 GB         |
| Guardrails & T5 encoder & Diffusion decoder                    | 29.0 GB        | 46.9 GB         |
| Guardrails & T5 encoder & Diffusion decoder & Tokenizer        | 28.8 GB        | 46.7 GB         |
| Guardrails & T5 encoder & Diffusion decoder & Tokenizer & AR model | 21.1 GB        | 30.9 GB         |

These numbers vary by system configuration and are provided as guidance.

### End-to-End Runtime on One H100 (Reference)

| Model                          | Offloading configuration | Runtime (after init) |
|--------------------------------|--------------------------|----------------------|
| Cosmos-Predict1-5B-Video2World | None                     | ~73 seconds          |
| Cosmos-Predict1-13B-Video2World| Guardrail offloading     | ~150 seconds         |

### Failure Analysis

- Video extension up to 33 frames is supported.
- Failure definition: Severe distortions (e.g., sudden large unexpected objects, collapse to a single solid color).
- Not counted as failures: Static frames, minor distortions or artifacts.

| Model                          | Image input failure rate | Video input (9 frames) failure rate |
|--------------------------------|--------------------------|-------------------------------------|
| Cosmos-Predict1-4B             | 15%                      | 1%                                  |
| Cosmos-Predict1-5B-Video2World | 7%                       | 2%                                  |
| Cosmos-Predict1-12B            | 2%                       | 1%                                  |
| Cosmos-Predict1-13B-Video2World| 3%                       | 0%                                  |

### Usage

- Use the Cosmos runtime to run inference with the appropriate model variant.
- Provide:
  - Text prompt (< 300 words) describing the scene.
  - Either a single image (1024×640) or the first 9 frames of a video (1024×640).
- Select the appropriate model based on input modality requirements:
  - Use Video2World variants when conditioning on text plus vision inputs.
  - Use non-Video2World variants for vision-only conditioning.

### Practical Tips

- Maintain the 1024×640 resolution for both inputs and outputs.
- Keep prompts concise and descriptive, focusing on objects, background, and intended motions within 1 second.
- Prefer BF16 on supported NVIDIA GPUs for best throughput.
- For memory-constrained deployments, use offloading strategies starting with guardrails, then progressively offload T5 encoder, diffusion decoder, tokenizer, and AR model as needed.

***

[1](https://huggingface.co/collections/nvidia/cosmos-6751e884dc10e013a0a0d8e6)
[2](https://github.com/NVIDIA/Cosmos)