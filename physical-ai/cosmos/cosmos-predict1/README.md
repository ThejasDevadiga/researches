# Cosmos-Reason1-7B Overview

NVIDIA Cosmos Reason is an open, customizable 7B-parameter reasoning vision-language model for physical AI and robotics. It equips robots and vision AI agents with spatiotemporal reasoning, prior knowledge, physics understanding, and common sense to perceive, plan, and act in real-world environments. The model understands space, time, and fundamental physics, enabling step-by-step planning for embodied agents.

Cosmos Reason is post-trained with physical common sense and embodied reasoning via supervised fine-tuning and reinforcement learning. It uses chain-of-thought style reasoning to infer world dynamics without human annotations. Given a video and a text prompt, a vision encoder and projector translate frames into tokens that are fused with text, then processed by the core LLM to produce detailed, logical responses.

### Key Capabilities

- Spatiotemporal understanding for long-tail, diverse real-world scenarios.
- Physical common sense and planning for embodied agents.
- Step-by-step reasoning for environment interpretation and task decomposition.
- Accurate temporal localization using frame timestamps.
- Commercially ready and optimized for NVIDIA GPU-accelerated systems.

### Primary Use Cases

- Data curation and annotation for large, diverse training datasets.
- Robot planning and reasoning for humanoids, manipulators, and autonomous vehicles.
- Video analytics agents for insights and root-cause analysis across city and industrial operations.

### Model Architecture and Parameters

- Architecture type: Multi-modal LLM with a Vision Transformer (ViT) encoder and Dense Transformer LLM.
- Network architecture: Qwen2.5-VL-7B-Instruct base.
- Post-training: Cosmos-Reason-7B follows the same architecture with physical reasoning enhancements.
- Parameters:
  - Vision Transformer (ViT): 675.76M (675,759,104)
  - Language Model (LLM): 7.07B (7,070,619,136)
  - Output projection and other components: 545.00M (544,997,376)
- Input sequence length: 128K tokens.

### Compute and Sustainability

- Cumulative compute: 3.2603016e+21 FLOPs.
- Estimated training energy: 16,658,432 kWh.
- Estimated emissions: 5,380.674 tCO2e.

### Inputs and Outputs

- Inputs: Text, Video.
- Formats: Text, Video.
- Video FPS: Use 4 FPS to match training setup.
- Input dimensionality: Text (1D), Video (3D).
- Outputs: Text string.
- Output token budget: Use 4096 or more max tokens to avoid truncation for long reasoning.
- Temporal cues: Recognizes per-frame timestamps for precise temporal localization.
- Prompting tip: Append “Answer the question in the following format: <think>\nyour reasoning\n</think>\n\n<answer>\nyour answer\n</answer>.” in the system prompt to elicit detailed reasoning.

### Licensing and Terms

- Governing terms: NVIDIA API Trial Terms of Service for the trial service.
- Model license: NVIDIA Open Model License Agreement.
- Additional information: Apache License 2.0 components.
- Commercial use: Allowed.
- Derivative models: You may create and distribute derivative models; NVIDIA does not claim ownership of outputs.
- Guardrails: If you bypass or weaken a model guardrail without an appropriate replacement, rights under the NVIDIA Open Model License terminate automatically.

### Release and Availability

- Developer: NVIDIA.
- Deployment geography: Global.
- Release dates:
  - Build.NVIDIA.com: 08/11/2025.
  - Hugging Face: 08/01/2025.
- Model readiness: Production-ready for commercial use.

### Hardware and Runtime Support

- Runtime engines: vLLM.
- Supported hardware: NVIDIA Blackwell, NVIDIA Hopper.
- Inference precision: BF16 tested.
- Operating systems: Tested on Linux.

### Datasets and Training Sources

- Modalities: Video, Text.
- Video training size: Less than 10,000 hours (about 2M video-text pairs across SFT and RL).
- Core embodied reasoning datasets and benchmarks: RoboVQA, BridgeDataV2, Agibot, RobFail, HoloAssist, Autonomous Vehicle driving video.
- Augmentation for capabilities:
  - PLM-Video-Human and Nexar for dense temporal captioning.
  - Describe Anything for Set-of-Mark prompting.
  - ITS and warehouse for transportation and logistics scenarios.
  - Visual Critics contains AI-generated videos (Cosmos-Predict2, Wan2.1) with human annotations for physical correctness.
- Data collection methods:
  - Automatic/Sensors: RoboVQA, BridgeDataV2, AgiBot, RoboFail, AV, Nexar.
  - Human: HoloAssist, PLM-Video-Human, Describe Anything, ITS/Warehouse.
  - Mixed: As listed above per dataset.
- Labeling methods:
  - Hybrid (Human, Automated): RoboVQA, BridgeDataV2, AgiBot, RoboFail, HoloAssist, AV, PLM-Video-Human, Describe Anything, ITS/Warehouse, Visual Critics.
  - Human only: Nexar.
- Dataset quantification snapshots:
  - 05/17/2025: SFT 300.6 GB across core embodied datasets; RL 2.6 GB; Benchmark 1.5 GB.
  - 08/01/2025: Augmented SFT 2.6 TB across PLM-Video-Human, Nexar, Describe Anything, ITS/Warehouse, Visual Critics.
- Data availability notes:
  - Text annotations are released for all embodied datasets.
  - Videos released for RoboVQA and AV; other datasets require obtaining source videos via original providers using provided video names.
  - RoboFail held-out benchmark is released for generalization measurement.

### Evaluation Results

| Dataset       | Accuracy |
|---------------|----------|
| RoboVQA       | 87.3     |
| AV            | 70.8     |
| BridgeDataV2  | 63.7     |
| Agibot        | 48.9     |
| HoloAssist    | 62.7     |
| RoboFail      | 57.2     |
| Average       | 65.1     |

Note: Results differ from earlier reports due to additional training for broader Physical AI tasks.

### Install and Setup

```bash
# Python 3.10+ recommended
pip install vllm transformers accelerate
# Ensure qwen_vl_utils is available in your environment (package or module)
```

### Quickstart: Video QA with vLLM

```python
from transformers import AutoProcessor
from vllm import LLM, SamplingParams
from qwen_vl_utils import process_vision_info

MODEL_PATH = "nvidia/Cosmos-Reason1-7B"

llm = LLM(
    model=MODEL_PATH,
    limit_mm_per_prompt={"image": 10, "video": 10},
)

sampling_params = SamplingParams(
    temperature=0.6,
    top_p=0.95,
    repetition_penalty=1.05,
    max_tokens=4096,
)

video_messages = [
    {
        "role": "system",
        "content": (
            "You are a helpful assistant. "
            "Answer the question in the following format: <think>\n"
            "your reasoning\n</think>\n\n<answer>\n"
            "your answer\n</answer>."
        ),
    },
    {
        "role": "user",
        "content": [
            {"type": "text", "text": "Is it safe to turn right?"},
            {
                "type": "video",
                "video": "file:///path/to/your/video.mp4",
                "fps": 4,
            },
        ],
    },
]

messages = video_messages

processor = AutoProcessor.from_pretrained(MODEL_PATH)
prompt = processor.apply_chat_template(
    messages,
    tokenize=False,
    add_generation_prompt=True,
)
image_inputs, video_inputs, video_kwargs = process_vision_info(
    messages, return_video_kwargs=True
)

mm_data = {}
if image_inputs is not None:
    mm_data["image"] = image_inputs
if video_inputs is not None:
    mm_data["video"] = video_inputs

llm_inputs = {
    "prompt": prompt,
    "multi_modal_data": mm_data,
    "mm_processor_kwargs": video_kwargs,  # FPS derived from video_kwargs
}

outputs = llm.generate([llm_inputs], sampling_params=sampling_params)
generated_text = outputs[0].outputs[0].text
print(generated_text)
```

### Inference Tips

- Use fps=4 for video inputs to match training.
- Set max_tokens to 4096 or higher for long reasoning outputs.
- Include the structured reasoning answer format in the system prompt if you require explicit step-by-step outputs.
- Prefer BF16 on NVIDIA GPUs for best throughput.
- Tested on Linux; other operating systems are not covered.

### Deployment Notes

- Designed and optimized for NVIDIA GPU-accelerated systems.
- Validated on H100; compatible with NVIDIA Hopper and Blackwell families.
- Use vLLM for production inference with multi-modal data limits configured per prompt.

***
