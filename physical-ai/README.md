Foundation models are large AI systems pre-trained on massive, broad datasets—typically via self-supervised learning—that can be adapted or prompted to perform a wide range of tasks across language, vision, code, and more. They act as general-purpose “base” models for downstream applications such as text understanding, content generation, image analysis, and conversational agents.[1][2][4][5]

### Key characteristics
- Pretrained on broad data using self-supervised learning to learn general patterns and representations at scale.[2][3][5]
- Generality and adaptability across many tasks and domains, often with minimal fine-tuning or instruction prompting.[4][5][1]
- Support for multiple modalities (text, images, audio, video) in many modern systems.[5][6]
- Very large parameter counts and data scales, with some policy definitions referencing size thresholds.[2]
- Emergent capabilities that appear as models scale, enabling tasks not explicitly trained for.[5]

### How they work
Foundation models are deep neural networks—commonly transformers and related architectures—trained on vast unlabeled corpora using objectives like masked prediction or next-token prediction to learn rich representations. After pretraining, they are adapted through prompting or fine-tuning to specific tasks, enabling broad applicability from translation to image understanding.[3][1][5]

### Examples
Early and well-known examples include language models like GPT and BERT that underpin many text applications. Beyond text, models such as DALL·E and Stable Diffusion generate images from text, while multimodal and domain-specific models extend to areas like robotics and scientific domains.[2]

### Why they matter
Using a single pretrained model as a starting point can accelerate development, reduce labeled data needs, and improve performance across diverse tasks through transfer learning. Their generality enables cross-industry applications, from customer service and software development to healthcare and scientific analysis.[6][1][4][5]

### Relationship to generative AI
Many foundation models are generative and power today’s text, image, and code generation applications, though not every foundation model must be generative by design. Their scale and training objectives often enable them to produce coherent content across modalities when prompted.[1][5]

### How they differ from traditional ML
Traditional ML models are typically trained for a single, narrow task, whereas foundation models are general-purpose and can be adapted to many tasks through prompting or light fine-tuning. This shift moves AI from bespoke, task-specific systems to reusable infrastructure that supports many applications.[3][4][1][2]

### Adaptation methods
Common ways to tailor foundation models include prompt engineering to steer outputs, parameter-efficient fine-tuning to specialize behavior, and integration into applications as a base capability layer. These approaches let teams achieve strong task performance with less data and compute than training from scratch.[9][4][6][1][5]

### Risks and considerations
Risks include biases inherited from training data, potential misuse, and significant computational and energy costs to train and run large models. Evolving policy definitions from the U.S., EU, and UK reflect the need for transparency and safety as these models become widely deployed.[6][2]

### Origin of the term
The term “foundation model” was coined by Stanford HAI’s Center for Research on Foundation Models in 2021 and has since been incorporated into technical and policy discussions globally. This framing emphasizes broad pretraining and adaptability to many downstream tasks.[5][2]

[1](https://aws.amazon.com/what-is/foundation-models/)
[2](https://en.wikipedia.org/wiki/Foundation_model)
[3](https://blogs.nvidia.com/blog/what-are-foundation-models/)
[4](https://www.ibm.com/think/topics/foundation-models)
[5](https://cloud.google.com/discover/what-are-foundation-models)
[6](https://www.splunk.com/en_us/blog/learn/foundation-models.html)
[7](https://www.datacamp.com/blog/what-are-foundation-models)
[8](https://www.adalovelaceinstitute.org/resource/foundation-models-explainer/)
[9](https://www.redhat.com/en/topics/ai/what-are-foundation-models)
[10](https://www.youtube.com/watch?v=Zdr37rlkZA8)