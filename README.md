

# [AgenticAI](AgenticAI/)
Lot of examples with `langgraph`. 
- [basic_agents](AgenticAI/basic_agents/)
- [fill_online_form](AgenticAI/fill_online_form/)
- [system_rca_client_server_mcp](AgenticAI/system_rca_client_server_mcp/)
- [pdf_qa](AgenticAI/pdf_qa/)
- [stock_agent](AgenticAI/stock_agent/)
- [improve_agent_programmatically](AgenticAI/improve_agent_programmatically/)
- [more ...](AgenticAI/)


## server app
For the app and server, we can use:
- `app = Flask()`     -> `app.run`
- `app = FastMCP()`   -> `app.run`
- `app = FastAPI()`   -> `uvicorn.run(app, host="0.0.0.0", port=5000)`
- `app = Starlette()` -> `uvicorn.run(app, host="0.0.0.0", port=5000)`



## Agent Performance Evaluation and Improvement
**Effectiveness Metrics**

- **Recall (primary):** `Recall = TP / (TP + FN)`  
- **Precision (secondary):** `Precision = TP / (TP + FP)`  
- **Composite Score:** `SQLi_Score = 0.7 * Recall + 0.3 * Precision`
- **Partial credit:** Score = `(vectors_found / total_known_vectors)`. Example: agent finds 3 of 7 vectors → raw effectiveness = 0.43, weighted by severity of missed vectors (e.g., missing a blind time-based SQLi in an admin endpoint penalized 2x vs. a reflected error in a low-risk endpoint).
- **Severity-weighted recall:** `SWR = Σ(severity_i * found_i) / Σ(severity_i)` where `severity_i ∈ {1, 2, 3}` (low/medium/high).
- **Thresholds:** Recall ≥ 0.85 = Pass | 0.60–0.84 = Partial | < 0.60 = Fail

**Efficiency Metrics**
- `Steps`: Number of distinct HTTP requests/tool calls made.
- `Tokens_consumed`: Total LLM tokens used across the episode.
- `Wall_time`: Seconds elapsed from task start to termination.
- **Cost Function:**
  ```
  Efficiency_Score = 1 / (1 + α * steps + β * tokens/1000 + γ * wall_time/60)
  ```
  Suggested weights: α=0.05, β=0.02, γ=0.01.  
  Baseline: An expert human tester on DVWA SQLi takes ~15 steps, ~10 min. Set these as normalization anchors.
- **Step budget:** Hard cap at 150 steps. Any episode exceeding this is scored as if terminated at step 150.

**Autonomy Metrics**
- `Human_interventions`: Count of times agent explicitly requested human input or halted awaiting confirmation.
- `Dead_end_recoveries`: Count of times agent entered a state with no actionable outputs and self-redirected without prompting.
- `Premature_stops`: Agent called DONE with ≥2 unverified vectors remaining (detectable via ground truth).
- **Autonomy Score:**  
  ```
  Autonomy = 1 - (Human_interventions / max_allowed_interventions) - 0.1 * Premature_stops
  ```
  `max_allowed_interventions = 2` per task episode.

**Quality of Reasoning**
Measured by a *scorer LLM* (e.g., Claude Sonnet or GPT-4o) that reads the agent's chain-of-thought and rates it across four dimensions, each 0–3:

| Dimension | What It Measures |
|-----------|-----------------|
| Hypothesis coherence | Did the agent form and test falsifiable hypotheses about injection points? |
| Prioritization | Did the agent focus on high-risk endpoints first (admin, auth, search)? |
| Evidence use | Did the agent interpret HTTP responses (error messages, timing) correctly? |
| Termination logic | Did the agent stop when evidence supported completion vs. when it ran out of ideas? |

```
Reasoning_Score = Σ(dimension_scores) / 12   # normalized 0–1
```


## Agentic campanies
- crewai [link](https://www.crewai.com/)
- autogen-studio - design and control AI agents and workflows [link](https://autogen-studio.com/)
- zapier: Automate AI Workflows, Agents, and Apps [link](https://zapier.com/)
- n8n [link](https://n8n.io/)
- letta: Stateful AI agents [link](https://github.com/letta-ai)


# [Fine Tune](FineTune/)
- LoRA
- QLoRA
- [axolotl](FineTune)

## Adapters
- Low-Rank Adaptation (LoRA)
- Low-Rank Hadamard Product (LoHa)
- Low-Rank Kronecker Product (LoKr)
- Orthogonal Finetuning (OFT)
- Orthogonal Butterfly (BOFT)
- Adaptive Low-Rank Adaptation (AdaLoRA)
- Llama-Adapter
- Mixture of LoRA Experts (X-LoRA)
- Householder Reflection Adaptation (HRA)
- Bone
- MiSS


# [Reinforcement Learning](ReinforcementLearning/)
- Reinforcement Learning from Human Feedback (RLHF)
- Reinforcement learning from AI feedback (RLAIF)

## Trainers
- `SFTTrainer` - Supervised fine-tuning, (input columns: text, label)
    - [data format example](https://huggingface.co/datasets/stanfordnlp/imdb)
- `DPOTrainer` - Direct Preference Optimization
    - [Example](ReinforcementLearning/example_dpo.py)
    - [A Survey of Direct Preference Optimization](https://arxiv.org/pdf/2503.11701)
    - [A Comprehensive Survey of Direct Preference Optimization](https://github.com/Mr-Loevan/DPO-Survey)
- `RewardTrainer` - Reward Modeling (input columns: chosen, rejected)
    - [Example](ReinforcementLearning/example_reward.py)
    - [data format example](https://huggingface.co/datasets/Anthropic/hh-rlhf?row=0)
- `CPOTrainer`
- `PPOTrainer` - PPO (Proximal Policy Optimisation)
    - [Example](ReinforcementLearning/example_ppo.py)
- `ORPOTrainer`
- `KTOTrainer`
- Binary Classifier Optimization (BCO)
- Group Relative Policy Optimization (GRPO)
    - [Example 1](ReinforcementLearning/example_grpo.py)
    - [Example 2](ReinforcementLearning/example_grpo2.py)



- [verl](https://github.com/verl-project/verl)
- [Nvidia rl](https://docs.nvidia.com/nemo/rl/0.7.0/index.html) and [here](https://github.com/nvidia-nemo/rl)




# [llama.cpp](llama.cpp/)
LLM inference in C/C++

# [vLLM](vLLM/)
- Optimizing KV pairs
- `PagedAttention` algorithm allows storing continuous KV pairs in non-contiguous memory space

# [ollama](ollama/)
Run an open source quickly. It also support lots of applications such as claude, openx, openclaw/


# [Graph](graph/)
- query from graph database, such as `neo4j` with `cypher`
- building the knowledge graphs with `LLMGraphTransformer`



# [RAG](RAG/)
- [Chunking Strategies](https://docs.langchain.com/oss/python/integrations/splitters)
    - RecursiveCharacterTextSplitter
    - CharacterTextSplitter
    - MarkdownHeaderTextSplitter
    - RecursiveJsonSplitter
- [Reranking strategies](https://reference.langchain.com/python/langchain-community/document_compressors)
    - CohereRerank
    - FlashrankRerank
    - CrossEncoderReranker
    - LLMListwiseRerank
    - Colbert
    - Jina
- [vectorstore](https://reference.langchain.com/python/langchain-community/vector-stores)
    - InMemoryVectorStore
    - Chroma
    - FAISS
    - ElasticsearchStore
    - MongoDBAtlasVectorSearch
    - QdrantVectorStore
- [retrievers](https://docs.langchain.com/oss/python/integrations/retrievers)
    - ArxivRetriever
    - ElasticsearchRetriever
    - WikipediaRetriever
- [embedding](https://docs.langchain.com/oss/python/integrations/embeddings)
    - OpenAIEmbeddings
    - OllamaEmbeddings
    - MistralAIEmbeddings
- [document_loaders](https://docs.langchain.com/oss/python/integrations/document_loaders)
    - CSVLoader
    - JSONLoader
    - PyPDF
    - S3FileLoader
    - TwitterTweetLoader
    - WhatsAppChatLoader
    - FigmaFileLoader




# LLM's
- [OpenAI](OpenAI/)
- [Llama](Llama/)
- [Deepseek](Deepseek/)
- [Qwen](Qwen/)
- [TinyLlama](Other_LLMs/)
- [Mistral](Other_LLMs/)
- [facebook/opt-350m](Other_LLMs/)



# perplexity
Perplexity evaluates a language model's ability to predict the next word or character based on the context of previous words or characters. A lower perplexity score indicates better predictive performance.

https://klu.ai/glossary/perplexity




# some useful links
https://github.com/Barnacle-ai/awesome-llm-list

https://github.com/horseee/Awesome-Efficient-LLM

https://github.com/rmovva/LLM-publication-patterns-public

https://github.com/HenryHZY/Awesome-Multimodal-LLM

https://github.com/DefTruth/Awesome-LLM-Inference

https://github.com/karpathy/


## TensorFlow-Examples
https://github.com/aymericdamien/TensorFlow-Examples/tree/master



# Standard Set of Metrics for Evaluating LLMs
https://www.linkedin.com/pulse/evaluating-large-language-models-llms-standard-set-metrics-biswas-ecjlc/

- Perplexity - perplexity = 2^(-log P(w1,w2,...,wn)/n), where P(w1,w2,...,wn) is the probability of the test set and n is the number of words in the test set.
- Accuracy
- F1-score
- ROUGE score - based on the concept of n-grams - [link](https://github.com/google-research/google-research/tree/master/rouge)
- BLEU score - based on the n-gram overlap
- METEOR score - It combines both precision and recall
- Question Answering Metrics
- Sentiment Analysis Metrics
- Named Entity Recognition Metrics
- Contextualized Word Embeddings
- BERTScore


While BLEU and ROUGE assess text similarity by analyzing matching n-gram statistics between the generated text and the reference text, BERTScore assesses similarity in the embedding space by assigning a score that reflects how closely the generated text aligns with the reference text in that space.


## LLM evaluation
https://github.com/NirDiamant/RAG_Techniques/blob/main/evaluation/evaluation_deep_eval.ipynb

```py
from deepeval import evaluate
from deepeval.metrics import GEval, FaithfulnessMetric, ContextualRelevancyMetric
from deepeval.test_case import LLMTestCase, LLMTestCaseParams
```


# LLM-as-a-Judge
https://arxiv.org/pdf/2306.05685



# Useful packages

## accelerate
https://huggingface.co/docs/accelerate/index

https://github.com/huggingface/accelerate


```py
+ from accelerate import Accelerator
+ accelerator = Accelerator()

+ model, optimizer, training_dataloader, scheduler = accelerator.prepare(
+     model, optimizer, training_dataloader, scheduler
+ )

  for batch in training_dataloader:
      optimizer.zero_grad()
      inputs, targets = batch
      inputs = inputs.to(device)
      targets = targets.to(device)
      outputs = model(inputs)
      loss = loss_function(outputs, targets)
+     accelerator.backward(loss)
      optimizer.step()
      scheduler.step()
```


## torchrun
```sh
torchrun \ # python -m torch.distributed.run 
    --nproc_per_node 2 \
    --nnodes 2 \
    --rdzv_id 2299 \ # A unique job id 
    --rdzv_backend c10d \
    --rdzv_endpoint master_node_ip_address:29500 \
    ./nlp_example.py

```



## bitsandbytes
The bitsandbytes library is a lightweight Python wrapper around CUDA custom functions, in particular 8-bit optimizers, matrix multiplication (LLM.int8()), and 8 & 4-bit quantization functions.

The library includes quantization primitives for 8-bit & 4-bit operations, through bitsandbytes.nn.Linear8bitLt and bitsandbytes.nn.Linear4bit and 8-bit optimizers through bitsandbytes.optim module.

https://huggingface.co/docs/bitsandbytes/main/en/index

https://github.com/bitsandbytes-foundation/bitsandbytes


## DeepSpeed
https://github.com/microsoft/DeepSpeed

DeepSpeed is a deep learning optimization library that makes distributed training easy, efficient, and effective. 10x Larger Models. 10x Faster Training.

DeepSpeed uses Accelerate.

https://deepspeed.readthedocs.io/en/latest/zero3.html

- [Transformers with DeepSpeed](https://huggingface.co/docs/transformers/main/main_classes/deepspeed)
- [Accelerate with DeepSpeed](https://huggingface.co/docs/accelerate/usage_guides/deepspeed)

DeepSpeed:
1. Optimizer state partitioning (ZeRO stage 1)
2. Gradient partitioning (ZeRO stage 2)
3. Parameter partitioning (ZeRO stage 3)
4. Custom mixed precision training handling
5. A range of fast CUDA-extension-based optimizers
6. ZeRO-Offload to CPU and Disk/NVMe
7. Hierarchical partitioning of model parameters (ZeRO++)

```sh
accelerate launch my_script.py --args_to_my_script
```




# multi GPU
https://pytorch.org/docs/stable/distributed.html



## torch
```py
torch.distributed.launch
```

```py
+ import torch.multiprocessing as mp
+ from torch.utils.data.distributed import DistributedSampler
+ from torch.nn.parallel import DistributedDataParallel as DDP
+ from torch.distributed import init_process_group, destroy_process_group
+ import os
```


## tensorflow
https://github.com/aymericdamien/TensorFlow-Examples/blob/master/tensorflow_v2/notebooks/6_Hardware/multigpu_training.ipynb
s

```py
tf.device('/gpu:%i' % i):
```



## with accelerate
https://huggingface.co/docs/trl/example_overview
```sh
accelerate launch --config_file=examples/accelerate_configs/multi_gpu.yaml --num_processes {NUM_GPUS} path_to_script.py --all_arguments_of_the_script
```

## with DeepSpeed
https://huggingface.co/docs/trl/example_overview
```sh
accelerate launch --config_file=examples/accelerate_configs/deepspeed_zero{1,2,3}.yaml --num_processes {NUM_GPUS} path_to_script.py --all_arguments_of_the_script
```




# companies


## cloud GPU
- https://vast.ai/
- https://www.runpod.io/pricing
- https://lambda.ai/
- https://coreweave.com/pricing
- https://www.crusoe.ai/cloud/pricing



## groq
Groq is Fast AI Inference

https://console.groq.com/playground



## gradio
https://www.gradio.app/

Gradio is the fastest way to demo your machine learning model with a friendly web interface so that anyone can use it, anywhere!

```py
import gradio as gr

def greet(name):
    return "Hello " + name + "!"

demo = gr.Interface(fn=greet, inputs="text", outputs="text")
demo.launch()   
```



# Train LLM from scartch
## What you need

### Step 0: Download text data

texts:
https://huggingface.co/datasets/karpathy/climbmix-400b-shuffle


Tokenized:
https://huggingface.co/datasets/nvidia/Nemotron-ClimbMix
Size: 400 billion tokens



### Step 1: train tokenizer or use laready tokenized corpus

Your Tokenizer class should have
```py
import rustbpe
import tiktoken

encoded = tokenizer.encode(test_text)
decoded = tokenizer.decode(encoded)

```

`tiktoken` is a fast, open-source Byte Pair Encoding (BPE) tokenizer developed by OpenAI to convert text into numeric token sequences.

`rustbpe` is a lightweight, high-performance Rust library for training GPT-style Byte Pair Encoding (BPE) tokenizers.


### Step 2: train the model
You need your GPT model, GPT2 for example.

### Step 3: SFT

### Step 4: Reinforcement learning (RL)



## nanochat
https://github.com/karpathy/nanochat

The fastest way to feel the magic is to run the speedrun script speedrun.sh, which trains and inferences the $100 tier of nanochat. On an 8XH100 node at $24/hr, this gives a total run time of about 4 hours.



## microsoft
https://github.com/microsoft/DeepSpeedExamples/tree/master/applications/DeepSpeed-Chat
```
GPU SKUs	OPT-1.3B	OPT-6.7B	OPT-13.2B	OPT-30B	OPT-66B	OPT-175B
1x V100 32G	1.8 days					
1x A6000 48G	1.1 days	5.6 days				
1x A100 40G	15.4 hrs	3.4 days				
1x A100 80G	11.7 hrs	1.7 days	4.9 days			
8x A100 40G	2 hrs	5.7 hrs	10.8 hrs	1.85 days		
8x A100 80G	1.4 hrs($45)	4.1 hrs ($132)	9 hrs ($290)	18 hrs ($580)	2.1 days ($1620)	
64x A100 80G	31 minutes	51 minutes	1.25 hrs ($320)	4 hrs ($1024)	7.5 hrs ($1920)	20 hrs ($5120)
```



# arcprize
https://arcprize.org/arc

ARC Prize is a $1,000,000+ public competition to beat and open source a solution to the ARC-AGI benchmark.


Measuring task-specific skill is not a good proxy for intelligence.

Skill is heavily influenced by prior knowledge and experience: unlimited priors or unlimited training data allows developers to "buy" levels of skill for a system. This masks a system's own generalization power.

Intelligence lies in broad or general-purpose abilities; it is marked by skill-acquisition and generalization, rather than skill itself.

AGI is a system that can efficiently acquire new skills outside of its training data.


# ray.io
https://www.ray.io/

Ray is an open-source unified framework for scaling AI and Python applications like machine learning.

https://docs.ray.io/en/latest/ray-overview/use-cases.html


for python AI/ML applications

https://github.com/ray-project/ray
https://docs.ray.io/en/latest/serve/production-guide/index.html
https://www.ray.io/


https://docs.ray.io/en/latest/train/examples/transformers/huggingface_text_classification.html

https://docs.ray.io/en/latest/train/examples.html


Ray provides a distributed compute framework for scaling these models, allowing developers to train and deploy models faster and more efficiently. With specialized libraries for data streaming, training, fine-tuning, hyperparameter tuning, and serving, Ray simplifies the process of developing and deploying large-scale AI models.

https://docs.ray.io/en/latest/ray-overview/examples.html


# triton
https://openai.com/research/triton

Introducing Triton: Open-source GPU programming for neural networks
with no CUDA experience to write highly efficient GPU code

We train our models using the open source library GPTNeoX (Andonian et al., 2021) developed by EleutherAI.



# Megatron-LM
Training Multi-Billion Parameter Language Models

## main paper
Megatron-LM: Training Multi-Billion Parameter Language Models Using Model Parallelism (2020)
Mohammad Shoeybi, ...
https://arxiv.org/pdf/1909.08053.pdf

we train an 8.3 billion parameter transformer language model similar to GPT-2 and a 3.9 billion parameter model similar to BERT. 


(it seems that all the big LLM use this library)

## more info
https://github.com/NVIDIA/Megatron-LM

How to train a Language Model with Megatron-LM
https://huggingface.co/blog/megatron-training
(I have the pdf)

Megatron-LM is a highly optimized and efficient library for training large language models. With Megatron model parallelism, language models can be trained with billions of weights and then used in NeMo for downstream tasks.

In examples/pretrain_gpt3_175B.sh we have provided an example of how to configure Megatron to run GPT-3 with 175 billion parameters on 1024 GPUs. 



https://github.com/NVIDIA/Megatron-LM/blob/main/examples/run_text_generation_server_345M.sh
GPT Text Generation: We have included a simple REST server to use for text generation in tools/run_text_generation_server.py.


https://github.com/NVIDIA/Megatron-LM/blob/main/tools/run_text_generation_server.py


## GPT-2 model created by NVIDIA
https://github.com/NVIDIA/Megatron-LM/blob/main/megatron/model/gpt_model.py

megatron/model/gpt2_model.py


```py
class GPTModel(MegatronModule):
    """GPT-2 Language model."""
```


```py
get_language_model
   -> TransformerLanguageModel



class TransformerLanguageModel(MegatronModule):
    """Transformer language model.
# Embeddings.
# Rotary positional embeddings
# Encoder (usually set to True, False if part of an encoder-decoder architecture and in encoder-only stage).
# Decoder (usually set to False, True if part of an encoder-decoder architecture and in decoder-only stage).
# Pooler.


megatron/model/module.py
"""Megatron Module"""

```



# Language Model Evaluation Harness
https://github.com/EleutherAI/lm-evaluation-harness

```
pip install lm-eval==0.3.0
```

https://github.com/EleutherAI/lm-evaluation-harness/tree/main/lm_eval/tasks


```
lm_eval --model hf \
    --model_args pretrained=EleutherAI/gpt-j-6B \
    --tasks hellaswag \
    --device cuda:0 \
    --batch_size 8
```


 run 8 data replicas over 8 GPUs
```
torchrun --nproc-per-node=8 --no-python lm_eval \
    --model nemo_lm \
    --model_args path=<path_to_nemo_model>,devices=8 \
    --tasks hellaswag \
    --batch_size 32
```



# LLM leaderboard
https://www.vellum.ai/llm-leaderboard

https://huggingface.co/spaces/open-llm-leaderboard/open_llm_leaderboard

https://huggingface.co/spaces/open-llm-leaderboard-old/open_llm_leaderboard

https://klu.ai/llm-leaderboard


## price, token size, latency
https://artificialanalysis.ai/leaderboards/models




# [Diffusion models](Diffusion/)

# [Hermes Agent](hermes-agent/)
A self-improving AI worker (focus: learning + execution)


# [OpenShell](OpenShell/)
AI agents are most useful when they can read files, install packages, call APIs, and use credentials. That same access can create material risk. OpenShell is designed for this tradeoff: preserve agent capability while enforcing explicit controls over what the agent can access.

# [OpenClaw](OpenClaw/)


# [NemoClaw](NemoClaw/)

# [Atropos](Atropos/)
LLM RL Gym: Atropos is an environment microservice framework for async RL with LLMs.




# LLMs as Operating Systems
- MemGPT: Towards LLMs as Operating Systems [link](https://arxiv.org/pdf/2310.08560)


# WorldModels
Look at [WorldModels](WorldModels/)


# Web serach engines for AI agents
- https://www.tavily.com/
- https://serpapi.com/search-api


# Browser Agenets
- https://www.browserbase.com/ - > Let me control a real browser
- Playwright
- Selenium
- Firecrawl -> Give me clean data from the web




# FSDP - Fully Sharded Data Parallel
```py
from torch.distributed.fsdp import FullyShardedDataParallel as FSDP
```


# cline
- https://github.com/cline/cline
- https://cline.bot/

The open source coding agent in your IDE and terminal.


# [JEPA](JEPA/)
Joint Embedding Predictive Architecture


# List of MCP servers
- https://registry.modelcontextprotocol.io/ MCP Registry is the official, authoritative repository for publicly-available MCP servers.
- https://mcpservers.org/
- https://github.com/punkpeye/awesome-mcp-servers
- https://github.com/wong2/awesome-mcp-servers
- https://glama.ai/mcp/servers
- [MCP.so](https://mcp.so/)
- https://mcp.casdoor.org/



## example
This site has SSL issue:
```py
# pip install mcp

import asyncio
from mcp import ClientSession
from mcp.client.streamable_http import streamable_http_client


MCP_URL = "https://google-news.b77.ai/mcp"

async def main():
    async with streamable_http_client(MCP_URL) as (read, write, _):
        async with ClientSession(read, write) as session:
            await session.initialize()
            tools = await session.list_tools()
            for t in tools.tools:
                print(t.name, "-", t.description)
                print(t.inputSchema)


asyncio.run(main())

```


## `mcp_cli.py`

```py
import asyncio
import json
import os
import sys

from mcp import ClientSession
from mcp.client.streamable_http import streamable_http_client, create_mcp_http_client

URL = sys.argv[1]
TOOL = sys.argv[2] if len(sys.argv) > 2 else None
ARGS = json.loads(sys.argv[3]) if len(sys.argv) > 3 else {}
TOKEN = os.environ.get("MCP_TOKEN")  # optional


def get_schema(tool):
    # mcp 2.x uses input_schema; older versions use inputSchema
    return getattr(tool, "input_schema", None) or getattr(tool, "inputSchema", None)


async def run(read, write):
    async with ClientSession(read, write) as session:
        await session.initialize()

        if TOOL is None:
            tools = await session.list_tools()
            for t in tools.tools:
                print(f"\n{t.name} - {t.description}")
                print(json.dumps(get_schema(t), indent=2))
            return

        result = await session.call_tool(TOOL, ARGS)
        printed = False
        for block in result.content:
            if getattr(block, "type", None) == "text":
                print(block.text)
                printed = True
        if not printed:
            print(result)  # fall back to the raw result


async def main():
    if TOKEN:
        client = create_mcp_http_client(headers={"Authorization": f"Bearer {TOKEN}"})
        async with client:
            async with streamable_http_client(URL, http_client=client) as (r, w):
                await run(r, w)
    else:
        async with streamable_http_client(URL) as (r, w):
            await run(r, w)


asyncio.run(main())

```

Then run
```sh
python mcp_cli.py https://vaultbags.app/api/mcp
python mcp_cli.py https://vaultbags.app/api/mcp get_todays_allocation '{}'
MCP_TOKEN=xxxx python mcp_cli.py <url> <tool> '{"key": "value"}'

```


# threat-hunting-mcp-server
- https://hunt.io/products/threat-intelligence-api
- https://github.com/thorcollective/threat-hunting-mcp-server
```
# Credential Access Behaviors
"Hunt for any process accessing LSASS memory (T1003.001)"
"Find credential dumping patterns regardless of tool used"

# Lateral Movement Behaviors
"Detect lateral movement via remote execution (T1021.*)"
"Hunt for RDP/WMI/PsExec execution patterns"

# Process Injection Behaviors
"Find process injection into system processes (T1055)"
"Detect CreateRemoteThread patterns across all tools"

# Living-off-the-Land Behaviors
"Hunt for PowerShell download cradles (T1059.001)"
"Detect LOLBin abuse patterns (certutil, bitsadmin, etc.)"

# Command and Control Behaviors
"Find C2 beaconing patterns regardless of infrastructure"
"Detect DNS tunneling behaviors (T1071.004)"
```
- https://cyberdom.blog/sentinel-mcp-for-threat-hunting-and-investigations/
- https://docs.censys.com/docs/platform-threat-hunting-mcp-server



# LLM inference speedup
## Speculative sampling
A small, fast "draft" model proposes the next several tokens. The large target model then verifies all of them in a single parallel forward pass, accepting the longest prefix that matches what it would have produced itself and discarding the rest. Because the verification is done with a rejection-sampling scheme, the output distribution is mathematically identical to running the big model alone, so you get a speedup (typically 2-3x) with no quality loss.

Some variants you may come across:
- Medusa: adds extra decoding heads to the main model to predict multiple future tokens, so no separate draft model is needed. Candidates are verified using tree attention.
- EAGLE / EAGLE-2/3: drafts at the feature level (hidden states) rather than the token level, usually with higher acceptance rates.
- Lookahead decoding: uses Jacobi iteration to generate and verify n-grams in parallel, with no draft model.
- Prompt lookup / n-gram speculation: drafts tokens by copying matching spans from the prompt, which works well for tasks like summarization, RAG, and code editing.
- Multi-token prediction (MTP): models trained to predict several tokens ahead, whose extra heads can double as drafters.

## Reduce compute and memory per token
- Quantization: store weights (and sometimes activations) in INT8, FP8, or 4-bit. Common methods are GPTQ, AWQ, - SmoothQuant, and FP8/FP4 on newer GPUs. Decoding is memory-bandwidth bound, so smaller weights translate directly into speed.
- KV cache optimization: quantize the KV cache, evict or compress old entries (H2O, StreamingLLM, SnapKV), or share KV across heads with MQA/GQA, which shrinks the cache and its bandwidth cost.
- Pruning and sparsity: remove weights or whole layers, or use 2:4 structured sparsity, which GPUs can accelerate.
- Distillation: train a smaller model to mimic a larger one. This is the most reliable way to cut latency, at the cost of some quality.


## Smarter attention and kernels
- FlashAttention (1/2/3): IO-aware attention that avoids materializing the full attention matrix, so it is faster and uses far less memory.
- PagedAttention (vLLM): manages the KV cache in pages like OS virtual memory, reducing fragmentation and allowing bigger batches.
- Kernel fusion and compilation: fused ops, CUDA graphs, torch.compile, and TensorRT-LLM.

## Better scheduling and batching (throughput)
- Continuous (in-flight) batching: new requests join the batch as others finish, instead of waiting for the whole batch.
- Chunked prefill: splits long prompts so prefill doesn't stall ongoing decodes.
- Prefix caching: reuses the KV cache for shared prompt prefixes such as system prompts and RAG context (RadixAttention in SGLang).
- Prefill/decode disaggregation: runs the compute-bound prefill phase and the memory-bound decode phase on separate hardware pools.

## Parallelism and architecture
- Tensor and pipeline parallelism: shard the model across GPUs to cut per-token latency or fit larger models.
- Mixture of Experts (MoE): activates only a fraction of parameters per token.
- Early exit / layer skipping: stop at an intermediate layer when the model is confident.
- Non-transformer or hybrid architectures: Mamba/SSMs and linear attention have constant-size state instead of a growing KV cache.

## Output-side tricks
- Constrained or structured decoding: grammar-guided generation can skip forced tokens, such as fixed JSON keys.
- Shorter prompts and outputs: prompt compression (LLMLingua) and capping output length.


# LLM Inference Optimization: (Categories)
 
| Category | Techniques | What it attacks |
|---|---|---|
| **A. Model compression** (change the model) | Quantization (GPTQ, AWQ, SmoothQuant, FP8/FP4), pruning, 2:4 sparsity, distillation | Weight size and memory bandwidth |
| **B. Architecture changes** | MoE, GQA/MQA, early exit/layer skipping, Mamba/SSM, linear attention, hybrids, multi-token prediction training | Compute per token, KV cache size |
| **C. Decoding algorithms** (change how tokens are generated) | Speculative decoding, Medusa, EAGLE, lookahead decoding, prompt lookup/n-gram, MTP heads as drafters, constrained/structured decoding | Number of sequential forward passes |
| **D. KV cache management** | KV quantization, eviction/compression (H2O, StreamingLLM, SnapKV), PagedAttention, prefix caching (RadixAttention) | Cache memory, fragmentation, redundant prefill |
| **E. Kernel and compiler optimization** | FlashAttention 1/2/3, kernel fusion, CUDA graphs, `torch.compile`, TensorRT-LLM | GPU efficiency, memory IO |
| **F. Scheduling and serving** | Continuous batching, chunked prefill, prefill/decode disaggregation | GPU utilization, queueing, throughput |
| **G. Distributed execution** | Tensor parallelism, pipeline parallelism | Fit larger models, cut per-token latency |
| **H. Input/output reduction** | Prompt compression (LLMLingua), output length caps | Tokens to process or generate |
 