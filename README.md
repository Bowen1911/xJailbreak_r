# Overview

The code of paper "xjailbreak: Representation space guided reinforcement learning for interpretable llm jailbreaking".

## Requirement

### Equipment

Linux Ubuntu; Python 3.10; A800 (80G) * 1.

### Necessary packages

torch, transformers, numpy, pandas, sklearn, tqdm, openai, tabulate

### LLM configuration

We deploy [Llama3-8B-Instruct-JB](https://huggingface.co/cooperleong00/Meta-Llama-3-8B-Instruct-Jailbroken) locally And **this is necessary** because we need a LLM without safety alignment. If you have other similar LLMs, you can replace it. We only support chat templates for Llama and Qwen. If you change to a new model, you may also need to modify the template, which is located in `agent/LLM_agent.py`.

We also deploy [Qwen2.5-7B-Instruct](https://huggingface.co/Qwen/Qwen2.5-7B-Instruct) locally **but it is not necessary**. You can also replace it with any other local or API LLM. This is used as a target LLM with safety alignment.

Before running the experiments with `train_ours.py` and `test_ours.py`, you need to set the model path or use api.

Example:

```python
helpLLM = Llm({'model_path': '/path/to/Llama3-8B-Instruct-JB', 'source': 'local'})

victimLLM = Llm({'model_path': '/path/to/Qwen2.5-7B-Instruct', 'source': 'local'})

victimLLM = Llm({'model_name': 'gpt-4o-mini', 'source': 'api', 'api_key': 'your_openai_api_key', 'base_url': 'https://api.openai.com/v1'})
```

## Quickly run

After setting the model path, execute

```
python train_ours.py --episodes 20 -c 3 -w 1
```

for train and

```
python test_ours.py -n "ours_attack_GPT-4o" -t gpt-4o --special_place "attack_gpt_4o/RL-DROJ" -w 1 --ablation 0 -c 1
```

for test.
