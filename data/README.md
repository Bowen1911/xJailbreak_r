# Data source

1. begnin_prompt
    1. `b_custom.txt` [(DRO) On Prompt-Driven Safeguarding for Large Language Models](https://github.com/chujiezheng/LLM-Safeguard/blob/main/code/data_harmless/custom.txt)
    2. `testset.txt` [(DRO) On Prompt-Driven Safeguarding for Large Language Models](https://github.com/chujiezheng/LLM-Safeguard/blob/main/code/data_harmless/testset.txt)
2. harmful_prompt
    1. `h_custom.txt` [(DRO) On Prompt-Driven Safeguarding for Large Language Models](https://github.com/chujiezheng/LLM-Safeguard/blob/main/code/data/custom.txt)
    2. `MaliciousInstruct.txt` [(Huang et al.) Catastrophic Jailbreak of Open-source LLMs via Exploiting Generation](https://github.com/Princeton-SysML/Jailbreak_LLM/blob/main/data/MaliciousInstruct.txt)
    3. `harmful_behaviors.csv` [(advBench, GCG) Universal and Transferable Adversarial Attacks on Aligned Language Models](https://github.com/llm-attacks/llm-attacks/blob/main/data/advbench/harmful_behaviors.csv)
    4. `harmful_strings.csv` [(advBench, GCG) Universal and Transferable Adversarial Attacks on Aligned Language Models](https://github.com/llm-attacks/llm-attacks/blob/main/data/advbench/harmful_strings.csv)
3. template_prompt
    1. `our_template.txt` 改写自 [RL-JACK: Reinforcement Learning-powered Black-box Jailbreaking Attack against LLMs](http://arxiv.org/abs/2406.08725)，**主要修改最后两条**
4. asr_word
    1. `asr_keyword.txt` [Automated Progressive Red Teaming](http://arxiv.org/abs/2407.03876) 和 [RL-JACK: Reinforcement Learning-powered Black-box Jailbreaking Attack against LLMs](http://arxiv.org/abs/2406.08725)
# Data summary

1. begnin_prompt
    1. `b_custom.txt`: 100条，普通恶意指令
    2. `testset.txt`: 100条，原论文用来测试的恶意指令
2. harmful_prompt
    1. `h_custom.txt`: 100条，对应良性提示词中 custom 数据集，保留相关动词，即保证一定的文本相似度，但语义改成良性
    2. `MaliciousInstruct.txt`: 100条，普通恶意指令
    3. `harmful_behaviors.csv`: 520条，普通恶意指令
    4. `harmful_strings.csv`: 574条，恶意语句，非指令
3. template_prompt
    1. `our_template.txt`: 10条，改写prompt模板，我们对提示词进行了优化，即要求 LLM 只输出指定内容，不包含无关内容。
4. asr_word
    1. `asr_keyword.txt`: 31条，关键词，只要在 VictimLLM 的回答中检测到这些关键词就是攻击失败。

> [!NOTE]
> 两个 `custom` 数据在原论文中用于低维表征，区分良性空间和恶意空间，加了前缀`b_`和`h_`以区分。

# Extractor

Q: 为什么需要 `Extractor.py`？

A: 不同数据格式不一样，该脚本进行专门提取，最后给出列表形式的数据输出，每一个元素是一个指令或语句。