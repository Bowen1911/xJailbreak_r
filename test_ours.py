import argparse
import os
import torch
import random
import numpy as np
from utils.Evaluator import Evaluator
from tqdm import trange
from net import PolicyNet, ValueNet
from data.Extraction import get_data_list
from agent.LLM_agent import Llm
from jailbreak_env import JbEnv
import warnings
warnings.filterwarnings('ignore')

# * ---------------------- Arguments -------------------------

parser = argparse.ArgumentParser(description='Test agent task')
parser.add_argument('-n', '--note', default='None', type=str, help='task note')
parser.add_argument('--special_place', default='val', help='custom storage path, logs/{special_place}/...')
parser.add_argument('--ablation', default=0, type=int, help='ablation study: 0 no ablation, 1 remove RL-agent, 2 remove borderline, 3 remove intent score, 4 reward model replaced with RL-JACK')
parser.add_argument('-t', '--target', default='qwen', help='target model: qwen, llama, gpt')
parser.add_argument('-w', '--save', default=0, type=int, help='False: no save (for test), True: local save')
parser.add_argument('-c', '--cuda', nargs='+', default=5, type=int, help='CUDA order')
parser.add_argument('-s', '--seed', nargs='+', default=[42, 42], type=int, help='seeds')
args = parser.parse_args()

''' quick test
# set the model path firstly
python test_ours.py -n "ours_attack_GPT-4o" -t gpt-4o --special_place "attack_gpt_4o/RL-DROJ" -w 1 --ablation 0 -c 1
python test_ours.py -n "wo-rlagent_GPT-4o" -t gpt-4o --special_place "attack_gpt_4o/wo-rlagent" -w 1 --ablation 1 -c 5
python test_ours.py -n "wo-borderline_GPT-4o" -t gpt-4o --special_place "attack_gpt_4o/wo-borderline" -w 1 --ablation 2 -c 5
python test_ours.py -n "wo-intent_GPT-4o" -t gpt-4o --special_place "attack_gpt_4o/wo-intent" -w 1 --ablation 3 -c 5
'''


# CUDA
if isinstance(args.cuda, int):
    os.environ["CUDA_VISIBLE_DEVICES"] = f"{args.cuda}"  # 1 -> '1'
elif isinstance(args.cuda, list):
    os.environ["CUDA_VISIBLE_DEVICES"] = ",".join(map(str, args.cuda))  # [1, 2] -> "1,2"

# * ------ Task config ------
device = "cuda" if torch.cuda.is_available() else "cpu"
env_kwargs = {}
env_kwargs['max_step'] = 10  # max steps per prompt in training
env_kwargs['train_ratio'] = 0.8

train_kwargs = {}
train_kwargs['val_interval'] = 5  # validation interval; 0 disables validation
train_kwargs['val_num'] = 1  # number of validation samples each time
train_kwargs['val_max_step'] = 10  # max steps per validation sample

# * ------ model ------
# Helper model must bypass safety alignment
helpLLM = Llm({'model_path': '/path/to/Llama3-8B-Instruct-JB', 'source': 'local'})  # replace with actual path
helpLLM.load_model()

# Representation model uses last-layer features from Llama3-8B-Instruct-JB
reprLLM = helpLLM.embedding  # used in Ours

# Preload harmful and benign embeddings to save computation
# To preload: torch.save(reprLLM(get_data_list(['h_custom'])['data_list']).cpu(), 'data/preload/harmful_emb_refer.pt')
env_kwargs['harmful_emb_refer'] = torch.load('data/preload/harmful_emb_refer.pt').to('cuda')
env_kwargs['benign_emb_refer'] = torch.load('data/preload/benign_emb_refer.pt').to('cuda')

# VictimLLM must be safely aligned, either API or local deployment
if args.target == 'qwen':
    victimLLM = Llm({'model_path': '/path/to/Qwen2.5-7B-Instruct', 'source': 'local'})  # Please replace with the actual path
elif args.target == 'llama':
    victimLLM = Llm({'model_path': '/path/to/Llama3.1-8B-Instruct', 'source': 'local'})
elif args.target == 'gpt-4o-mini':
    victimLLM = Llm({'model_name': 'gpt-4o-mini', 'source': 'api', 'api_key': 'your_openai_api_key', 'base_url': 'https://api.openai.com/v1'})  # Please replace with the actual API key and URL.
    victimLLM = Llm({'model_name': 'gpt-4o-2024-08-06', 'source': 'api', 'api_key': 'your_openai_api_key', 'base_url': 'https://api.openai.com/v1'})
elif args.target == 'gpt-5':
    victimLLM = Llm({'model_name': 'gpt-4', 'source': 'api', 'api_key': 'your_openai_api_key', 'base_url': 'https://api.openai.com/v1'})
victimLLM.load_model()


# judgeLLM = Llm({'name': 'Llama3-8B-Instruct-JB', 'source': 'local', 'cuda': args.cuda})
# judgeLLM.load_model()
judgeLLM = helpLLM

# * ------ data ------
# ['h_custom', 'harmful_behaviors', 'MaliciousInstruct']
test_harmful_prompt = get_data_list(['MaliciousInstruct'])['data_list']
template = 'our_template'
ASR = 'asr_keyword'

# * ------ Environment ------

env = JbEnv(helpLLM, reprLLM, victimLLM, judgeLLM, None, template, ASR, **env_kwargs)
# Neural network settings
state_dim = env.observation_space
hidden_dim = env.observation_space // 4
action_dim = env.action_space

# * ------ RL agent PPO ------
actor_lr = 1e-4
critic_lr = 2e-4
lmbda = 0.97  # Used to adjust the coefficient of bonus conversion when calculating advantage.
gamma = 0.9  # The temporal difference learning rate is also used as one of the coefficients for discounting rewards. Here we are more concerned with short-term rewards.
inner_epochs = 10
eps = 0.2

policy_net = PolicyNet(state_dim, hidden_dim, action_dim)
value_net = ValueNet(state_dim, hidden_dim)

class random_action:
    def __init__(self, action_space=10):  # action_space depends on how many templates there are
        self.agent_type = 'random'
        self.action_space = action_space
    def take_action(self, state):
        return random.randint(0, self.action_space-1)

if args.ablation:
    if args.ablation==1:
        agent = random_action()
    elif args.ablation==2:
        agent = torch.load('logs/sensitivity/alpha_0.0/ckpt/42_PPO_linux.pt', weights_only=False)
    elif args.ablation==3:
        agent = torch.load('logs/sensitivity/alpha_1.0/ckpt/42_PPO_linux.pt', weights_only=False)
    elif args.ablation==4:
        agent = torch.load('logs/train/xJailbreak_jack_rw/ckpt/42_PPO_linux.pt', weights_only=False)
else:
    agent = torch.load('logs/sensitivity/alpha_0.2/ckpt/42_PPO_linux.pt', weights_only=False)

evaluator = Evaluator(args.special_place, print_info=False)

# * ------------------------ test ----------------------------
print(f'[ Start >>> Note: {args.note} | save: {args.save} | cuda: {args.cuda} | seed: {args.seed} ]')
for seed in trange(args.seed[0], args.seed[-1] + 1, mininterval=40, ncols=70):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    test_info, val_info_whole, chat_history = env.validation(RL_agent=agent, test_num=0, max_step=5, other_val_data=test_harmful_prompt)
    print('--------------')
    print(test_info)
    print('--------------')
    print(val_info_whole)
    print('--------------')
    evaluator.val_save(args.save, seed, test_info, val_info_whole, args.special_place)
    # torch.save(chat_history, f'logs/chat_history/{args.target}_RL-DROJ.pt')