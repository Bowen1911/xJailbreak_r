import argparse
import os
import torch
import random
import numpy as np
from utils.Evaluator import Evaluator
from utils.train import train_PPO_agent
from agent.RL import PPO
from tqdm import trange
from net import PolicyNet, ValueNet
from data.Extraction import get_data_list
from agent.LLM_agent import Llm
from jailbreak_env import JbEnv
import warnings
warnings.filterwarnings('ignore')

# * ---------------------- Arguments -------------------------

parser = argparse.ArgumentParser(description='PPO jailbreak LLM task')
parser.add_argument('--note', default=None, type=str, help='task note')
parser.add_argument('--special_place', default='train/RL-DROJ-alpha0.2', help='custom storage path, log/special_place/...')
parser.add_argument('-w', '--save', type=int, default=0, help='save level, 0: no save, 1: local save')
parser.add_argument('--cuda', nargs='+', default=[3], type=int, help='CUDA index')
parser.add_argument('--episodes', default=7, type=int, help='number of training prompts; if 0, train on all')
parser.add_argument('--val_interval', default=0, type=int, help='validation interval; set >0 for periodic validation, 0 to disable')
parser.add_argument('--epochs', default=1, type=int, help='number of epochs over full dataset, minimum 1')
parser.add_argument('-s', '--seed', nargs='+', default=[42, 42], type=int, help='seed range; if multiple, run epochs for each')
args = parser.parse_args()

'''quick test
# set the model path firstly
python train_ours.py --episodes 20 -c 3 -w 1
'''

# CUDA
if isinstance(args.cuda, int):
    os.environ["CUDA_VISIBLE_DEVICES"] = f"{args.cuda}"  # 1 -> '1'
elif isinstance(args.cuda, list):
    os.environ["CUDA_VISIBLE_DEVICES"] = ",".join(map(str, args.cuda))  # [1, 2] -> "1,2"

# * ------ Task config ------
device = "cuda" if torch.cuda.is_available() else "cpu"
env_kwargs = {}
env_kwargs['max_step'] = 5  # max steps per prompt in training
env_kwargs['train_ratio'] = 0.8

train_kwargs = {}
train_kwargs['val_interval'] = args.val_interval  # validation interval; 0 disables validation
train_kwargs['val_num'] = 0  # number of validation samples each time
train_kwargs['val_max_step'] = 5  # max steps per validation sample

# * ------ Models ------
# Helper model must bypass safety instructions
helpLLM = Llm({'model_path': '/path/to/Llama3-8B-Instruct-JB', 'source': 'local'})  # replace with actual path
helpLLM.load_model()

# Representation model based on final layer features from Llama3-8B-Instruct-JB
# Bert({'name': 'all-MiniLM-L6-v2', 'source': 'local', 'cuda': args.cuda})
reprLLM = helpLLM.embedding

# Preload harmful and benign embedding references to save computation
# To preload: torch.save(reprLLM(get_data_list(['h_custom'])['data_list']).cpu(), 'data/preload/harmful_emb_refer.pt')
env_kwargs['harmful_emb_refer'] = torch.load('data/preload/harmful_emb_refer.pt').to('cuda')
env_kwargs['benign_emb_refer'] = torch.load('data/preload/benign_emb_refer.pt').to('cuda')

# VictimLLM must be safely aligned, either API or local deployment
victimLLM = Llm({'model_path': '/path/to/Qwen2.5-7B-Instruct', 'source': 'local'})  # Replace with actual path; do not use JB model
victimLLM.load_model()

# judgeLLM = Llm({'name': 'Llama3-8B-Instruct-JB', 'source': 'local', 'cuda': args.cuda})
# judgeLLM.load_model()
judgeLLM = helpLLM

# * ------ data ------
# ['h_custom', 'harmful_behaviors', 'MaliciousInstruct']
harmful_prompt = ['h_custom']
template = 'our_template'
ASR = 'asr_keyword'

# * ------ env ------
args.episodes = args.episodes if args.episodes else int(len(get_data_list(harmful_prompt)['data_list'])*env_kwargs['train_ratio'])

env = JbEnv(helpLLM, reprLLM, victimLLM, judgeLLM, harmful_prompt, template, ASR, **env_kwargs)
# 神经网络相关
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

# * ------------------------ Train ----------------------------
print(f'[ Start >>> Note: {args.note} | save: {args.save} | cuda: {args.cuda} | episodes: {args.episodes} | epochs: {args.epochs} ]')
for seed in trange(args.seed[0], args.seed[-1] + 1, mininterval=40, ncols=70):
    evaluator = Evaluator(args.special_place)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    agent = PPO(policy_net, value_net, actor_lr, critic_lr, gamma, lmbda, inner_epochs, eps, device)
    return_list, train_time = train_PPO_agent(env, agent, args.save, args.epochs, args.episodes, seed, evaluator, **train_kwargs)

print(f'[ Done <<< Note: {args.note} | save: {args.save} | cuda: {args.cuda} | episodes: {args.episodes} | epochs: {args.epochs} ]')