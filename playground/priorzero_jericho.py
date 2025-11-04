# priorzero_jericho.py

import asyncio
import copy
import json
import os
import re
from collections import defaultdict, deque
from dataclasses import dataclass, field
from functools import cached_property
from typing import Any, Awaitable, Callable, List, Optional, Tuple, Dict

import numpy as np
import ray
import torch
import torch.nn.functional as F
from loguru import logger
from omegaconf import OmegaConf
from omegaconf.listconfig import ListConfig
from typing_extensions import override

# =========================================================================================
# ORZ Imports (Assume they are in the python path)
# =========================================================================================
from orz.exps.examples.ppo.ppo_base_exp import BasePPOExp, BasePPOExpConfig
from orz.ppo import RayPPOTrainer
from orz.common.utils import get_tokenizer

# =========================================================================================
# UniZero Imports (Crucial: Port these files into your project structure)
# =========================================================================================
# Assume these files are ported and available for import
# from lzero.model.unizero_model import UniZeroModel
# from lzero.policy.unizero import UniZeroPolicy # We will borrow logic, not use the class directly
# from lzero.mcts.ctree.unizero_mcts_ctree import UniZeroMCTSCtree as MCTS

# Mocking imports for demonstration if files are not present
class MockModel(torch.nn.Module):
    def __init__(self, *args, **kwargs):
        super().__init__()
        self.dummy = torch.nn.Linear(10, 10)
    def forward(self, *args, **kwargs):
        return None
    def initial_inference(self, *args, **kwargs):
        # Mock outputs: latent_state, reward, value, policy_logits
        latent_state = torch.randn(1, 256)
        reward = torch.randn(1, 64)
        value = torch.randn(1, 64)
        policy_logits = torch.randn(1, 18)
        return latent_state, reward, value, policy_logits
    def recurrent_inference(self, *args, **kwargs):
        # Mock outputs: next_latent_state, reward, value, policy_logits
        next_latent_state = torch.randn(1, 256)
        reward = torch.randn(1, 64)
        value = torch.randn(1, 64)
        policy_logits = torch.randn(1, 18)
        return next_latent_state, reward, value, policy_logits
    def compute_loss(self, *args, **kwargs):
        class MockLoss:
            def __init__(self):
                self.loss_total = torch.tensor(0.5, requires_grad=True)
                self.intermediate_losses = defaultdict(lambda: torch.tensor(0.1))
        return MockLoss()

# Use mock if real models aren't ported yet
try:
    from lzero.model.unizero_model import UniZeroModel
except ImportError:
    logger.warning("UniZeroModel not found. Using a mock model. Please port UniZero model files.")
    UniZeroModel = MockModel

# MCTS is a complex class, we will represent its logic functionally
# For a real implementation, you'd need the full MCTS class from UniZero/LightZero

# =========================================================================================
# Jericho Environment Wrapper (A placeholder for the actual environment)
# =========================================================================================
class JerichoEnvWrapper:
    """ A simple wrapper for the Jericho text-based environment. """
    def __init__(self, game_path):
        self.game_path = game_path
        # In a real implementation, you would initialize the Jericho environment here.
        # from jericho.util import load_game
        # self.env = load_game(game_path)
        self.history = deque(maxlen=10) # To store observation history
        self.last_obs = "You are in a room. A table is in the center."
        self.score = 0
        self.steps = 0
        self.valid_actions = ["look", "take table", "inventory", "go north"]
        logger.info(f"Mock JerichoEnvWrapper initialized for {game_path}")

    def reset(self):
        self.history.clear()
        self.last_obs = "You are in a new room. A chest is here."
        self.score = 0
        self.steps = 0
        self.history.append(self.last_obs)
        return self.get_state()

    def step(self, action: str):
        # Mock interaction
        self.steps += 1
        reward = 0
        done = False
        if "take" in action:
            self.last_obs = f"You took the item. Your score is {self.score + 1}."
            reward = 1
            self.score += 1
        elif "go" in action:
            self.last_obs = "You moved to another room."
        else:
            self.last_obs = "You can't do that."
        
        if self.steps > 50:
            done = True
        
        self.history.append(f"> {action}\n{self.last_obs}")
        return self.get_state(), reward, done, {"valid_actions": self.valid_actions}

    def get_state(self):
        # The state is the recent history of observations and actions
        return "\n".join(self.history)

# =========================================================================================
# PriorZero Configuration
# =========================================================================================
@dataclass
class PriorZeroExpConfig(BasePPOExpConfig):
    """ Configuration for the PriorZero experiment. """
    # --- ORZ/PPO related ---
    pretrain: str = "Qwen/Qwen2.5-7B"
    actor_learning_rate: float = 1e-6
    critic_learning_rate: float = 5e-6
    rollout_batch_size: int = 32 # Number of environments to run in parallel
    n_samples_per_prompt: int = 1 # In our case, this is 1, as we do MCTS per state
    prompt_max_len: int = 4096
    generate_max_len: int = 512
    
    # --- UniZero/World Model related ---
    world_model_cfg: Dict = field(default_factory=lambda: {
        'observation_shape': 768, # Dimension of text embedding
        'action_space_size': 20, # Max number of valid actions
        'model_type': 'mlp',
        'encoder_option': 'legacy', # Let's assume we use a separate encoder for the world model
        'encoder_url': 'BAAI/bge-base-en-v1.5',
        'num_layers': 4,
        'embed_dim': 768,
        'num_heads': 12,
        'num_unroll_steps': 5,
        'td_steps': 5,
        'device': 'cuda',
        'final_norm_option_in_obs_head': 'LayerNorm',
        'final_norm_option_in_encoder': 'LayerNorm',
        'predict_latent_loss_type': 'mse',
        'policy_entropy_weight': 5e-3,
    })
    world_model_lr: float = 3e-4
    world_model_weight_decay: float = 1e-4

    # --- MCTS related ---
    num_simulations: int = 25
    mcts_root_dirichlet_alpha: float = 0.3
    mcts_root_noise_weight: float = 0.25
    
    # --- Jericho Env related ---
    game_path: str = "zork1.z5" # Example game
    history_len: int = 10

    # --- Training Loop ---
    num_episodes: int = 1000
    # How many collect steps before a training step
    collect_steps_per_train_step: int = 128
    # How many updates to perform in one training step
    world_model_update_steps: int = 1
    policy_model_update_steps: int = 1
    # Buffer size in terms of transitions
    replay_buffer_size: int = 50000

# =========================================================================================
# Replay Buffer
# =========================================================================================
class PriorZeroReplayBuffer:
    def __init__(self, capacity: int, history_len: int):
        self.capacity = capacity
        self.history_len = history_len
        self.buffer = deque(maxlen=capacity)

    def push(self, state: str, action: int, reward: float, next_state: str, done: bool, mcts_policy: np.ndarray, valid_actions: List[str]):
        """ Pushes a transition to the buffer. """
        # For text envs, state is a long string. We store it directly.
        self.buffer.append((state, action, reward, next_state, done, mcts_policy, valid_actions))

    def sample(self, batch_size: int) -> List[Dict]:
        """ Samples a batch of transitions. """
        indices = np.random.choice(len(self.buffer), batch_size, replace=False)
        
        # This sampling is for demonstration. A real implementation would need more sophisticated
        # sampling for unrolling (N-step returns).
        samples = [self.buffer[i] for i in indices]
        
        batch = {
            'states': [s[0] for s in samples],
            'actions': torch.tensor([s[1] for s in samples], dtype=torch.long),
            'rewards': torch.tensor([s[2] for s in samples], dtype=torch.float32),
            'next_states': [s[3] for s in samples],
            'dones': torch.tensor([s[4] for s in samples], dtype=torch.bool),
            'mcts_policies': torch.from_numpy(np.array([s[5] for s in samples])).float(),
            'valid_actions': [s[6] for s in samples],
        }
        return batch

    def __len__(self):
        return len(self.buffer)

# =========================================================================================
# The Fused PriorZero Trainer
# =========================================================================================
class PriorZeroTrainer(RayPPOTrainer):
    """
    This trainer fuses the ORZ PPO framework with the UniZero-style planning.
    - LLM (from ORZ) acts as the high-level policy prior.
    - UniZero World Model acts as the planning model for MCTS.
    - Training is done online, with data collected from the MCTS-guided interaction.
    """
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.cfg: PriorZeroExpConfig # Type hint for config

        # 1. Initialize the World Model (UniZero part)
        logger.info("Initializing UniZero World Model...")
        # We need a separate tokenizer for the world model's encoder
        self.world_model_tokenizer = get_tokenizer(self.cfg.world_model_cfg['encoder_url'])
        self.world_model = UniZeroModel(**self.cfg.world_model_cfg).to(self.strategy.device)
        
        # 2. Initialize a separate optimizer for the World Model
        self.world_model_optimizer = torch.optim.AdamW(
            self.world_model.parameters(),
            lr=self.cfg.world_model_lr,
            weight_decay=self.cfg.world_model_weight_decay
        )
        
        # 3. Initialize the Replay Buffer
        self.replay_buffer = PriorZeroReplayBuffer(self.cfg.replay_buffer_size, self.cfg.history_len)

        # 4. Initialize environments
        self.envs = [JerichoEnvWrapper(self.cfg.game_path) for _ in range(self.cfg.rollout_batch_size)]
        self.current_states = [env.reset() for env in self.envs]

        logger.info("PriorZeroTrainer initialized successfully.")

    @torch.no_grad()
    async def collect_experience(self):
        """
        The core online interaction loop. Replaces `generate_vllm`.
        This function performs one step in each parallel environment.
        """
        prompts = []
        for state in self.current_states:
            # Create a prompt for the LLM policy
            instruction = (
                "You are an expert player in a text-based adventure game. "
                "Based on the history, think step-by-step and propose the best action to take next. "
                "Your goal is to maximize the score.\n\n"
                f"=== History ===\n{state}\n\n"
                "=== Analysis and Action ==="
            )
            prompts.append(self.tokenizer.apply_chat_template(
                [{"role": "user", "content": instruction}], tokenize=False
            ))

        # --- Step 1: Get Policy Prior from LLM ---
        # Use the actor model (vLLM) to generate CoT and a ranked list of actions
        from vllm import SamplingParams
        sampling_params = SamplingParams(
            temperature=1.0, top_p=1.0, max_tokens=self.cfg.generate_max_len, stop=["==="]
        )
        llm_outputs = await self.actor_model.generate(prompts, sampling_params)
        
        new_transitions = []
        
        for i, output in enumerate(llm_outputs):
            llm_text = output.outputs[0].text
            env = self.envs[i]
            current_state_str = self.current_states[i]
            
            # --- Step 2: Parse LLM output and Align with Action Space ---
            # This is a simplified parser. A real one needs to be more robust.
            parsed_actions = [line.strip() for line in llm_text.split('\n') if re.match(r'^\d*\. ', line.strip())]
            parsed_actions = [re.sub(r'^\d*\. ', '', pa) for pa in parsed_actions]

            # Map parsed actions to valid actions and create a root prior for MCTS
            valid_actions = env.valid_actions
            action_map = {action: i for i, action in enumerate(valid_actions)}
            
            root_prior = torch.full((len(valid_actions),), 1e-4) # Small epsilon for unmentioned actions
            for pa in parsed_actions:
                if pa in action_map:
                    # A simple heuristic: higher ranked actions get higher probability
                    # This can be replaced with the more advanced softmax-based method
                    rank = parsed_actions.index(pa)
                    root_prior[action_map[pa]] += 0.5 / (rank + 1)
            
            root_prior = root_prior / root_prior.sum()

            # --- Step 3: Run MCTS Search ---
            # The MCTS search uses the world model to simulate and the LLM prior to guide.
            mcts_policy, mcts_value = self.run_mcts(current_state_str, root_prior, valid_actions)
            
            # --- Step 4: Select Action and Interact with Environment ---
            # Action is sampled from the MCTS-improved policy
            action_idx = torch.multinomial(torch.from_numpy(mcts_policy), 1).item()
            action_text = valid_actions[action_idx]
            
            next_state_str, reward, done, info = env.step(action_text)
            
            # --- Step 5: Store transition in Replay Buffer ---
            self.replay_buffer.push(current_state_str, action_idx, reward, next_state_str, done, mcts_policy, valid_actions)
            
            # Update current state or reset env
            if done:
                self.current_states[i] = env.reset()
            else:
                self.current_states[i] = next_state_str

        logger.info(f"Collected {len(llm_outputs)} transitions. Buffer size: {len(self.replay_buffer)}")

    def run_mcts(self, state_str: str, root_prior: torch.Tensor, valid_actions: List[str]) -> Tuple[np.ndarray, float]:
        """
        A placeholder for the MCTS search logic.
        In a real implementation, this would involve a loop of `num_simulations`.
        """
        # For demonstration, we'll just return a slightly modified prior.
        # A real implementation would be a full PUCT algorithm loop.
        
        # 1. Encode the state for the world model
        world_model_obs = self.world_model_tokenizer(state_str, return_tensors='pt', padding=True, truncation=True, max_length=512).to(self.strategy.device)
        
        # 2. Get initial prediction from world model (for root value)
        # Note: The real UniZero model would take a more complex input
        latent_state, _, value_dist, policy_dist = self.world_model.initial_inference(world_model_obs['input_ids'])
        
        # This is where the MCTS loop would be:
        # for _ in range(self.cfg.num_simulations):
        #   - Select a leaf node based on UCB score
        #   - Expand the leaf node using world_model.recurrent_inference
        #   - Backpropagate the value
        
        # Mocking the result of MCTS:
        # Let's assume MCTS slightly changes the policy and gives a value.
        mcts_policy = (root_prior * 0.5 + torch.softmax(torch.randn(len(valid_actions)), dim=0) * 0.5).numpy()
        mcts_policy /= mcts_policy.sum()
        
        # Value is a combination of LLM's implicit value and world model's prediction
        mcts_value = 0.5 # Mock value
        
        return mcts_policy, mcts_value

    async def train_step(self):
        """
        Performs one training step, updating both the world model and the policy model.
        """
        if len(self.replay_buffer) < self.cfg.micro_train_batch_size:
            return {}

        # --- Part 1: Train the World Model (UniZero style) ---
        for _ in range(self.cfg.world_model_update_steps):
            wm_batch = self.replay_buffer.sample(self.cfg.micro_train_batch_size)
            # This requires converting the text batch to the format UniZero's model expects
            # (e.g., tokenized tensors, actions, rewards). This is a complex step.
            # For now, we mock this.
            
            # A real implementation would look like this:
            # prepared_batch = self.prepare_batch_for_world_model(wm_batch)
            # loss_info = self.world_model.compute_loss(prepared_batch)
            # loss = loss_info.loss_total
            
            loss_info = self.world_model.compute_loss({}) # Mock
            loss = loss_info.loss_total

            self.world_model_optimizer.zero_grad()
            loss.backward()
            self.world_model_optimizer.step()
            
            self.writer.add_scalar("train_wm/loss", loss.item(), self.global_step)

        # --- Part 2: Train the LLM Policy Model (ORZ PPO/RFT style) ---
        # Here, we use the ORZ's PPO trainer, but we need to format the data correctly.
        # The 'prompts' are the states, and the 'responses' are the target actions.
        # The 'rewards' are derived from the MCTS value or policy improvement.
        
        policy_batch = self.replay_buffer.sample(self.cfg.micro_train_batch_size)
        
        # Convert the MCTS policy into a reward signal for PPO.
        # A simple way: the reward is the value predicted by MCTS.
        # A more advanced way (like AlphaZero): the training target is the MCTS policy itself.
        # ORZ PPO expects a scalar reward.
        
        prompts = []
        responses = []
        rewards = []

        for i in range(len(policy_batch['states'])):
            state = policy_batch['states'][i]
            mcts_policy = policy_batch['mcts_policies'][i]
            valid_actions = policy_batch['valid_actions'][i]
            
            # The target for the LLM is to generate the action with the highest MCTS probability
            best_action_idx = mcts_policy.argmax().item()
            best_action_text = valid_actions[best_action_idx]
            
            # Format for ORZ's PPO
            instruction = (
                "You are an expert player in a text-based adventure game. "
                "Based on the history, think step-by-step and output the best action to take next.\n\n"
                f"=== History ===\n{state}\n\n"
                "=== Analysis and Action ==="
            )
            prompt = self.tokenizer.apply_chat_template(
                [{"role": "user", "content": instruction}], tokenize=False
            )
            prompts.append(prompt)
            responses.append(best_action_text) # The "correct" response is the best action from MCTS
            
            # The reward for PPO can be the actual game reward + MCTS value
            # For simplicity, let's just use the game reward for now.
            rewards.append(torch.tensor(policy_batch['rewards'][i]))

        # We need to construct the `sequences` and `advantages` that ORZ's trainer expects.
        # This part is complex and requires adapting the ORZ internal logic.
        # For this blueprint, we'll assume we can call a simplified PPO update.
        # The following is a conceptual sketch of what would happen inside the ORZ trainer.
        
        # `custom_reward_fn` in ORZ is for post-processing rollouts.
        # Here, we are in the training step, so we need to call the update logic directly.
        
        # This part would replace the standard ORZ `train` call.
        # It's a conceptual representation of the PPO update.
        logger.info("Performing conceptual PPO update for LLM Policy...")
        # 1. Tokenize prompts and responses
        # 2. Forward pass with actor and critic to get logprobs and values
        # 3. Calculate advantages (e.g., GAE) using the rewards
        # 4. Calculate policy loss (PPO-clip) and value loss
        # 5. Backward pass and optimizer step
        
        # Since we cannot easily call the internal PPO update, we log the intent.
        self.writer.add_scalar("train_policy/conceptual_reward_mean", torch.stack(rewards).mean().item(), self.global_step)
        self.writer.add_text("train_policy/sample_prompt", prompts[0], self.global_step)
        self.writer.add_text("train_policy/sample_target_response", responses[0], self.global_step)

        self.global_step += 1
        return {"wm_loss": loss.item()}

    @override
    async def run(self):
        """ The main training loop. """
        self.global_step = 0
        for episode in range(self.cfg.num_episodes):
            logger.info(f"Starting Episode {episode + 1}/{self.cfg.num_episodes}")
            
            # Collect experience
            for i in range(self.cfg.collect_steps_per_train_step):
                await self.collect_experience()
                if (i + 1) % 10 == 0:
                    logger.info(f"Collect step {i+1}/{self.cfg.collect_steps_per_train_step}")

            # Train models
            logger.info("Starting training step...")
            log_vars = await self.train_step()
            
            log_str = f"Episode: {episode}, Step: {self.global_step}, "
            log_str += ", ".join([f"{k}: {v:.4f}" for k, v in log_vars.items()])
            logger.info(log_str)

            # Evaluation and checkpointing can be added here
            if (episode + 1) % self.cfg.eval_interval == 0:
                # await self.eval() # ORZ's eval needs to be adapted
                logger.info("Skipping eval in this blueprint.")
            if (episode + 1) % self.cfg.save_interval == 0:
                # self.save_checkpoint() # ORZ's saving needs to be adapted
                logger.info("Skipping checkpoint in this blueprint.")

# =========================================================================================
# Main Experiment Class
# =========================================================================================
class PriorZeroExp(BasePPOExp):
    @cached_property
    def trainer(self):
        # This is where we plug in our custom PriorZeroTrainer
        vllm_engines = self.create_inference_engine()
        return PriorZeroTrainer(
            cfg=self.cfg,
            strategy=self.strategy,
            tokenizer=self.tokenizer,
            # These datasets are now just for initialization
            train_dataset=self.train_dataset,
            eval_dataset=self.eval_dataset,
            vllm_engines=vllm_engines,
            colocate_pg=self.get_colocate_pg,
        )

    # The datasets are now less important as we collect data online.
    # They can be used to provide a set of starting states.
    @override
    @cached_property
    def train_dataset(self):
        # For online learning, the train_dataset can be a dummy or a set of initial states.
        # We'll create a dummy dataset.
        return [{"prompt": "Initial state prompt"}]

    @override
    @cached_property
    def eval_dataset(self):
        return [{"prompt": "Initial eval state prompt"}]
    
    async def run(self):
        """
        Overriding the run method to call our custom trainer's loop.
        """
        await self.trainer.run()

# =========================================================================================
# Entry Point
# =========================================================================================
if __name__ == "__main__":
    # Use OmegaConf to easily manage the nested config
    config = OmegaConf.structured(PriorZeroExpConfig)
    
    # You can override configs from command line, e.g.,
    # python priorzero_jericho.py game_path=zork1.z5 num_simulations=50
    cli_conf = OmegaConf.from_cli()
    config = OmegaConf.merge(config, cli_conf)

    exp = PriorZeroExp().set_cfg(config)
    
    logger.info("Starting PriorZero Experiment with config:")
    logger.info(OmegaConf.to_yaml(exp.cfg))
    
    # Create necessary directories
    # os.makedirs(exp.cfg.save_path, exist_ok=True)
    # os.makedirs(exp.cfg.tensorboard_log_dir, exist_ok=True)

    # Start the experiment
    asyncio.run(exp.run())