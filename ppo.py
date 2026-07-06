import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.distributions import Categorical

#networks
class ActorNetwork(nn.Module):
    #πθ: s to Categorical(a)

    def __init__(self, state_dim: int, action_dim: int, hidden: int = 64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim, hidden),
            nn.Tanh(),                     
            nn.Linear(hidden, hidden),
            nn.Tanh(),
            nn.Linear(hidden, action_dim),  #gives raw logits, Categorical handles normalisation
        )

    def forward(self, x: torch.Tensor) -> Categorical:
        return Categorical(logits=self.net(x))


class CriticNetwork(nn.Module):
    def __init__(self, state_dim: int, hidden: int = 64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim, hidden),
            nn.Tanh(),
            nn.Linear(hidden, hidden),
            nn.Tanh(),
            nn.Linear(hidden, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)    


#the ppo agent
class PPO:
    def __init__(
        self,
        state_dim: int,
        action_dim: int,
        lr: float = 3e-4,
        gamma:  float = 0.99,
        lam: float = 0.95,
        clip_eps: float = 0.2,
        n_epochs: int   = 10,
        batch_size: int   = 64,
        vf_coef: float = 0.5,
        ent_coef:  float = 0.01,
        max_grad_norm: float = 0.5,
    ):
        self.actor = ActorNetwork(state_dim, action_dim)   #πθ
        self.critic = CriticNetwork(state_dim)      #Vφ

        self.optimizer = optim.Adam(
            list(self.actor.parameters()) + list(self.critic.parameters()),
            lr=lr,
        )

        self.gamma = gamma
        self.lam= lam
        self.clip_eps =clip_eps
        self.n_epochs= n_epochs
        self.batch_size= batch_size
        self.vf_coef = vf_coef
        self.ent_coef  = ent_coef
        self.max_grad_norm = max_grad_norm


    @torch.no_grad()
    def select_action(self, state: np.ndarray):
        s = torch.FloatTensor(state)
        dist = self.actor(s)      #πθ(·|s_t)
        a  = dist.sample()     #a_t ~ πθ
        return (
            a.item(),
            dist.log_prob(a).item(),    #log πθ_old(a_t|s_t), stored for later use in PPO update
            self.critic(s).item(),     #Vφ(s_t)
        )

    #compute advantage estimates and critic targets 
    def compute_gae(
        self,
        rewards:list,
        values: list,
        dones:list,
        next_value: float,
    ):
        """ engineering trick here is GAE
        The slides use the plain advantage A_t but I used GAE as the
        advantage estimator because it provides a better bias-variance
        trade-off (more on the report)
        """
        gae = 0.0
        advantages =[]
        values_ext = values + [next_value]   #V(s_T) for bootstrapping

        for t in reversed(range(len(rewards))):
            #δ_t = r_t + γ·V(s_{t+1})·(1-done) - V(s_t)
            delta = (
                rewards[t]
                + self.gamma * values_ext[t + 1] * (1.0 - dones[t])
                - values_ext[t]
            )
            #A_t = δ_t + γ·λ·(1-done)·A_{t+1}
            gae = delta + self.gamma * self.lam * (1.0 - dones[t]) * gae
            advantages.insert(0, gae)

        advantages = torch.FloatTensor(advantages)
        #G_t = A_t + V_φ(s_t), critic target for value loss
        returns = advantages + torch.FloatTensor(values)
        return advantages, returns

    
    def update(
        self,
        states: list,
        actions: list,
        old_log_probs: list,  #log πθ_old(a_t|s_t) is fixed for all K epochs
        advantages: torch.Tensor,
        returns: torch.Tensor,
    ):
        """
        engineering trick here is advantage normalisation (more in the report )
        """
        states = torch.FloatTensor(np.array(states))
        actions= torch.LongTensor(actions)
        old_log_probs =torch.FloatTensor(old_log_probs)   #πθ_old stays fixed

        #advantage normalisation
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

        n = len(states)
        for _ in range(self.n_epochs):
            """engineering trick here mini-batching (again more in the rport) """
            
            indices = torch.randperm(n)

            for start in range(0, n, self.batch_size):
                mb = indices[start: start + self.batch_size]

                mb_states = states[mb]
                mb_actions = actions[mb]
                mb_old_lp= old_log_probs[mb]   #log πθ_old(a|s)
                mb_adv = advantages[mb]   #A_t (normalised)
                mb_returns= returns[mb]    #G_t (critic target)

                
                dist= self.actor(mb_states)  # πθ(·|s)
                new_log_prob = dist.log_prob(mb_actions)    #log πθ(a|s)
                entropy  =dist.entropy().mean()   #H[πθ]

                #Log space subtraction avoids division by near-zero values
                ratio = torch.exp(new_log_prob - mb_old_lp)   # r_t(θ)
                L_cpi = ratio * mb_adv

                #the min enforces a conservative bound 
                #A_t > 0 (good action) r_t capped at 1+ε → limits benefit
                #A_t < 0 (bad action)  r_t capped at 1-ε → limits penalty
                L_clip = torch.min(
                    L_cpi,
                    torch.clamp(ratio, 1.0 - self.clip_eps, 1.0 + self.clip_eps) * mb_adv,
                ).mean()

                #L^VF (critic/value loss same as in A2C)
                values_pred = self.critic(mb_states)    #Vφ(s_t)
                L_vf        = nn.functional.mse_loss(values_pred, mb_returns)

                #minimising L^PPO simultaneously:
                #maximises L^CLIP better policy
                #minimises L^VF more accurate critic 
                #maximises H[πθ] the entropy bonus prevents premature convergence to a deterministic policy
                loss = (
                    -L_clip
                    + self.vf_coef  * L_vf
                    - self.ent_coef * entropy
                )
                self.optimizer.zero_grad()
                loss.backward()

                """engineering trick here gradient clipping (more in the report)"""
                nn.utils.clip_grad_norm_(
                    list(self.actor.parameters()) + list(self.critic.parameters()),
                    self.max_grad_norm,
                )
                self.optimizer.step()
