from agents.BaseQSAC import QSACAgent
from components.qnetworks import QuantumActorDoubleQCriticNet

class QSACActorAgent(QSACAgent): 
    def __init__(self, config): 
        super().__init__(config)

        self.prenet_size_actor     = config["train"].get("prenet_size_actor", None)
        self.postnet_size_actor    = config["train"].get("postnet_size_actor", None)
        self.hidden_size_critic    = config["train"].get("hidden_size_critic", [64, 64])
        self.hidden_act_cri        = config["train"].get("hidden_act_cri", "ReLU")
        self.hidden_act_pre_actor  = config["train"].get("hidden_act_pre_actor", "ReLU")
        self.hidden_act_post_actor = config["train"].get("hidden_act_post_actor", "ReLU")
        self.output_act_cri        = config["train"].get("output_act_cri", "Linear")
        self.output_act_pre_actor  = config["train"].get("output_act_pre_actor", "Linear")
        self.output_act_post_actor = config["train"].get("output_act_post_actor", "Linear")

        self.net = QuantumActorDoubleQCriticNet(self.obs_dim, self.act_dim, self.action_lim, self.qnn_layers, self.qnn_type, 
                                                self.pooling_type, self.n_drops, self.seed, self.QPU_device, self.torch_device, self.rsample, 
                                                prenet_size=self.prenet_size_actor, hidden_pre_act=self.hidden_act_pre_actor, 
                                                out_pre_act=self.output_act_pre_actor, postnet_size=self.postnet_size_actor, 
                                                hidden_post_act=self.hidden_act_post_actor,out_post_act=self.output_act_post_actor,
                                                hidden_size_cri=self.hidden_size_critic, hidden_act_cri=self.hidden_act_cri, 
                                                out_act_cri=self.output_act_cri).to(self.device)
        self.build_targets_and_optimizers()
