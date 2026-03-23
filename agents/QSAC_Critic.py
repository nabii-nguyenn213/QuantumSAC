from agents.BaseQSAC import QSACAgent
from components.qnetworks import ActorQuantumDoubleQCriticNet

class QSACCriticAgent(QSACAgent): 
    def __init__(self, config): 
        super().__init(config)

        self.prenet_size_critic     = config["train"].get("prenet_size_critic", None)
        self.postnet_size_critic    = config["train"].get("postnet_size_critic", None)
        self.hidden_size_actor    = config["train"].get("hidden_size_actor", [64, 64])

        self.hidden_act_actor        = config["train"].get("hidden_act_actor", "ReLU")
        self.output_act_actor        = config["train"].get("output_act_actor", "Linear")

        self.hidden_act_pre_cri  = config["train"].get("hidden_act_pre_cri", "ReLU")
        self.hidden_act_post_cri = config["train"].get("hidden_act_post_cri", "ReLU")
        self.output_act_pre_cri  = config["train"].get("output_act_pre_cri", "Linear")
        self.output_act_post_cri = config["train"].get("output_act_post_cri", "Linear")

        self.net = ActorQuantumDoubleQCriticNet(self.obs_dim, self.act_dim, self.qnn_layers, self.qnn_type, self.pooling_type, self.QPU_device, 
                                                self.torch_device, self.prenet_size_critic, self.hidden_act_pre_cri, self.output_act_pre_cri, self.postnet_size_critic, 
                                                self.hidden_act_post_cri, self.output_act_post_cri, self.hidden_size_actor, self.hidden_act_actor, 
                                                self.output_act_actor).to(self.device)
        self.build_targets_and_optimizers()
