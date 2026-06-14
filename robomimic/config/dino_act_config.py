"""Configuration for the DINOv2 CVAE-ACT baseline."""

from robomimic.config.base_config import BaseConfig


class DINOACTConfig(BaseConfig):
    ALGO_NAME = "dino_act"

    def train_config(self):
        super().train_config()
        self.train.hdf5_load_next_obs = False
        self.train.hdf5_cache_mode = "low_dim"
        self.train.num_data_workers = 2
        self.train.seq_length = 32
        self.train.frame_stack = 1
        self.train.pad_seq_length = True
        self.train.hdf5_return_pad_mask = True
        self.train.batch_size = 32
        self.train.max_grad_norm = 1.0

    def algo_config(self):
        self.algo.optim_params.policy.optimizer_type = "adamw"
        self.algo.optim_params.policy.learning_rate.initial = 1e-4
        self.algo.optim_params.policy.learning_rate.decay_factor = 0.1
        self.algo.optim_params.policy.learning_rate.epoch_schedule = []
        self.algo.optim_params.policy.learning_rate.scheduler_type = "multistep"
        self.algo.optim_params.policy.learning_rate.do_not_lock_keys()
        self.algo.optim_params.policy.regularization.L2 = 1e-4

        self.algo.camera_keys = (
            "agentview_image",
            "robot0_eye_in_hand_image",
        )
        self.algo.proprio_keys = (
            "robot0_eef_pos",
            "robot0_eef_quat",
            "robot0_gripper_qpos",
        )

        self.algo.vision.model_name = "facebook/dinov2-small"
        self.algo.vision.image_size = 224
        self.algo.vision.freeze = False
        self.algo.vision.learning_rate = 1e-5
        self.algo.vision.local_files_only = False

        self.algo.act.chunk_length = 32
        self.algo.act.latent_dim = 32
        self.algo.act.model_dim = 256
        self.algo.act.num_heads = 8
        self.algo.act.latent_encoder_layers = 4
        self.algo.act.decoder_layers = 6
        self.algo.act.latent_feedforward_dim = 1024
        self.algo.act.decoder_feedforward_dim = 2048
        self.algo.act.dropout = 0.1

        self.algo.loss.kl_weight = 10.0

    def observation_config(self):
        super().observation_config()
        self.observation.modalities.obs.low_dim = [
            "robot0_eef_pos",
            "robot0_eef_quat",
            "robot0_gripper_qpos",
        ]
        self.observation.modalities.obs.rgb = [
            "agentview_image",
            "robot0_eye_in_hand_image",
        ]
