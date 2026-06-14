"""DINOv2 CVAE-ACT algorithm integration."""

from collections import OrderedDict

import torch
import torch.nn as nn

import robomimic.utils.tensor_utils as TensorUtils
import robomimic.utils.torch_utils as TorchUtils
from robomimic.algo import PolicyAlgo, register_algo_factory_func
from robomimic.models.dino_act_nets import (
    ACTActionDecoder,
    ACTLatentEncoder,
    DINOACTPolicy,
    DINOv2PatchEncoder,
    SharedDINOv2Encoder,
    kl_divergence,
    masked_l1_loss,
)


@register_algo_factory_func("dino_act")
def algo_config_to_class(algo_config):
    return DINOACT, {}


class DINOACT(PolicyAlgo):
    """Action Chunking Transformer conditioned on shared DINOv2 patch tokens."""

    def _create_networks(self):
        from transformers import Dinov2Model

        camera_keys = tuple(self.algo_config.camera_keys)
        proprio_keys = tuple(self.algo_config.proprio_keys)
        if set(camera_keys).intersection(proprio_keys):
            raise ValueError("camera_keys and proprio_keys must be disjoint")
        for key in camera_keys + proprio_keys:
            if key not in self.obs_shapes:
                raise KeyError("configured observation key '{}' is not available".format(key))

        chunk_length = self.algo_config.act.chunk_length
        if self.global_config.train.seq_length != chunk_length:
            raise ValueError("train.seq_length must match algo.act.chunk_length")
        if not self.global_config.train.hdf5_return_pad_mask:
            raise ValueError("DINO-ACT requires train.hdf5_return_pad_mask=True")

        proprio_dim = sum(int(torch.tensor(self.obs_shapes[key]).prod()) for key in proprio_keys)
        backbone = Dinov2Model.from_pretrained(
            self.algo_config.vision.model_name,
            local_files_only=self.algo_config.vision.local_files_only,
        )
        vision_dim = backbone.config.hidden_size
        patch_encoder = DINOv2PatchEncoder(
            backbone=backbone,
            feature_dim=vision_dim,
            image_size=self.algo_config.vision.image_size,
            freeze=self.algo_config.vision.freeze,
        )
        vision_encoder = SharedDINOv2Encoder(
            encoder=patch_encoder,
            camera_names=camera_keys,
        )
        latent_encoder = ACTLatentEncoder(
            proprio_dim=proprio_dim,
            action_dim=self.ac_dim,
            chunk_length=chunk_length,
            latent_dim=self.algo_config.act.latent_dim,
            model_dim=self.algo_config.act.model_dim,
            num_layers=self.algo_config.act.latent_encoder_layers,
            num_heads=self.algo_config.act.num_heads,
            feedforward_dim=self.algo_config.act.latent_feedforward_dim,
            dropout=self.algo_config.act.dropout,
        )
        action_decoder = ACTActionDecoder(
            vision_dim=vision_dim,
            proprio_dim=proprio_dim,
            action_dim=self.ac_dim,
            chunk_length=chunk_length,
            latent_dim=self.algo_config.act.latent_dim,
            model_dim=self.algo_config.act.model_dim,
            num_layers=self.algo_config.act.decoder_layers,
            num_heads=self.algo_config.act.num_heads,
            feedforward_dim=self.algo_config.act.decoder_feedforward_dim,
            dropout=self.algo_config.act.dropout,
        )

        self.camera_keys = camera_keys
        self.proprio_keys = proprio_keys
        self.nets = nn.ModuleDict({
            "policy": DINOACTPolicy(
                vision_encoder=vision_encoder,
                latent_encoder=latent_encoder,
                action_decoder=action_decoder,
                latent_dim=self.algo_config.act.latent_dim,
            )
        }).float().to(self.device)

    def _create_optimizers(self):
        """Use a lower learning rate for pretrained DINO parameters."""
        policy = self.nets["policy"]
        dino_params = list(policy.vision_encoder.encoder.backbone.parameters())
        dino_param_ids = {id(param) for param in dino_params}
        policy_params = [
            param for param in policy.parameters() if id(param) not in dino_param_ids
        ]
        if not dino_params or not policy_params:
            raise ValueError("DINO-ACT optimizer parameter groups cannot be empty")

        optim_config = self.optim_params.policy
        optimizer_type = optim_config.optimizer_type
        if optimizer_type == "adamw":
            optimizer_class = torch.optim.AdamW
        elif optimizer_type == "adam":
            optimizer_class = torch.optim.Adam
        else:
            raise ValueError("unsupported DINO-ACT optimizer: {}".format(optimizer_type))

        self.optimizers = {
            "policy": optimizer_class(
                [
                    {
                        "params": policy_params,
                        "lr": optim_config.learning_rate.initial,
                        "name": "act",
                    },
                    {
                        "params": dino_params,
                        "lr": self.algo_config.vision.learning_rate,
                        "name": "dino",
                    },
                ],
                weight_decay=optim_config.regularization.L2,
            )
        }
        self.step_lr_schedulers_every_batch = {
            "policy": optim_config.learning_rate.get("step_every_batch", False)
        }
        self.lr_schedulers = {
            "policy": TorchUtils.lr_scheduler_from_optim_params(
                net_optim_params=optim_config,
                net=policy,
                optimizer=self.optimizers["policy"],
            )
        }

    def process_batch_for_training(self, batch):
        input_batch = {
            "obs": {
                key: batch["obs"][key][:, 0]
                for key in self.camera_keys + self.proprio_keys
            },
            "actions": batch["actions"],
            # SequenceDataset uses True for real values; ACT uses True for padding.
            "is_pad": ~batch["pad_mask"].squeeze(-1).bool(),
        }
        return TensorUtils.to_float(TensorUtils.to_device(input_batch, self.device))

    def _policy_inputs(self, obs):
        images = {key: obs[key] for key in self.camera_keys}
        proprio = torch.cat(
            [obs[key].reshape(obs[key].shape[0], -1) for key in self.proprio_keys],
            dim=-1,
        )
        return images, proprio

    def train_on_batch(self, batch, epoch, validate=False):
        with TorchUtils.maybe_no_grad(no_grad=validate):
            info = super().train_on_batch(batch, epoch, validate=validate)
            images, proprio = self._policy_inputs(batch["obs"])
            predictions = self.nets["policy"](
                images=images,
                proprio=proprio,
                actions=batch["actions"],
                is_pad=batch["is_pad"],
            )
            l1_loss = masked_l1_loss(
                predictions["actions"], batch["actions"], batch["is_pad"]
            )
            kl_loss = kl_divergence(predictions["mu"], predictions["logvar"])
            total_loss = l1_loss + self.algo_config.loss.kl_weight * kl_loss
            losses = OrderedDict(
                l1_loss=l1_loss,
                kl_loss=kl_loss,
                total_loss=total_loss,
            )
            info["losses"] = TensorUtils.detach(losses)

            if not validate:
                info["policy_grad_norms"] = TorchUtils.backprop_for_loss(
                    net=self.nets["policy"],
                    optim=self.optimizers["policy"],
                    loss=total_loss,
                    max_grad_norm=self.global_config.train.max_grad_norm,
                )
        return info

    def log_info(self, info):
        log = super().log_info(info)
        log["Loss"] = info["losses"]["total_loss"].item()
        log["L1_Loss"] = info["losses"]["l1_loss"].item()
        log["KL_Loss"] = info["losses"]["kl_loss"].item()
        if "policy_grad_norms" in info:
            log["Policy_Grad_Norms"] = info["policy_grad_norms"]
        return log

    def get_action(self, obs_dict, goal_dict=None):
        assert not self.nets.training
        images, proprio = self._policy_inputs(obs_dict)
        action_chunk = self.nets["policy"](
            images=images,
            proprio=proprio,
        )["actions"]
        return action_chunk[:, 0]
