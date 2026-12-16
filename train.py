"""Train the PhGS recurrent refinement module on top of a frozen Flash3D / Niagara backbone.

    python train.py +experiment=flash3d_re10k pretrain_ckpt=<backbone checkpoint> prune.keep_ratio=0.5 ...

Only the RRM is trained (the backbone and VGG are frozen). Each step: backbone
(once) -> importance mask -> RRM with T ~ U{rrm.train_iterations} iterations ->
step-wise loss on the source and a target view (trainer.py).
"""
import os
import random
import time
import logging
import torch
import hydra
import torch.optim as optim
from ema_pytorch import EMA
from omegaconf import DictConfig
from hydra.core.hydra_config import HydraConfig
from pytorch_lightning import seed_everything
from lightning.fabric import Fabric
from lightning.fabric.strategies import DDPStrategy

from misc.logger import setup_logger
from evaluation.evaluator import Evaluator
from datasets.util import create_datasets
from trainer import Trainer
from misc.pruning import compute_prune_mask


def sample_keep_ratio(cfg):
    """Keep ratio for one training step: prune.keep_ratio, or with krMix
    (prune.train_keep_ratios set) a ratio drawn uniformly from that list."""
    choices = cfg.prune.get("train_keep_ratios", None)
    if not choices:
        return float(cfg.prune.keep_ratio)
    return float(random.choice(list(choices)))


def run_epoch(fabric,
              trainer,
              ema,
              train_loader,
              val_loader,
              optimiser,
              lr_scheduler,
              evaluator):
    """Run a single epoch of training and validation
    """
    cfg = trainer.cfg
    trainer.model.set_train()

    if fabric.is_global_zero:
        logging.info("Training on epoch {}".format(trainer.epoch))

    for batch_idx, inputs in enumerate(train_loader):
        # instruct the model which novel frames to render
        inputs["target_frame_ids"] = cfg.model.gauss_novel_frames

        # Importance mask from the frozen backbone. The backbone runs once
        # (predict_base) and its outputs are reused by the RRM forward below.
        base_outputs = None
        if cfg.prune.enabled:
            base_outputs = trainer.model.predict_base(inputs, trainer.step)
            keep_ratio = sample_keep_ratio(cfg)
            with torch.no_grad():
                mask, _ = compute_prune_mask(cfg, base_outputs, inputs, keep_ratio=keep_ratio)
            if (fabric.is_global_zero and trainer.logger is not None
                    and trainer.step % cfg.run.log_frequency == 0):
                trainer.logger.log({"train/keep_ratio": keep_ratio}, trainer.step)
            inputs[("prune_mask", 0)] = mask
        try:
            losses, outputs = trainer(inputs, base_outputs=base_outputs)
            optimiser.zero_grad(set_to_none=True)
            fabric.backward(losses["loss/total"])

            # Gradient clipping of the RRM parameters (+ logging of the norm)
            if cfg.rrm.enabled:
                _rnn_params = [p for group in trainer.model.parameters_to_train
                               for p in group["params"]]
                _max_norm = cfg.rrm.grad_clip
                _grad_norm = torch.nn.utils.clip_grad_norm_(_rnn_params, max_norm=_max_norm)
                if (fabric.is_global_zero
                        and trainer.logger is not None
                        and trainer.step % trainer.cfg.run.log_frequency == 0):
                    trainer.logger.log(
                        {"train/rnn/grad_norm": _grad_norm.item()}, trainer.step
                    )

            optimiser.step()
            if ema is not None:
                ema.update()
        except torch.cuda.OutOfMemoryError as e:
            if fabric.is_global_zero:
                print(f"CUDA out of memory at step {trainer.step}")
            raise e

        step = trainer.step
        # Logging: every log_frequency steps, plus every 2000 steps
        early_log = (batch_idx % trainer.cfg.run.log_frequency == 0 and step < 6000)
        late_log = (step % 2000 == 0)
        freq_log = (step % trainer.cfg.run.log_frequency == 0)
        if early_log or late_log or freq_log:
            if fabric.is_global_zero:
                learning_rate = lr_scheduler.get_lr()
                if type(learning_rate) is list:
                    learning_rate = max(learning_rate)
                trainer.log_scalars("train", outputs, losses, learning_rate)
                trainer.log("train", inputs, outputs)

        if step % cfg.run.save_frequency == 0 and step != 0:
            if fabric.is_global_zero:
                trainer.model.save_model(optimiser, step, ema)

        # Validation: every 500 steps during the first 6000 steps, then every val_frequency
        early_val = (step < 6000) and (step % 500 == 0) and (cfg.run.val_frequency < 999999)
        freq_val = (step % cfg.run.val_frequency == 0)
        if early_val or freq_val:
            if fabric.is_global_zero:
                print(f"Running validation at step {step}")
                model_eval = ema if ema is not None else trainer.model
                do_save_vis = cfg.eval.save_vis_on_val
                trainer.validate(model_eval, evaluator, val_loader, device=fabric.device, save_vis=do_save_vis)
                torch.cuda.empty_cache()

        trainer.step += 1
        lr_scheduler.step()
        max_steps = cfg.optimiser.get("max_steps", -1)
        if max_steps > 0 and trainer.step >= max_steps:
            if fabric.is_global_zero:
                print(f"Reached max steps ({max_steps}). Ending training.")
            break

@hydra.main(
    config_path="configs",
    config_name="config",
    version_base=None
)
def main(cfg: DictConfig):
    hydra_cfg = HydraConfig.get()
    # set up the output directory
    output_dir = hydra_cfg['runtime']['output_dir']
    os.chdir(output_dir)
    logging.info(f"Working dir: {output_dir}")
    # set up random set
    torch.set_float32_matmul_precision('high')
    seed_everything(cfg.run.random_seed)
    # set up training precision
    fabric = Fabric(
        accelerator="cuda",
        devices=cfg.train.num_gpus,
        strategy=DDPStrategy(find_unused_parameters=True),
        precision=cfg.train.mixed_precision
    )
    fabric.launch()
    fabric.barrier()
    print("Loaded datasets")
    # set up model
    trainer = Trainer(cfg)
    model = trainer.model
    # set up optimiser
    optimiser = optim.Adam(model.parameters_to_train, cfg.optimiser.learning_rate)
    def lr_lambda(*args):
        threshold = cfg.optimiser.scheduler_lambda_step_size
        if trainer.step < threshold:
            return 1.0
        else:
            return 0.1
    lr_scheduler = optim.lr_scheduler.LambdaLR(
        optimiser, lr_lambda
    )
    if cfg.rrm.enabled:
        ema = None   # no EMA when training the RRM
    elif cfg.train.ema.use and fabric.is_global_zero:
        ema = EMA(  
            model, 
            beta=cfg.train.ema.beta,
            update_every=cfg.train.ema.update_every,
            update_after_step=cfg.train.ema.update_after_step
        )
        ema = fabric.to_device(ema)
    else:
        ema = None
    # Backbone weights first, so that RRM-only checkpoints can be loaded on top.
    if cfg.get("pretrain_ckpt", None):
        print(f"Loading backbone weights from {cfg.pretrain_ckpt} ...")
        model.load_model(cfg.pretrain_ckpt)
    # set up checkpointing
    if (ckpt_dir := model.checkpoint_dir()).exists():
        # resume training
        print(f"Resuming training from checkpoint {ckpt_dir} ...")
        model.load_model(ckpt_dir, optimiser=optimiser)
        trainer.step = model.step + 1   # the checkpoint was saved after this step's update
    elif cfg.train.load_weights_folder:
        print(f"Loading weights from {cfg.train.load_weights_folder} ...")
        model.load_model(cfg.train.load_weights_folder)
    trainer, optimiser = fabric.setup(trainer, optimiser)
    # When resuming, the optimiser state was loaded before the model moved to the GPU;
    # reloading it casts the state to the device of the parameters.
    optimiser.load_state_dict(optimiser.state_dict())

    if cfg.prune.enabled and not cfg.rrm.enabled:
        # The mask is computed from the model's own backbone, which is only
        # guaranteed to equal the pretrained one when the backbone is frozen.
        raise ValueError("Training with prune.enabled requires rrm.enabled (frozen backbone).")
    # set up dataset
    train_dataset, train_loader = create_datasets(cfg, split="train")
    train_loader = fabric.setup_dataloaders(train_loader)
    if fabric.is_global_zero:
        if cfg.train.logging:
            trainer.set_logger(setup_logger(cfg, cfg.logger.type))
        val_dataset, val_loader = create_datasets(cfg, split="val")
        evaluator = Evaluator()
        evaluator = fabric.to_device(evaluator)
    else:
        val_loader = None
        evaluator = None
    # launch training
    trainer.epoch = 0
    trainer.start_time = time.time()
    if hasattr(trainer, "mark_forward_method"):
        trainer.mark_forward_method("validate")

    for trainer.epoch in range(cfg.optimiser.num_epochs):
        run_epoch(fabric, trainer, ema, train_loader, val_loader, optimiser, lr_scheduler, evaluator)

        max_steps = cfg.optimiser.get("max_steps", -1)
        if max_steps > 0 and trainer.step >= max_steps:
            if fabric.is_global_zero:
                print(f"Reached max steps ({max_steps}). Ending training.")
            break

if __name__ == "__main__":
    # os._exit avoids hangs from lingering dataloader / DDP processes at shutdown
    import traceback
    try:
        main()
        os._exit(0)
    except KeyboardInterrupt:
        os._exit(1)
    except SystemExit as e:
        os._exit(e.code if isinstance(e.code, int) else 1)
    except Exception:
        traceback.print_exc()
        os._exit(1)