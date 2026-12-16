from pathlib import Path
import numpy as np
import torch

from omegaconf import OmegaConf


class TensorBoardLogger:
    """TensorBoard logging alternative to Neptune"""
    
    def __init__(self, cfg):
        try:
            from torch.utils.tensorboard import SummaryWriter
        except ImportError:
            raise ImportError("TensorBoard not installed. Install with: pip install tensorboard")
        
        # Create logs directory
        log_dir = Path("logs") / cfg.config.exp_name
        log_dir.mkdir(parents=True, exist_ok=True)
        
        self.writer = SummaryWriter(log_dir=str(log_dir))
        print(f"TensorBoard logging to: {log_dir}")
        print(f"View logs with: tensorboard --logdir {log_dir}")
        
        # Log config
        cfg_dict = OmegaConf.to_container(cfg)
        if "config" in cfg_dict:
            del cfg_dict["config"]
        self.writer.add_text("config", str(cfg_dict))
    
    def log(self, values, step):
        """Log scalar values"""
        for key, value in values.items():
            if torch.is_tensor(value):
                value = value.item()
            self.writer.add_scalar(key, value, step)
    
    def log3d(self, kv, step):
        """Placeholder for 3D logging"""
        pass
    
    def upload_file(self, key, filename):
        """Upload file (not implemented for TensorBoard)"""
        print(f"File upload not supported in TensorBoard: {key} -> {filename}")
    
    def upload_image(self, key, image):
        """Upload single image"""
        if isinstance(image, np.ndarray):
            # Convert HWC to CHW for tensorboard
            if len(image.shape) == 3 and image.shape[2] in [1, 3, 4]:
                image = image.transpose(2, 0, 1)
            self.writer.add_image(key, image)
    
    def log_image(self, key, image, step=0):
        """Log image at specific step"""
        if isinstance(image, np.ndarray):
            # Convert HWC to CHW for tensorboard
            if len(image.shape) == 3 and image.shape[2] in [1, 3, 4]:
                image = image.transpose(2, 0, 1)
            self.writer.add_image(key, image, step)


class WandBLogger:
    """Weights & Biases logging alternative to Neptune"""
    
    def __init__(self, cfg):
        try:
            import wandb
        except ImportError:
            raise ImportError("Weights & Biases not installed. Install with: pip install wandb")
        
        # Initialize wandb run
        cfg_dict = OmegaConf.to_container(cfg)
        if "config" in cfg_dict:
            del cfg_dict["config"]
        project_name = cfg.config.get("project_name", "Flash3D")
        self.run = wandb.init(
            project=project_name,
            config=cfg_dict,
            name=cfg.config.exp_name,
            mode="online" if not cfg.run.debug else "disabled"
        )
        print(f"W&B logging initialized: {self.run.url if self.run.url else 'offline mode'}")
    
    def log(self, values, step):
        """Log scalar values"""
        import wandb
        log_dict = {}
        for key, value in values.items():
            if torch.is_tensor(value):
                value = value.item()
            log_dict[key] = value
        wandb.log(log_dict, step=step)
    
    def log3d(self, kv, step):
        """Placeholder for 3D logging"""
        pass
    
    def upload_file(self, key, filename):
        """Upload file"""
        import wandb
        wandb.save(filename)
    
    def upload_image(self, key, image):
        """Upload single image"""
        import wandb
        if isinstance(image, np.ndarray):
            wandb.log({key: wandb.Image(image)})
    
    def log_image(self, key, image, step=0):
        """Log image at specific step"""
        import wandb
        if isinstance(image, np.ndarray):
            wandb.log({key: wandb.Image(image)}, step=step)
    
    def log_histogram(self, key, values, step=0):
        """log histogram of values"""
        import wandb
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        if torch.is_tensor(values):
            values = values.detach().cpu().float().numpy()
        
        values = values.flatten()
        wandb.log({f"{key}_heatmap": wandb.Histogram(values)}, step=step)
        fig, ax = plt.subplots(figsize=(6,4))
        ax.hist(values, bins=50, color="skyblue", alpha=0.7)
        ax.set_title(f"Histogram of {key}")
        ax.set_xlabel("Value")
        ax.set_ylabel("Count")
        wandb.log({f"{key}_chart": wandb.Image(fig)}, step=step)
        plt.close(fig)

def setup_logger(cfg, logger_type="tensorboard"):
    """Create the training logger ("tensorboard" or "wandb")."""
    if logger_type == "tensorboard":
        return TensorBoardLogger(cfg)
    elif logger_type == "wandb":
        return WandBLogger(cfg)
    raise ValueError(f"Unknown logger type: {logger_type} (use 'tensorboard' or 'wandb')")
