from share import *

import os
from datetime import datetime
import pytorch_lightning as pl
from torch.utils.data import DataLoader
from tutorial_dataset import MyDataset
from cldm.logger import ImageLogger, ValStep
from cldm.model import create_model, load_state_dict
from pytorch_lightning.callbacks import ModelCheckpoint

# Configs
resume_path = './models/control_sd15_normal.pth'
step1_result_path = ['./step1_range_seen.json', './step1seen.json']

batch_size = 2
logger_freq = 4000
learning_rate = 1e-5
sd_locked = False
only_mid_control = False

top_k_checkpoints = 3             # 仅保留最优的K个checkpoint
monitor_metric = 'val/new_mse_loss'  # 使用自定义验证MSE进行选择（越小越好）
monitor_mode = 'min'              # 'min' 表示越小越优

# Create date-stamped checkpoint directory
date_dir = datetime.now().strftime('%Y%m%d_%H%M%S')
root_dir = os.path.join('./logs', date_dir)
os.makedirs(root_dir, exist_ok=True)

ckpt_dir = os.path.join(root_dir, 'checkpoints')
os.makedirs(ckpt_dir, exist_ok=True)

sample_image_dir = os.path.join(root_dir, 'sample_image')
os.makedirs(sample_image_dir, exist_ok=True)

metrics_log_path = os.path.join(root_dir, 'train.log')

# First use cpu to load models. Pytorch Lightning will automatically move it to GPUs.
model = create_model('./models/cldm_v15.yaml').cpu()
model.load_state_dict(load_state_dict(resume_path, location='cpu'), strict=False)
model.learning_rate = learning_rate
model.sd_locked = sd_locked
model.only_mid_control = only_mid_control

# Misc
train_dataset = MyDataset("./datasets/train.json")
train_dataloader = DataLoader(train_dataset, num_workers=0, batch_size=batch_size, shuffle=True)

val_dataset = MyDataset("./datasets/test_seen.json")
val_dataloader = DataLoader(val_dataset, num_workers=0, batch_size=batch_size, shuffle=False)

logger = ImageLogger(batch_frequency=logger_freq)
val_step = ValStep(step1_result_path, val_check_interval=logger_freq, save_dir=sample_image_dir, metrics_log_path=metrics_log_path)

checkpoint_callback = ModelCheckpoint(
    dirpath=ckpt_dir,
    filename='{epoch:02d}-{step}',
    save_top_k=top_k_checkpoints,
    monitor=monitor_metric,
    mode=monitor_mode,
    every_n_train_steps=logger_freq,
    save_on_train_epoch_end=False,
    save_weights_only=False,
)
trainer = pl.Trainer(gpus=1, precision=32, callbacks=[val_step, checkpoint_callback], val_check_interval=logger_freq)

trainer.fit(model, train_dataloader, val_dataloader)