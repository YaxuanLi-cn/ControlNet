import os
import cv2
import numpy as np
import torch
import torchvision
from PIL import Image
from pytorch_lightning.callbacks import Callback
from pytorch_lightning.utilities.distributed import rank_zero_only
import json
from tqdm import tqdm
from collate_data import do_denormalize, do_normalize

import cv2
from skimage.metrics import structural_similarity as ssim

def ssim_sim(img1, img2):
    im1 = cv2.imread(img1, cv2.IMREAD_GRAYSCALE)
    im2 = cv2.imread(img2, cv2.IMREAD_GRAYSCALE)
    h, w = im1.shape
    im2r = cv2.resize(im2, (w, h), interpolation=cv2.INTER_AREA)
    score, _ = ssim(im1, im2r, full=True)
    return score

def correct_angle(angle):
    if angle > 180:
        angle -= 360
    if angle < -180:
        angle += 360
    return angle

class ValStep(Callback):
    def __init__(self, step1_jsonl, val_check_interval=1, save_dir=None, metrics_log_path=None):
        super().__init__()
        
        self.save_dir = save_dir
        self.metrics_log_path = metrics_log_path

        range_json_path = step1_jsonl[0]
        angle_json_path = step1_jsonl[1]

        with open(range_json_path, 'r') as f:
            range_json = json.load(f)

        with open(angle_json_path, 'r') as f:
            angle_json = json.load(f)

        self.step1_angle_pred = angle_json['pred_num']
        self.step1_range_pred = range_json['pred_num']
        self.gt_angle = angle_json['true_num']
        self.gt_range = range_json['true_num']

        self.source = []
        self.target = []
        self.fine_angle = [-10, 0, 10, 'gt']
        self.fine_range = [-10, 0, 10, 'gt']

        self.step1_mae_angle = 0.0
        for i in range(len(self.step1_angle_pred)):
            self.step1_mae_angle += abs(correct_angle(self.gt_angle[i] - self.step1_angle_pred[i]))
        self.step1_mae_angle /= len(self.step1_angle_pred)

        self.step1_mae_range = 0.0
        for i in range(len(self.step1_range_pred)):
            self.step1_mae_range += abs(self.gt_range[i] - self.step1_range_pred[i])
        self.step1_mae_range /= len(self.step1_range_pred)

        for now_json_path in angle_json['json_path']:
            with open(now_json_path, 'r') as f:
                now_json = json.load(f)
            
            source = cv2.imread(now_json['image_a'])
            target = cv2.imread(now_json['image_b'])

            source = cv2.cvtColor(source, cv2.COLOR_BGR2RGB)
            target = cv2.cvtColor(target, cv2.COLOR_BGR2RGB)

            source = source.astype(np.float32) / 255.0
            target = (target.astype(np.float32) / 127.5) - 1.0

            self.source.append(source)
            self.target.append(target)

        
        self.val_check_interval = val_check_interval

    @rank_zero_only
    def log_local(self, save_dir, images, changes, global_step, pl_module=None):
        
        root = os.path.join(save_dir, str(global_step))
        os.makedirs(root, exist_ok=True)

        mae_angle_loss = 0.0
        mae_range_loss = 0.0

        for now_id, now_image_list in enumerate(images):
            expect_num = self.gt[now_id] - self.step1_pred[now_id]
            expect_num = correct_angle(expect_num)
            
            now_files = []

            for tune_id, now_image in enumerate(now_image_list):
                tune_angle = self.fine_angle[tune_id]
                grid = torchvision.utils.make_grid(now_image, nrow=4)
                grid = (grid + 1.0) / 2.0  # -1,1 -> 0,1; c,h,w
                grid = grid.transpose(0, 1).transpose(1, 2).squeeze(-1)
                grid = grid.detach().cpu().numpy()
                grid = (grid * 255).astype(np.uint8)
                filename = "{}_generate_{}_expect_{:.0f}.png".format(now_id, tune_angle, self.step1_pred[now_id], expect_num)
                path = os.path.join(root, filename)
                os.makedirs(os.path.split(path)[0], exist_ok=True)
                Image.fromarray(grid).save(path)
                now_files.append(path)
            
            tgt_file = now_files[-1]
            scores = []

            for now_file in now_files[:-1]:
                scores.append(ssim_sim(tgt_file, now_file))
            
            max_id = np.argmax(scores)
            fine_angle, fine_range = changes[max_id]

            new_angle = self.step1_angle_pred[now_id] + fine_angle
            delta_angle = correct_angle(self.gt_angle[now_id] - new_angle)

            new_range = self.step1_range_pred[now_id] + fine_range
            delta_range = (self.gt_range[now_id] - new_range)
            
            mae_angle_loss += abs(delta_angle)
            mae_range_loss += abs(delta_range)
        
        mae_angle_loss /= len(images)
        mae_range_loss /= len(images)
        pl_module.log('val/mae_angle_loss', float(mae_angle_loss), prog_bar=True, on_step=True, logger=True)
        pl_module.log('val/mae_range_loss', float(mae_range_loss), prog_bar=True, on_step=True, logger=True)

        with open(self.metrics_log_path, 'a') as f:
            f.write(f"{int(global_step)}, val/mae_range_loss: {float(mae_range_loss):.2f}, old_mae_range_loss: {self.step1_mse_range:.2f}, val/mae_angle_loss: {float(mae_angle_loss):.2f}, old_mae_angle_loss: {self.step1_mse_angle:.2f}\n")
            f.flush()
        f.close()

        return mae_angle_loss

    def do_eval(self, pl_module):

        images = []        
        changes = []

        for i in tqdm(range(len(self.source))):
            
            source = self.source[i]
            target = self.target[i]

            step1_angle_pred = self.step1_angle_pred[i]
            step1_range_pred = self.step1_range_pred[i]

            gt_angle = np.array(np.float32(self.gt_angle[i]))
            gt_range = np.array(np.float32(self.gt_range[i]))

            now_images = []

            for tune_angle in self.fine_angle:
                if tune_angle == 'gt':
                    break
                
                for tune_range in self.fine_range:
                    if tune_range == 'gt':
                        break
                
                    now_angle, now_range = do_normalize(step1_angle_pred + tune_angle, step1_range_pred + tune_range)
                    
                    now_angle = np.array(np.float32(now_angle))
                    now_range = np.array(np.float32(now_range))

                    jpg = torch.from_numpy(target).unsqueeze(0).to(pl_module.device)
                    heading_num = torch.from_numpy(now_angle).unsqueeze(0).to(pl_module.device)
                    range_num = torch.from_numpy(now_range).unsqueeze(0).to(pl_module.device)
                    hint = torch.from_numpy(source).unsqueeze(0).to(pl_module.device)

                    batch = {'jpg': jpg, 'heading_num': heading_num, 'range_num': range_num, 'hint': hint}
                    
                    with torch.no_grad():
                        now_image = pl_module.log_images(batch)
                        now_images.append(now_image['samples_cfg_scale_9.00'])
                    changes.append((tune_angle, tune_range))

            now_images.append(now_image['reconstruction'])
            images.append(now_images)
            changes.append((0,0))
            #if len(images) == 2:
            #    break
                
        for now_images in images:
            for now_image in now_images:
                if isinstance(now_image, torch.Tensor):
                    now_image = now_image.detach().cpu()
                    now_image = torch.clamp(now_image, -1., 1.)
        
        # compute and log metric
        self.log_local(self.save_dir, images, changes, pl_module.global_step, pl_module)

    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx, dataloader_idx):
        
        if batch_idx % self.val_check_interval == 0:
            pl_module.eval()
            
            self.do_eval(pl_module)

            pl_module.train()

class ImageLogger(Callback):
    def __init__(self, batch_frequency=2000, max_images=4, clamp=True, increase_log_steps=True,
                 rescale=True, disabled=False, log_on_batch_idx=False, log_first_step=False,
                 log_images_kwargs=None):
        super().__init__()
        self.rescale = rescale
        self.batch_freq = batch_frequency
        self.max_images = max_images
        if not increase_log_steps:
            self.log_steps = [self.batch_freq]
        self.clamp = clamp
        self.disabled = disabled
        self.log_on_batch_idx = log_on_batch_idx
        self.log_images_kwargs = log_images_kwargs if log_images_kwargs else {}
        self.log_first_step = log_first_step

    @rank_zero_only
    def log_local(self, save_dir, split, images, global_step, current_epoch, batch_idx):
        root = os.path.join(save_dir, "image_log", split)
        for k in images:
            grid = torchvision.utils.make_grid(images[k], nrow=4)
            if self.rescale:
                grid = (grid + 1.0) / 2.0  # -1,1 -> 0,1; c,h,w
            grid = grid.transpose(0, 1).transpose(1, 2).squeeze(-1)
            grid = grid.numpy()
            grid = (grid * 255).astype(np.uint8)
            filename = "{}_gs-{:06}_e-{:06}_b-{:06}.png".format(k, global_step, current_epoch, batch_idx)
            path = os.path.join(root, filename)
            os.makedirs(os.path.split(path)[0], exist_ok=True)
            Image.fromarray(grid).save(path)

    def log_img(self, pl_module, batch, batch_idx, split="train"):
        check_idx = batch_idx  # if self.log_on_batch_idx else pl_module.global_step

        if (self.check_frequency(check_idx) and  # batch_idx % self.batch_freq == 0
                hasattr(pl_module, "log_images") and
                callable(pl_module.log_images) and
                self.max_images > 0):
            logger = type(pl_module.logger)

            is_train = pl_module.training
            if is_train:
                pl_module.eval()

            with torch.no_grad():
                images = pl_module.log_images(batch, split=split, **self.log_images_kwargs)

            for k in images:
                N = min(images[k].shape[0], self.max_images)
                images[k] = images[k][:N]
                if isinstance(images[k], torch.Tensor):
                    images[k] = images[k].detach().cpu()
                    if self.clamp:
                        images[k] = torch.clamp(images[k], -1., 1.)

            self.log_local(pl_module.logger.save_dir, split, images,
                           pl_module.global_step, pl_module.current_epoch, batch_idx)

            if is_train:
                pl_module.train()

    def check_frequency(self, check_idx):
        return check_idx % self.batch_freq == 0

    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx, dataloader_idx):
        if not self.disabled:
            self.log_img(pl_module, batch, batch_idx, split="train")
