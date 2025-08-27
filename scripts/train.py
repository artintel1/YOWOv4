# File: scripts/train.py

import torch
import torch.utils.data as data
import torch.nn as nn
import torch.optim as optim
import os
import shutil
import csv
from datetime import datetime

from utils.EMA import EMA
from utils.build_config import build_config
from cus_datasets.collate_fn import collate_fn
from cus_datasets.build_dataset import build_dataset
from model.TSN.YOWOv3 import build_yowov3
from utils.loss import build_loss
from utils.warmup_lr import LinearWarmup
from utils.flops import get_info

class TrainingLogger:
    def __init__(self, log_dir):
        self.log_dir = log_dir
        os.makedirs(self.log_dir, exist_ok=True)
        self.text_log_path = os.path.join(self.log_dir, "training.log")
        self.metrics_csv_path = os.path.join(self.log_dir, "learning_curves.csv")
        self._setup_csv_file()
        self.text_log_file = open(self.text_log_path, 'a')

    def _setup_csv_file(self):
        if not os.path.exists(self.metrics_csv_path):
            with open(self.metrics_csv_path, 'w', newline='') as f:
                writer = csv.writer(f)
                writer.writerow(['epoch', 'update', 'loss', 'learning_rate'])

    def log_text(self, message):
        timestamp = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
        log_entry = f"[{timestamp}] - {message}"
        print(message, flush=True)
        self.text_log_file.write(log_entry + '\n')
        self.text_log_file.flush()

    def log_learning_curve(self, epoch, update, loss, lr):
        with open(self.metrics_csv_path, 'a', newline='') as f:
            writer = csv.writer(f)
            writer.writerow([epoch, update, f"{loss:.6f}", f"{lr:.6f}"])

    def close(self):
        self.text_log_file.close()


def train_model(config):

    # --- 1. SETUP ---
    save_folder = config['save_folder']
    os.makedirs(save_folder, exist_ok=True)

    if not config.get('resume_path'):
        source_file = config['config_path']
        destination_file = os.path.join(save_folder, 'config.yaml')
        shutil.copyfile(source_file, destination_file)

    log_dir = os.path.join(save_folder, 'logs')
    logger = TrainingLogger(log_dir=log_dir)

    # --- 2. BUILD MODEL, DATASET, AND OPTIMIZER ---
    dataset = build_dataset(config, phase='train')
    dataloader = data.DataLoader(dataset, config['batch_size'], True, collate_fn=collate_fn,
                                 num_workers=config['num_workers'], pin_memory=True)

    model = build_yowov3(config)
    get_info(config, model)
    model.to("cuda")

    criterion = build_loss(model, config)

    g = [], [], []
    bn = tuple(v for k, v in nn.__dict__.items() if "Norm" in k)
    for v in model.modules():
        for p_name, p in v.named_parameters(recurse=0):
            if p_name == "bias": g[2].append(p)
            elif p_name == "weight" and isinstance(v, bn): g[1].append(p)
            else: g[0].append(p)
    optimizer = torch.optim.AdamW(g[0], lr=config['lr'], weight_decay=config['weight_decay'])
    optimizer.add_param_group({"params": g[1], "weight_decay": 0.0})
    optimizer.add_param_group({"params": g[2], "weight_decay": 0.0})

    # --- 3. RESUME LOGIC ---
    start_epoch = 1
    ema = EMA(model)
    resume_path = config.get('resume_path')

    if resume_path and os.path.exists(resume_path):
        logger.log_text(f"Resuming training from checkpoint: {resume_path}")
        checkpoint = torch.load(resume_path, map_location='cuda')

        model.load_state_dict(checkpoint['model'])
        ema.ema.load_state_dict(checkpoint['ema'])
        optimizer.load_state_dict(checkpoint['optimizer'])

        start_epoch = checkpoint['epoch'] + 1
        logger.log_text(f"Resuming from epoch {start_epoch}")
    else:
        logger.log_text("Starting new training run.")

    # --- 4. TRAINING SETUP ---
    warmup_lr = LinearWarmup(config)
    adjustlr_schedule = config['adjustlr_schedule']
    acc_grad = config['acc_grad']
    max_epoch = config['max_epoch']
    lr_decay = config['lr_decay']

    torch.backends.cudnn.benchmark = True

    # --- 5. TRAINING LOOP ---
    for cur_epoch in range(start_epoch, max_epoch + 1):
        cnt_pram_update = 0
        model.train()

        for iteration, (batch_clip, batch_bboxes, batch_labels) in enumerate(dataloader):
            batch_clip = batch_clip.to("cuda")
            targets = []
            for i, (bboxes, labels) in enumerate(zip(batch_bboxes, batch_labels)):
                target = torch.zeros(bboxes.shape[0], 5 + labels.shape[1], device='cuda')
                target[:, 0] = i
                target[:, 1:5] = bboxes
                target[:, 5:] = labels
                targets.append(target)
            targets = torch.cat(targets, dim=0)

            outputs = model(batch_clip)
            loss = criterion(outputs, targets) / acc_grad

            loss.backward()

            if (iteration + 1) % acc_grad == 0:
                cnt_pram_update += 1
                if cur_epoch == 1 and not resume_path:
                    warmup_lr(optimizer, cnt_pram_update)

                nn.utils.clip_grad_value_(model.parameters(), clip_value=2.0)
                optimizer.step()
                optimizer.zero_grad()
                ema.update(model)
                
                # Corrected logging logic: log every update
                log_message = f"Epoch: {cur_epoch}/{max_epoch}, Update: {cnt_pram_update}, Loss: {loss.item() * acc_grad:.4f}"
                logger.log_text(log_message)
                
                current_lr = optimizer.param_groups[0]['lr']
                logger.log_learning_curve(
                    epoch=cur_epoch,
                    update=cnt_pram_update,
                    loss=(loss.item() * acc_grad),
                    lr=current_lr
                )

                # Save 'latest' checkpoint periodically
                if cnt_pram_update % 200 == 0:
                    checkpoint = {
                        'model': model.state_dict(),
                        'ema': ema.ema.state_dict(),
                        'optimizer': optimizer.state_dict(),
                        'epoch': cur_epoch
                    }
                    torch.save(checkpoint, os.path.join(save_folder, "latest.pt"))

        if cur_epoch in adjustlr_schedule:
            for param_group in optimizer.param_groups:
                param_group['lr'] *= lr_decay

        checkpoint = {
            'model': model.state_dict(),
            'ema': ema.ema.state_dict(),
            'optimizer': optimizer.state_dict(),
            'epoch': cur_epoch
        }
        torch.save(checkpoint, os.path.join(save_folder, f"epoch_{cur_epoch}.pt"))
        logger.log_text(f"Saved final checkpoint for epoch {cur_epoch}.")

    logger.close()