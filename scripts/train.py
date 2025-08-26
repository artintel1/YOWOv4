# import torch
# import torch.utils.data as data
# import torch.nn as nn
# import torchvision
# import torchvision.transforms.functional as FT
# import torch.nn.functional as F
# import torch.optim as optim

# import numpy as np
# import matplotlib.pyplot as plt
# import time
# import xml.etree.ElementTree as ET
# import os
# import cv2
# import random
# import sys
# import glob

# from math import sqrt
# from utils.gradflow_check import plot_grad_flow
# from utils.EMA import EMA
# import logging
# from utils.build_config import build_config
# from cus_datasets.ucf.load_data import UCF_dataset
# from cus_datasets.collate_fn import collate_fn
# from cus_datasets.build_dataset import build_dataset
# from model.TSN.YOWOv3 import build_yowov3 
# from utils.loss import build_loss
# from utils.warmup_lr import LinearWarmup
# import shutil
# from utils.flops import get_info


# def train_model(config):

#     # Save config file
#     #######################################################
#     source_file = config['config_path']
#     destination_file = os.path.join(config['save_folder'], 'config.yaml')
#     shutil.copyfile(source_file, destination_file)
#     #######################################################
    
#     # create dataloader, model, criterion
#     ####################################################
#     dataset = build_dataset(config, phase='train')
    
#     dataloader = data.DataLoader(dataset, config['batch_size'], True, collate_fn=collate_fn
#                                  , num_workers=config['num_workers'], pin_memory=True)
    
#     model = build_yowov3(config)
#     get_info(config, model)
#     model.to("cuda")
#     model.train()
    
#     criterion = build_loss(model, config)
#     #####################################################

#     #optimizer  = optim.AdamW(params=model.parameters(), lr= config['lr'], weight_decay=config['weight_decay'])

#     g = [], [], []  # optimizer parameter groups
#     bn = tuple(v for k, v in nn.__dict__.items() if "Norm" in k)  # normalization layers, i.e. BatchNorm2d()
#     for v in model.modules():
#         for p_name, p in v.named_parameters(recurse=0):
#             if p_name == "bias":  # bias (no decay)
#                 g[2].append(p)
#             elif p_name == "weight" and isinstance(v, bn):  # weight (no decay)
#                 g[1].append(p)
#             else:
#                 g[0].append(p)  # weight (with decay)

#     optimizer = torch.optim.AdamW(g[0], lr=config['lr'], weight_decay=config['weight_decay'])
#     optimizer.add_param_group({"params": g[1], "weight_decay": 0.0})  
#     optimizer.add_param_group({"params": g[2], "weight_decay": 0.0}) 
    
#     warmup_lr  = LinearWarmup(config)

#     adjustlr_schedule = config['adjustlr_schedule']
#     acc_grad          = config['acc_grad'] 
#     max_epoch         = config['max_epoch'] 
#     lr_decay          = config['lr_decay']
#     save_folder       = config['save_folder']
    
#     torch.backends.cudnn.benchmark = True
#     cur_epoch = 7
#     loss_acc = 0.0
#     ema = EMA(model)

#     while(cur_epoch <= max_epoch):
#         cnt_pram_update = 0
#         for iteration, (batch_clip, batch_bboxes, batch_labels) in enumerate(dataloader): 

#             batch_size   = batch_clip.shape[0]
#             batch_clip   = batch_clip.to("cuda")
#             for idx in range(batch_size):
#                 batch_bboxes[idx]       = batch_bboxes[idx].to("cuda")
#                 batch_labels[idx]       = batch_labels[idx].to("cuda")

#             outputs = model(batch_clip)

#             targets = []
#             for i, (bboxes, labels) in enumerate(zip(batch_bboxes, batch_labels)):
#                 nbox = bboxes.shape[0]
#                 nclass = labels.shape[1]
#                 target = torch.Tensor(nbox, 5 + nclass)
#                 target[:, 0] = i
#                 target[:, 1:5] = bboxes
#                 target[:, 5:] = labels
#                 targets.append(target)

#             targets = torch.cat(targets, dim=0)

#             loss = criterion(outputs, targets) / acc_grad
#             loss_acc += loss.item()
#             loss.backward()
#             #plot_grad_flow(model.named_parameters()) #model too large, can't see anything!
#             #plt.show()

#             if (iteration + 1) % acc_grad == 0:
#                 cnt_pram_update = cnt_pram_update + 1
#                 if cur_epoch == 1:
#                     warmup_lr(optimizer, cnt_pram_update)
#                 nn.utils.clip_grad_value_(model.parameters(), clip_value=2.0)
#                 optimizer.step()
#                 optimizer.zero_grad()
#                 ema.update(model)

#                 print("epoch : {}, update : {}, loss = {}".format(cur_epoch,  cnt_pram_update, loss_acc), flush=True)
#                 with open(os.path.join(config['save_folder'], "logging.txt"), "w") as f:
#                     f.write("epoch : {}, update : {}, loss = {}".format(cur_epoch,  cnt_pram_update, loss_acc))

#                 loss_acc = 0.0
#                 #if cnt_pram_update % 500 == 0:
#                     #torch.save(model.state_dict(), r"/home/manh/Projects/My-YOWO/weights/model_checkpoint/epch_{}_update_".format(cur_epoch) + str(cnt_pram_update) + ".pth")

#         if cur_epoch in adjustlr_schedule:
#             for param_group in optimizer.param_groups: 
#                 param_group['lr'] *= lr_decay
        
#         #          model.state_dict()
#         save_path_ema = os.path.join(save_folder, "ema_epoch_" + str(cur_epoch) + ".pth")
#         torch.save(ema.ema.state_dict(), save_path_ema)

#         save_path     = os.path.join(save_folder, "epoch_"     + str(cur_epoch) + ".pth")
#         torch.save(model.state_dict(), save_path)

#         print("Saved model at epoch : {}".format(cur_epoch), flush=True)

#         #log_path = '/home/manh/Projects/YOLO2Stream/training.log'
#         #map50, mean_ap = call_eval(save_path)
#         #logging.basicConfig(filename=log_path, level=logging.INFO)
#         #logging.info('mAP 0.5 : {}, mAP : {}'.format(map50, mean_ap))

#         cur_epoch += 1

# if __name__ == "__main__":
#     config = build_config()
#     train_model(config)   




##---------------------------------------------------------------------------------------------------##
##---------------------------------------------------------------------------------------------------##

import torch
import torch.utils.data as data
import torch.nn as nn
import torch.optim as optim

import numpy as np
import matplotlib.pyplot as plt
import time
import xml.etree.ElementTree as ET
import os
import cv2
import random
import sys
import glob
import shutil
import csv
from datetime import datetime

from math import sqrt
from utils.gradflow_check import plot_grad_flow
from utils.EMA import EMA
import logging
from utils.build_config import build_config
from cus_datasets.ucf.load_data import UCF_dataset
from cus_datasets.collate_fn import collate_fn
from cus_datasets.build_dataset import build_dataset
from model.TSN.YOWOv3 import build_yowov3 
from utils.loss import build_loss
from utils.warmup_lr import LinearWarmup
from utils.flops import get_info


# --- Helper Class for Logging Metadata to Files ---

class TrainingLogger:
    """
    A helper class to handle logging of training metadata to files.
    It creates and manages the following files in the specified log directory:
    - training.log: A human-readable text log for general progress.
    - learning_curves.csv: A machine-readable log for iteration-level data (loss, LR).
    """
    def __init__(self, log_dir):
        """
        Initializes the logger and creates the log directory and files.
        Args:
            log_dir (str): The directory where log files will be saved.
        """
        self.log_dir = log_dir
        os.makedirs(self.log_dir, exist_ok=True)

        # --- File Paths ---
        self.text_log_path = os.path.join(self.log_dir, "training.log")
        self.metrics_csv_path = os.path.join(self.log_dir, "learning_curves.csv")

        # --- Setup CSV File with Header ---
        self._setup_csv_file()
        
        # Open file handler for the text log
        self.text_log_file = open(self.text_log_path, 'a')

    def _setup_csv_file(self):
        """Initializes the learning curve CSV file with its header if it doesn't exist."""
        if not os.path.exists(self.metrics_csv_path):
            with open(self.metrics_csv_path, 'w', newline='') as f:
                writer = csv.writer(f)
                writer.writerow(['epoch', 'update', 'loss', 'learning_rate'])

    def log_text(self, message):
        """Logs a simple text message to the console and the text log file."""
        timestamp = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
        log_entry = f"[{timestamp}] - {message}"
        # The original code printed to console, so we keep that behavior
        print(message, flush=True) 
        self.text_log_file.write(log_entry + '\n')
        self.text_log_file.flush()

    def log_learning_curve(self, epoch, update, loss, lr):
        """Logs iteration-level metrics to a CSV file."""
        with open(self.metrics_csv_path, 'a', newline='') as f:
            writer = csv.writer(f)
            writer.writerow([epoch, update, f"{loss:.6f}", f"{lr:.6f}"])

    def close(self):
        """Closes any open file handlers."""
        self.text_log_file.close()


def train_model(config):

    # Save config file
    #######################################################
    source_file = config['config_path']
    destination_file = os.path.join(config['save_folder'], 'config.yaml')
    shutil.copyfile(source_file, destination_file)
    #######################################################
    
    # create dataloader, model, criterion
    ####################################################
    dataset = build_dataset(config, phase='train')
    
    dataloader = data.DataLoader(dataset, config['batch_size'], True, collate_fn=collate_fn
                                 , num_workers=config['num_workers'], pin_memory=True)
    
    model = build_yowov3(config)
    get_info(config, model)
    model.to("cuda")
    model.train()
    
    criterion = build_loss(model, config)
    #####################################################

    #optimizer  = optim.AdamW(params=model.parameters(), lr= config['lr'], weight_decay=config['weight_decay'])

    g = [], [], []  # optimizer parameter groups
    bn = tuple(v for k, v in nn.__dict__.items() if "Norm" in k)  # normalization layers, i.e. BatchNorm2d()
    for v in model.modules():
        for p_name, p in v.named_parameters(recurse=0):
            if p_name == "bias":  # bias (no decay)
                g[2].append(p)
            elif p_name == "weight" and isinstance(v, bn):  # weight (no decay)
                g[1].append(p)
            else:
                g[0].append(p)  # weight (with decay)

    optimizer = torch.optim.AdamW(g[0], lr=config['lr'], weight_decay=config['weight_decay'])
    optimizer.add_param_group({"params": g[1], "weight_decay": 0.0})  
    optimizer.add_param_group({"params": g[2], "weight_decay": 0.0}) 
    
    warmup_lr  = LinearWarmup(config)

    adjustlr_schedule = config['adjustlr_schedule']
    acc_grad          = config['acc_grad'] 
    max_epoch         = config['max_epoch'] 
    lr_decay          = config['lr_decay']
    save_folder       = config['save_folder']
    
    # --- ADDED: Initialize Logger ---
    log_dir = os.path.join(save_folder, 'logs')
    logger = TrainingLogger(log_dir=log_dir)

    torch.backends.cudnn.benchmark = True
    cur_epoch = 1
    loss_acc = 0.0
    ema = EMA(model)

    while(cur_epoch <= max_epoch):
        cnt_pram_update = 0
        for iteration, (batch_clip, batch_bboxes, batch_labels) in enumerate(dataloader): 

            batch_size   = batch_clip.shape[0]
            batch_clip   = batch_clip.to("cuda")
            for idx in range(batch_size):
                batch_bboxes[idx]       = batch_bboxes[idx].to("cuda")
                batch_labels[idx]       = batch_labels[idx].to("cuda")

            outputs = model(batch_clip)

            targets = []
            for i, (bboxes, labels) in enumerate(zip(batch_bboxes, batch_labels)):
                nbox = bboxes.shape[0]
                nclass = labels.shape[1]
                target = torch.Tensor(nbox, 5 + nclass)
                target[:, 0] = i
                target[:, 1:5] = bboxes
                target[:, 5:] = labels
                targets.append(target)

            targets = torch.cat(targets, dim=0).to("cuda") # Ensure targets are on CUDA

            loss = criterion(outputs, targets) / acc_grad
            loss_acc += loss.item()
            loss.backward()
            #plot_grad_flow(model.named_parameters()) #model too large, can't see anything!
            #plt.show()

            if (iteration + 1) % acc_grad == 0:
                cnt_pram_update = cnt_pram_update + 1
                if cur_epoch == 1:
                    warmup_lr(optimizer, cnt_pram_update)
                nn.utils.clip_grad_value_(model.parameters(), clip_value=2.0)
                optimizer.step()
                optimizer.zero_grad()
                ema.update(model)

                # --- MODIFIED: Replaced original logging with logger calls ---
                log_message = "epoch : {}, update : {}, loss = {}".format(cur_epoch,  cnt_pram_update, loss_acc)
                logger.log_text(log_message)
                
                current_lr = optimizer.param_groups[0]['lr']
                logger.log_learning_curve(
                    epoch=cur_epoch,
                    update=cnt_pram_update,
                    loss=loss_acc,
                    lr=current_lr
                )
                
                loss_acc = 0.0
                #if cnt_pram_update % 500 == 0:
                    #torch.save(model.state_dict(), r"/home/manh/Projects/My-YOWO/weights/model_checkpoint/epch_{}_update_".format(cur_epoch) + str(cnt_pram_update) + ".pth")

        if cur_epoch in adjustlr_schedule:
            for param_group in optimizer.param_groups: 
                param_group['lr'] *= lr_decay
        
        save_path_ema = os.path.join(save_folder, "ema_epoch_" + str(cur_epoch) + ".pth")
        torch.save(ema.ema.state_dict(), save_path_ema)

        save_path     = os.path.join(save_folder, "epoch_"     + str(cur_epoch) + ".pth")
        torch.save(model.state_dict(), save_path)

        # --- MODIFIED: Replaced original print with logger call ---
        logger.log_text("Saved model at epoch : {}".format(cur_epoch))

        # --- ORIGINAL COMMENTED CODE PRESERVED ---
        #log_path = '/home/manh/Projects/YOLO2Stream/training.log'
        #map50, mean_ap = call_eval(save_path)
        #logging.basicConfig(filename=log_path, level=logging.INFO)
        #logging.info('mAP 0.5 : {}, mAP : {}'.format(map50, mean_ap))

        cur_epoch += 1
    
    # --- ADDED: Close the logger file ---
    logger.close()

if __name__ == "__main__":
    config = build_config()
    train_model(config)
