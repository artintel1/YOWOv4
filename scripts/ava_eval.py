import torch
import torch.utils.data as data
import os
import csv
import tqdm

from cus_datasets.build_dataset import build_dataset
from model.TSN.YOWOv3 import build_yowov3
from utils.box import non_max_suppression
from utils.build_config import build_config
from evaluator.Evaluation import get_ava_performance
from utils.flops import get_info

def ava_eval_collate_fn(batch):
    """
    Custom collate function for AVA evaluation to handle the specific data format.
    """
    clips, vid_n, secs = [], [], []
    for b in batch:
        clips.append(b[0])
        vid_n.append(b[3])
        secs.append(b[4])
    clips = torch.stack(clips, dim=0)
    return clips, vid_n, secs

def eval(config):
    # --- 1. SETUP ---
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # --- 2. BUILD AND LOAD MODEL ---
    # The build_yowov3 function handles loading the weights specified in config['pretrain_path']
    # The logic inside YOWOv3.py has been corrected to handle this properly.
    model = build_yowov3(config)
    get_info(config, model)
    
    model = model.to(device).eval()

    # --- 3. BUILD DATALOADER ---
    dataset = build_dataset(config, phase='test')
    dataloader = data.DataLoader(dataset, config['batch_size'], False, collate_fn=ava_eval_collate_fn,
                                 num_workers=config['num_workers'], pin_memory=True)

    # --- 4. EVALUATION LOOP ---
    ava_result_file = config['detections']
    black_list = [2, 16, 18, 19, 21, 23, 25, 31, 32, 33, 35, 39, 40, 42, 44, 50, 53, 55, 71, 75]
    results = []
    
    print("Starting evaluation loop...")
    with torch.no_grad():
        for clips, video_names, secs in tqdm.tqdm(dataloader, desc="Evaluating Batches"):
            clips = clips.to(device)
            outputss = model(clips)
            outputss = outputss.cpu()
            
            for outputs, video_name, sec in zip(outputss, video_names, secs):
                outputs = outputs.unsqueeze(0)
                outputs = non_max_suppression(outputs, 0.1, 0.5)[0]

                if outputs is None:
                    continue

                H, W = config['img_size'], config['img_size']
                outputs[:, 0] /= W
                outputs[:, 1] /= H
                outputs[:, 2] /= W
                outputs[:, 3] /= H
        
                for output in outputs:
                    class_id = int(output[5].item()) + 1
                    if class_id in black_list:
                        continue
                        
                    results.append([
                        video_name, sec, 
                        round(output[0].item(), 3), round(output[1].item(), 3), 
                        round(output[2].item(), 3), round(output[3].item(), 3), 
                        class_id, round(output[4].item(), 3)
                    ])

    # --- 5. SAVE RESULTS AND CALCULATE METRICS ---
    print(f"Evaluation loop finished. Writing {len(results)} detections to {ava_result_file}...")
    with open(ava_result_file, 'w', newline='') as file:
        writer = csv.writer(file)
        writer.writerows(results)
    print("Detection file written successfully.")

    print("Calculating mAP using the official evaluator...")
    get_ava_performance.eval(config)
    print("Evaluation complete.")
