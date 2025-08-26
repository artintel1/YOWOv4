# File: model/backbone2D/build_backbone2D.py

from model.backbone2D import YOLOv8
from model.backbone2D import YOLOv12 # <--- ADD THIS LINE

def build_backbone2D(config):
    backbone_2D = config['backbone2D']

    if backbone_2D == 'yolov8':
        backbone2D = YOLOv8.build_yolov8(config)
    # ADD THESE THREE LINES BELOW
    elif backbone_2D == 'yolov12':
        backbone2D = YOLOv12.build_yolov12(config)
    
    return backbone2D