# # File: scripts/infer.py
# # This script contains the logic for video inference and is called by main.py

# import torch
# import cv2
# from PIL import Image
# import numpy as np
# import torchvision.transforms.functional as FT

# # --- Relative imports based on the project structure ---
# # When main.py runs, it adds the project root to the Python path,
# # so these imports will work correctly.
# from utils.box import draw_bounding_box
# from utils.box import non_max_suppression
# from model.TSN.YOWOv3 import build_yowov3
# from utils.flops import get_info

# class VideoTransform():
#     """
#     Transforms a single image frame for model input. This is specifically
#     for inference on video frames or live camera feeds.
#     """
#     def __init__(self, img_size):
#         self.img_size = img_size

#     def to_tensor(self, image):
#         """Converts a PIL Image to a PyTorch tensor."""
#         return FT.to_tensor(image)
    
#     def normalize(self, clip):
#         """Normalizes a tensor image with ImageNet stats."""
#         mean = torch.FloatTensor([0.485, 0.456, 0.406]).view(-1, 1, 1)
#         std = torch.FloatTensor([0.229, 0.224, 0.225]).view(-1, 1, 1)
#         clip -= mean
#         clip /= std
#         return clip
    
#     def __call__(self, img):
#         """Applies the full transformation pipeline."""
#         img = img.resize([self.img_size, self.img_size])
#         img = self.to_tensor(img)
#         img = self.normalize(img)
#         return img

# def process_video(config, input_path, output_path):
#     """
#     Processes an input video file to perform action recognition and saves the
#     result to an output video file.

#     Args:
#         config (dict): Model and processing configuration.
#         input_path (str): Path to the input video file.
#         output_path (str): Path to save the output video file.
#     """
#     # 1. --- Model Setup ---
#     print("Loading model for inference...")
#     model = build_yowov3(config) 
#     # get_info(config, model) # Optional: uncomment for model details
#     model.to("cuda")
#     model.eval()
#     mapping = config['idx2name']
#     print("Model loaded successfully.")

#     # 2. --- Video I/O Setup ---
#     print(f"Opening input video: {input_path}")
#     cap = cv2.VideoCapture(input_path)
#     if not cap.isOpened():
#         print(f"Error: Could not open video file {input_path}")
#         return

#     # Get video properties for the output writer
#     fps = int(cap.get(cv2.CAP_PROP_FPS))
#     total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
#     output_size = (config['img_size'], config['img_size'])
#     fourcc = cv2.VideoWriter_fourcc(*'mp4v') # Codec for .mp4 files
#     out = cv2.VideoWriter(output_path, fourcc, fps, output_size)
#     print(f"Output will be saved to: {output_path} ({fps} FPS, {output_size} size)")

#     # 3. --- Processing Loop ---
#     frame_list = []
#     transform = VideoTransform(config['img_size'])
#     frame_count = 0

#     while cap.isOpened():
#         ret, frame = cap.read()
#         if not ret:
#             break # End of video
        
#         frame_count += 1
#         # Provide progress feedback in the console
#         print(f"Processing frame {frame_count}/{total_frames}", end='\r')

#         # Convert frame from BGR (OpenCV) to RGB (PIL)
#         frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
#         pil_image = Image.fromarray(frame_rgb)
        
#         # Transform the frame and add it to our clip (a list of frames)
#         processed_frame = transform(pil_image)
#         frame_list.append(processed_frame)

#         # Maintain a sliding window of 16 frames for the model
#         if len(frame_list) > 16:
#             frame_list.pop(0)
        
#         # We need a full clip of 16 frames to make a prediction
#         if len(frame_list) < 16:
#             # Until we have enough frames, write the original resized frame
#             frame_to_write = cv2.resize(frame, output_size)
#             out.write(frame_to_write)
#             continue

#         # Stack frames into a tensor clip for the model
#         clip = torch.stack(frame_list, 0).permute(1, 0, 2, 3).contiguous()
#         clip = clip.unsqueeze(0).to("cuda")
        
#         # Perform inference
#         with torch.no_grad():
#             outputs = model(clip)
        
#         # Post-process detections (Non-Max Suppression)
#         outputs = non_max_suppression(outputs, conf_threshold=0.45, iou_threshold=0.5)[0]
        
#         # Prepare the original frame for drawing bounding boxes
#         frame_to_draw_on = cv2.resize(frame, output_size)

#         # Draw bounding boxes if any detections were found
#         if outputs is not None:
#             draw_bounding_box(frame_to_draw_on, outputs[:, :4], outputs[:, 5], outputs[:, 4], mapping)

#         # Write the final frame to the output video
#         out.write(frame_to_draw_on)

#     # 4. --- Cleanup ---
#     print(f"\nProcessing complete. Releasing video resources.")
#     cap.release()
#     out.release()
#     cv2.destroyAllWindows()
#     print(f"Output video saved successfully to {output_path}")


##----------------##---------------##-----------------_##----------------_##--------------##_-------------##-

import torch
import cv2
from PIL import Image
import numpy as np
import torchvision.transforms.functional as FT

# --- Relative imports based on the project structure ---
# (Assuming these are correct in your project)
from utils.box import draw_bounding_box
from utils.box import non_max_suppression
from model.TSN.YOWOv3 import build_yowov3
from utils.flops import get_info

class VideoTransform():
    """
    Transforms a single image frame for model input. This is specifically
    for inference on video frames or live camera feeds.
    """
    def __init__(self, img_size):
        self.img_size = img_size

    def to_tensor(self, image):
        """Converts a PIL Image to a PyTorch tensor."""
        return FT.to_tensor(image)
    
    def normalize(self, clip):
        """Normalizes a tensor image with ImageNet stats."""
        mean = torch.FloatTensor([0.485, 0.456, 0.406]).view(-1, 1, 1)
        std = torch.FloatTensor([0.229, 0.224, 0.225]).view(-1, 1, 1)
        clip -= mean
        clip /= std
        return clip
    
    def __call__(self, img):
        """Applies the full transformation pipeline."""
        img = img.resize([self.img_size, self.img_size])
        img = self.to_tensor(img)
        img = self.normalize(img)
        return img

def process_video(config, input_path, output_path):
    """
    Processes an input video file to perform action recognition and saves the
    result to an output video file.

    Args:
        config (dict): Model and processing configuration.
        input_path (str): Path to the input video file.
        output_path (str): Path to save the output video file.
    """
    # 1. --- Model Setup ---
    print("Loading model for inference...")
    model = build_yowov3(config) 
    # get_info(config, model) # Optional: uncomment for model details
    model.to("cuda")
    model.eval()
    mapping = config['idx2name']
    print("Model loaded successfully.")

    # 2. --- Video I/O Setup ---
    print(f"Opening input video: {input_path}")
    cap = cv2.VideoCapture(input_path)
    if not cap.isOpened():
        print(f"Error: Could not open video file {input_path}")
        return

    # Get original video properties for the output writer
    # <-- MODIFIED: Get original width and height from the source video
    original_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    original_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = int(cap.get(cv2.CAP_PROP_FPS))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    
    # <-- MODIFIED: Set output size to original video dimensions
    output_size = (original_width, original_height) 
    
    fourcc = cv2.VideoWriter_fourcc(*'mp4v') # Codec for .mp4 files
    out = cv2.VideoWriter(output_path, fourcc, fps, output_size)
    print(f"Output will be saved to: {output_path} ({fps} FPS, {output_size} size)")

    # 3. --- Processing Loop ---
    frame_list = []
    transform = VideoTransform(config['img_size'])
    frame_count = 0

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break # End of video
        
        frame_count += 1
        print(f"Processing frame {frame_count}/{total_frames}", end='\r')

        # Keep a copy of the original frame for drawing later
        # <-- MODIFIED: Use the original frame as the base for drawing
        frame_to_draw_on = frame.copy()

        # Convert frame from BGR (OpenCV) to RGB (PIL) for processing
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        pil_image = Image.fromarray(frame_rgb)
        
        # Transform the frame and add it to our clip
        processed_frame = transform(pil_image)
        frame_list.append(processed_frame)

        if len(frame_list) > 16:
            frame_list.pop(0)
        
        # For the first few frames before a full clip is ready
        if len(frame_list) < 16:
            # <-- MODIFIED: Write the original, unmodified frame
            out.write(frame_to_draw_on)
            continue

        clip = torch.stack(frame_list, 0).permute(1, 0, 2, 3).contiguous()
        clip = clip.unsqueeze(0).to("cuda")
        
        with torch.no_grad():
            outputs = model(clip)
        
        outputs = non_max_suppression(outputs, conf_threshold=0.45, iou_threshold=0.5)[0]
        
        if outputs is not None:
            # <-- MODIFIED: Scale bounding boxes to original frame size
            # Get model input size for scaling calculation
            model_img_size = config['img_size']
            
            # Calculate scaling factors
            x_scale = original_width / model_img_size
            y_scale = original_height / model_img_size

            # Get the bounding box coordinates (x1, y1, x2, y2)
            bboxes = outputs[:, :4]

            # Scale the coordinates
            bboxes[:, 0] = bboxes[:, 0] * x_scale
            bboxes[:, 1] = bboxes[:, 1] * y_scale
            bboxes[:, 2] = bboxes[:, 2] * x_scale
            bboxes[:, 3] = bboxes[:, 3] * y_scale
            
            # Draw the newly scaled bounding boxes on the original frame
            draw_bounding_box(frame_to_draw_on, bboxes, outputs[:, 5], outputs[:, 4], mapping)

        # Write the final frame (original size) to the output video
        out.write(frame_to_draw_on)

    # 4. --- Cleanup ---
    print(f"\nProcessing complete. Releasing video resources.")
    cap.release()
    out.release()
    cv2.destroyAllWindows()
    print(f"Output video saved successfully to {output_path}")