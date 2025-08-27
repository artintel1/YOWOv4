# File: main.py
# Main entry point for the YOWOv3 project.

import argparse
import sys
from pathlib import Path

# Add the project root to the Python path to allow for absolute imports
FILE = Path(__file__).resolve()
ROOT = FILE.parents[0]  # Project root directory
if str(ROOT) not in sys.path:
    sys.path.append(str(ROOT))

# Import all the necessary script modules
from scripts import train, ava_eval, ucf_eval, detect, live, onnx, infer
from utils.build_config import build_config

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="YOWOv3 Action Recognition")

    # --- General Arguments ---
    parser.add_argument(
        '-m', '--mode',
        type=str,
        required=True,
        help='Select mode: train/eval/live/detect/onnx/infer'
    )
    parser.add_argument(
        '-cf', '--config',
        type=str,
        default='config/yowo_v3_ucf.yaml',
        help='Path to the configuration file (e.g., config/yowo_v3_ucf.yaml)'
    )

    # --- Argument for resuming training ---
    parser.add_argument(
        '--resume',
        type=str,
        default=None,
        help='Path to the checkpoint file to resume training from (e.g., weights/model_checkpoint/latest.pt)'
    )

    # --- Mode-Specific Arguments (for 'infer' mode) ---
    parser.add_argument(
        '-i', '--input',
        type=str,
        help="[Infer mode only] Path to the input video file."
    )
    parser.add_argument(
        '-o', '--output',
        type=str,
        help="[Infer mode only] Path to save the processed output video file."
    )

    args = parser.parse_args()

    # Build the configuration dictionary from the specified YAML file
    config = build_config(args.config)

    # Pass the resume path into the config dictionary
    config['resume_path'] = args.resume

    # --- Mode Dispatcher ---
    if args.mode == 'train':
        train.train_model(config=config)

    elif args.mode == 'eval':
        if config['dataset'] in ['ucf', 'jhmdb', 'ucfcrime']:
            ucf_eval.eval(config=config)
        elif config['dataset'] == 'ava':
            ava_eval.eval(config=config)

    elif args.mode == 'detect':
        detect.detect(config=config)

    elif args.mode == 'live':
        live.detect(config=config)

    elif args.mode == 'onnx':
        onnx.export2onnx(config=config)

    elif args.mode == 'infer':
        if not args.input or not args.output:
            parser.error("--input and --output arguments are required for 'infer' mode.")
        infer.process_video(config, args.input, args.output)

    else:
        print(f"Error: Unknown mode '{args.mode}'")
        parser.print_help()