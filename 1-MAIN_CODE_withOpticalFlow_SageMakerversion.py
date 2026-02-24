import cv2
import numpy as np
from collections import deque, defaultdict
import torch
import os
import tempfile
import shutil
import json
import base64
import zlib
import time
import pandas as pd
import gc
from sam2.sam2_video_predictor import SAM2VideoPredictor
from ultralytics import YOLO
import boto3
from clearml import Task
import argparse

clearml_key = "LI40O1SG6F79XZAYVEWCOBQBPLAJDY"
clearml_secret = "xCsXI-L6VoQVjsBPq7yqTLLrdDN8FlyRJ6G2UWQ42Vh9dYITyhf8YeJOQpqr5395_K0"

Task.set_credentials(
    api_host='https://api.community.clear.ml',
    web_host='https://app.community.clear.ml',
    files_host='s3://sdsc-clearml',
    key=clearml_key,
    secret=clearml_secret
)

task = Task.init(
    project_name="tool_segmentation_recai",
    task_name="test_5",
    continue_last_task=False,
    reuse_last_task_id=False   # Set this parameter to resume an existing task
)

parser = argparse.ArgumentParser(description='A simple script to demonstrate ClearML.')
# parser.add_argument('--learning_rate', type=float, default=0.001, help='The learning rate for the model.')
# parser.add_argument('--epochs', type=int, default=10, help='Number of training epochs.')
parser.add_argument('--CHUNK_SIZE', type=int, default=50, help='')
parser.add_argument('--MIN_BBOX_SIZE', type=int, default=100, help='')

parser.add_argument('--OPTICAL_FLOW_MAX_POINTS', type=int, default=50, help='')
parser.add_argument('--OPTICAL_FLOW_QUALITY_LEVEL', type=float, default=0.3, help='')
parser.add_argument('--OPTICAL_FLOW_MIN_DISTANCE', type=int, default=7, help='')
parser.add_argument('--OPTICAL_FLOW_BLOCK_SIZE', type=int, default=7, help='')
parser.add_argument('--OPTICAL_FLOW_MAX_LEVEL', type=int, default=2, help='')
parser.add_argument('--SAVE_VIDEOS', type=bool, default=False, help='')
parser.add_argument('--RESUME_PROCESSING', type=bool, default=True, help='')
parser.add_argument('--S3_SKIP_CHECK', type=bool, default=True, help='')
parser.add_argument('--OPTICAL_FLOW_ENABLED', type=bool, default=True, help='')
parser.add_argument('--YOLO_MODEL_PATH', type=str, 
                    default="models/sdsc-eea-tools-detection-15-classes-v3-0-0-01-05-25.pt")
parser.add_argument('--FINAL_LIST_PATH', type=str, default="procedures_not_always_v2-1.csv")
parser.add_argument('--OUTPUT_BASE_DIR', type=str, default="Output")
args = parser.parse_args()

task.connect(args)

# Configuration
YOLO_MODEL_PATH = "models/sdsc-eea-tools-detection-15-classes-v3-0-0-01-05-25.pt"
FINAL_LIST_PATH = "procedures_not_always_v2-1.csv"
OUTPUT_BASE_DIR = "Output"
CHUNK_SIZE = 50
MIN_BBOX_SIZE = 100  # Minimum width or height for bounding boxes to be considered "large enough"
SAVE_VIDEOS = False  # Set to False to skip video saving and only save segmentation data
RESUME_PROCESSING = True  # Set to True to resume from existing progress, False to start fresh
S3_SKIP_CHECK = True  # Set to True to check S3 for already processed videos and skip them

# Optical Flow Configuration
OPTICAL_FLOW_ENABLED = True  # Set to False to disable optical flow tracking
OPTICAL_FLOW_MAX_POINTS = 50  # Number of points to track
OPTICAL_FLOW_QUALITY_LEVEL = 0.3
OPTICAL_FLOW_MIN_DISTANCE = 7
OPTICAL_FLOW_BLOCK_SIZE = 7
OPTICAL_FLOW_WIN_SIZE = (15, 15)
OPTICAL_FLOW_MAX_LEVEL = 2
OPTICAL_FLOW_CRITERIA = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 10, 0.03)


def uploadDirectory(path, bucketname, folder):
    s3 = boto3.client('s3')
    for root, dirs, files in os.walk(path):
        for file in files:
            s3.upload_file(os.path.join(root, file), bucketname, os.path.join(folder, file))

def check_video_already_processed(procedure_id, video_id, clip_id, destination_bucket='sdsc-pituitary-outcome'):
    """
    Check if a video has already been processed and uploaded to the destination S3 bucket.
    Checks for both standard filenames and versioned filenames (e.g., with _v2 suffix).
    
    Args:
        procedure_id: The procedure ID
        video_id: The video ID
        clip_id: The clip ID
        destination_bucket: The destination S3 bucket name
        
    Returns:
        bool: True if video is already processed, False otherwise
    """
    s3_client = boto3.client('s3')
    s3_prefix = f"{procedure_id}/{video_id}/"
    
    # Expected output files (standard naming)
    expected_files = [
        f"{clip_id}_segmentation.json"
    ]
    
    # Add optical flow file only if optical flow is enabled
    if OPTICAL_FLOW_ENABLED:
        expected_files.append(f"{clip_id}_optical_flow.json")
    
    # If video saving is enabled, also check for the segmented video
    if SAVE_VIDEOS:
        expected_files.append(f"{clip_id}_segmented.mp4")
    
    # Also check for versioned filenames (e.g., with _v2 suffix)
    versioned_files = [
        f"{clip_id}_v2_segmentation.json"
    ]
    
    if OPTICAL_FLOW_ENABLED:
        versioned_files.append(f"{clip_id}_v2_optical_flow.json")
    
    if SAVE_VIDEOS:
        versioned_files.append(f"{clip_id}_v2_segmented.mp4")
    
    print(f"Checking if video {video_id}/{clip_id} is already processed in s3://{destination_bucket}/{s3_prefix}")
    print(f"Expected files (standard): {expected_files}")
    print(f"Expected files (versioned): {versioned_files}")
    
    try:
        # List objects in the S3 folder
        response = s3_client.list_objects_v2(Bucket=destination_bucket, Prefix=s3_prefix)
        
        if 'Contents' not in response:
            print(f"No files found in s3://{destination_bucket}/{s3_prefix} - video not processed yet")
            return False
        
        # Get list of existing files
        existing_files = [obj['Key'].split('/')[-1] for obj in response['Contents']]
        print(f"Found {len(existing_files)} existing files: {existing_files}")
        
        # Check if all expected files exist (either standard or versioned)
        missing_files = []
        for i, expected_file in enumerate(expected_files):
            # Check for standard filename
            if expected_file in existing_files:
                continue
            
            # Check for versioned filename
            versioned_file = versioned_files[i] if i < len(versioned_files) else None
            if versioned_file and versioned_file in existing_files:
                continue
            
            # If neither exists, mark as missing
            missing_files.append(expected_file)
        
        if missing_files:
            print(f"Video not fully processed - missing files: {missing_files}")
            return False
        else:
            print(f"Video {video_id}/{clip_id} is already fully processed - skipping")
            return True
            
    except Exception as e:
        print(f"Error checking S3 for existing files: {e}")
        print("Assuming video is not processed and continuing...")
        return False

def cleanup_downloaded_video(video_path):
    """
    Remove downloaded video file to free up disk space.
    Uses permanent deletion to avoid trash accumulation.
    """
    try:
        if os.path.exists(video_path):
            # Force permanent deletion (bypass trash)
            os.remove(video_path)
            print(f"Permanently deleted downloaded video: {video_path}")
    except Exception as e:
        print(f"Warning: Could not clean up video {video_path}: {e}")

def cleanup_processed_output(output_dir):
    """
    Remove processed output files after successful upload to S3 to free up disk space.
    Uses permanent deletion to avoid trash accumulation.
    """
    try:
        if os.path.exists(output_dir):
            # Force permanent deletion (bypass trash)
            shutil.rmtree(output_dir)
            print(f"Permanently deleted processed output directory: {output_dir}")
    except Exception as e:
        print(f"Warning: Could not clean up output directory {output_dir}: {e}")

def cleanup_trash_and_temp():
    """
    Clean up trash and temporary files to prevent accumulation on SageMaker instances.
    """
    try:
        import subprocess
        
        # Clean up Linux trash
        trash_paths = [
            os.path.expanduser("~/.local/share/Trash"),
            os.path.expanduser("~/.Trash"),
            "/tmp/.Trash-*"
        ]
        
        for trash_path in trash_paths:
            if os.path.exists(trash_path):
                try:
                    subprocess.run(["rm", "-rf", trash_path], check=True)
                    print(f"Cleaned up trash: {trash_path}")
                except subprocess.CalledProcessError:
                    pass  # Ignore if can't clean specific trash location
        
        # Clean up temporary files
        temp_paths = [
            "/tmp",
            os.path.expanduser("~/tmp"),
            "/var/tmp"
        ]
        
        for temp_path in temp_paths:
            if os.path.exists(temp_path):
                try:
                    # Remove files older than 1 hour
                    subprocess.run(["find", temp_path, "-type", "f", "-mmin", "+60", "-delete"], 
                                 check=False, capture_output=True)
                    print(f"Cleaned up temporary files in: {temp_path}")
                except subprocess.CalledProcessError:
                    pass  # Ignore if can't clean specific temp location
        
        print("Trash and temporary files cleanup completed")
        
    except Exception as e:
        print(f"Warning: Could not clean up trash and temp files: {e}")

def cleanup_memory():
    """
    Perform explicit memory cleanup to free up RAM and GPU memory.
    """
    try:
        # Force garbage collection
        gc.collect()
        
        # Clear CUDA cache if available
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.synchronize()
            print("Cleaned up GPU memory")
        
        print("Memory cleanup completed")
    except Exception as e:
        print(f"Warning: Memory cleanup failed: {e}")

def validate_and_repair_json_file(file_path):
    """
    Validate JSON file and attempt to repair if corrupted.
    Returns the valid data and whether repair was needed.
    """
    if not os.path.exists(file_path):
        return [], False
    
    try:
        # Try to load the JSON file normally
        with open(file_path, 'r') as f:
            data = json.load(f)
        print(f"JSON file {file_path} is valid")
        return data, False
    except json.JSONDecodeError as e:
        print(f"JSON file {file_path} is corrupted: {e}")
        print("Attempting to repair by truncating to last valid entry...")
        
        try:
            # Try to read the file line by line and find the last valid JSON entry
            valid_data = []
            with open(file_path, 'r') as f:
                content = f.read()
            
            # Try to find the last complete JSON object
            # Look for the last complete entry by finding the last '}' followed by ']'
            lines = content.split('\n')
            valid_content = ""
            brace_count = 0
            bracket_count = 0
            in_string = False
            escape_next = False
            
            for i, line in enumerate(lines):
                if i == 0 and line.strip().startswith('['):
                    valid_content += line + '\n'
                    bracket_count += 1
                    continue
                
                for char in line:
                    if escape_next:
                        escape_next = False
                        valid_content += char
                        continue
                    
                    if char == '\\':
                        escape_next = True
                        valid_content += char
                        continue
                    
                    if char == '"' and not escape_next:
                        in_string = not in_string
                    
                    if not in_string:
                        if char == '{':
                            brace_count += 1
                        elif char == '}':
                            brace_count -= 1
                        elif char == '[':
                            bracket_count += 1
                        elif char == ']':
                            bracket_count -= 1
                    
                    valid_content += char
                
                valid_content += '\n'
                
                # If we've closed all braces and brackets, this might be a good stopping point
                if brace_count == 0 and bracket_count == 0 and not in_string:
                    # Try to parse what we have so far
                    try:
                        test_data = json.loads(valid_content)
                        valid_data = test_data
                        print(f"Successfully repaired JSON file up to line {i+1}")
                        break
                    except json.JSONDecodeError:
                        continue
            
            # If we couldn't repair, try a more aggressive approach
            if not valid_data:
                print("Standard repair failed, trying aggressive truncation...")
                # Find the last complete entry by looking for patterns
                entries = content.split('},\n')
                if len(entries) > 1:
                    # Reconstruct with all but the last (potentially incomplete) entry
                    repaired_content = '},\n'.join(entries[:-1]) + '}]'
                    try:
                        valid_data = json.loads(repaired_content)
                        print(f"Successfully repaired JSON file with {len(valid_data)} entries")
                    except json.JSONDecodeError:
                        print("Could not repair JSON file, will start fresh")
                        return [], True
            
            # Backup the corrupted file
            backup_path = file_path + '.corrupted_backup'
            shutil.copy2(file_path, backup_path)
            print(f"Backed up corrupted file to: {backup_path}")
            
            # Write the repaired data
            with open(file_path, 'w') as f:
                json.dump(valid_data, f, indent=2, default=str)
            
            return valid_data, True
            
        except Exception as repair_error:
            print(f"Failed to repair JSON file: {repair_error}")
            print("Will start fresh with empty data")
            return [], True
    
    except Exception as e:
        print(f"Unexpected error validating JSON file: {e}")
        return [], True


def create_output_directories(procedure_id, video_id):
    """
    Create output directory for a specific video with procedure_id as parent.
    """
    video_output_dir = os.path.join(OUTPUT_BASE_DIR, procedure_id, video_id)
    os.makedirs(video_output_dir, exist_ok=True)
    return video_output_dir

def discover_videos_in_s3_procedure(procedure_id, source_bucket='sdsc-prod-analysis'):
    """
    Discover all video files in the S3 folder for a given procedure_id.
    Structure: procedure_id -> video_id -> clip_id -> video_file
    Returns a list of (video_id, clip_id, s3_path) tuples.
    """
    s3_client = boto3.client('s3')
    s3_prefix = f"prod/{procedure_id}/"
    
    print(f"Discovering videos in S3: s3://{source_bucket}/{s3_prefix}")
    
    try:
        # List objects in the S3 folder recursively
        paginator = s3_client.get_paginator('list_objects_v2')
        pages = paginator.paginate(Bucket=source_bucket, Prefix=s3_prefix)
        
        video_files = []
        all_objects = []
        for page in pages:
            if 'Contents' in page:
                for obj in page['Contents']:
                    key = obj['Key']
                    all_objects.append(key)
                    # Check if it's a video file (common video extensions)
                    if key.lower().endswith(('.mp4', '.avi', '.mov', '.mkv', '.webm')):
                        # Parse the path: prod/procedure_id/video_id/clip_id.mp4
                        path_parts = key.split('/')
                        if len(path_parts) >= 4:  # prod/procedure_id/video_id/clip_id.mp4
                            video_id = path_parts[2]
                            # Extract clip_id from filename (remove .mp4 extension)
                            clip_filename = path_parts[3]
                            clip_id = os.path.splitext(clip_filename)[0]  # Remove .mp4 extension
                            s3_path = f"s3://{source_bucket}/{key}"
                            video_files.append((video_id, clip_id, s3_path))
                            print(f"Found video: {video_id}/{clip_id} -> {s3_path}")
        
        # Debug: Show what objects were found
        print(f"Total objects found in folder: {len(all_objects)}")
        if all_objects:
            print("Sample objects found:")
            for i, obj in enumerate(all_objects[:10]):  # Show first 10 objects
                print(f"  {i+1}: {obj}")
            if len(all_objects) > 10:
                print(f"  ... and {len(all_objects) - 10} more objects")
        
        if not video_files:
            print(f"No video files found in s3://{source_bucket}/{s3_prefix}")
            print(f"Note: Videos should be located at: s3://{source_bucket}/prod/{procedure_id}/{{video_id}}/{{clip_id}}.mp4")
        else:
            print(f"Found {len(video_files)} video files total")
        
        return video_files
        
    except Exception as e:
        print(f"Error discovering videos in S3 folder: {e}")
        return []

def get_video_path_from_s3(s3_path):
    """
    Download video from S3 to local temporary directory.
    """
    # Parse S3 URL
    s3_parts = s3_path.replace('s3://', '').split('/', 1)
    if len(s3_parts) != 2:
        raise ValueError(f"Invalid S3 URL format: {s3_path}")
    
    bucket_name = s3_parts[0]
    s3_key = s3_parts[1]
    filename = os.path.basename(s3_key)
    
    # Create videos directory if it doesn't exist
    videos_dir = os.path.join(os.getcwd(), "videos")
    os.makedirs(videos_dir, exist_ok=True)
    
    # Local path where video will be downloaded
    local_video_path = os.path.join(videos_dir, filename)
    
    # Check if video already exists locally
    if os.path.exists(local_video_path):
        print(f"Video already exists locally: {local_video_path}")
        return local_video_path
    
    # Download video from S3
    print(f"Downloading video from S3: {s3_path}")
    print(f"Downloading to: {local_video_path}")
    
    try:
        s3_client = boto3.client('s3')
        
        # Check if file exists in S3 before downloading
        try:
            s3_client.head_object(Bucket=bucket_name, Key=s3_key)
        except s3_client.exceptions.NoSuchKey:
            raise FileNotFoundError(f"Video not found in S3: {s3_path}")
        except Exception as e:
            print(f"Warning: Could not verify S3 file existence: {e}")
        
        # Download the file
        s3_client.download_file(bucket_name, s3_key, local_video_path)
        
        # Verify download was successful
        if not os.path.exists(local_video_path) or os.path.getsize(local_video_path) == 0:
            raise Exception("Downloaded file is empty or missing")
            
        print(f"Successfully downloaded video: {local_video_path} ({os.path.getsize(local_video_path)} bytes)")
        return local_video_path
        
    except Exception as e:
        print(f"ERROR downloading video from S3: {e}")
        # Clean up partial download if it exists
        if os.path.exists(local_video_path):
            try:
                os.remove(local_video_path)
            except:
                pass
        raise e

def merge_overlapping_bboxes(detections, overlap_threshold=0.75):
    """
    Merge bounding boxes that overlap by 75% or more to prevent duplicate detections.
    Combines any overlapping detections regardless of class and keeps all instrument names.
    Returns a list of merged detections with combined class information.
    """
    if len(detections) <= 1:
        return detections
    
    merged_detections = []
    used_indices = set()
    
    for i, (bbox1, conf1, cls_id1) in enumerate(detections):
        if i in used_indices:
            continue
            
        # Group overlapping detections
        overlapping_group = [(bbox1, conf1, cls_id1)]
        used_indices.add(i)
        
        for j, (bbox2, conf2, cls_id2) in enumerate(detections[i+1:], i+1):
            if j in used_indices:
                continue
                
            # Calculate IoU (Intersection over Union)
            x1_max = max(bbox1[0], bbox2[0])
            y1_max = max(bbox1[1], bbox2[1])
            x2_min = min(bbox1[2], bbox2[2])
            y2_min = min(bbox1[3], bbox2[3])
            
            if x2_min <= x1_max or y2_min <= y1_max:
                iou = 0.0
            else:
                intersection = (x2_min - x1_max) * (y2_min - y1_max)
                area1 = (bbox1[2] - bbox1[0]) * (bbox1[3] - bbox1[1])
                area2 = (bbox2[2] - bbox2[0]) * (bbox2[3] - bbox2[1])
                union = area1 + area2 - intersection
                iou = intersection / union if union > 0 else 0.0
            
            # If overlap is 75% or more, merge them (regardless of class)
            if iou >= overlap_threshold:
                overlapping_group.append((bbox2, conf2, cls_id2))
                used_indices.add(j)
        
        # Merge the overlapping group into a single detection
        if len(overlapping_group) == 1:
            merged_detections.append(overlapping_group[0])
        else:
            # Calculate the merged bounding box (union of all overlapping boxes)
            x1_min = min(bbox[0] for bbox, _, _ in overlapping_group)
            y1_min = min(bbox[1] for bbox, _, _ in overlapping_group)
            x2_max = max(bbox[2] for bbox, _, _ in overlapping_group)
            y2_max = max(bbox[3] for bbox, _, _ in overlapping_group)
            
            # Use the highest confidence score
            max_conf = max(conf for _, conf, _ in overlapping_group)
            
            # Collect all unique class IDs and their names
            class_ids = list(set(cls_id for _, _, cls_id in overlapping_group))
            
            merged_bbox = [x1_min, y1_min, x2_max, y2_max]
            # Store class_ids as a list for merged detections
            merged_detections.append((merged_bbox, max_conf, class_ids))
    
    return merged_detections

def encode_mask_data(mask_binary):
    """
    Encode binary mask data using run-length encoding and compress with zlib.
    Returns a base64 encoded string that can be stored in JSON.
    """
    # Flatten the mask to 1D array
    flat_mask = mask_binary.flatten()
    
    # Run-length encoding
    encoded = []
    count = 1
    current_val = flat_mask[0]
    
    for val in flat_mask[1:]:
        if val == current_val:
            count += 1
        else:
            encoded.append((current_val, count))
            current_val = val
            count = 1
    
    # Add the last run
    encoded.append((current_val, count))
    
    # Convert to bytes and compress
    encoded_bytes = str(encoded).encode('utf-8')
    compressed = zlib.compress(encoded_bytes)
    
    # Encode as base64 for JSON storage
    return base64.b64encode(compressed).decode('utf-8')

def decode_mask_data(encoded_data, shape):
    """
    Decode mask data from base64 encoded string back to binary mask.
    """
    # Decode from base64
    compressed = base64.b64decode(encoded_data.encode('utf-8'))
    
    # Decompress
    encoded_bytes = zlib.decompress(compressed)
    
    # Convert back to list of tuples
    encoded = eval(encoded_bytes.decode('utf-8'))
    
    # Reconstruct the mask
    flat_mask = []
    for val, count in encoded:
        flat_mask.extend([val] * count)
    
    # Reshape to original shape
    return np.array(flat_mask).reshape(shape)

def save_segmentation_data(segmentation_data, output_file, append_mode=False):
    """
    Save segmentation data to JSON file.
    Args:
        segmentation_data: Data to save
        output_file: Output file path
        append_mode: If True, append to existing file; if False, overwrite
    """
    print(f"Saving segmentation data to {output_file}...")
    try:
        if append_mode and os.path.exists(output_file):
            # Validate and repair existing data before appending
            existing_data, was_repaired = validate_and_repair_json_file(output_file)
            if was_repaired:
                print(f"Repaired corrupted segmentation file, continuing with {len(existing_data)} valid entries")
            all_data = existing_data + segmentation_data
        else:
            all_data = segmentation_data
        
        # Write to a temporary file first, then rename to avoid corruption
        temp_file = output_file + '.tmp'
        with open(temp_file, 'w') as f:
            json.dump(all_data, f, indent=2, default=str)
        
        # Atomic rename to avoid corruption
        if os.path.exists(output_file):
            os.remove(output_file)
        os.rename(temp_file, output_file)
        
        print(f"Successfully saved {len(segmentation_data)} new entries to {output_file} (total: {len(all_data)} entries)")
    except Exception as e:
        print(f"Error saving segmentation data: {e}")
        # Check for disk space error
        if "No space left on device" in str(e) or "errno 28" in str(e).lower():
            print("CRITICAL ERROR: No space left on device - stopping processing")
            global disk_space_error_occurred
            disk_space_error_occurred = True
        # Clean up temporary file if it exists
        temp_file = output_file + '.tmp'
        if os.path.exists(temp_file):
            try:
                os.remove(temp_file)
            except:
                pass

def create_optical_flow_mask(frame, segmentation_masks=None):
    """
    Create a mask for optical flow that excludes segmented areas and black regions.
    
    Args:
        frame: Current frame
        segmentation_masks: List of binary masks for segmented instruments
    
    Returns:
        mask: Binary mask where 255 indicates valid regions for optical flow
    """
    height, width = frame.shape[:2]
    mask = np.ones((height, width), dtype=np.uint8) * 255
    
    # Exclude black regions (endoscopic view boundaries)
    if len(frame.shape) == 3:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    else:
        gray = frame  # Already grayscale
    black_threshold = 30
    black_mask = gray < black_threshold
    mask[black_mask] = 0
    
    # Exclude segmented instrument areas with more aggressive dilation
    if segmentation_masks is not None:
        for seg_mask in segmentation_masks:
            if seg_mask is not None and seg_mask.shape == mask.shape:
                # Use larger kernel and more iterations for better exclusion
                kernel = np.ones((15, 15), np.uint8)  # Even larger kernel for wider exclusion
                dilated_mask = cv2.dilate(seg_mask.astype(np.uint8), kernel, iterations=6)
                mask[dilated_mask > 0] = 0
    
    # Create a central region mask to focus on the main surgical area
    # Exclude the outer 1/6 of the frame on each side for more tracking area
    margin_x = width // 6
    margin_y = height // 6
    mask[:margin_y, :] = 0  # Top margin
    mask[height-margin_y:, :] = 0  # Bottom margin
    mask[:, :margin_x] = 0  # Left margin
    mask[:, width-margin_x:] = 0  # Right margin
    
    return mask

def initialize_optical_flow(frame, segmentation_masks=None):
    """
    Initialize optical flow tracking for the first frame.
    
    Args:
        frame: First frame to initialize tracking
        segmentation_masks: List of binary masks for segmented instruments
    
    Returns:
        p0: Initial points to track
        old_gray: Grayscale version of the frame
        original_count: Number of initial points
    """
    if not OPTICAL_FLOW_ENABLED:
        return None, None, 0
    
    # Create optical flow mask with segmentation exclusion
    mask = create_optical_flow_mask(frame, segmentation_masks)
    
    # Convert to grayscale
    if len(frame.shape) == 3:
        old_gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    else:
        old_gray = frame  # Already grayscale
    
    # Define feature parameters
    feature_params = dict(
        maxCorners=OPTICAL_FLOW_MAX_POINTS,
        qualityLevel=OPTICAL_FLOW_QUALITY_LEVEL,
        minDistance=OPTICAL_FLOW_MIN_DISTANCE,
        blockSize=OPTICAL_FLOW_BLOCK_SIZE
    )
    
    # Find good features to track
    p0 = cv2.goodFeaturesToTrack(old_gray, mask=mask, **feature_params)
    
    if p0 is None or len(p0) == 0:
        print("Warning: No good features found for optical flow tracking")
        return None, old_gray, 0
    
    # Ensure p0 is in the correct format
    p0 = p0.astype(np.float32)
    original_count = len(p0)
    
    print(f"Initialized optical flow with {original_count} tracking points")
    return p0, old_gray, original_count

def calculate_optical_flow(old_gray, frame_gray, p0, segmentation_masks=None, frame_for_visualization=None):
    """
    Calculate optical flow between two frames.
    
    Args:
        old_gray: Previous frame in grayscale
        frame_gray: Current frame in grayscale
        p0: Previous points to track
        segmentation_masks: List of binary masks for segmented instruments
        frame_for_visualization: Color frame for drawing optical flow visualization
    
    Returns:
        optical_flow_data: Dictionary containing optical flow results and visualization frame
    """
    if not OPTICAL_FLOW_ENABLED or p0 is None:
        return None
    
    # Ensure p0 is in the correct format for OpenCV
    if len(p0) == 0:
        print("Warning: No points to track for optical flow")
        return None
    
    # Convert p0 to the correct format if needed
    if p0.dtype != np.float32:
        p0 = p0.astype(np.float32)
    
    # Ensure p0 is 2D with shape (N, 1, 2) for OpenCV
    if len(p0.shape) == 2 and p0.shape[1] == 2:
        p0 = p0.reshape(-1, 1, 2)
    elif len(p0.shape) == 1:
        p0 = p0.reshape(-1, 1, 2)
    
    # Define Lucas-Kanade parameters
    lk_params = dict(
        winSize=OPTICAL_FLOW_WIN_SIZE,
        maxLevel=OPTICAL_FLOW_MAX_LEVEL,
        criteria=OPTICAL_FLOW_CRITERIA
    )
    
    try:
        # Calculate optical flow
        p1, st, err = cv2.calcOpticalFlowPyrLK(old_gray, frame_gray, p0, None, **lk_params)
    except cv2.error as e:
        print(f"OpenCV error in optical flow calculation: {e}")
        print(f"p0 shape: {p0.shape}, p0 dtype: {p0.dtype}")
        print(f"old_gray shape: {old_gray.shape}, frame_gray shape: {frame_gray.shape}")
        return None
    
    if p1 is None:
        return None
    
    # Filter good points
    good_new = p1[st == 1]
    good_old = p0[st == 1]
    
    # If too many points are lost, reinitialize
    if len(good_new) < (2/3 * len(p0)):
        # Create new mask for reinitialization with segmentation exclusion
        mask = create_optical_flow_mask(frame_gray, segmentation_masks)
        
        # Find new features
        feature_params = dict(
            maxCorners=OPTICAL_FLOW_MAX_POINTS,
            qualityLevel=OPTICAL_FLOW_QUALITY_LEVEL,
            minDistance=OPTICAL_FLOW_MIN_DISTANCE,
            blockSize=OPTICAL_FLOW_BLOCK_SIZE
        )
        
        p0_new = cv2.goodFeaturesToTrack(frame_gray, mask=mask, **feature_params)
        if p0_new is not None and len(p0_new) > 0:
            p0_new = p0_new.astype(np.float32)
            good_new = p0_new
            good_old = p0_new
            print(f"Reinitialized optical flow with {len(good_new)} new points")
            
            # Reset camera motion points since we have new points
            camera_motion_points = list(range(len(good_new)))  # All points are camera motion initially
            independent_motion_points = []
        else:
            print("Warning: Could not find new features for reinitialization")
            return None
    
    # Calculate motion vectors and identify outliers
    motion_diff = good_new - good_old
    total_points = len(good_new)
    
    # Safety check: ensure motion_diff has the same length as good_new/good_old
    if len(motion_diff) != len(good_new) or len(motion_diff) != len(good_old):
        print(f"Warning: Motion diff length ({len(motion_diff)}) doesn't match good points length ({len(good_new)})")
        # Recalculate motion_diff to ensure consistency
        motion_diff = good_new - good_old
    
    # Calculate average motion (camera movement)
    avg_motion = np.mean(motion_diff, axis=0) if len(motion_diff) > 0 else np.array([0, 0])
    
    # Identify outliers (independently moving points) using motion consistency
    camera_motion_points = []
    independent_motion_points = []
    
    if len(motion_diff) > 0:
        # Calculate motion consistency for each point
        motion_consistencies = []
        for i, motion in enumerate(motion_diff):
            # Calculate how much this point's motion differs from average camera motion
            motion_deviation = np.linalg.norm(motion - avg_motion)
            motion_consistencies.append(motion_deviation)
        
        # Calculate threshold for outlier detection (using standard deviation)
        if len(motion_consistencies) > 1:
            mean_consistency = np.mean(motion_consistencies)
            std_consistency = np.std(motion_consistencies)
            outlier_threshold = mean_consistency + 1.5 * std_consistency  # 1.5 sigma rule
            
            # Classify points based on motion consistency
            for i, consistency in enumerate(motion_consistencies):
                if consistency <= outlier_threshold:
                    camera_motion_points.append(i)  # Point moves with camera
                else:
                    independent_motion_points.append(i)  # Independently moving point
        else:
            # If only one point, consider it camera motion
            camera_motion_points = [0]
    
    # Calculate camera speed using only camera motion points
    if len(camera_motion_points) > 0:
        camera_motions = []
        for i in camera_motion_points:
            if i < len(motion_diff):
                camera_motions.append(motion_diff[i])
            else:
                # Fallback: calculate motion from point positions if available
                if i < len(good_new) and i < len(good_old):
                    camera_motions.append(good_new[i] - good_old[i])
        
        if camera_motions:
            estimated_speed = np.mean([np.linalg.norm(motion) for motion in camera_motions])
            estimated_speed_x = np.mean([motion[0] for motion in camera_motions])
            estimated_speed_y = np.mean([motion[1] for motion in camera_motions])
        else:
            estimated_speed = 0
            estimated_speed_x = 0
            estimated_speed_y = 0
    else:
        estimated_speed = 0
        estimated_speed_x = 0
        estimated_speed_y = 0
    
    camera_speed = f"{estimated_speed:.2f}"
    camera_speed_x = f"{estimated_speed_x:.2f}"
    camera_speed_y = f"{estimated_speed_y:.2f}"
    
    # Create point data for all tracked points
    point_data = []
    try:
        for i, (new, old) in enumerate(zip(good_new, good_old)):
            # Ensure we have a valid motion_diff entry for this point
            if i < len(motion_diff):
                motion_mag = np.linalg.norm(motion_diff[i])
                motion_vector = motion_diff[i].tolist()
            else:
                # Fallback: calculate motion from point positions
                motion_vector = (new - old).tolist()
                motion_mag = np.linalg.norm(motion_vector)
            
            point_data.append({
                'point_id': i,
                'old_position': old.tolist(),
                'new_position': new.tolist(),
                'motion_vector': motion_vector,
                'motion_magnitude': float(motion_mag)
            })
    except Exception as e:
        print(f"Error creating point data: {e}")
        print(f"good_new shape: {good_new.shape if good_new is not None else 'None'}")
        print(f"good_old shape: {good_old.shape if good_old is not None else 'None'}")
        print(f"motion_diff shape: {motion_diff.shape if motion_diff is not None else 'None'}")
        # Return None to indicate failure
        return None
    
    # Create visualization if frame is provided
    visualization_frame = None
    if frame_for_visualization is not None:
        visualization_frame = frame_for_visualization.copy()
        
        # Draw optical flow points and motion vectors
        if good_old is not None and good_new is not None and len(good_old) > 0 and len(good_new) > 0:
            try:
                # Draw motion vectors (lines from old to new positions)
                for i, (old_pt, new_pt) in enumerate(zip(good_old, good_new)):
                    old_pt = tuple(map(int, old_pt.ravel()))
                    new_pt = tuple(map(int, new_pt.ravel()))
                    
                    # Determine colors based on point classification
                    if i in camera_motion_points:
                        # Camera motion points (green)
                        line_color = (0, 255, 0)  # Green for camera motion
                        point_color = (0, 0, 255)  # Red for current positions
                    else:
                        # Independently moving points (blue)
                        line_color = (255, 0, 0)  # Blue for independent motion
                        point_color = (255, 255, 0)  # Cyan for current positions
                    
                    # Draw line from old to new position
                    cv2.line(visualization_frame, old_pt, new_pt, line_color, 2)
                    
                    # Draw circle at new position
                    cv2.circle(visualization_frame, new_pt, 3, point_color, -1)
                    
                    # Draw small circle at old position
                    cv2.circle(visualization_frame, old_pt, 1, (255, 255, 255), -1)
            except Exception as e:
                print(f"Error in optical flow visualization: {e}")
                print(f"camera_motion_points: {camera_motion_points}")
                print(f"good_old length: {len(good_old) if good_old is not None else 'None'}")
                print(f"good_new length: {len(good_new) if good_new is not None else 'None'}")
        
        # Add text showing number of tracked points and camera speed
        cv2.putText(visualization_frame, f'Optical Flow Points: {len(good_new)}', 
                   (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        cv2.putText(visualization_frame, f'Camera Speed: {camera_speed}', 
                   (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        cv2.putText(visualization_frame, f'Camera Motion Points: {len(camera_motion_points)}/{total_points}', 
                   (10, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    
    return {
        'total_points': total_points,
        'camera_speed': camera_speed,
        'camera_speed_x': camera_speed_x,
        'camera_speed_y': camera_speed_y,
        'estimated_speed': estimated_speed,
        'estimated_speed_x': estimated_speed_x,
        'estimated_speed_y': estimated_speed_y,
        'avg_motion': avg_motion.tolist(),
        'point_data': point_data,
        'good_new': good_new.tolist() if good_new is not None else None,
        'visualization_frame': visualization_frame
    }


def check_existing_progress(optical_flow_file, segmentation_file, total_frames):
    """
    Check existing progress by examining optical flow and segmentation files.
    Returns the last processed frame index and whether to resume.
    
    Args:
        optical_flow_file: Path to optical flow JSON file
        segmentation_file: Path to segmentation JSON file  
        total_frames: Total number of frames in the video
        
    Returns:
        tuple: (last_processed_frame, should_resume, progress_percentage)
    """
    last_optical_flow_frame = -1
    last_segmentation_frame = -1
    
    # Check optical flow progress
    if os.path.exists(optical_flow_file):
        try:
            optical_flow_data, was_repaired = validate_and_repair_json_file(optical_flow_file)
            if was_repaired:
                print(f"Repaired corrupted optical flow file during progress check")
            if optical_flow_data:
                last_optical_flow_frame = max(entry['frame_idx'] for entry in optical_flow_data)
                print(f"Found existing optical flow data: {len(optical_flow_data)} entries, last frame: {last_optical_flow_frame}")
        except Exception as e:
            print(f"Warning: Could not read optical flow file {optical_flow_file}: {e}")
    
    # Check segmentation progress
    if os.path.exists(segmentation_file):
        try:
            segmentation_data, was_repaired = validate_and_repair_json_file(segmentation_file)
            if was_repaired:
                print(f"Repaired corrupted segmentation file during progress check")
            if segmentation_data:
                last_segmentation_frame = max(entry['frame_idx'] for entry in segmentation_data)
                # Count frames with actual detections vs empty records
                frames_with_detections = sum(1 for entry in segmentation_data if entry.get('object_id') != 'no_detections')
                frames_with_no_detections = sum(1 for entry in segmentation_data if entry.get('object_id') == 'no_detections')
                print(f"Found existing segmentation data: {len(segmentation_data)} entries, last frame: {last_segmentation_frame}")
                print(f"  - Frames with detections: {frames_with_detections}")
                print(f"  - Frames with no detections: {frames_with_no_detections}")
        except Exception as e:
            print(f"Warning: Could not read segmentation file {segmentation_file}: {e}")
    
    # Determine the last processed frame (minimum of both to ensure consistency)
    last_processed_frame = min(last_optical_flow_frame, last_segmentation_frame) if min(last_optical_flow_frame, last_segmentation_frame) >= 0 else max(last_optical_flow_frame, last_segmentation_frame)
    
    # Calculate progress percentage
    progress_percentage = (last_processed_frame / total_frames * 100) if total_frames > 0 else 0
    
    # Determine if we should resume or if video is already complete
    should_resume = last_processed_frame >= 0 and last_processed_frame < total_frames - 1
    is_complete = last_processed_frame >= total_frames - 1 and last_processed_frame >= 0
    
    if should_resume:
        print(f"RESUME DETECTED: Last processed frame: {last_processed_frame}/{total_frames-1} ({progress_percentage:.1f}%)")
        print(f"Will resume from chunk starting at frame: {((last_processed_frame // CHUNK_SIZE) + 1) * CHUNK_SIZE}")
    elif is_complete:
        print(f"VIDEO ALREADY COMPLETE: Last processed frame: {last_processed_frame}/{total_frames-1} ({progress_percentage:.1f}%)")
        print("Skipping this video - processing already complete.")
    else:
        print(f"No existing progress found. Starting from beginning.")
    
    return last_processed_frame, should_resume, progress_percentage, is_complete

def get_resume_frame_index(last_processed_frame):
    """
    Calculate the frame index to resume from based on chunk boundaries.
    
    Args:
        last_processed_frame: Last successfully processed frame
        
    Returns:
        int: Frame index to resume from (start of next chunk)
    """
    if last_processed_frame < 0:
        return 0
    
    # Find the next chunk boundary
    next_chunk_start = ((last_processed_frame // CHUNK_SIZE) + 1) * CHUNK_SIZE
    return next_chunk_start


def get_next_video_filename(base_path, should_resume):
    """
    Generate the next available video filename with suffix when resuming.
    
    Args:
        base_path: Base video path (e.g., "/path/to/clip_id_segmented.mp4")
        should_resume: Whether we're resuming from existing progress
        
    Returns:
        str: The final video path to use
    """
    if not should_resume or not os.path.exists(base_path):
        return base_path
    
    # Extract directory, base name, and extension
    directory = os.path.dirname(base_path)
    filename = os.path.basename(base_path)
    name, ext = os.path.splitext(filename)
    
    # Find the next available suffix
    suffix = 1
    while True:
        new_filename = f"{name}_part{suffix}{ext}"
        new_path = os.path.join(directory, new_filename)
        if not os.path.exists(new_path):
            print(f"Resuming video: Creating new video file with suffix: {new_filename}")
            return new_path
        suffix += 1
        
        # Safety check to prevent infinite loop
        if suffix > 100:
            print(f"Warning: Too many video parts found, using timestamp suffix")
            import time
            timestamp = int(time.time())
            new_filename = f"{name}_part{timestamp}{ext}"
            new_path = os.path.join(directory, new_filename)
            return new_path

def validate_progress_consistency(optical_flow_file, segmentation_file):
    """
    Validate that optical flow and segmentation progress are consistent.
    
    Args:
        optical_flow_file: Path to optical flow JSON file
        segmentation_file: Path to segmentation JSON file
        
    Returns:
        bool: True if progress is consistent, False otherwise
    """
    try:
        # Check optical flow file
        optical_flow_frames = set()
        if os.path.exists(optical_flow_file):
            with open(optical_flow_file, 'r') as f:
                optical_flow_data = json.load(f)
            optical_flow_frames = set(entry['frame_idx'] for entry in optical_flow_data)
        
        # Check segmentation file
        segmentation_frames = set()
        if os.path.exists(segmentation_file):
            with open(segmentation_file, 'r') as f:
                segmentation_data = json.load(f)
            segmentation_frames = set(entry['frame_idx'] for entry in segmentation_data)
        
        # Check for significant gaps (more than 2 chunks difference)
        if optical_flow_frames and segmentation_frames:
            max_optical_flow = max(optical_flow_frames)
            max_segmentation = max(segmentation_frames)
            gap = abs(max_optical_flow - max_segmentation)
            
            if gap > CHUNK_SIZE * 2:
                print(f"WARNING: Large gap detected between optical flow ({max_optical_flow}) and segmentation ({max_segmentation}) progress")
                return False
        
        print(f"Progress validation: Optical flow frames: {len(optical_flow_frames)}, Segmentation frames: {len(segmentation_frames)}")
        return True
        
    except Exception as e:
        print(f"Error validating progress consistency: {e}")
        return False

def save_optical_flow_data(optical_flow_data, output_file, append_mode=False):
    """
    Save optical flow data to JSON file.
    
    Args:
        optical_flow_data: Data to save
        output_file: Output file path
        append_mode: If True, append to existing file; if False, overwrite
    """
    if not OPTICAL_FLOW_ENABLED:
        return
    
    print(f"Saving optical flow data to {output_file}...")
    try:
        if append_mode and os.path.exists(output_file):
            # Validate and repair existing data before appending
            existing_data, was_repaired = validate_and_repair_json_file(output_file)
            if was_repaired:
                print(f"Repaired corrupted optical flow file, continuing with {len(existing_data)} valid entries")
            all_data = existing_data + optical_flow_data
        else:
            all_data = optical_flow_data
        
        # Write to a temporary file first, then rename to avoid corruption
        temp_file = output_file + '.tmp'
        with open(temp_file, 'w') as f:
            json.dump(all_data, f, indent=2, default=str)
        
        # Atomic rename to avoid corruption
        if os.path.exists(output_file):
            os.remove(output_file)
        os.rename(temp_file, output_file)
        
        print(f"Successfully saved {len(optical_flow_data)} new entries to {output_file} (total: {len(all_data)} entries)")
    except Exception as e:
        print(f"Error saving optical flow data: {e}")
        # Check for disk space error
        if "No space left on device" in str(e) or "errno 28" in str(e).lower():
            print("CRITICAL ERROR: No space left on device - stopping processing")
            global disk_space_error_occurred
            disk_space_error_occurred = True
        # Clean up temporary file if it exists
        temp_file = output_file + '.tmp'
        if os.path.exists(temp_file):
            try:
                os.remove(temp_file)
            except:
                pass

def find_optimal_frames_for_sam2_from_detections(chunk_frames, all_frame_detections):
    """
    Analyze stored detections to find the optimal frame(s) that contain all instruments.
    Returns a list of frame indices and their detections that should be fed to SAM2.
    """
    print(f"Analyzing {len(chunk_frames)} frames to find optimal SAM2 input frames...")
    
    # Collect all unique class IDs from all frames
    all_detections = []
    for detections in all_frame_detections:
        for bbox, conf, cls_id in detections:
            if isinstance(cls_id, list):
                all_detections.extend(cls_id)
            else:
                all_detections.append(cls_id)
    
    # Get unique class IDs that appear in the entire chunk
    unique_classes_in_chunk = list(set(all_detections))
    print(f"Found {len(unique_classes_in_chunk)} unique instrument classes in chunk: {unique_classes_in_chunk}")
    
    # Find frames that contain the most instruments
    frame_scores = []
    for chunk_frame_idx, detections in enumerate(all_frame_detections):
        frame_classes = []
        for bbox, conf, cls_id in detections:
            if isinstance(cls_id, list):
                frame_classes.extend(cls_id)
            else:
                frame_classes.append(cls_id)
        
        unique_frame_classes = list(set(frame_classes))
        coverage_score = len(unique_frame_classes) / len(unique_classes_in_chunk) if unique_classes_in_chunk else 0
        
        frame_scores.append({
            'frame_idx': chunk_frame_idx,
            'detections': detections,
            'classes': unique_frame_classes,
            'coverage_score': coverage_score,
            'num_detections': len(detections)
        })
    
    # Sort frames by coverage score (descending)
    frame_scores.sort(key=lambda x: x['coverage_score'], reverse=True)
    
    # Select optimal frames for SAM2
    optimal_frames = []
    covered_classes = set()
    
    # First, try to find frames that cover all instruments
    for frame_score in frame_scores:
        if frame_score['coverage_score'] == 1.0:  # Perfect coverage
            optimal_frames.append(frame_score)
            covered_classes.update(frame_score['classes'])
            print(f"Found perfect coverage frame {frame_score['frame_idx']} with {len(frame_score['classes'])} instruments")
            break
    
    # If no single frame covers all instruments, select multiple frames
    if not optimal_frames:
        print("No single frame covers all instruments, selecting multiple frames...")
        
        for frame_score in frame_scores:
            if frame_score['coverage_score'] > 0:  # Frame has some instruments
                # Check if this frame adds new instruments
                new_classes = set(frame_score['classes']) - covered_classes
                if new_classes:
                    optimal_frames.append(frame_score)
                    covered_classes.update(frame_score['classes'])
                    print(f"Added frame {frame_score['frame_idx']} with coverage {frame_score['coverage_score']:.2f}, "
                          f"adds {len(new_classes)} new instruments")
                
                # If we've covered all instruments, stop
                if len(covered_classes) == len(unique_classes_in_chunk):
                    break
    
    # If still no frames selected, take the best frame
    if not optimal_frames and frame_scores:
        optimal_frames = [frame_scores[0]]
        print(f"No optimal combination found, using best frame {frame_scores[0]['frame_idx']} "
              f"with coverage {frame_scores[0]['coverage_score']:.2f}")
    
    print(f"Selected {len(optimal_frames)} optimal frames for SAM2 processing")
    for frame_info in optimal_frames:
        print(f"  Frame {frame_info['frame_idx']}: {len(frame_info['classes'])} instruments, "
              f"coverage {frame_info['coverage_score']:.2f}")
    
    return optimal_frames

def track_objects_across_chunk_from_detections(chunk_frames, all_frame_detections):
    """
    Track objects across all frames in the chunk using stored detections.
    Returns tracking information for visualization.
    """
    print("Tracking objects across chunk frames...")
    
    object_tracks = {}
    next_object_id = 1
    
    for chunk_frame_idx, detections in enumerate(all_frame_detections):
        # Track objects
        tracked_detections = []
        
        # If no previous tracks, create new ones
        if not object_tracks:
            for bbox, conf, cls_id in detections:
                obj_id = next_object_id
                next_object_id += 1
                
                # Handle both single class_id and list of class_ids from merged detections
                if isinstance(cls_id, list):
                    track_class_id = cls_id[0]
                else:
                    track_class_id = cls_id
                
                object_tracks[obj_id] = {
                    'bbox': bbox,
                    'class_id': track_class_id,
                    'last_seen': chunk_frame_idx,
                    'history': deque(maxlen=10)
                }
                object_tracks[obj_id]['history'].append((chunk_frame_idx, bbox))
                tracked_detections.append((bbox, conf, track_class_id, obj_id))
        else:
            # Match current detections with existing tracks
            used_track_ids = set()

            for bbox, conf, cls_id in detections:
                best_iou = 0.0
                best_track_id = None

                # Handle both single class_id and list of class_ids from merged detections
                if isinstance(cls_id, list):
                    track_class_id = cls_id[0]
                else:
                    track_class_id = cls_id

                # Find best matching track
                for track_id, track_info in object_tracks.items():
                    if track_info['class_id'] != track_class_id:
                        continue

                    # Calculate IoU
                    x1_max = max(bbox[0], track_info['bbox'][0])
                    y1_max = max(bbox[1], track_info['bbox'][1])
                    x2_min = min(bbox[2], track_info['bbox'][2])
                    y2_min = min(bbox[3], track_info['bbox'][3])

                    if x2_min <= x1_max or y2_min <= y1_max:
                        iou = 0.0
                    else:
                        intersection = (x2_min - x1_max) * (y2_min - y1_max)
                        area1 = (bbox[2] - bbox[0]) * (bbox[3] - bbox[1])
                        area2 = (track_info['bbox'][2] - track_info['bbox'][0]) * (
                                    track_info['bbox'][3] - track_info['bbox'][1])
                        union = area1 + area2 - intersection
                        iou = intersection / union if union > 0 else 0.0

                    if iou > best_iou and iou > 0.3 and track_id not in used_track_ids:
                        best_iou = iou
                        best_track_id = track_id

                if best_track_id is not None:
                    # Update existing track
                    used_track_ids.add(best_track_id)
                    object_tracks[best_track_id]['bbox'] = bbox
                    object_tracks[best_track_id]['last_seen'] = chunk_frame_idx
                    object_tracks[best_track_id]['history'].append((chunk_frame_idx, bbox))
                    tracked_detections.append((bbox, conf, track_class_id, best_track_id))
                else:
                    # Create new track
                    obj_id = next_object_id
                    next_object_id += 1
                    object_tracks[obj_id] = {
                        'bbox': bbox,
                        'class_id': track_class_id,
                        'last_seen': chunk_frame_idx,
                        'history': deque(maxlen=10)
                    }
                    object_tracks[obj_id]['history'].append((chunk_frame_idx, bbox))
                    tracked_detections.append((bbox, conf, track_class_id, obj_id))
        
        # Remove old tracks
        to_remove = []
        for track_id, track_info in object_tracks.items():
            if chunk_frame_idx - track_info['last_seen'] > 30:  # Remove if not seen for 30 frames
                to_remove.append(track_id)

        for track_id in to_remove:
            del object_tracks[track_id]
    
    return object_tracks

def process_single_video(input_video_path, output_video_path, segmentation_json_path, video_id, clip_id, video_output_dir):
    """
    Process a single video with the given input and output paths.
    """
    print(f"\n{'='*80}")
    print(f"Processing video: {input_video_path}")
    print(f"Video ID: {video_id}")
    print(f"Clip ID: {clip_id}")
    print(f"Output video: {output_video_path}")
    print(f"Segmentation JSON: {segmentation_json_path}")
    print(f"Output directory: {video_output_dir}")
    print(f"{'='*80}")
    
    # Open video
    cap = cv2.VideoCapture(input_video_path)
    if not cap.isOpened():
        print(f"ERROR: Could not open video: {input_video_path}")
        return False
    
    # Get video properties
    fps = int(cap.get(cv2.CAP_PROP_FPS))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    
    print(f"Video properties: {width}x{height}, {fps} FPS, {total_frames} frames")
    
    # Create output video writer (only if SAVE_VIDEOS is True)
    out = None
    if SAVE_VIDEOS:
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(output_video_path, fourcc, fps, (width, height))
        print(f"Video saving enabled - output will be saved to: {output_video_path}")
    else:
        print(f"Video saving disabled - only segmentation data will be saved to: {segmentation_json_path}")
    
    # Initialize optical flow tracking
    p0 = None
    old_gray = None
    original_count = 0
    
    if OPTICAL_FLOW_ENABLED:
        print("Optical flow tracking enabled - will initialize after segmentation")
    
    # Check for existing progress and determine resume point
    optical_flow_output_path = os.path.join(video_output_dir, f"{clip_id}_optical_flow.json")
    
    if RESUME_PROCESSING:
        last_processed_frame, should_resume, progress_percentage, is_complete = check_existing_progress(
            optical_flow_output_path, segmentation_json_path, total_frames
        )
        
        # Check if video is already complete - if so, skip processing entirely
        if is_complete:
            print(f"SKIPPING VIDEO: {video_id}/{clip_id} - already completely processed")
            cap.release()
            return True  # Return success since video is already done
        
        # Calculate starting frame index
        if should_resume:
            frame_idx = get_resume_frame_index(last_processed_frame)
            print(f"RESUMING: Starting from frame {frame_idx} (chunk boundary)")
            
            # Seek video to the resume point
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
            print(f"Video seeked to frame {frame_idx}")
        else:
            frame_idx = 0
            print("STARTING FRESH: No existing progress found")
    else:
        frame_idx = 0
        should_resume = False
        print("STARTING FRESH: RESUME_PROCESSING is disabled")
        
        # Clean up existing files if starting fresh
        if os.path.exists(optical_flow_output_path):
            os.remove(optical_flow_output_path)
            print(f"Deleted existing optical flow file: {optical_flow_output_path}")
        if os.path.exists(segmentation_json_path):
            os.remove(segmentation_json_path)
            print(f"Deleted existing segmentation file: {segmentation_json_path}")
    
    # Generate appropriate video output path (with suffix if resuming)
    if SAVE_VIDEOS and output_video_path is not None:
        output_video_path = get_next_video_filename(output_video_path, should_resume)

    # Create temporary directory
    with tempfile.TemporaryDirectory() as temp_dir:
        chunk_segmentation_data = []  # Store segmentation data for current chunk only

        while True:
            # Timing: Start of chunk
            chunk_start_time = time.time()

             # Read chunk of frames
            t_read_start = time.time()
            # Read chunk of frames
            frames = []
            chunk_start = frame_idx

            for _ in range(CHUNK_SIZE):
                ret, frame = cap.read()
                if not ret:
                    break
                frames.append(frame)
                frame_idx += 1
            
            t_read_end = time.time()

            if not frames:
                break

            chunk_start_time = time.time()
            print(f"\nProcessing chunk: frames {chunk_start} to {frame_idx - 1} ({len(frames)} frames)")

            # Step 1: Run YOLO once on all frames and store results
            print("Running YOLO detection on all frames in chunk...")
            t_yolo_start = time.time()
            all_frame_detections = []
            
            for chunk_frame_idx, frame in enumerate(frames):
                # Run YOLO detection
                results = yolo_model(frame, verbose=False)
                
                # Extract detections
                detections = []
                if len(results) > 0 and results[0].boxes is not None:
                    boxes = results[0].boxes.xyxy.cpu().numpy()
                    confidences = results[0].boxes.conf.cpu().numpy()
                    class_ids = results[0].boxes.cls.cpu().numpy().astype(int)

                    for box, conf, cls_id in zip(boxes, confidences, class_ids):
                        if conf > 0.5:  # Confidence threshold
                            detections.append((box, conf, cls_id))
                
                # Merge overlapping bounding boxes
                detections = merge_overlapping_bboxes(detections, overlap_threshold=0.75)
                all_frame_detections.append(detections)
            t_yolo_end = time.time()
            
            # Step 2: Find optimal frames for SAM2 processing using stored detections
            t_optimal_start = time.time()
            optimal_frames_info = find_optimal_frames_for_sam2_from_detections(frames, all_frame_detections)
            t_optimal_end = time.time()
            
            # Step 3: Track objects across the entire chunk using stored detections - possibly redundant if tracker is implemented.
            t_track_start = time.time()
            object_tracks = track_objects_across_chunk_from_detections(frames, all_frame_detections)
            t_track_end = time.time()

            # Step 4: Prepare SAM2 processing with optimal frames
            t_sam2_prep_start = time.time()
            chunk_temp_dir = os.path.join(temp_dir, f"chunk_{chunk_start}")
            os.makedirs(chunk_temp_dir, exist_ok=True)

            # Save all frames for SAM2 (we'll use optimal frames for prompts)
            frame_paths = []
            for i, frame in enumerate(frames):
                frame_path = os.path.join(chunk_temp_dir, f"{i:06d}.jpg")
                cv2.imwrite(frame_path, frame)
                frame_paths.append(frame_path)

            # Note: SAM2 initialization moved to optimal frame processing loop to avoid redundant frame loading
            t_sam2_prep_end = time.time()
            
            # Step 5: Process each optimal frame separately and apply segmentation independently
            t_sam2_seg_start = time.time()
            print("Processing optimal frames separately and applying segmentation independently...")
            all_video_segments = []  # Store segments from each optimal frame separately
            segmented_classes = set()  # Track which instrument classes have already been segmented
            original_instrument_names = {}  # Map SAM2 obj_id to original instrument names from initialization
            
            # Process each optimal frame separately
            for optimal_frame_info in optimal_frames_info:
                chunk_frame_idx = optimal_frame_info['frame_idx']
                detections = optimal_frame_info['detections']
                
                print(f"\nProcessing optimal frame {chunk_frame_idx} with {len(detections)} detections")
                
                # Reinitialize SAM2 for each optimal frame to avoid dtype conflicts
                print(f"Reinitializing SAM2 for frame {chunk_frame_idx}...")
                inference_state = sam2_predictor.init_state(video_path=chunk_temp_dir)
                
                # Add prompts for this frame - only for new instrument classes
                obj_id = 1  # Start with obj_id 1 for each frame
                new_detections = []  # Store detections for new instrument classes only
                
                for bbox, conf, cls_id in detections:
                    # Handle both single class_id and list of class_ids from merged detections
                    if isinstance(cls_id, list):
                        track_class_id = cls_id[0]
                    else:
                        track_class_id = cls_id
                    
                    # Check if this instrument class has already been segmented
                    if track_class_id in segmented_classes:
                        print(f"Skipping class {track_class_id} - already segmented in previous optimal frame")
                        continue
                    
                    # This is a new instrument class, add it for segmentation
                    new_detections.append((bbox, conf, cls_id))
                    segmented_classes.add(track_class_id)
                    print(f"Adding new object {obj_id} (class {track_class_id}) with bbox {bbox} at frame {chunk_frame_idx}")
                    
                    # Store original instrument name for this obj_id
                    original_instrument_name = yolo_model.names[track_class_id] if track_class_id in yolo_model.names else f"Unknown_{track_class_id}"
                    original_instrument_names[obj_id] = original_instrument_name
                    
                    try:
                        bbox_array = np.array([bbox], dtype=np.float32)
                        
                        _, out_obj_ids, out_mask_logits = sam2_predictor.add_new_points_or_box(
                            inference_state=inference_state,
                            frame_idx=chunk_frame_idx,
                            obj_id=obj_id,
                            box=bbox_array
                        )
                        obj_id += 1
                    except Exception as e:
                        if "already exists" in str(e) or "duplicate" in str(e).lower():
                            print(f"Object {obj_id} already exists in SAM2 state, skipping...")
                            obj_id += 1
                        else:
                            print(f"Error adding object {obj_id}: {e}")
                            continue
                
                print(f"Frame {chunk_frame_idx}: Added {len(new_detections)} new instrument classes out of {len(detections)} total detections")
                
                # After adding prompts for this frame, run SAM2 propagation
                print(f"Running SAM2 propagation after adding frame {chunk_frame_idx}...")
                frame_segments = {}  # Store segments for this frame only
                try:
                    # Forward propagation (from optimal frame to end of chunk)
                    with torch.autocast(device_type='cuda'):
                        for out_frame_idx, out_obj_ids, out_mask_logits in sam2_predictor.propagate_in_video(inference_state):
                            frame_segments[out_frame_idx] = {
                                'obj_ids': out_obj_ids,
                                'masks': out_mask_logits,
                                'direction': 'forward'
                            }
                        
                    # Backward propagation: Create reversed video and run SAM2
                    if chunk_frame_idx > 0:  # Only if optimal frame is not the first frame
                        print(f"Creating reversed video for backward propagation from frame {chunk_frame_idx} to 0...")
                        
                        # Create reversed video directory
                        reversed_chunk_dir = os.path.join(temp_dir, f"reversed_chunk_{chunk_start}_{chunk_frame_idx}")
                        os.makedirs(reversed_chunk_dir, exist_ok=True)
                        
                        # Save frames in reverse order (from optimal frame back to 0)
                        for i in range(chunk_frame_idx, -1, -1):
                            reversed_idx = chunk_frame_idx - i
                            frame_path = os.path.join(reversed_chunk_dir, f"{reversed_idx:06d}.jpg")
                            cv2.imwrite(frame_path, frames[i])
                        
                        # Initialize SAM2 with reversed video
                        reversed_inference_state = sam2_predictor.init_state(video_path=reversed_chunk_dir)
                        
                        # Determine which detections to use for backward propagation
                        if len(segmented_classes) == len(new_detections):
                            # This is the first optimal frame - use all detections for backward propagation
                            backward_detections = detections
                            print(f"First optimal frame: Using all {len(detections)} detections for backward propagation")
                        else:
                            # This is a subsequent optimal frame - use only new detections for backward propagation
                            backward_detections = new_detections
                            print(f"Subsequent optimal frame: Using only {len(new_detections)} new detections for backward propagation")
                        
                        # Add prompts at frame 0 of reversed video (which is the optimal frame)
                        obj_id = 1
                        for bbox, conf, cls_id in backward_detections:
                            if isinstance(cls_id, list):
                                track_class_id = cls_id[0]
                            else:
                                track_class_id = cls_id
                            
                            try:
                                bbox_array = np.array([bbox], dtype=np.float32)
                                print(f"Adding object {obj_id} (class {track_class_id}) for backward propagation")
                                
                                _, out_obj_ids, out_mask_logits = sam2_predictor.add_new_points_or_box(
                                    inference_state=reversed_inference_state,
                                    frame_idx=0,  # Frame 0 in reversed video is the optimal frame
                                    obj_id=obj_id,
                                    box=bbox_array
                                )
                                obj_id += 1
                            except Exception as e:
                                print(f"Error adding object {obj_id} for backward propagation: {e}")
                                continue
                        
                        # Propagate through reversed video
                        with torch.autocast(device_type='cuda'):
                            for out_frame_idx, out_obj_ids, out_mask_logits in sam2_predictor.propagate_in_video(reversed_inference_state):
                                # Convert reversed frame index back to original frame index
                                original_frame_idx = chunk_frame_idx - out_frame_idx
                                if original_frame_idx >= 0:
                                    frame_segments[original_frame_idx] = {
                                        'obj_ids': out_obj_ids,
                                        'masks': out_mask_logits,
                                        'direction': 'backward'
                                    }
                        
                        # Clean up reversed video directory
                        shutil.rmtree(reversed_chunk_dir, ignore_errors=True)
                    
                    # Store this frame's segments separately
                    all_video_segments.append(frame_segments)
                    print(f"Successfully processed frame {chunk_frame_idx} with {len(frame_segments)} segmented frames")
                    
                    # Collect segmentation data for JSON output
                    for out_frame_idx, frame_data in frame_segments.items():
                        global_frame_idx = chunk_start + out_frame_idx
                        
                        # Get direction from frame_data
                        direction = frame_data.get('direction', 'unknown')
                        
                        # Get current frame's YOLO detections (not optimal frame's detections)
                        current_frame_detections = all_frame_detections[out_frame_idx]
                        
                        # Create a mapping from SAM2 object IDs to detection info using IoU-based matching
                        obj_id_to_detection = {}
                        
                        # Helper function to calculate IoU between two bounding boxes
                        def calculate_iou(bbox1, bbox2):
                            x1_max = max(bbox1[0], bbox2[0])
                            y1_max = max(bbox1[1], bbox2[1])
                            x2_min = min(bbox1[2], bbox2[2])
                            y2_min = min(bbox1[3], bbox2[3])
                            
                            if x2_min <= x1_max or y2_min <= y1_max:
                                return 0.0
                            
                            intersection = (x2_min - x1_max) * (y2_min - y1_max)
                            area1 = (bbox1[2] - bbox1[0]) * (bbox1[3] - bbox1[1])
                            area2 = (bbox2[2] - bbox2[0]) * (bbox2[3] - bbox2[1])
                            union = area1 + area2 - intersection
                            
                            return intersection / union if union > 0 else 0.0
                        
                        # For each SAM2 object, find the best matching YOLO detection
                        for obj_id, mask in zip(frame_data['obj_ids'], frame_data['masks']):
                            # Calculate mask bounding box for IoU comparison
                            if hasattr(mask, 'cpu'):
                                mask_np = mask.cpu().numpy()
                            else:
                                mask_np = mask
                            
                            if len(mask_np.shape) > 2:
                                mask_np = mask_np[0]
                            
                            mask_binary = (mask_np > 0.0).astype(np.uint8)
                            mask_area = np.sum(mask_binary)
                            
                            if mask_area > 0:
                                # Find bounding box of mask
                                rows = np.any(mask_binary, axis=1)
                                cols = np.any(mask_binary, axis=0)
                                if np.any(rows) and np.any(cols):
                                    row_indices = np.where(rows)[0]
                                    col_indices = np.where(cols)[0]
                                    
                                    if len(row_indices) == 1:
                                        rmin = rmax = row_indices[0]
                                    else:
                                        rmin, rmax = row_indices[0], row_indices[-1]
                                    
                                    if len(col_indices) == 1:
                                        cmin = cmax = col_indices[0]
                                    else:
                                        cmin, cmax = col_indices[0], col_indices[-1]
                                    
                                    mask_bbox = [int(cmin), int(rmin), int(cmax), int(rmax)]
                                    
                                    # Find best matching YOLO detection using IoU
                                    best_iou = 0.0
                                    best_detection = None
                                    
                                    for bbox, conf, cls_id in current_frame_detections:
                                        if isinstance(cls_id, list):
                                            track_class_id = cls_id[0]
                                        else:
                                            track_class_id = cls_id
                                        
                                        # Calculate IoU between mask bbox and YOLO detection bbox
                                        iou = calculate_iou(mask_bbox, bbox.tolist() if hasattr(bbox, 'tolist') else list(bbox))
                                        
                                        if iou > best_iou and iou > 0.3:  # IoU threshold for matching
                                            best_iou = iou
                                            best_detection = (bbox, conf, cls_id)
                                    
                                    # If we found a good match, store the detection info
                                    if best_detection is not None:
                                        bbox, conf, cls_id = best_detection
                                        if isinstance(cls_id, list):
                                            track_class_id = cls_id[0]
                                        else:
                                            track_class_id = cls_id
                                        
                                        instrument_name = yolo_model.names[track_class_id] if track_class_id in yolo_model.names else f"Unknown_{track_class_id}"
                                        
                                        obj_id_to_detection[obj_id] = {
                                            'bbox': bbox.tolist() if hasattr(bbox, 'tolist') else list(bbox),
                                            'confidence': float(conf),
                                            'class_id': int(track_class_id),
                                            'instrument_name': instrument_name,
                                            'iou': best_iou  # Store IoU for debugging
                                        }
                        
                        for obj_id, mask in zip(frame_data['obj_ids'], frame_data['masks']):
                            # Get detection info using the mapping
                            detection_info = obj_id_to_detection.get(obj_id)
                            
                            # If no detection info found for this obj_id, use None (this is expected behavior)
                            # SAM2 can propagate masks to frames where YOLO doesn't detect objects
                            if detection_info is None:
                                detection_info = None  # No YOLO detection for this frame - use mask-only data
                            
                            # Convert mask to binary and get mask properties
                            if hasattr(mask, 'cpu'):
                                mask_np = mask.cpu().numpy()
                            else:
                                mask_np = mask
                            
                            if len(mask_np.shape) > 2:
                                mask_np = mask_np[0]
                            
                            mask_binary = (mask_np > 0.0).astype(np.uint8)
                            
                            # Resize mask to match video frame resolution for consistency with visualization
                            if mask_binary.shape != frames[0].shape[:2]:
                                mask_binary = cv2.resize(mask_binary, (frames[0].shape[1], frames[0].shape[0]),
                                                         interpolation=cv2.INTER_NEAREST)
                            
                            # Calculate mask properties on the resized mask (same as visualization)
                            mask_area = np.sum(mask_binary)
                            mask_bbox = None
                            if mask_area > 0:
                                # Find bounding box of mask
                                rows = np.any(mask_binary, axis=1)
                                cols = np.any(mask_binary, axis=0)
                                if np.any(rows) and np.any(cols):
                                    # Get row indices
                                    row_indices = np.where(rows)[0]
                                    col_indices = np.where(cols)[0]
                                    
                                    # Handle single row/column case
                                    if len(row_indices) == 1:
                                        rmin = rmax = row_indices[0]
                                    else:
                                        rmin, rmax = row_indices[0], row_indices[-1]
                                    
                                    if len(col_indices) == 1:
                                        cmin = cmax = col_indices[0]
                                    else:
                                        cmin, cmax = col_indices[0], col_indices[-1]
                                    
                                    mask_bbox = [int(cmin), int(rmin), int(cmax), int(rmax)]
                            
                            # Get instrument name for this object (current frame detection)
                            instrument_name = detection_info['instrument_name'] if detection_info else f"Unknown_{obj_id}"
                            
                            # Get original instrument name from initialization (if available)
                            original_instrument_name = original_instrument_names.get(obj_id, None)
                            
                            # Create unique object ID combining SAM2's internal obj_id with instrument name
                            # This allows differentiation between multiple instances of the same instrument type
                            unique_object_id = f"{instrument_name}_{obj_id}"
                            
                            # Calculate chunk range (start and end frames of this chunk in global coordinates)
                            chunk_range = [chunk_start, chunk_start + len(frames) - 1]
                            
                            # Calculate global optimal frame index
                            global_optimal_frame_idx = chunk_start + chunk_frame_idx
                            
                            segmentation_entry = {
                                'frame_idx': int(global_frame_idx),  # Frame number in the overall video
                                'chunk_frame_idx': int(out_frame_idx),  # Frame number within the chunk
                                'chunk_range': chunk_range,
                                'sam2_optimal_frame_idx': int(global_optimal_frame_idx),
                                'direction': direction,  # 'forward' or 'backward' based on propagation direction
                                'object_id': unique_object_id,  # Now includes SAM2's internal obj_id for uniqueness
                                'sam2_internal_obj_id': int(obj_id),  # SAM2's internal object ID
                                'instrument_name': instrument_name,  # Instrument type name (current frame detection)
                                'original_instrument_name': original_instrument_name,  # Original instrument name from initialization
                                'detection_info': detection_info,
                                'mask_area': int(mask_area),
                                'mask_bbox': mask_bbox,
                                'mask_shape': list(mask_binary.shape),
                                'mask_data': encode_mask_data(mask_binary) # Store mask data
                            }
                            chunk_segmentation_data.append(segmentation_entry)
                            
                except Exception as e:
                    print(f"Error in SAM2 propagation after frame {chunk_frame_idx}: {e}")
                    print("Continuing with next frame...")
                    # Add empty segments for this frame to maintain indexing
                    all_video_segments.append({})
            t_sam2_seg_end = time.time()

            # Step 6: Visualization and mask blending
            t_vis_start = time.time()
            processed_frames = []
            
            for chunk_frame_idx, frame in enumerate(frames):
                global_frame_idx = chunk_start + chunk_frame_idx
                
                # Use stored detections instead of running YOLO again
                detections = all_frame_detections[chunk_frame_idx]
                
                # Match detections with tracked objects
                tracked_detections = []
                for bbox, conf, cls_id in detections:
                    best_iou = 0.0
                    best_track_id = None
                    
                    if isinstance(cls_id, list):
                        track_class_id = cls_id[0]
                    else:
                        track_class_id = cls_id
                    
                    for track_id, track_info in object_tracks.items():
                        if track_info['class_id'] != track_class_id:
                            continue
                        
                        # Calculate IoU
                        x1_max = max(bbox[0], track_info['bbox'][0])
                        y1_max = max(bbox[1], track_info['bbox'][1])
                        x2_min = min(bbox[2], track_info['bbox'][2])
                        y2_min = min(bbox[3], track_info['bbox'][3])

                        if x2_min <= x1_max or y2_min <= y1_max:
                            iou = 0.0
                        else:
                            intersection = (x2_min - x1_max) * (y2_min - y1_max)
                            area1 = (bbox[2] - bbox[0]) * (bbox[3] - bbox[1])
                            area2 = (track_info['bbox'][2] - track_info['bbox'][0]) * (
                                        track_info['bbox'][3] - track_info['bbox'][1])
                            union = area1 + area2 - intersection
                            iou = intersection / union if union > 0 else 0.0

                        if iou > best_iou and iou > 0.3:
                            best_iou = iou
                            best_track_id = track_id
                    
                    if best_track_id is not None:
                        tracked_detections.append((bbox, conf, track_class_id, best_track_id))
                
                # Create visualization frame
                vis_frame = frame.copy()

                # Draw bounding boxes
                for bbox, conf, cls_id, obj_id in tracked_detections:
                    x1, y1, x2, y2 = map(int, bbox)

                    # Generate color for this object ID
                    np.random.seed(obj_id * 3)
                    color = tuple(map(int, np.random.randint(0, 255, 3)))

                    # Draw bounding box
                    cv2.rectangle(vis_frame, (x1, y1), (x2, y2), color, 2)

                    # Draw label with instrument name from YOLO model
                    instrument_name = yolo_model.names[cls_id] if cls_id in yolo_model.names else f"Unknown_{cls_id}"
                    label = f"{instrument_name} ({conf:.2f})"
                    cv2.putText(vis_frame, label, (x1, y1 - 10),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)

                # Apply segmentation masks from all optimal frames independently
                for frame_segments in all_video_segments:
                    if chunk_frame_idx in frame_segments:
                        masks = frame_segments[chunk_frame_idx]['masks']
                        obj_ids = frame_segments[chunk_frame_idx]['obj_ids']
                        direction = frame_segments[chunk_frame_idx].get('direction', 'unknown')

                        # Apply masks from this optimal frame
                        for obj_id, mask in zip(obj_ids, masks):
                            if mask is not None:
                                try:
                                    # Convert tensor to numpy if needed
                                    if hasattr(mask, 'cpu'):
                                        mask_np = mask.cpu().numpy()
                                    else:
                                        mask_np = mask

                                    # Ensure mask is float32 for consistency
                                    mask_np = mask_np.astype(np.float32)

                                    # Handle different mask shapes
                                    if len(mask_np.shape) > 2:
                                        mask_np = mask_np[0]  # Take first channel if multi-channel

                                    # Convert mask to binary
                                    mask_binary = (mask_np > 0.0).astype(np.uint8)

                                    # Resize mask to match video frame resolution (same as mask calculations)
                                    if mask_binary.shape != vis_frame.shape[:2]:
                                        mask_binary = cv2.resize(mask_binary, (vis_frame.shape[1], vis_frame.shape[0]),
                                                                 interpolation=cv2.INTER_NEAREST)

                                    # Create colored overlay only for segmented regions
                                    np.random.seed(obj_id * 3)
                                    color = tuple(map(int, np.random.randint(0, 255, 3)))

                                    # Create a colored mask for the segmented area only
                                    colored_mask = np.zeros_like(vis_frame)
                                    colored_mask[mask_binary > 0] = color

                                    # Apply the colored mask only to the segmented regions
                                    alpha = 0.4  # Reduced alpha for subtler effect
                                    mask_3d = np.stack([mask_binary] * 3, axis=2).astype(np.float32)
                                    vis_frame = vis_frame.astype(np.float32)
                                    colored_mask = colored_mask.astype(np.float32)

                                    # Only blend where the mask is present
                                    vis_frame = vis_frame * (1 - alpha * mask_3d) + colored_mask * alpha * mask_3d
                                    vis_frame = vis_frame.astype(np.uint8)
                                except Exception as e:
                                    print(f"Error processing mask for object {obj_id}: {e}")
                                    continue

                processed_frames.append(vis_frame)
            t_vis_end = time.time()


            # Clean up temp directory for this chunk
            shutil.rmtree(chunk_temp_dir, ignore_errors=True)

            # Process optical flow for this chunk AFTER segmentation is complete
            t_optical_flow_start = time.time()
            if OPTICAL_FLOW_ENABLED:
                print("Processing optical flow for chunk (after segmentation)...")
                chunk_optical_flow_data = []
                
                # Reinitialize optical flow for every chunk to prevent accumulation in same positions
                print("Reinitializing optical flow for new chunk with segmentation data...")
                # Get segmentation masks for the first frame
                first_frame_segmentation_masks = []
                for frame_segments in all_video_segments:
                    if 0 in frame_segments:  # First frame in chunk
                        masks = frame_segments[0]['masks']
                        for mask in masks:
                            if mask is not None:
                                # Convert tensor to numpy if needed
                                if hasattr(mask, 'cpu'):
                                    mask_np = mask.cpu().numpy()
                                else:
                                    mask_np = mask
                                
                                # Ensure mask is binary
                                if len(mask_np.shape) > 2:
                                    mask_np = mask_np[0]
                                mask_binary = (mask_np > 0.0).astype(np.uint8)
                                
                                # Resize mask to frame size if needed
                                if mask_binary.shape != frames[0].shape[:2]:
                                    mask_binary = cv2.resize(mask_binary, (frames[0].shape[1], frames[0].shape[0]),
                                                             interpolation=cv2.INTER_NEAREST)
                                
                                first_frame_segmentation_masks.append(mask_binary)
                
                print(f"Found {len(first_frame_segmentation_masks)} segmentation masks for optical flow exclusion")
                try:
                    p0, old_gray, original_count = initialize_optical_flow(frames[0], first_frame_segmentation_masks)
                    if p0 is None or len(p0) == 0:
                        print("Warning: Could not initialize optical flow for this chunk")
                        chunk_optical_flow_data = []
                    else:
                        print(f"Reinitialized optical flow with {len(p0)} fresh points for chunk (avoiding segmented areas)")
                except Exception as e:
                    print(f"Error initializing optical flow: {e}")
                    p0 = None
                    chunk_optical_flow_data = []
                
                if p0 is not None and len(p0) > 0:
                    for chunk_frame_idx, frame in enumerate(frames):
                        global_frame_idx = chunk_start + chunk_frame_idx
                        
                        # Convert frame to grayscale for optical flow
                        if len(frame.shape) == 3:
                            frame_gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                        else:
                            frame_gray = frame  # Already grayscale
                        
                        # Create comprehensive mask to exclude segmented areas and black background
                        # This combines all segmentation masks from this frame
                        combined_segmentation_mask = np.zeros(frame_gray.shape, dtype=np.uint8)
                        
                        # Add all segmentation masks for this frame
                        for frame_segments in all_video_segments:
                            if chunk_frame_idx in frame_segments:
                                masks = frame_segments[chunk_frame_idx]['masks']
                                for mask in masks:
                                    if mask is not None:
                                        # Convert tensor to numpy if needed
                                        if hasattr(mask, 'cpu'):
                                            mask_np = mask.cpu().numpy()
                                        else:
                                            mask_np = mask
                                        
                                        # Ensure mask is binary
                                        if len(mask_np.shape) > 2:
                                            mask_np = mask_np[0]
                                        mask_binary = (mask_np > 0.0).astype(np.uint8)
                                        
                                        # Resize mask to frame size if needed
                                        if mask_binary.shape != frame_gray.shape:
                                            mask_binary = cv2.resize(mask_binary, (frame_gray.shape[1], frame_gray.shape[0]),
                                                                     interpolation=cv2.INTER_NEAREST)
                                        
                                        # Add to combined mask
                                        combined_segmentation_mask = cv2.bitwise_or(combined_segmentation_mask, mask_binary)
                        
                        # Create optical flow mask that excludes both segmented areas and black background
                        optical_flow_mask = create_optical_flow_mask(frame, [combined_segmentation_mask])
                        
                        # Calculate optical flow with the comprehensive mask
                        try:
                            optical_flow_result = calculate_optical_flow(old_gray, frame_gray, p0, [combined_segmentation_mask], processed_frames[chunk_frame_idx])
                        except Exception as e:
                            print(f"Error in optical flow calculation for frame {global_frame_idx}: {e}")
                            print(f"p0 shape: {p0.shape if p0 is not None else 'None'}, len: {len(p0) if p0 is not None else 'None'}")
                            optical_flow_result = None
                        
                        if optical_flow_result is not None:
                            # Add frame information to optical flow data
                            optical_flow_entry = {
                                'frame_idx': global_frame_idx,
                                'timestamp': global_frame_idx / fps,
                                'fps': fps,
                                **optical_flow_result
                            }
                            chunk_optical_flow_data.append(optical_flow_entry)
                            
                            # Update the processed frame with optical flow visualization
                            if optical_flow_result.get('visualization_frame') is not None:
                                processed_frames[chunk_frame_idx] = optical_flow_result['visualization_frame']
                            
                            # Update optical flow tracking for next frame
                            if optical_flow_result['good_new'] is not None:
                                good_new_points = np.array(optical_flow_result['good_new'])
                                if len(good_new_points) > 0:
                                    p0 = good_new_points.reshape(-1, 1, 2).astype(np.float32)
                                else:
                                    print("Warning: No valid points for next frame tracking")
                            old_gray = frame_gray.copy()
                        else:
                            print(f"Warning: Optical flow calculation failed for frame {global_frame_idx}")
                    
                    # Save optical flow data for this chunk
                    if chunk_optical_flow_data:
                        # Use the already defined optical flow output path
                        save_optical_flow_data(chunk_optical_flow_data, optical_flow_output_path, append_mode=True)
                        print(f"Saved {len(chunk_optical_flow_data)} optical flow entries for chunk {chunk_start}-{frame_idx-1}")
                        # Note: Data is saved to disk, no need to keep in memory
                else:
                    print("No valid optical flow points available for this chunk")
            
            t_optical_flow_end = time.time()

            # Write processed frames to output video AFTER optical flow processing
            t_write_start = time.time()
            if SAVE_VIDEOS:
                for frame in processed_frames:
                    out.write(frame)
                t_write_end = time.time()
                print(f"Wrote {len(processed_frames)} frames to output video")
            else:
                t_write_end = time.time() # No video saving, so no time for writing
            
            # Add empty segmentation records for frames with no detections to track processing progress
            print("Adding empty segmentation records for frames with no detections...")
            frames_with_segmentation = set()
            for entry in chunk_segmentation_data:
                frames_with_segmentation.add(entry['frame_idx'])
            
            # Add empty records for frames that were processed but had no detections
            for chunk_frame_idx, detections in enumerate(all_frame_detections):
                global_frame_idx = chunk_start + chunk_frame_idx
                if global_frame_idx not in frames_with_segmentation:
                    # This frame was processed but had no detections - add empty record
                    empty_segmentation_entry = {
                        'frame_idx': int(global_frame_idx),
                        'chunk_frame_idx': int(chunk_frame_idx),
                        'chunk_range': [chunk_start, chunk_start + len(frames) - 1],
                        'sam2_optimal_frame_idx': None,  # No optimal frame used
                        'direction': 'none',  # No propagation
                        'object_id': 'no_detections',
                        'sam2_internal_obj_id': None,  # No SAM2 object ID for no detections
                        'instrument_name': None,  # No instrument name for no detections
                        'detection_info': None,
                        'mask_area': 0,
                        'mask_bbox': None,
                        'mask_shape': None,
                        'mask_data': None
                    }
                    chunk_segmentation_data.append(empty_segmentation_entry)
            
            print(f"Added {len(chunk_segmentation_data) - len(frames_with_segmentation)} empty records for frames with no detections")
            
            # Save segmentation data for this chunk
            t_json_start = time.time()
            if chunk_segmentation_data:
                save_segmentation_data(chunk_segmentation_data, segmentation_json_path, append_mode=True)
                print(f"Saved {len(chunk_segmentation_data)} segmentation entries for chunk {chunk_start}-{frame_idx-1}")
                chunk_segmentation_data = []  # Reset for next chunk
            t_json_end = time.time()

            # Show progress and timing
            chunk_end_time = time.time()
            chunk_duration = chunk_end_time - chunk_start_time
            progress = (frame_idx / total_frames) * 100
            print(f"Progress: {progress:.1f}% - Chunk completed in {chunk_duration:.2f} seconds")

            print("=============================================================")
            print("=============================================================")
            print("=============================================================")

            # Print timing breakdown
            print(f"\n--- Timing breakdown for chunk {chunk_start}-{frame_idx-1} ---")
            print(f"Read frames:         {t_read_end - t_read_start:.2f} s")
            print(f"YOLO detection:      {t_yolo_end - t_yolo_start:.2f} s")
            print(f"Optimal frames:      {t_optimal_end - t_optimal_start:.2f} s")
            print(f"Tracking:            {t_track_end - t_track_start:.2f} s")
            print(f"SAM2 prep:           {t_sam2_prep_end - t_sam2_prep_start:.2f} s")
            print(f"SAM2 segmentation:   {t_sam2_seg_end - t_sam2_seg_start:.2f} s")
            print(f"Visualization:       {t_vis_end - t_vis_start:.2f} s")
            print(f"Write video:         {t_write_end - t_write_start:.2f} s")
            if OPTICAL_FLOW_ENABLED:
                print(f"Optical flow:        {t_optical_flow_end - t_optical_flow_start:.2f} s")
            print(f"Save JSON:           {t_json_end - t_json_start:.2f} s")
            print(f"Total chunk time:    {chunk_duration:.2f} s")
            print("-----------------------------------------------------------\n")

            # Perform memory cleanup after each chunk
            print("Performing memory cleanup after chunk...")
            cleanup_memory()

            print("=============================================================")
            print("=============================================================")
            print("=============================================================")

            # break -> diagnostics / to finish after processing the first chunk

    # Clean up
    cap.release()
    if out is not None:
        out.release()
    
    # Perform final memory cleanup
    print("Performing final memory cleanup...")
    cleanup_memory()
    
    # Validate final progress consistency
    if RESUME_PROCESSING:
        validate_progress_consistency(optical_flow_output_path, segmentation_json_path)
    
    # Print final summary
    print(f"\n{'='*80}")
    print("PROCESSING COMPLETED")
    print(f"{'='*80}")
    
    if SAVE_VIDEOS:
        print(f"Video saved: {output_video_path}")
    else:
        print(f"Video saving disabled - only segmentation data saved")
    
    print(f"Segmentation data saved: {segmentation_json_path}")
    
    if OPTICAL_FLOW_ENABLED:
        print(f"Optical flow data saved: {optical_flow_output_path}")
        # Note: Total entries are saved incrementally to disk, not kept in memory
    
    # Show resume information
    if RESUME_PROCESSING:
        print(f"Resume processing: ENABLED")
        print(f"Next run will automatically resume from existing progress")
        if SAVE_VIDEOS and output_video_path and "_part" in os.path.basename(output_video_path):
            print(f"Video saved as part: {os.path.basename(output_video_path)}")
    else:
        print(f"Resume processing: DISABLED")
        print(f"Next run will start fresh (existing files will be deleted)")
    
    print(f"{'='*80}")
    return True

# Initialize models
print("Loading YOLO model...")
yolo_model = YOLO(YOLO_MODEL_PATH)
yolo_model.model = torch.compile(yolo_model.model)  # Compile the model for faster inference

print("Loading SAM2 model...")
model_type = "large" # "tiny" > "small" > "large" in terms of speed, trade-off with accuracy (to be checked by testing)
sam2_predictor = SAM2VideoPredictor.from_pretrained(
    model_id=f"facebook/sam2.1-hiera-{model_type}")

# Perform initial memory cleanup after model loading
print("Performing initial memory cleanup after model loading...")
cleanup_memory()

# Start timing
start_time = time.time()
print(f"Starting batch video processing at {time.strftime('%Y-%m-%d %H:%M:%S')}")

# Read the FINAL_LIST.csv file
print(f"Reading video list from: {FINAL_LIST_PATH}")
try:
    df = pd.read_csv(FINAL_LIST_PATH)
    print(f"Found {len(df)} videos to process")
except Exception as e:
    print(f"ERROR: Could not read {FINAL_LIST_PATH}: {e}")
    exit(1)

# Create output base directory
os.makedirs(OUTPUT_BASE_DIR, exist_ok=True)

# Process each procedure
successful_videos = 0
failed_videos = 0
skipped_videos = 0  # Videos already processed in S3
total_videos_processed = 0
disk_space_error_occurred = False  # Global flag to stop processing on disk space errors

for index, row in df.iterrows():
    # Check if disk space error occurred - stop entire processing
    if disk_space_error_occurred:
        print(f"\n{'='*80}")
        print("DISK SPACE ERROR DETECTED - STOPPING ALL PROCESSING")
        print("No space left on device error occurred during data saving.")
        print("Please free up disk space before restarting.")
        print(f"{'='*80}")
        break
    
    try:
        # Skip rows without procedure_id
        if pd.isna(row['Procedure ID']):
            print(f"Skipping row {index + 1}: Missing Procedure ID")
            continue
            
        procedure_id = row['Procedure ID']
        
        print(f"\n{'='*80}")
        print(f"Processing procedure {index + 1}/{len(df)}: {procedure_id}")
        print(f"{'='*80}")
        
        # Discover all videos in this procedure's S3 folder
        video_files = discover_videos_in_s3_procedure(procedure_id)
        
        if not video_files:
            print(f"No videos found for procedure {procedure_id}")
            continue
        
        # Process each video found in the procedure
        for video_id, clip_id, s3_path in video_files:
            total_videos_processed += 1
            print(f"\n--- Processing video {total_videos_processed}: {video_id}/{clip_id} ---")
            print(f"S3 path: {s3_path}")
            
            # Check if video is already processed in destination S3
            if S3_SKIP_CHECK and check_video_already_processed(procedure_id, video_id, clip_id):
                print(f"SKIPPING: Video {video_id}/{clip_id} already processed and uploaded to S3")
                skipped_videos += 1
                continue
            
            try:
                # Create output directories for this video with procedure_id as parent
                video_output_dir = create_output_directories(procedure_id, video_id)
                
                # Download video from S3
                input_video_path = get_video_path_from_s3(s3_path)
                
                # Check if video exists
                if not os.path.exists(input_video_path):
                    print(f"ERROR: Video file not found: {input_video_path}")
                    print("Skipping this video...")
                    failed_videos += 1
                    continue
                
                # Set output paths using clip_id for file naming
                segmentation_json_path = os.path.join(video_output_dir, f"{clip_id}_segmentation.json")
                
                # Set video output path only if video saving is enabled
                output_video_path = None
                if SAVE_VIDEOS:
                    output_video_path = os.path.join(video_output_dir, f"{clip_id}_segmented.mp4")
                
                # Process the video
                success = process_single_video(input_video_path, output_video_path, segmentation_json_path, video_id, clip_id, video_output_dir)
                
                # Upload results to S3 with procedure_id/video_id hierarchy (no clip_id folder)
                s3_save_path = os.path.join(procedure_id, video_id)
                uploadDirectory(video_output_dir, 'sdsc-pituitary-outcome', s3_save_path)
                
                # Clean up downloaded video to free disk space
                cleanup_downloaded_video(input_video_path)
                
                # Clean up processed output files after successful upload
                cleanup_processed_output(video_output_dir)
                
                # Perform memory cleanup after each video (only if no disk space error)
                if not disk_space_error_occurred:
                    print("Performing memory cleanup after video processing...")
                    cleanup_memory()
                    
                    # Clean up trash and temporary files to prevent accumulation
                    cleanup_trash_and_temp()
                else:
                    print("Skipping memory cleanup due to disk space error - preserving state for debugging")
                
                if success:
                    successful_videos += 1
                    print(f"SUCCESS: Video {video_id}/{clip_id} processed successfully")
                else:
                    failed_videos += 1
                    print(f"FAILED: Video {video_id}/{clip_id} processing failed")
                    
            except Exception as e:
                print(f"ERROR processing video {video_id}/{clip_id}: {e}")
                failed_videos += 1
                continue
            
    except Exception as e:
        print(f"ERROR processing procedure {index + 1}: {e}")
        continue

# End timing and display results
end_time = time.time()
total_duration = end_time - start_time

print(f"\n" + "="*60)
print(f"BATCH VIDEO PROCESSING COMPLETED")
print(f"="*60)
print(f"Start time: {time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(start_time))}")
print(f"End time: {time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(end_time))}")
print(f"Total processing time: {total_duration:.2f} seconds ({total_duration/60:.2f} minutes)")
print(f"Videos processed: {successful_videos}/{total_videos_processed} successful, {failed_videos} failed")
if S3_SKIP_CHECK:
    print(f"Videos skipped (already processed): {skipped_videos}")
print(f"Procedures processed: {len(df)} total procedures")
print(f"Video saving: {'Enabled' if SAVE_VIDEOS else 'Disabled'}")
if OPTICAL_FLOW_ENABLED:
    print(f"Optical flow tracking: Enabled")
else:
    print(f"Optical flow tracking: Disabled")
print(f"Resume processing: {'Enabled' if RESUME_PROCESSING else 'Disabled'}")
print(f"S3 skip check: {'Enabled' if S3_SKIP_CHECK else 'Disabled'}")
print(f"Output directory: {OUTPUT_BASE_DIR}")
print(f"="*60)

def reconstruct_masks_from_json(json_file_path):
    """
    Utility function to reconstruct masks from the saved JSON file.
    Returns a dictionary with frame_idx as key and list of masks as value.
    """
    with open(json_file_path, 'r') as f:
        data = json.load(f)
    
    reconstructed_masks = {}
    
    for entry in data:
        frame_idx = entry['frame_idx']
        if frame_idx not in reconstructed_masks:
            reconstructed_masks[frame_idx] = []
        
        # Decode the mask data
        mask_data = entry['mask_data']
        mask_shape = tuple(entry['mask_shape'])
        
        # Reconstruct the binary mask
        mask_binary = decode_mask_data(mask_data, mask_shape)
        
        # Add mask info to the frame
        mask_info = {
            'object_id': entry['object_id'],
            'mask': mask_binary,
            'bbox': entry['mask_bbox'],
            'area': entry['mask_area'],
            'detection_info': entry['detection_info']
        }
        
        reconstructed_masks[frame_idx].append(mask_info)
    
    return reconstructed_masks

# Example usage:
# masks = reconstruct_masks_from_json("segmentation_data.json")
# for frame_idx, frame_masks in masks.items():
#     print(f"Frame {frame_idx}: {len(frame_masks)} masks")
#     for mask_info in frame_masks:
#         print(f"  Object {mask_info['object_id']}: area={mask_info['area']}")
