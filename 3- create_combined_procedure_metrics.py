"""
Script to combine all frame_metrics.csv files for each procedure_id into a single file.

This script:
1. Discovers all procedure_ids and video_ids from the Extracted Metrics directory structure
2. Reads all frame_metrics.csv files for each procedure_id
3. Combines all frames from all video_ids for each procedure_id in the correct order
4. Makes frame indices continuous across all files (cumulative timing)
5. Calculates timestamps as frame_idx / fps (fps = 15) to ensure continuous timestamps
6. Saves combined data to a single file per procedure_id (always overwrites existing files)

The order of video_ids is required from "procedure_id_subclip_order.csv".
Procedures without an entry in the CSV file will be skipped.
Existing output files will be overwritten without prompting.
"""

import os
import pandas as pd
import numpy as np
import glob
from pathlib import Path
from datetime import datetime

# Configuration
ORIGINAL_METRICS_DIR = r"D:\MyWorks\Segmentation Work\Extracted Metrics"
COMBINED_METRICS_DIR = r"D:\MyWorks\Segmentation Work\Extracted Metrics - Per Procedure ID"
VIDEO_ORDER_FILE = r"procedure_id_subclip_order.csv"
FPS = 15  # Frames per second - used to calculate timestamps from frame indices
SKIP_ALREADY_PROCESSED = True  # If True, skip procedures that already have combined output files

def load_video_order_data(csv_file):
    """
    Load procedure_id to ordered video_ids mapping from CSV file.
    
    Args:
        csv_file: Path to CSV file with procedure_id and video_ids
        
    Returns:
        Dictionary mapping procedure_id to ordered list of video_ids
    """
    print(f"Loading video order data from {csv_file}...")
    
    try:
        df = pd.read_csv(csv_file)
        print(f"  Loaded {len(df)} rows from video order file")
        
        # Find procedure ID column
        procedure_id_col = None
        for col in ['id', 'procedure_id', 'Procedure ID', 'Procedure_ID']:
            if col in df.columns:
                procedure_id_col = col
                break
        
        if procedure_id_col is None:
            raise ValueError("Could not find procedure ID column in video order file")
        
        # Find video_ids column
        video_ids_col = None
        for col in ['video_ids', 'video_id', 'Video IDs', 'Video_IDs']:
            if col in df.columns:
                video_ids_col = col
                break
        
        if video_ids_col is None:
            raise ValueError("Could not find video_ids column in video order file")
        
        print(f"  Using '{procedure_id_col}' as procedure ID column")
        print(f"  Using '{video_ids_col}' as video_ids column")
        
        # Create dictionary mapping procedure_id to ordered list of video_ids
        video_orders = {}
        
        for idx, row in df.iterrows():
            procedure_id = str(row[procedure_id_col]).strip()
            
            if pd.isna(procedure_id) or procedure_id.lower() in ['nan', '']:
                continue
            
            # Parse video_ids (format: "{id1,id2,id3}" or just "id1,id2,id3")
            video_ids_str = str(row[video_ids_col]).strip()
            
            # Remove curly braces if present
            if video_ids_str.startswith('{') and video_ids_str.endswith('}'):
                video_ids_str = video_ids_str[1:-1]
            
            # Split by comma and clean up
            video_ids = [vid.strip() for vid in video_ids_str.split(',') if vid.strip()]
            
            if len(video_ids) > 0:
                video_orders[procedure_id] = video_ids
        
        print(f"  Found video order data for {len(video_orders)} procedures")
        return video_orders
        
    except Exception as e:
        print(f"  ✗ Error loading video order file: {e}")
        raise

def load_all_videos_for_procedure(procedure_id, video_ids, base_dir):
    """
    Load all frame_metrics.csv files from all video_ids for a procedure_id in order.
    Makes frame indices and timestamps continuously accumulate from the first file to the last.
    
    Frame numbers continuously accumulate across all files (cumulative timing):
    - Each file's frame indices are offset using the same formula: offset = cumulative_last_frame_idx + first_frame_idx + 1
    - This works for all cases:
      * If file starts at frame 0: offset = cumulative_last_frame_idx + 0 + 1 = cumulative_last_frame_idx + 1
      * If file starts at frame N > 0: offset = cumulative_last_frame_idx + N + 1
    - Example 1: Previous file ended at frame 30, next file starts at frame 0
      → Offset = 30 + 0 + 1 = 31
      → Next file's frame 0 becomes 0 + 31 = 31 (no gap)
    - Example 2: Previous file ended at frame 30, next file starts at frame 10
      → Offset = 30 + 10 + 1 = 41
      → Next file's frame 10 becomes 10 + 41 = 51
      → Gap: frames 31-50 are missing (20 frames)
    
    Timestamps are calculated as: timestamp = frame_idx / fps (where fps = 15)
    This ensures timestamps are continuous throughout the procedure_id.
    
    Args:
        procedure_id: Procedure ID
        video_ids: Ordered list of video IDs
        base_dir: Base metrics directory
        
    Returns:
        Combined DataFrame with all frames from all videos, or None if no data found
    """
    all_metrics = []
    # Track the cumulative last frame index across all files processed so far
    # This accumulates from the first file to the last for this procedure_id
    cumulative_last_frame_idx = -1  # -1 means no previous file yet
    
    for video_id in video_ids:
        # Find frame_metrics.csv files for this video_id
        video_path = os.path.join(base_dir, procedure_id, video_id)
        pattern = os.path.join(video_path, "*_frame_metrics.csv")
        csv_files = glob.glob(pattern)
        
        # Sort files to ensure consistent ordering
        csv_files = sorted(csv_files)
        
        for csv_file in csv_files:
            try:
                df = pd.read_csv(csv_file, low_memory=False)
                
                if len(df) == 0:
                    continue
                
                frame_indices = None  # Initialize for use in timestamp calculation
                if 'frame_idx' in df.columns:
                    frame_indices = pd.to_numeric(df['frame_idx'], errors='coerce')
                    
                    # Frame numbers continuously accumulate from first file to last (cumulative timing)
                    # Example 1: Previous file ended at frame 30, next file starts at frame 0
                    #   → Offset = 30 + 0 + 1 = 31, so next file's frame 0 becomes 0 + 31 = 31 (no gap)
                    # Example 2: Previous file ended at frame 30, next file starts at frame 10
                    #   → Offset = 30 + 10 + 1 = 41, so next file's frame 10 becomes 10 + 41 = 51
                    #   → Gap: frames 31-50 are missing (20 frames, including the 10 missing at start of file)
                    df['frame_idx'] = frame_indices + cumulative_last_frame_idx + 1
                    # put an if statement to check if the first value of frame_idx is greater than 0
                    
                    # Update cumulative_last_frame_idx to the maximum frame index in this file (after offset)
                    # This accumulates the frame count cumulatively across all files for this procedure_id
                    max_frame_idx = df['frame_idx'].max()
                    cumulative_last_frame_idx = max_frame_idx
                
                # Calculate timestamp from frame_idx: timestamp = frame_idx / fps
                # This ensures timestamps are continuous throughout the procedure_id
                if 'frame_idx' in df.columns:
                    # Convert frame_idx to numeric if not already
                    frame_idx_numeric = pd.to_numeric(df['frame_idx'], errors='coerce')
                    # Calculate timestamp: frame_idx / fps
                    df['timestamp'] = frame_idx_numeric / FPS
                elif 'timestamp' in df.columns:
                    # If no frame_idx but timestamp exists, keep original timestamp
                    # (though this shouldn't happen in normal operation)
                    print(f"    Warning: No frame_idx column, keeping original timestamp")
                else:
                    # No frame_idx or timestamp column
                    print(f"    Warning: No frame_idx or timestamp column in {csv_file}")
                
                # Add video_id column for tracking
                df['video_id'] = video_id
                
                all_metrics.append(df)
                
            except Exception as e:
                print(f"    Warning: Could not load {csv_file}: {e}")
                continue
    
    if len(all_metrics) == 0:
        return None
    
    # Combine all metrics
    combined_df = pd.concat(all_metrics, ignore_index=True)
    combined_df = combined_df.sort_values('frame_idx').reset_index(drop=True)
    
    return combined_df

def get_combined_output_path(procedure_id, output_base_dir):
    """Return the path to the combined output CSV for a procedure."""
    return os.path.join(output_base_dir, procedure_id, f"{procedure_id}_combined_frame_metrics.csv")


def process_procedure(procedure_id, video_ids, base_dir, output_base_dir):
    """
    Process all videos for a procedure_id: load, combine, and save to a single file.
    Always overwrites existing files if they exist.
    
    Args:
        procedure_id: Procedure ID to process
        video_ids: Ordered list of video IDs
        base_dir: Base metrics directory
        output_base_dir: Base output directory
        
    Returns:
        Tuple of (frame_count, success)
    """
    try:
        # Load all videos for this procedure
        print(f"    Loading {len(video_ids)} video(s) for procedure {procedure_id}...")
        combined_df = load_all_videos_for_procedure(procedure_id, video_ids, base_dir)
        
        if combined_df is None or len(combined_df) == 0:
            print(f"    ⚠ Warning: No data found for procedure {procedure_id}")
            return (0, False)
        
        frame_count = len(combined_df)
        
        # Create output directory
        output_procedure_dir = os.path.join(output_base_dir, procedure_id)
        os.makedirs(output_procedure_dir, exist_ok=True)
        
        # Generate output filename - single combined file per procedure
        output_file = os.path.join(output_procedure_dir, f"{procedure_id}_combined_frame_metrics.csv")
        
        # Check if file already exists (for reporting)
        file_exists = os.path.exists(output_file)
        
        # Save combined data (always overwrites existing files)
        combined_df.to_csv(output_file, index=False)
        
        if file_exists:
            print(f"    ⚠ Overwrote existing file: {output_file}")
        
        return (frame_count, True)
        
    except Exception as e:
        import traceback
        print(f"  ✗ Error processing procedure {procedure_id}: {e}")
        print(f"    Error type: {type(e).__name__}")
        traceback.print_exc()
        return (0, False)

def discover_procedures_from_directory(base_dir):
    """
    Discover all procedure_ids and their video_ids from the directory structure.
    
    Directory structure: base_dir/procedure_id/video_id/*_frame_metrics.csv
    
    Args:
        base_dir: Base metrics directory
        
    Returns:
        Dictionary mapping procedure_id to list of video_ids (discovered from directory)
    """
    print(f"Discovering procedures from directory: {base_dir}...")
    
    discovered_procedures = {}
    
    if not os.path.exists(base_dir):
        print(f"  ✗ Directory does not exist: {base_dir}")
        return discovered_procedures
    
    # Get all procedure_id directories
    procedure_dirs = [d for d in os.listdir(base_dir) 
                     if os.path.isdir(os.path.join(base_dir, d))]
    
    for procedure_id in procedure_dirs:
        procedure_path = os.path.join(base_dir, procedure_id)
        
        # Get all video_id directories for this procedure
        video_dirs = [d for d in os.listdir(procedure_path)
                     if os.path.isdir(os.path.join(procedure_path, d))]
        
        # Check if any video_id has frame_metrics.csv files
        video_ids_with_data = []
        for video_id in video_dirs:
            video_path = os.path.join(procedure_path, video_id)
            pattern = os.path.join(video_path, "*_frame_metrics.csv")
            csv_files = glob.glob(pattern)
            if len(csv_files) > 0:
                video_ids_with_data.append(video_id)
        
        if len(video_ids_with_data) > 0:
            # Sort video_ids for consistent ordering (fallback if not in CSV)
            discovered_procedures[procedure_id] = sorted(video_ids_with_data)
    
    print(f"  Found {len(discovered_procedures)} procedures with data")
    return discovered_procedures

def create_combined_metrics():
    """
    Main function to create combined metrics dataset.
    Processes all procedures found in the Extracted Metrics folder.
    """
    print("=" * 60)
    print("Creating Combined Metrics Dataset")
    print("=" * 60)
    print(f"Original metrics directory: {ORIGINAL_METRICS_DIR}")
    print(f"Combined metrics directory: {COMBINED_METRICS_DIR}")
    print(f"Video order file: {VIDEO_ORDER_FILE} (optional - used for ordering)")
    print(f"Skip already processed: {SKIP_ALREADY_PROCESSED}")
    print("=" * 60)
    
    if not os.path.exists(ORIGINAL_METRICS_DIR):
        print(f"✗ ERROR: Original metrics directory not found: {ORIGINAL_METRICS_DIR}")
        return
    
    # Discover all procedures from directory structure
    all_procedures = discover_procedures_from_directory(ORIGINAL_METRICS_DIR)
    
    if len(all_procedures) == 0:
        print(f"✗ ERROR: No procedures found in directory: {ORIGINAL_METRICS_DIR}")
        return
    
    # Load video order data (required)
    script_dir = os.path.dirname(os.path.abspath(__file__))
    video_order_path = os.path.join(script_dir, VIDEO_ORDER_FILE)
    
    if not os.path.exists(video_order_path):
        print(f"✗ ERROR: Video order file not found: {video_order_path}")
        print(f"  This file is required for processing.")
        return
    
    try:
        video_orders = load_video_order_data(video_order_path)
        print(f"  Loaded video order for {len(video_orders)} procedures from CSV")
    except Exception as e:
        print(f"✗ ERROR: Failed to load video order file: {e}")
        return
    
    if len(video_orders) == 0:
        print(f"✗ ERROR: No procedure IDs found in video order file")
        return
    
    # Only process procedures that are in both directory and CSV file
    procedures_to_process = {pid: video_orders[pid] for pid in video_orders.keys() 
                            if pid in all_procedures}
    
    # Track skipped procedures
    skipped_procedures_in_dir = [pid for pid in all_procedures.keys() 
                                 if pid not in video_orders]
    skipped_procedures_in_csv = [pid for pid in video_orders.keys() 
                                 if pid not in all_procedures]
    
    print(f"\nFound {len(all_procedures)} procedure IDs in directory")
    print(f"Found {len(video_orders)} procedure IDs in CSV file")
    print(f"Processing {len(procedures_to_process)} procedures (with CSV order)...")
    if len(skipped_procedures_in_dir) > 0:
        print(f"Skipping {len(skipped_procedures_in_dir)} procedures (in directory but not in CSV)")
    if len(skipped_procedures_in_csv) > 0:
        print(f"Found {len(skipped_procedures_in_csv)} procedures in CSV but not in directory")
    print()
    
    # Statistics
    total_frames = 0
    successful_procedures = 0
    already_processed_count = 0
    failed_procedures = 0
    
    # Process each procedure that has CSV order
    for idx, procedure_id in enumerate(sorted(procedures_to_process.keys()), 1):
        print(f"[{idx}/{len(procedures_to_process)}] Processing procedure: {procedure_id}")
        
        # Skip if already processed (output file exists)
        if SKIP_ALREADY_PROCESSED:
            output_path = get_combined_output_path(procedure_id, COMBINED_METRICS_DIR)
            if os.path.isfile(output_path):
                already_processed_count += 1
                print(f"    ⏭ Skipping (already processed: {output_path})")
                continue
        
        # Get video_ids from CSV (required)
        video_ids = video_orders[procedure_id]
        print(f"    Using video order from CSV ({len(video_ids)} videos)")
        
        if video_ids is None or len(video_ids) == 0:
            print(f"    ⚠ Warning: No video_ids found for procedure {procedure_id} in CSV")
            failed_procedures += 1
            continue
        
        frame_count, success = process_procedure(
            procedure_id, video_ids, ORIGINAL_METRICS_DIR, COMBINED_METRICS_DIR
        )
        
        if success:
            total_frames += frame_count
            successful_procedures += 1
            print(f"  ✓ Combined {frame_count:,} frames into single file")
        else:
            failed_procedures += 1
    
    # Build summary report
    summary_lines = []
    
    def add_line(text=""):
        """Add a line to both console and summary report"""
        print(text)
        summary_lines.append(text)
    
    add_line("\n" + "=" * 60)
    add_line("Processing Complete!")
    add_line("=" * 60)
    add_line(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    add_line(f"Total procedures found in directory: {len(all_procedures)}")
    add_line(f"Total procedures in CSV file: {len(video_orders)}")
    add_line(f"  Processed successfully: {successful_procedures}")
    if already_processed_count > 0:
        add_line(f"  Skipped (already processed): {already_processed_count}")
    add_line(f"  Failed: {failed_procedures}")
    add_line(f"  Skipped (no CSV order): {len(skipped_procedures_in_dir)}")
    add_line(f"  In CSV but not in directory: {len(skipped_procedures_in_csv)}")
    add_line(f"\nTotal frames combined: {total_frames:,}")
    add_line(f"\nCombined data saved to: {COMBINED_METRICS_DIR}")
    
    # Detailed skipped procedures report
    if len(skipped_procedures_in_dir) > 0 or len(skipped_procedures_in_csv) > 0:
        add_line("\n" + "=" * 60)
        add_line("SKIPPED PROCEDURES REPORT")
        add_line("=" * 60)
        
        if len(skipped_procedures_in_dir) > 0:
            add_line(f"\nProcedures in directory but NOT in CSV file ({len(skipped_procedures_in_dir)}):")
            add_line("  (These were skipped because no order was available)")
            for idx, proc_id in enumerate(sorted(skipped_procedures_in_dir), 1):
                video_count = len(all_procedures[proc_id])
                add_line(f"  {idx:4d}. {proc_id} ({video_count} video(s))")
        
        if len(skipped_procedures_in_csv) > 0:
            add_line(f"\nProcedures in CSV file but NOT in directory ({len(skipped_procedures_in_csv)}):")
            add_line("  (These were not found in the Extracted Metrics directory)")
            for idx, proc_id in enumerate(sorted(skipped_procedures_in_csv), 1):
                video_count = len(video_orders[proc_id])
                add_line(f"  {idx:4d}. {proc_id} ({video_count} video(s) in CSV)")
    
    add_line("=" * 60)
    
    # Save summary report to file
    script_dir = os.path.dirname(os.path.abspath(__file__))
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    summary_file = os.path.join(script_dir, f"combined_procedureid_metrics_summary_{timestamp}.txt")
    
    try:
        with open(summary_file, 'w', encoding='utf-8') as f:
            f.write('\n'.join(summary_lines))
        print(f"\nSummary report saved to: {summary_file}")
    except Exception as e:
        print(f"\n⚠ Warning: Could not save summary report to file: {e}")

if __name__ == "__main__":
    create_combined_metrics()

