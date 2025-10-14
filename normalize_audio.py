#!/usr/bin/env python3
"""
Audio Volume Normalisation Script

This script normalises all audio files in the audio_data directory to the same volume level.
It processes all .wav files and applies RMS normalisation to ensure consistent volume levels.

Requirements:
- librosa
- soundfile
- numpy

Install with: pip install librosa soundfile numpy
"""

import os
import librosa
import soundfile as sf
import numpy as np
from pathlib import Path
import argparse
import logging

# Set up logging
logging.basicConfig(level=logging.INFO,
                    format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


def normalize_audio_file(input_path, output_path, target_rms=0.1, sample_rate=44100):
    """
    Normalise a single audio file to a target RMS level.

    Args:
        input_path (str): Path to input audio file
        output_path (str): Path to output audio file
        target_rms (float): Target RMS level for normalisation (default: 0.1)
        sample_rate (int): Sample rate for audio processing (default: 44100)

    Returns:
        bool: True if successful, False otherwise
    """
    try:
        # Load audio file
        audio, sr = librosa.load(input_path, sr=sample_rate)

        # Calculate current RMS
        current_rms = np.sqrt(np.mean(audio**2))

        if current_rms == 0:
            logger.warning(f"Silent audio file detected: {input_path}")
            return False

        # Calculate normalisation factor
        normalisation_factor = target_rms / current_rms

        # Apply normalisation
        normalised_audio = audio * normalisation_factor

        # Ensure we don't clip the audio
        max_val = np.max(np.abs(normalised_audio))
        if max_val > 0.95:  # Prevent clipping
            normalised_audio = normalised_audio * (0.95 / max_val)
            logger.info(
                f"Applied peak limiting to prevent clipping: {input_path}")

        # Save normalised audio
        sf.write(output_path, normalised_audio, sr)

        logger.info(f"Normalised: {input_path} -> {output_path}")
        logger.info(
            f"  Original RMS: {current_rms:.4f}, Target RMS: {target_rms:.4f}")

        return True

    except Exception as e:
        logger.error(f"Error processing {input_path}: {str(e)}")
        return False


def find_audio_files(directory):
    """
    Find all .wav files in the given directory and subdirectories.

    Args:
        directory (str): Directory to search for audio files

    Returns:
        list: List of audio file paths
    """
    audio_files = []
    for root, dirs, files in os.walk(directory):
        for file in files:
            if file.lower().endswith('.wav'):
                audio_files.append(os.path.join(root, file))
    return sorted(audio_files)


def calculate_target_rms(audio_files, sample_rate=44100):
    """
    Calculate a suitable target RMS level based on the average RMS of all files.

    Args:
        audio_files (list): List of audio file paths
        sample_rate (int): Sample rate for audio processing

    Returns:
        float: Calculated target RMS level
    """
    rms_values = []

    logger.info("Calculating average RMS level from all files...")

    for audio_file in audio_files:
        try:
            audio, sr = librosa.load(audio_file, sr=sample_rate)
            current_rms = np.sqrt(np.mean(audio**2))
            if current_rms > 0:  # Skip silent files
                rms_values.append(current_rms)
        except Exception as e:
            logger.warning(
                f"Could not process {audio_file} for RMS calculation: {str(e)}")

    if not rms_values:
        logger.warning(
            "No valid audio files found for RMS calculation. Using default target.")
        return 0.1

    avg_rms = np.mean(rms_values)
    target_rms = min(avg_rms, 0.15)  # Cap at 0.15 to prevent clipping

    logger.info(f"Average RMS: {avg_rms:.4f}, Target RMS: {target_rms:.4f}")
    return target_rms


def main():
    parser = argparse.ArgumentParser(
        description='Normalise audio files to the same volume level')
    parser.add_argument('--input-dir', default='audio_data',
                        help='Input directory containing audio files (default: audio_data)')
    parser.add_argument('--output-dir', default='audio_data_normalised',
                        help='Output directory for normalised files (default: audio_data_normalised)')
    parser.add_argument('--target-rms', type=float, default=None,
                        help='Target RMS level (if not specified, will calculate from input files)')
    parser.add_argument('--sample-rate', type=int, default=44100,
                        help='Sample rate for processing (default: 44100)')
    parser.add_argument('--backup', action='store_true',
                        help='Create backup of original files')

    args = parser.parse_args()

    # Check if input directory exists
    if not os.path.exists(args.input_dir):
        logger.error(f"Input directory does not exist: {args.input_dir}")
        return 1

    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)

    # Find all audio files
    audio_files = find_audio_files(args.input_dir)

    if not audio_files:
        logger.error(f"No .wav files found in {args.input_dir}")
        return 1

    logger.info(f"Found {len(audio_files)} audio files to process")

    # Calculate target RMS if not specified
    if args.target_rms is None:
        args.target_rms = calculate_target_rms(audio_files, args.sample_rate)

    # Create backup if requested
    if args.backup:
        backup_dir = f"{args.input_dir}_backup"
        logger.info(f"Creating backup in {backup_dir}")
        os.makedirs(backup_dir, exist_ok=True)

        for audio_file in audio_files:
            backup_path = audio_file.replace(args.input_dir, backup_dir)
            os.makedirs(os.path.dirname(backup_path), exist_ok=True)
            try:
                import shutil
                shutil.copy2(audio_file, backup_path)
            except Exception as e:
                logger.error(f"Failed to backup {audio_file}: {str(e)}")

    # Process each audio file
    successful = 0
    failed = 0

    for audio_file in audio_files:
        # Create output path maintaining directory structure
        relative_path = os.path.relpath(audio_file, args.input_dir)
        output_path = os.path.join(args.output_dir, relative_path)

        # Create output directory if it doesn't exist
        os.makedirs(os.path.dirname(output_path), exist_ok=True)

        # Normalise the file
        if normalize_audio_file(audio_file, output_path, args.target_rms, args.sample_rate):
            successful += 1
        else:
            failed += 1

    logger.info(
        f"Processing complete: {successful} successful, {failed} failed")

    if successful > 0:
        logger.info(f"Normalised files saved to: {args.output_dir}")
        logger.info(f"Target RMS level: {args.target_rms:.4f}")

    return 0 if failed == 0 else 1


if __name__ == "__main__":
    exit(main())
