#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Binary I/O utility module.
Provides basic binary file read/write operations with support for random access and automatic file extension.
"""

import os
from typing import Union, BinaryIO


def read_bytes(file_path: Union[str, os.PathLike], offset: int, size: int) -> bytes:
    """
    Read a fixed number of bytes from a specified offset.

    Args:
        file_path: Path to the file
        offset: Starting offset (in bytes) to read from
        size: Number of bytes to read

    Returns:
        Bytes data read

    Raises:
        FileNotFoundError: If the file does not exist
        OSError: If reading fails (e.g., offset beyond file size)
    """
    with open(file_path, 'rb') as f:
        f.seek(offset)
        return f.read(size)


def write_bytes(file_path: Union[str, os.PathLike], offset: int, data: bytes) -> None:
    """
    Write data at a specified offset.
    Creates the file if it does not exist, and extends the file automatically if needed.

    Args:
        file_path: Path to the file
        offset: Starting offset (in bytes) to write to
        data: Bytes data to write

    Raises:
        OSError: If writing fails (e.g., permission denied)
    """
    # Create an empty file if it does not exist
    if not os.path.exists(file_path):
        open(file_path, 'wb').close()

    with open(file_path, 'r+b') as f:
        # Extend the file if the offset plus data length exceeds current size
        if offset + len(data) > os.path.getsize(file_path):
            f.seek(0, os.SEEK_END)  # Move to end of file
            # Fill any gap with zeros if offset is beyond current end
            if offset > f.tell():
                f.write(b'\x00' * (offset - f.tell()))
        f.seek(offset)
        f.write(data)


def get_file_size(file_path: Union[str, os.PathLike]) -> int:
    """
    Get the size of a file in bytes.

    Args:
        file_path: Path to the file

    Returns:
        File size in bytes

    Raises:
        FileNotFoundError: If the file does not exist
        OSError: If getting size fails
    """
    return os.path.getsize(file_path)


def ensure_file_size(file_path: Union[str, os.PathLike], required_size: int) -> None:
    """
    Ensure that the file is at least the required size; extend with zeros if necessary.

    Args:
        file_path: Path to the file
        required_size: Minimum required size in bytes
    """
    current = get_file_size(file_path) if os.path.exists(file_path) else 0
    if current < required_size:
        with open(file_path, 'ab') as f:
            f.write(b'\x00' * (required_size - current))
