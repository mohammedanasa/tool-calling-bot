import sys
from .tools_helper import tool
import subprocess


@tool
def Read(file_path: str) -> str:
    """Read and return the contents of a file.
    :param file_path: The path to the file to read.
    """
    try:
        with open(file_path, "r") as f:
            return f.read()

    except Exception as e:
        error_msg = f"Error reading file: {e}"
        print(error_msg, file=sys.stderr)
        return error_msg


@tool
def Write(file_path: str, content: str) -> str:
    """Write content to a file.
    :param file_path: The path of the file to write to.
    :param content: The content to write to the file.
    """
    try:
        with open(file_path, "w") as f:
            f.write(content)
        return f"Successfully wrote to {file_path}"
    except Exception as e:
        error_msg = f"Error writing to file: {e}"
        print(error_msg, file=sys.stderr)
        return error_msg


@tool
def Bash(command: str) -> str:
    """Execute a shell command
    :param command: The command to execute
    """
    result = subprocess.run(command.split(), capture_output=True, text=True)
    if result.stderr:
        return result.stderr
    return result.stdout