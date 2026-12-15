import os
import subprocess
import sys

def execute_scripts_in_folders():
    base_directory = os.path.dirname(os.path.abspath(__file__))

    for file in sorted(os.listdir(base_directory)):
        if file.endswith(".py") and file != os.path.basename(__file__):
            script_path = os.path.join(base_directory, file)

            print(f"\n{'='*60}")
            print(f"Executing: {script_path}")
            print(f"{'='*60}")

            try:
                subprocess.run(
                    [sys.executable, script_path],
                    check=True
                )
            except subprocess.CalledProcessError as e:
                print(f"\nError executing {script_path}: {e}")

if __name__ == "__main__":
    execute_scripts_in_folders()