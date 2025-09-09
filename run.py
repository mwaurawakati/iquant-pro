import os
import subprocess
import sys
import threading


def run_script(script_name, show_output=False):
    """Runs a Python script using subprocess, optionally displaying output."""
    try:
        # Get the absolute path of the script
        script_path = os.path.abspath(script_name)

        # Debugging print statements
        print(f"Debugging: script_name = {script_name}")
        print(f"Debugging: script_path = {script_path}")

        print(f"Running: {script_name}...")
        if show_output:
            process = subprocess.Popen(
                ["python3", script_path],  # Use script_path here
                stdout=sys.stdout,
                stderr=sys.stderr,
            )  # Direct output to console
            process.wait()  # Wait for the process to finish
        else:
            subprocess.run(
                ["python3", script_path],  # Use script_path here
                check=True,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )  # Suppress output
        print(f"Finished: {script_name}")
    except subprocess.CalledProcessError as e:
        print(f"Error running {script_name}: {e}")
    except FileNotFoundError:
        print(
            f"Error: {script_name} not found.  Make sure the script is in the same directory or the correct path is specified."
        )


def main():
    """Runs the scripts in the specified order using threads, selectively showing output."""
    scripts = [
        ("graduated_tokens.py", True),  # Show output
        ("data_fetch.py", True),  # Don't show output
        ("realtime_listener_simulator.py", True),  # Don't show output
        ("sniper_bot.py", True),  # Show output
    ]

    threads = []
    for script_name, show_output in scripts:
        thread = threading.Thread(target=run_script, args=(script_name, show_output))
        threads.append(thread)
        thread.start()

    for thread in threads:
        thread.join()

    print("All scripts finished.")


if __name__ == "__main__":
    main()
