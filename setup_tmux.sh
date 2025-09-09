#!/bin/bash

SESSION="iquant"

# Start new tmux session in detached mode
tmux new-session -d -s $SESSION

# Run setup in first pane (main)
tmux send-keys -t $SESSION "git clone https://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@github.com/morceautrou26/iquant-pro.git" C-m
tmux send-keys -t $SESSION "cd iquant-pro" C-m
tmux send-keys -t $SESSION "apt update && apt install python3-venv -y" C-m
tmux send-keys -t $SESSION "cd APP" C-m
tmux send-keys -t $SESSION "python3 -m venv venv" C-m
tmux send-keys -t $SESSION "source venv/bin/activate" C-m
tmux send-keys -t $SESSION "pip install --upgrade pip aiohttp requests websocket" C-m

# Wait for a few seconds for installs to finish (optional)
tmux send-keys -t $SESSION "sleep 3" C-m

# Split horizontally and activate venv in second pane
tmux split-window -h -t $SESSION
tmux send-keys -t $SESSION "cd iquant-pro/APP && source venv/bin/activate" C-m

# Split vertically in the first (left) pane and activate venv
tmux select-pane -t $SESSION:0.0
tmux split-window -v -t $SESSION
tmux send-keys -t $SESSION "cd iquant-pro/APP && source venv/bin/activate" C-m

# Attach to session
tmux attach -t $SESSION
