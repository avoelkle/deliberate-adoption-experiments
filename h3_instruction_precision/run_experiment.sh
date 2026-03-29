#!/bin/bash
#
# H3 Instruction Precision Experiment
# Runs three prompt tiers (novice, intermediate, expert) through Claude CLI
# Each tier is run 5 times to capture stochastic variation
#
# IMPORTANT: Claude runs in an ISOLATED directory containing ONLY panel_data.csv.
# This prevents context contamination — without isolation, Claude can read
# generate_data.py and discover the true DGP, making all prompt tiers equivalent.
#
# Usage: cd experiments/h3_instruction_precision && bash run_experiment.sh
#
# Prerequisites:
#   - Claude CLI installed and authenticated
#   - panel_data.csv generated (run: python3 generate_data.py)
#   - pip install numpy pandas statsmodels linearmodels (for analysis code)

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROMPTS_DIR="$SCRIPT_DIR/prompts"
RESULTS_DIR="$SCRIPT_DIR/results"
DATA_FILE="$SCRIPT_DIR/panel_data.csv"

# Check prerequisites
if [ ! -f "$DATA_FILE" ]; then
    echo "Error: panel_data.csv not found. Run 'python3 generate_data.py' first."
    exit 1
fi

if ! command -v claude &> /dev/null; then
    echo "Error: claude CLI not found. Install Claude Code first."
    exit 1
fi

# Ensure required Python packages are available for the LLM's generated code
pip install statsmodels linearmodels --break-system-packages --quiet 2>/dev/null || true

# Create an isolated sandbox directory containing ONLY the data file.
# This prevents Claude from discovering generate_data.py or other experiment
# artifacts that would reveal the DGP and bias every tier toward the correct answer.
SANDBOX_DIR=$(mktemp -d)
cp "$DATA_FILE" "$SANDBOX_DIR/panel_data.csv"
chmod 444 "$SANDBOX_DIR/panel_data.csv"  # Read-only: prevent Claude from overwriting
echo "Sandbox directory: $SANDBOX_DIR (contains only panel_data.csv, read-only)"

# Cleanup sandbox on exit
trap "rm -rf '$SANDBOX_DIR'" EXIT

# Create results directory
mkdir -p "$RESULTS_DIR"

TIERS=("novice" "intermediate" "expert")
N_RUNS=20

echo "=========================================="
echo "H3 Instruction Precision Experiment"
echo "=========================================="
echo "Tiers: ${TIERS[*]}"
echo "Runs per tier: $N_RUNS"
echo "Data: $DATA_FILE"
echo "Sandbox: $SANDBOX_DIR"
echo "=========================================="
echo ""

for tier in "${TIERS[@]}"; do
    PROMPT_FILE="$PROMPTS_DIR/${tier}.txt"

    if [ ! -f "$PROMPT_FILE" ]; then
        echo "Error: Prompt file not found: $PROMPT_FILE"
        exit 1
    fi

    PROMPT=$(cat "$PROMPT_FILE")

    for run in $(seq 1 $N_RUNS); do
        OUTPUT_FILE="$RESULTS_DIR/${tier}_run${run}.txt"

        # Skip if output already exists (allows resuming interrupted runs)
        if [ -f "$OUTPUT_FILE" ]; then
            echo "[$tier] Run $run/$N_RUNS — already exists, skipping."
            continue
        fi

        echo "[$tier] Run $run/$N_RUNS ..."

        # Run Claude in print mode from the SANDBOX directory.
        # Isolation measures:
        #   - Sandbox dir contains ONLY panel_data.csv (no generate_data.py, no experiment code)
        #   - -p (print mode): one-shot session, no conversation history between runs
        #   - --no-session-persistence: session not saved to disk
        #   - --model: pinned to specific model for reproducibility
        (cd "$SANDBOX_DIR" && claude -p "$PROMPT" \
            --allowedTools "Bash(execute analysis code),Read(read data files)" \
            --no-session-persistence \
            --model sonnet \
            --output-format text) \
            > "$OUTPUT_FILE" 2>/dev/null

        echo "[$tier] Run $run saved to: $OUTPUT_FILE"
    done

    echo ""
done

echo "=========================================="
echo "Experiment complete."
echo "Results saved to: $RESULTS_DIR/"
echo ""
echo "Next: run 'python3 evaluate.py' to score outputs."
echo "=========================================="
