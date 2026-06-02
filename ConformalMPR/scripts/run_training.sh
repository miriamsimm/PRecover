#!/bin/bash

#================================================================================
# Before running this scipt: set the variables and settings marked with INSERT 
# below. Alternative options are commented out. In some cases, we included our
# own settings for reference. Please check if any other settings need to be 
# modified for your case. All path must be adjusted for your HPC system. Please
# do not hesitate to ask in case of problems or questions.
#================================================================================

set -e
echo $! 

#================================================================================
# Settings
#================================================================================
METHOD="cqr" # "scp" 
MODELS=("nn") # "rf" "xgb"
# The names of the process rates correspond to the names used in the manuscript in lowercase with a prefix "d_".
# For process rates that can take positive and negative values (Table B5), we train two models predicting only the 
# positive (negative) values. This is indicated by a suffix "_pos" ("_neg").
# Note that the heterogeneous ice nucleation rate (QI\_HET) is named "d_qi_homhet".
PROCESS_RATES="d_qr_ac d_qr_acc d_qnc_sc d_qnr_sc d_qr_evap d_qi_homhet d_qr_rf d_qr_melt d_qx_riming d_qi_dep_pos d_qi_dep_neg"
TIMESTEP="10min" # # "1min", "10min", "30min"
INTEGRATION_MODE="acc" # "inst"
TRANSFORM="log"
SCALING_METHOD="minmax"
LOSS_FUNCTION="quantile_loss"
SAMPLE_SIZE=1e7
DATASET_SPLIT=0.2
SEED=42

EMAIL="" # INSERT email for notifications
NOTIFICATIONS="END,FAIL,REQUEUE"
ACCOUNT="" # INSERT slurm account
CPU_PARTITION="" # INSERT name of CPU partition
GPU_PARTITION="" # INSERT name of GPU partition
N_TASKS_PER_NODE=76
CPU_PER_TASK=1
SET_MEM=497500mb
BEGIN=now

USE_LSDF=True # Specific setting for HoreKa HPC system at KIT 
USE_GPU=True
ASSIGN_ACCOUNT=True

# Specific setting for HoreKa HPC system at KIT 
CUDA_VERSION="devel/cuda/12.4" # INSERT
MODULE="compiler/intel/2025.1_llvm mpi/openmpi/5.0 numlib/mkl/2025.1 jupyter/base/2025-01-14" # INSERT
VENV="${HOME}/Jupyter_Modules_2025/bin/activate" # INSERT

INPUT_DATA_REGRESSION="" # path to input data (preprocessed datasets for regression)
INPUT_DATA_CLASSIFICATION="" # path to input data (preprocessed datasets for classification)
# Specific setting for HoreKa HPC system at KIT 
OUTPUT_PATH="/hkfs/work/workspace/scratch/pz4990-output_training/${INTEGRATION_MODE}_${TIMESTEP}" # path to output directory for conformal prediction results
RESULTS_PATH="${OUTPUT_PATH}/conformal_prediction_twostep"
MODEL_PATH="${RESULTS_PATH}/saved_models/${METHOD}"
CONFIG="../configs"

#================================================================================
# Directories
#================================================================================
if [ "$USE_LSDF" = "True" ]; then
	USE_LSDF="#SBATCH --constraint=LSDF"
else
	USE_LSDF=""
fi
if [[ "$USE_GPU" != "True" && "$USE_GPU" != "False" ]]; then
	echo "Error: USE_GPU must be set to 'True' or 'False'."
	exit 1
fi
if [ "$ASSIGN_ACCOUNT" = "True" ]; then
	ASSIGN_ACCOUNT="#SBATCH --account=${ACCOUNT}"
else
	ASSIGN_ACCOUNT=""
fi

if [ ! -d $OUTPUT_PATH ]; then # settings for HoreKa HPC system at KIT
	if [ ! -d "/hkfs/work/workspace/scratch/pz4990-output_training/" ]; then
		echo "Error: Output workspace not found."
		exit 1
	else
		mkdir -p $OUTPUT_PATH
	fi
fi
if [ ! -d $MODEL_PATH ]; then
    mkdir -p $MODEL_PATH
fi

SLURM_PATH="${OUTPUT_PATH}/slurm_files" # Directory for slurm files
TMP_PATH="${OUTPUT_PATH}/tmp" # Directory for temporary files

if [ ! -d $SLURM_PATH ]; then
	mkdir -p $SLURM_PATH
fi
if [ ! -d $TMP_PATH ]; then
	mkdir -p $TMP_PATH
fi

script_name=$(basename -- "$0")
cp "${script_name}" $OUTPUT_PATH/${script_name}

get_job_status() {
	local job="$1"
	sacct -j "$job" --format=JobIDRaw,State --noheader 2>/dev/null | awk -v job="$job" '$1 == job {print $2}'
}

wait_for_jobs() {
	local sleep_time="${1:-600}"
	local max_iterations="${2:-0}"
	local job_name="$3"
	local jobs=("${@:4}")

	local remaining_jobs=("${jobs[@]}")
	if [[ ${#remaining_jobs[@]} -eq 0 ]]; then
		echo "No jobs to wait for."
		return
	fi

	while [[ ${#remaining_jobs[@]} -gt 0 ]]; do
		echo "Remaining jobs:" "${remaining_jobs[@]}"
		local updated_jobs=() # Array to store jobs that are still pending or running
		for job in "${remaining_jobs[@]}"; do
			local status
			status=$(get_job_status "$job")
			local original_job_id="${job_to_original_id[$job]:-$job}"
			local count="${job_resubmissions[$original_job_id]:-0}"
			if [[ -z "$status" ]]; then
                updated_jobs+=("$job")
                continue
            fi
			if [[ ! "$status" =~ ^(COMPLETED|FAILED|CANCELLED|TIMEOUT|NODE_FAIL|OUT_OF_MEMORY|UNKNOWN)(\+.*)?$ ]]; then
				updated_jobs+=("$job")
			else
				echo "   ➔ Job $job finished with status $status." 
				if [[ "$status" =~ ^(TIMEOUT)(\+.*)?$ ]]; then
					if (( count < max_iterations )); then
						echo "Job $job timed out. Resubmitting (attempt $((count + 1))/$max_iterations)."
						new_job=$(sbatch --parsable "${job_to_script[$job]}")
						echo "   ➔ Resubmitted as job $new_job."
						job_resubmissions["$original_job_id"]=$((count + 1))
						job_to_script["$new_job"]="${job_to_script[$job]}"
						job_to_original_id["$new_job"]="$original_job_id"
						updated_jobs+=("$new_job")
					else
						echo "Job $original_job_id has been resubmitted $count times and reached the maximum number of resubmissions."
						echo "Run did not complete due to timeout."
						exit 1
					fi
				elif [[ "$status" =~ ^(OUT_OF_MEMORY)(\+.*)?$ ]]; then
					echo "Job $job did not complete due to OOM error."
					exit 1
				elif [[ "$status" =~ ^(COMPLETED)(\+.*)?$ ]]; then
					echo "Job $job completed successfully."
				elif [[ "$status" =~ ^(FAILED|CANCELLED|NODE_FAIL|OUT_OF_MEMORY|UNKNOWN)(\+.*)?$ ]]; then
					echo "Job $job failed with status $status."
					exit 1
				fi
			fi
		done
		remaining_jobs=("${updated_jobs[@]}")
		if [[ ${#remaining_jobs[@]} -gt 0 ]]; then
			echo "${#remaining_jobs[@]} job(s) still pending or running. Checking again in $sleep_time seconds."
			sleep "$sleep_time"
		fi
	done
	echo "All jobs have finished."
}

#================================================================================
# Run all tasks sequentially
#================================================================================
log_file="${SLURM_PATH}/log_${script_name%.*}.txt"

#================================================================================
# Model training
#================================================================================
declare -A job_to_script
declare -A job_to_original_id
declare -A job_resubmissions

run_scripts() {
local PROCESS_RATE=$1

declare -a all_jobs_training=()
for MODEL in "${MODELS[@]}"; do
	echo "Training $MODEL for ${PROCESS_RATE}..."
	if [ "$MODEL" = "nn" ]; then
		if [ "$USE_GPU" = "True" ]; then
			PARTITION=$GPU_PARTITION
			GPU="#SBATCH --gres=gpu:1"
			MEM="#SBATCH --mem=${SET_MEM}"
		else
			PARTITION=$CPU_PARTITION
			GPU=""
			MEM=""
		fi
		RUNTIME_TRAINING="00:30:00"
	elif [ "$MODEL" = "rf" ]; then
		PARTITION=$CPU_PARTITION
		GPU=""
		MEM=""
		RUNTIME_TRAINING="00:30:00"
	elif [ "$MODEL" = "xgb" ]; then
		PARTITION=$CPU_PARTITION
		GPU=""
		MEM=""
		RUNTIME_TRAINING="00:30:00"
	fi
	script_name="${PROCESS_RATE}_${MODEL}_training.sh"
	script_path="${TMP_PATH}/${script_name}"

	cat > "$script_path" <<-EOF_training
	#!/bin/bash
	#SBATCH --job-name="${TIMESTEP}_${INTEGRATION_MODE}_training_${PROCESS_RATE}_${MODEL}"
	#SBATCH --time=${RUNTIME_TRAINING}
	#SBATCH --nodes=1
	${GPU}
	#SBATCH --ntasks-per-node=${N_TASKS_PER_NODE}
	#SBATCH --cpus-per-task=${CPU_PER_TASK}
	${MEM}
	#SBATCH --begin=${BEGIN}
	${ASSIGN_ACCOUNT}
	#SBATCH --partition=${PARTITION}
	${USE_LSDF}
	#SBATCH --output=${SLURM_PATH}/%x_%j_out.txt
	#SBATCH --mail-type=${NOTIFICATIONS}
	#SBATCH --mail-user=${EMAIL}

	module load ${CUDA_VERSION} ${MODULE}
	source ${VENV}

	export OMPI_MCA_coll_hcoll_enable=0
	export PYTHONUNBUFFERED=TRUE

	python -m ConformalMPR.training.training \
	--seed="${SEED}" \
    --model="${MODEL}" \
	--method="${METHOD}" \
	--process_rate="${PROCESS_RATE}" \
	--input_data_regression="${INPUT_DATA_REGRESSION}" \
	--input_data_classification="${INPUT_DATA_CLASSIFICATION}" \
	--output_path="${OUTPUT_PATH}" \
    --model_path="${MODEL_PATH}" \
	--config="${CONFIG}" \
	--timestep="${TIMESTEP}" \
	--integration_mode="${INTEGRATION_MODE}" \
    --transform="${TRANSFORM}" \
	--scaling_method="${SCALING_METHOD}" \
    --loss_function=${LOSS_FUNCTION} \
	--sample_size="${SAMPLE_SIZE}" \
    --dataset_split="${DATASET_SPLIT}"
	EOF_training

	chmod +x "$script_path"
	job=$(sbatch --parsable "$script_path")
	job_to_script["$job"]="$script_path"
	all_jobs_training+=("$job")
	echo "Submitted batch job $job for ${MODEL} model."
done

wait_for_jobs 600 3 "training" "${all_jobs_training[@]}"
echo "End of model training loop."
}

export -f wait_for_jobs
export -f run_scripts

for PROCESS_RATE in $PROCESS_RATES; do (
	echo "Running process rate: $PROCESS_RATE" | tee -a "$log_file"
	local_log_file="${SLURM_PATH}/log_${script_name%.*}_${PROCESS_RATE}.txt"
	run_scripts "$PROCESS_RATE" > "$local_log_file" 2>&1 &
) &
done

wait 
exit