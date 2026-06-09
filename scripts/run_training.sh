#!/bin/bash

#=====================================================================================
# Before running this script: set all variables and settings marked with INSERT below.
# Alternative options are commented out. In some cases, we included our own settings 
# for reference. Please check if any other settings need to be modified for your case.
# All path must be adjusted for your HPC system. Please do not hesitate to ask in 
# case of problems or questions.
#=====================================================================================

set -e
echo $! 

#=====================================================================================
# Settings
#=====================================================================================
MODELS=("rf" "xgb" "nn")  # INSERT: set the model architecture to train ("rf", "nn", "xgb")
MODEL_TASK="classification"  # INSERT: set the task for which the models are trained ("classification", "regression")
TIMESTEP="10min"  # INSERT: set the ICON output time step ("1min", "2min", "5min", "10min", "30min", "60min")
INTEGRATION_MODE="acc"  # INSERT: set whether the models are trained for instantaneous or accumulated process rates
TRANSFORM="log"  # INSERT (optional): set the transformation applied to the process rates (only tested option is "log")
SCALING_METHOD="minmax"  # INSERT (optional): set the scaling method applied to the features ("minmax", "z", "maxabs")
SAMPLE_SIZE=1e7  # INSERT (optional): set the number of samples to use for training dataset
DATASET_SPLIT=0.2  # INSERT (optional): set the dataset split ratio (0.8 for 80% training, 20% testing)
SAMPLE_FRACTION=0.05  # INSERT (optional): set the fraction of samples to use
SEED=42  # INSERT (optional): set the random seed for reproducibility

#=====================================================================================
# The names of the process rates correspond to the names used in the manuscript in 
# lowercase with a prefix "d_". For process rates that can take positive and negative
# values (Table B5), we train two models predicting only the positive (negative)
# values. This is indicated by a suffix "_pos" ("_neg").
# Note that the heterogeneous ice nucleation rate (QI\_HET) is named "d_qi_homhet".
#=====================================================================================

# List of all the dates in the training, validation and test set:
DATES="20220117 20220216 20220315 20220415 20220519 20220616 20220717 20220819 20220916 20221018 20221117 20221216 20230121 20230223 20230325 20230423 20230522 20230623 20230723"
DOMAIN="icond2"  # INSERT: set the domain for which the models are trained (only "ICON_D2" for training)

# List of selected process rates (main text) for classification and regression:
SELECTED_RATES_CLASSIFICATION="d_qr_ac d_qr_acc d_qnc_sc d_qnr_sc d_qr_evap d_qi_homhet d_qr_rf d_qr_melt d_qx_riming d_qi_dep"
SELECTED_RATES_REGRESSION="d_qr_ac d_qr_acc d_qnc_sc d_qnr_sc_pos d_qnr_sc_neg d_qr_evap d_qi_homhet d_qr_rf d_qr_melt d_qx_riming d_qi_dep_pos d_qi_dep_neg"
# List of all process rates (classification models):
ALL_PROCESS_RATES_CLASSIFICATION="d_qr_ac d_qr_acc d_qnc_sc d_qnr_sc d_qr_evap d_qsgh_evap d_qc_melt d_qr_melt d_qi_hom d_qi_homhet d_qr_rf d_qi_rf d_qg_rf d_qh_rf d_qc_rime_i d_qc_rime_s d_qc_rime_gh d_qr_rime_i d_qr_rime_s d_qr_rime_gh d_qx_riming d_qi_dep d_qs_dep d_qg_dep d_qh_dep"
# List of all process rates (regression models, pos and neg separately for the rates that can take positive and negative values):
ALL_PROCESS_RATES_REGRESSION="d_qr_ac d_qr_acc d_qnc_sc d_qnr_sc_pos d_qnr_sc_neg d_qr_evap d_qsgh_evap d_qc_melt d_qr_melt d_qi_hom d_qi_homhet d_qr_rf d_qi_rf d_qg_rf d_qh_rf d_qc_rime_i d_qc_rime_s d_qc_rime_gh d_qr_rime_i d_qr_rime_s d_qr_rime_gh d_qx_riming d_qi_dep_pos d_qi_dep_neg d_qs_dep_pos d_qs_dep_neg d_qg_dep_pos d_qg_dep_neg d_qh_dep_pos d_qh_dep_neg"
# Special cases (appendix):
WIND_RATES="d_qi_hom d_qi_homhet d_qc_melt d_qi_hom_wind d_qi_homhet_wind d_qc_melt_wind"
AVERAGE_RATES="d_qr_ac_avg d_qr_acc_avg d_qr_evap_avg"
THRESHOLD_RATES="d_qr_ac_thr d_qr_acc_thr d_qr_evap_thr"


PROCESS_RATES_CLASSIFICATION=$SELECTED_RATES_CLASSIFICATION  # INSERT: set the process rate(s) for which classification models are trained
PROCESS_RATES_REGRESSION="d_qr_ac" # "d_qr_ac d_qr_acc d_qnr_sc_pos d_qnr_sc_neg d_qr_evap d_qr_rf d_qr_melt d_qx_riming d_qi_dep_pos d_qi_dep_neg"  # TODO: change back
# $SELECTED_RATES_REGRESSION  # INSERT: set the process rate(s) for which regression models are trained

# Settings for HoreKa HPC system at KIT
EMAIL="miriam.simm@kit.edu"  # INSERT: set your email address for job notifications
NOTIFICATIONS="END,FAIL,REQUEUE"  # INSERT (optional): set notifications
ACCOUNT=hk-project-test-p0027053  # INSERT: set the account to which the compute time should be charged
CPU_PARTITION=cpuonly  # INSERT: set the CPU partition
GPU_PARTITION=accelerated  # INSERT: set the GPU partition
LARGE_PARTITION=large  # INSERT: set the large partition for jobs that require more memory 
N_TASKS_PER_NODE=76  # INSERT: set the number of tasks per node (for HoreKa system with 2x38 cores per node)
CPU_PER_TASK=1  # INSERT: set the number of CPUs per task
SET_MEM=497500mb  # INSERT: set the memory per node (for HoreKa system with 512 GB per node, adjust for other systems)
BEGIN=now  # INSERT (optional): set when the job should begin

USE_LSDF=True  # specific setting for HoreKa system at KIT, set to False if not using LSDF storage
USE_GPU=True  # INSERT: set to True if GPU should be used for training (only for NNs)
ASSIGN_ACCOUNT=True  # INSERT: set to True if the account should be assigned for job submission 

# INSERT: set the CUDA version and modules required for your system, e.g. for HoreKa system at KIT:
CUDA_VERSION="devel/cuda/12.4"
MODULES="compiler/intel/2025.1_llvm mpi/openmpi/5.0 numlib/mkl/2025.1 jupyter/base/2025-01-14"
VENV="${HOME}/Jupyter_Modules_2025/bin/activate"

# INSERT: set the job runtimes (adjust based on the expected runtime and available resources)
RUNTIME_LOAD_DATA="00:20:00"
# all other jobs runtimes are set individually

# INSERT: paths for ICON input data and output workspaces (adjust for your HPC system)
# IMPORTANT: The scripts assume that inside the ICON_INPUT_PATH, the data is organized in subdirectories named "icon_run_DATE_INTEGRATION_MODE_TIMESTEP" (e.g. "icon_run_20230623_inst_10min") and "icon_init_DATE" (e.g. "icon_init_20230623"). Please make sure that your data is organized in this way.
if [ "$TIMESTEP" = "1min" ] || [ "$TIMESTEP" = "2min" ]; then
	ICON_INPUT_PATH="${LSDF}/kit/imk-tro/projects/MOD/Gruppe_Hoose/pz4990/icon_output"
else
	ICON_INPUT_PATH="/hkfs/work/workspace/scratch/pz4990-icon_output"
fi
# ICON_INPUT_PATH="" # Workspace where ICON output is stored
OUTPUT_WS="/hkfs/work/workspace/scratch/pz4990-output_microphysical_analysis"  # INSERT: Output workspace

#=====================================================================================
# Directories
#=====================================================================================
OUTPUT_PATH="${OUTPUT_WS}/${INTEGRATION_MODE}_${TIMESTEP}" # Directory where the results will be stored

if [ "$USE_LSDF" = "True" ]; then # only for HoreKa system at KIT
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
if [ ! -d "$ICON_INPUT_PATH" ]; then
	echo "Error: Workspace $ICON_INPUT_PATH not found."
	exit 1
fi
if [ ! -d $OUTPUT_PATH ]; then
	if [ ! -d "$OUTPUT_WS" ]; then
		echo "Error: Output workspace not found."
		exit 1
	else
		mkdir -p $OUTPUT_PATH
	fi
fi

CONFIG="../configs"
CONFIG_PATH="${OUTPUT_PATH}/configs" # Directory for configuration files
DATA_PATH="${OUTPUT_PATH}/datasets/$MODEL_TASK" # Directory for generated datasets
MODEL_PATH="${OUTPUT_PATH}/saved_models/${MODEL_TASK}" # Directory for trained models
PLOT_PATH="${OUTPUT_PATH}/plots/${MODEL_TASK}" # Directory for plots
RESULTS_PATH="${OUTPUT_PATH}/results/${MODEL_TASK}" # Directory for results
SLURM_PATH="${OUTPUT_PATH}/slurm_files/${MODEL_TASK}" # Directory for slurm files
TMP_PATH="${OUTPUT_PATH}/tmp/${MODEL_TASK}" # Directory for temporary files
TUNING_PATH="${OUTPUT_PATH}/hyperparameter_tuning/${MODEL_TASK}" # Directory for tuning results

if [ ! -d $CONFIG_PATH ]; then
	mkdir -p $CONFIG_PATH
fi
if [ ! -d $DATA_PATH ]; then
	mkdir -p $DATA_PATH
fi
if [ ! -d $MODEL_PATH ]; then
	mkdir -p $MODEL_PATH
fi
if [ ! -d $PLOT_PATH ]; then
	mkdir -p $PLOT_PATH
fi
if [ ! -d $RESULTS_PATH ]; then
	mkdir -p $RESULTS_PATH
fi
if [ ! -d $SLURM_PATH ]; then
	mkdir -p $SLURM_PATH
fi
if [ ! -d $TMP_PATH ]; then
	mkdir -p $TMP_PATH
fi
if [ ! -d $TUNING_PATH ]; then
	mkdir -p $TUNING_PATH
fi

if [ "$MODEL_TASK" = "classification" ]; then
	PROCESS_RATES="$PROCESS_RATES_CLASSIFICATION"
elif [ "$MODEL_TASK" = "regression" ]; then
	PROCESS_RATES="$PROCESS_RATES_REGRESSION"
fi

#=====================================================================================
# Functions
#=====================================================================================
script_name=$(basename -- "$0")
cp "${script_name}" $OUTPUT_PATH

get_job_status() {
	local job="$1"
	sacct -j "$job" --format=JobIDRaw,State --noheader 2>/dev/null | awk -v job="$job" '$1 == job {print $2}'
}

stats() {
	local filename="$1"
	python3 -c "
import json
import numpy as np

filename = '$filename'
with open(filename) as f:
	if 'regression' in filename.lower():
		vals = [json.loads(line)['R2 (val)'] for line in f]
	else:
		vals = [json.loads(line)['F1 (val)'] for line in f]
num_all = len(vals)
vals = [val for val in vals if val > 0.0]
vals = np.array(vals)
mean = np.mean(vals)
median = np.median(vals)
num = len(vals)

print(mean, median, num, num_all)
"
}

# Manual job dependencies and resubmissions
wait_for_jobs() {
	local sleep_time="${1:-600}"
	local max_iterations="${2:-0}"
	local job_name="$3"
	local jobs=("${@:4}")
	echo "Check job status: sleep_time=$sleep_time seconds, max_iterations=$max_iterations, job_name=$job_name, jobs=${jobs[*]}"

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
			current_date_time=$(date '+%Y-%m-%d %H:%M:%S')
			if [[ -z "$status" ]]; then
                updated_jobs+=("$job")
                continue
            fi
			if [[ ! "$status" =~ ^(COMPLETED|FAILED|CANCELLED|TIMEOUT|NODE_FAIL|OUT_OF_MEMORY|UNKNOWN)(\+.*)?$ ]]; then
				echo "   ➔ $current_date_time:  Job $job is still in status $status."
				updated_jobs+=("$job")
			else
				echo "   ➔ $current_date_time:  Job $job finished with status $status." 
				if [[ "$status" =~ ^(TIMEOUT)(\+.*)?$ ]]; then
					if [[ "$job_name" =~ "hyperparameter_tuning" ]]; then
						read -r mean median num num_all <<< "$(stats "${job_to_filename[$job]}")"
						if (( $(echo "$median > 0.5" | bc -l) )) && (( $(echo "$num > 20.0" | bc -l) )); then
							echo "$current_date_time: After $num_all iterations, Median(R²/F₁) = $median and Mean(R²/F₁) = $mean calculated with $num values > 0. No further tuning needed. Resubmitting with shorter runtime to finish tuning and write config file."
							sed -i "s/#SBATCH --partition=.*/#SBATCH --partition=${CPU_PARTITION}/" "${job_to_script[$job]}"
							sed -i "s/#SBATCH --time=.*/#SBATCH --time=00:10:00/" "${job_to_script[$job]}"
							sed -i "s/python -m MPR_recovery.training.hyperparameter_tuning/python -m MPR_recovery.training.hyperparameter_tuning --finish_tuning/" "${job_to_script[$job]}"
							new_job=$(sbatch --parsable "${job_to_script[$job]}")
							echo "   ➔ $current_date_time: Resubmitted as job $new_job."
							job_resubmissions["$original_job_id"]=$((count + 1))
							job_to_script["$new_job"]="${job_to_script[$job]}"
							job_to_original_id["$new_job"]="$original_job_id"
							job_to_filename["$new_job"]="${job_to_filename[$job]}"
							updated_jobs+=("$new_job")
						else
							echo "$current_date_time: After $num_all iterations, Median(R²/F₁) = $median and Mean(R²/F₁) = $mean calculated with $num values > 0. Further tuning is needed."
							if (( count < max_iterations )); then
								echo "Job $job timed out. Resubmitting (attempt $((count + 1))/$max_iterations)."
								new_job=$(sbatch --parsable "${job_to_script[$job]}")
								echo "   ➔ Resubmitted as job $new_job."
								job_resubmissions["$original_job_id"]=$((count + 1))
								job_to_script["$new_job"]="${job_to_script[$job]}"
								job_to_original_id["$new_job"]="$original_job_id"
								job_to_filename["$new_job"]="${job_to_filename[$job]}"
								updated_jobs+=("$new_job")
							else
								echo "$current_date_time:  Job $original_job_id has been resubmitted $count times and reached the maximum number of resubmissions."
								echo "Run did not complete due to timeout."
								read -r mean median num num_all <<< "$(stats "${job_to_filename[$job]}")"
								if (( $(echo "$median > 0.25" | bc -l) )) && (( $(echo "$num_all > 20.0" | bc -l) )); then
									echo "$current_date_time: After $num_all iterations, Median(R²/F₁) = $median and Mean(R²/F₁) = $mean calculated with $num values > 0. Stopping hyperparameter tuning."
									continue
								else
									echo "$current_date_time: After $num_all iterations, Median(R²/F₁) = $median and Mean(R²/F₁) = $mean calculated with $num values > 0. Stopping hyperparameter tuning."
									exit 1 # do not exit here (other runs might still be running or pending), just do not resubmit anymore
								fi
							fi
						fi
					else
						if (( count < max_iterations )); then
							echo "$current_date_time: Job $job timed out. Resubmitting (attempt $((count + 1))/$max_iterations)."
							new_job=$(sbatch --parsable "${job_to_script[$job]}")
							echo "   ➔ $current_date_time: Resubmitted as job $new_job."
							job_resubmissions["$original_job_id"]=$((count + 1))
							job_to_script["$new_job"]="${job_to_script[$job]}"
							job_to_original_id["$new_job"]="$original_job_id"
							updated_jobs+=("$new_job")
						else
							echo "$current_date_time: Job $original_job_id has been resubmitted $count times and reached the maximum number of resubmissions."
							echo "Run did not complete due to timeout."
							exit 1 # do not exit here (other runs might still be running or pending), just do not resubmit anymore
						fi
					fi
				elif [[ "$status" =~ ^(OUT_OF_MEMORY)(\+.*)?$ ]]; then
					if [[ "$job_name" =~ "hyperparameter_tuning" ]]; then
						if (( count < max_iterations )); then
							echo "$current_date_time: Job $job ran out of memory. Resubmitting (attempt $((count + 1))/$max_iterations)."
							new_job=$(sbatch --parsable "${job_to_script[$job]}")
							echo "   ➔ $current_date_time: Resubmitted as job $new_job."
							job_resubmissions["$original_job_id"]=$((count + 1))
							job_to_script["$new_job"]="${job_to_script[$job]}"
							job_to_original_id["$new_job"]="$original_job_id"
							job_to_filename["$new_job"]="${job_to_filename[$job]}"
							updated_jobs+=("$new_job")
						else
							echo "$current_date_time: Job $original_job_id has been resubmitted $count times and reached the maximum number of resubmissions."
							echo "Run did not complete due to OOM error."
							exit 1 # do not exit here (other runs might still be running or pending), just do not resubmit anymore
						fi
					else
						echo "$current_date_time: Job $job did not complete due to OOM error."
						exit 1 # do not exit here (other runs might still be running or pending), just do not resubmit anymore
					fi
				elif [[ "$status" =~ ^(COMPLETED)(\+.*)?$ ]]; then
					echo "$current_date_time: Job $job completed successfully."
				elif [[ "$status" =~ ^(FAILED|CANCELLED|NODE_FAIL|OUT_OF_MEMORY|UNKNOWN)(\+.*)?$ ]]; then
					echo "$current_date_time: Job $job failed with status $status."
					exit 1 # do not exit here (other runs might still be running or pending), just do not resubmit anymore
				fi
			fi
		done
		remaining_jobs=("${updated_jobs[@]}")
		if [[ ${#remaining_jobs[@]} -gt 0 ]]; then
			echo "$current_date_time: ${#remaining_jobs[@]} job(s) still pending or running. Checking again in $sleep_time seconds."
			sleep "$sleep_time"
		fi
	done
	echo "$current_date_time: All jobs have finished."
}

#=====================================================================================
# Run all tasks
#=====================================================================================
log_file="${SLURM_PATH}/log_${script_name%.*}.txt"

echo "Running script: $0: Training."
echo "Log file: $log_file"
echo " "
echo "Script started at $(date)" | tee "$log_file"
echo "Script name: $script_name" | tee -a "$log_file"
echo "Script path: $0" | tee -a "$log_file"
echo " " | tee -a "$log_file"
echo "Using ICON input path $ICON_INPUT_PATH for ICON input data." | tee -a "$log_file"
echo "Using data path $DATA_PATH for data." | tee -a "$log_file"
echo "Using output path $OUTPUT_PATH for output." | tee -a "$log_file"
echo " " | tee -a "$log_file"
echo "Settings:" | tee -a "$log_file"
echo "  MODEL_TASK: $MODEL_TASK" | tee -a "$log_file"
echo "  INTEGRATION_MODE: $INTEGRATION_MODE" | tee -a "$log_file"
echo "  TIMESTEP: $TIMESTEP" | tee -a "$log_file"
echo "  PROCESS_RATES: $PROCESS_RATES" | tee -a "$log_file"
echo " " | tee -a "$log_file"

#=====================================================================================
# Data generation
#=====================================================================================
declare -A job_to_script
declare -A job_to_filename
declare -A job_to_original_id
declare -A job_resubmissions

run_scripts() {
local PROCESS_RATE=$1

echo "Running scripts for process rate: $PROCESS_RATE"
declare -a all_jobs_load_data=()
for DATE in $DATES; do
	if [ ! -e "${DATA_PATH}/${PROCESS_RATE}_${DATE}_${INTEGRATION_MODE}_${TIMESTEP}.nc" ]; then
		script_name="${MODEL_TASK}_${PROCESS_RATE}_${DATE}_load_data.sh"
		script_path="${TMP_PATH}/${script_name}"

		echo "Generating data for ${PROCESS_RATE}, ${DATE}..."
		cat > "$script_path" <<-EOF_data
		#!/bin/bash 
		#SBATCH --job-name="${TIMESTEP}_${DATE}_load_data_${PROCESS_RATE}_${MODEL_TASK}"
		#SBATCH --time=${RUNTIME_LOAD_DATA}
		#SBATCH --nodes=1
		#SBATCH --ntasks-per-node=${N_TASKS_PER_NODE}
		#SBATCH --cpus-per-task=${CPU_PER_TASK}
		#SBATCH --begin=${BEGIN}
		${ASSIGN_ACCOUNT}
		#SBATCH --partition=${CPU_PARTITION}
		${USE_LSDF}
		#SBATCH --output=${SLURM_PATH}/%x_out.txt
		#SBATCH --mail-type=FAIL
		#SBATCH --mail-user=${EMAIL}

		module load ${CUDA_VERSION} ${MODULES}
		source ${VENV}

		export OMPI_MCA_coll_hcoll_enable=0
		export PYTHONUNBUFFERED=TRUE

		mpirun -np ${N_TASKS_PER_NODE} -report-bindings python -m PRecover.training.load_data_training \
		--model_task="${MODEL_TASK}" \
		--timestep="${TIMESTEP}" \
		--integration_mode="${INTEGRATION_MODE}" \
		--sample_fraction="${SAMPLE_FRACTION}" \
		--seed="${SEED}" \
		--date="${DATE}" \
		--domain="${DOMAIN}" \
		--process_rate="${PROCESS_RATE}" \
		--data_path="${DATA_PATH}" \
		--icon_input_path="${ICON_INPUT_PATH}" \
		--config=${CONFIG} \

		EOF_data

		chmod +x "$script_path"
		job=$(sbatch --parsable "$script_path")
		job_to_script["$job"]="$script_path"
		all_jobs_load_data+=("$job")
		echo "Submitted batch job $job for date ${DATE}."
	else
		echo "Data for ${PROCESS_RATE}, ${DATE} already exists. Skipping data generation."
	fi
done

wait_for_jobs 60 2 "load_data" "${all_jobs_load_data[@]}"
echo "End of data generation loop."
echo " "

#=====================================================================================
# Hyperparameter tuning
#=====================================================================================
declare -a all_jobs_hyperparameter_tuning=()
for MODEL in "${MODELS[@]}"; do
	if [ "$MODEL" = "nn" ]; then
		PARTITION=$CPU_PARTITION
		GPU=""
		MEM=""
		RUNTIME_TUNING="06:00:00"
	elif [ "$MODEL" = "rf" ]; then
		PARTITION=$LARGE_PARTITION
		GPU=""
		MEM=""
		RUNTIME_TUNING="04:00:00"
	elif [ "$MODEL" = "xgb" ]; then
		PARTITION=$CPU_PARTITION
		GPU=""
		MEM=""
		RUNTIME_TUNING="04:00:00"
	fi
	FINISH_TUNING=""
	if awk -v task=${MODEL_TASK} -v model="${MODEL}" '
		$0 ~ "^"task":" { in_task=1; next }
		in_task && $0 ~ "^[^[:space:]]" { in_task=0 }
		in_task && $0 ~ "^[[:space:]]+"model":" { found=1; exit }
		END { exit !found }
	' "${CONFIG_PATH}/config_${PROCESS_RATE}.yml"; then
		echo "Hyperparameters found in config file. Skipping hyperparameter tuning."
	else
		if [ ! -e "${TUNING_PATH}/log_${PROCESS_RATE}_${MODEL_TASK}_${MODEL}.jsonl" ]; then
			echo "No tuning log found for ${MODEL} model. Starting hyperparameter tuning."
		else
			echo "Tuning log found for ${MODEL} model."
			if [ -f "${TUNING_PATH}/log_${PROCESS_RATE}_${MODEL_TASK}_${MODEL}.jsonl" ]; then
				read -r mean median num num_all <<< "$(stats "${TUNING_PATH}/log_${PROCESS_RATE}_${MODEL_TASK}_${MODEL}.jsonl")"
				echo "Stats for ${MODEL} model: Mean = $mean, Median = $median, Num > 0 = $num, Total Num = $num_all"
				if (( $(echo "$median > 0.5" | bc -l) )) && (( $(echo "$num > 20.0" | bc -l) )); then
					echo "Median(R²/F₁) = $median and Mean(R²/F₁) = $mean calculated with $num values > 0. No further tuning needed. Submitting job with shorter runtime to finish the hyperparameter tuning and write the config file."
					PARTITION=$CPU_PARTITION
					RUNTIME_TUNING="00:10:00"
					FINISH_TUNING="--finish_tuning=True"
				else
					echo "Median(R²/F₁) = $median and Mean(R²/F₁) = $mean calculated with $num values > 0. Further tuning is needed. Re-starting hyperparameter tuning."
				fi
			else
				echo "Tuning log file not found for ${MODEL} model. Starting hyperparameter tuning."
			fi
		fi
		script_name="${MODEL_TASK}_${MODEL}_${PROCESS_RATE}_hyperparameter_tuning.sh"
		script_path="${TMP_PATH}/${script_name}"
		echo "Hyperparameter tuning for ${PROCESS_RATE}..."
		cat > "$script_path" <<-EOF_hyperparameter_tuning
		#!/bin/bash
		#SBATCH --job-name="${TIMESTEP}_hyperparameter_tuning_${PROCESS_RATE}_${MODEL}_${MODEL_TASK}"
		#SBATCH --time=${RUNTIME_TUNING}
		#SBATCH --nodes=1
		${GPU}
		#SBATCH --ntasks-per-node=${N_TASKS_PER_NODE}
		#SBATCH --cpus-per-task=${CPU_PER_TASK}
		${MEM}
		#SBATCH --begin=${BEGIN}
		${ASSIGN_ACCOUNT}
		#SBATCH --partition=${PARTITION}
		${USE_LSDF}
		#SBATCH --output=${SLURM_PATH}/%x_out.txt
		#SBATCH --mail-type=FAIL,TIMEOUT
		#SBATCH --mail-user=${EMAIL}

		module load ${CUDA_VERSION} ${MODULES}
		source ${VENV}

		export OMPI_MCA_coll_hcoll_enable=0
		export PYTHONUNBUFFERED=TRUE

		python -m PRecover.training.hyperparameter_tuning \
		--model="${MODEL}" \
		--model_task="${MODEL_TASK}" \
		--timestep="${TIMESTEP}" \
		--integration_mode="${INTEGRATION_MODE}" \
		--transform="${TRANSFORM}" \
		--scaling_method="${SCALING_METHOD}" \
		--sample_size="${SAMPLE_SIZE}" \
		--dataset_split="${DATASET_SPLIT}" \
		--seed="${SEED}" \
		--process_rate="${PROCESS_RATE}" \
		--n_tasks=${N_TASKS_PER_NODE} \
		--config_path=${CONFIG_PATH} \
		--data_path="${DATA_PATH}" \
		--output_path="${OUTPUT_PATH}" \
		--results_path="${RESULTS_PATH}" \
		--tuning_path="${TUNING_PATH}" \
		--config=${CONFIG} \
		${FINISH_TUNING}

		EOF_hyperparameter_tuning

		chmod +x "$script_path"
		job=$(sbatch --parsable "$script_path")
		echo "Submitted batch job $job for hyperparameter tuning of ${MODEL} model with script ${script_path}."
		job_to_script["$job"]="$script_path"
		job_to_filename["$job"]="${TUNING_PATH}/log_${PROCESS_RATE}_${MODEL_TASK}_${MODEL}.jsonl"
		all_jobs_hyperparameter_tuning+=("$job")
		echo "Submitted batch job $job for ${MODEL} model."
	fi
done

wait_for_jobs 600 3 "hyperparameter_tuning" "${all_jobs_hyperparameter_tuning[@]}"
echo "End of hyperparameter tuning loop."
echo " "

#=====================================================================================
# Model training
#=====================================================================================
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
		RUNTIME_TRAINING="04:00:00"
	elif [ "$MODEL" = "rf" ]; then
		PARTITION=$CPU_PARTITION
		GPU=""
		MEM=""
		RUNTIME_TRAINING="02:00:00"
	elif [ "$MODEL" = "xgb" ]; then
		PARTITION=$CPU_PARTITION
		GPU=""
		MEM=""
		RUNTIME_TRAINING="02:00:00"
	fi
	script_name="${MODEL_TASK}_${PROCESS_RATE}_${MODEL}_training.sh"
	script_path="${TMP_PATH}/${script_name}"

	cat > "$script_path" <<-EOF_training
	#!/bin/bash
	#SBATCH --job-name="${TIMESTEP}_training_${PROCESS_RATE}_${MODEL}_${MODEL_TASK}"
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

	module load ${CUDA_VERSION} ${MODULES}
	source ${VENV}

	export OMPI_MCA_coll_hcoll_enable=0
	export PYTHONUNBUFFERED=TRUE

	python -m PRecover.training.training \
	--model="${MODEL}" \
	--model_task="${MODEL_TASK}" \
	--timestep="${TIMESTEP}" \
	--integration_mode="${INTEGRATION_MODE}" \
	--transform="${TRANSFORM}" \
	--scaling_method="${SCALING_METHOD}" \
	--sample_size="${SAMPLE_SIZE}" \
	--seed="${SEED}" \
	--process_rate="${PROCESS_RATE}" \
	--config_path=${CONFIG_PATH} \
	--data_path="${DATA_PATH}" \
	--model_path="${MODEL_PATH}" \
	--output_path="${OUTPUT_PATH}" \
	--plot_path="${PLOT_PATH}" \
	--results_path="${RESULTS_PATH}" \
	--config=${CONFIG} \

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