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
MODEL_TASK="recalculation"
TIMESTEP="10min"  # INSERT: set the ICON output time step
INTEGRATION_MODE="inst"
SAMPLE_SIZE=1e7  # INSERT (optional): set the number of samples to use for the recalculation
SAMPLE_FRACTION=0.5  # INSERT (optional): set the fraction of samples to use
SEED=42  # INSERT (optional): set the random seed for reproducibility

#=====================================================================================
# The names of the process rates correspond to the names used in the manuscript in 
# lowercase with a prefix "d_". For process rates that can take positive and negative
# values (Table B5), we train two models predicting only the positive (negative)
# values. This is indicated by a suffix "_pos" ("_neg").
# Note that the heterogeneous ice nucleation rate (QI\_HET) is named "d_qi_homhet".
#=====================================================================================

# List of all the dates in the dataset for the recaluclation (corresponds to test set)
DATES="20230121 20230223 20230325 20230423 20230522 20230623 20230723"
DOMAIN="ICON_D2"

# List of selected process rates (main text)
PROCESS_RATES="d_qr_ac d_qr_acc d_qnc_sc d_qnr_sc d_qr_evap d_qr_rf d_qr_melt d_qi_dep"

# Settings for HoreKa HPC system at KIT
EMAIL="miriam.simm@kit.edu"  # INSERT: set your email address for job notifications
NOTIFICATIONS="END,FAIL,REQUEUE"  # INSERT (optional): set notifications
ACCOUNT=hk-project-test-p0027053  # INSERT: set the account to which the compute time should be charged
CPU_PARTITION=cpuonly  # INSERT: set the CPU partition
N_TASKS_PER_NODE=76  # INSERT: set the number of tasks per node (for HoreKa system with 2x38 cores per node)
CPU_PER_TASK=1  # INSERT: set the number of CPUs per task
BEGIN=now  # INSERT (optional): set when the job should begin

USE_LSDF=True  # specific setting for HoreKa system at KIT, set to False if not using LSDF storage

# INSERT: set the CUDA version and modules required for your system, e.g. for HoreKa system at KIT:
CUDA_VERSION="devel/cuda/12.4"
MODULES="compiler/intel/2025.1_llvm mpi/openmpi/5.0 numlib/mkl/2025.1 jupyter/base/2025-01-14"
VENV="${HOME}/Jupyter_Modules_2025/bin/activate"

# INSERT: set the job runtimes (adjust based on the expected runtime and available resources)
RUNTIME_LOAD_DATA="02:00:00" 
RUNTIME_RECALCULATION="00:07:00"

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
DATA_PATH="${OUTPUT_PATH}/datasets/$MODEL_TASK" # Directory for generated datasets
PLOT_PATH="${OUTPUT_PATH}/plots/${MODEL_TASK}" # Directory for plots
SLURM_PATH="${OUTPUT_PATH}/slurm_files/${MODEL_TASK}" # Directory for slurm files
TMP_PATH="${OUTPUT_PATH}/tmp/${MODEL_TASK}" # Directory for temporary files

if [ ! -d $DATA_PATH ]; then
	mkdir -p $DATA_PATH
fi
if [ ! -d $SLURM_PATH ]; then
	mkdir -p $SLURM_PATH
fi
if [ ! -d $TMP_PATH ]; then
	mkdir -p $TMP_PATH
fi
if [ ! -d $PLOT_PATH ]; then
	mkdir -p $PLOT_PATH
fi

#=====================================================================================
# Functions
#=====================================================================================
script_name=$(basename -- "$0")
cp "${script_name}" "$OUTPUT_PATH"

get_job_status() {
	local job="$1"
	sacct -j "$job" --format=JobIDRaw,State --noheader 2>/dev/null | awk -v job="$job" '$1 == job {print $2}'
}

wait_for_jobs() {
	local sleep_time="${1:-600}"
	local jobs=("${@:2}")
	
	local remaining_jobs=("${jobs[@]}")
	if [[ ${#remaining_jobs[@]} -eq 0 ]]; then
		echo "No jobs to wait for."
		return
	fi

	while [[ ${#remaining_jobs[@]} -gt 0 ]]; do
		echo "Remaining jobs:" "${remaining_jobs[@]}"
		local updated_jobs=()
		for job in "${remaining_jobs[@]}"; do
			local status
			status=$(get_job_status "$job")

			if [[ -z "$status" ]]; then
				updated_jobs+=("$job")
				continue
			fi

			if [[ ! "$status" =~ ^(COMPLETED|FAILED|CANCELLED|TIMEOUT|NODE_FAIL|OUT_OF_MEMORY|UNKNOWN)(\+.*)?$ ]]; then
				updated_jobs+=("$job")
			else
				echo "   ➔ Job $job finished with status $status" 
				if [[ "$status" =~ ^(FAILED|CANCELLED|TIMEOUT|NODE_FAIL|OUT_OF_MEMORY|UNKNOWN)(\+.*)?$ ]]; then
					echo "Job $job failed with status $status."
					exit 1
				elif [[ "$status" == "COMPLETED" ]]; then
					echo "Job $job completed successfully."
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

echo "Running script: $0: Recalculation baseline."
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
echo "PROCESS_RATES: $PROCESS_RATES" | tee -a "$log_file"
echo " " | tee -a "$log_file"

#================================================================================
# Run scripts
#================================================================================
run_scripts() {
local PROCESS_RATE=$1

#================================================================================
# Data generation
#================================================================================
echo "Running scripts for process rate: $PROCESS_RATE"
declare -a all_jobs_load_data=()
for DATE in $DATES; do
	if [ ! -e "${DATA_PATH}/${PROCESS_RATE}_${DATE}_${INTEGRATION_MODE}_${TIMESTEP}.nc" ]; then
		if [[ ${PROCESS_RATE} = "d_qr_melt" ]]; then
			PARTITION=large
		else 
			PARTITION=$CPU_PARTITION
		fi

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
		#SBATCH --partition=${PARTITION}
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
		all_jobs_load_data+=("$job")
		echo "Submitted batch job $job for date ${DATE}."
	else
		echo "Data for ${PROCESS_RATE}, ${DATE} already exists. Skipping data generation."
	fi
done

wait_for_jobs 60 "${all_jobs_load_data[@]}"
echo "End of data generation loop."
echo " "

#================================================================================
# Recalculation
#================================================================================
declare -a all_jobs_recalculation=()
script_name="${PROCESS_RATE}_recalculation.sh"
script_path="${TMP_PATH}/${script_name}"

echo "Running script for ${PROCESS_RATE}..."
cat > "$script_path" <<-EOF_recalculation
#!/bin/bash
#SBATCH --job-name="recalculation_${PROCESS_RATE}"
#SBATCH --time=${RUNTIME_RECALCULATION}
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=${N_TASKS_PER_NODE}
#SBATCH --cpus-per-task=${CPU_PER_TASK}
#SBATCH --begin=${BEGIN}
${ASSIGN_ACCOUNT}
#SBATCH --partition=${CPU_PARTITION}
${USE_LSDF}
#SBATCH --output=${SLURM_PATH}/%x_%j_out.txt
#SBATCH --mail-type=${NOTIFICATIONS}
#SBATCH --mail-user=${EMAIL}

module load ${CUDA_VERSION} ${MODULES}
source ${VENV}

export OMPI_MCA_coll_hcoll_enable=0
export PYTHONUNBUFFERED=TRUE

python -m PRecover.training.recalculation \
--model_task="${MODEL_TASK}" \
--timestep="${TIMESTEP}" \
--integration_mode="${INTEGRATION_MODE}" \
--sample_size="${SAMPLE_SIZE}" \
--seed="${SEED}" \
--process_rate="${PROCESS_RATE}" \
--data_path="${DATA_PATH}" \
--output_path="${OUTPUT_PATH}" \
--plot_path="${PLOT_PATH}" \
--config=${CONFIG} \

EOF_recalculation

chmod +x "$script_path"
job=$(sbatch --parsable "$script_path")
all_jobs_recalculation+=("$job")
echo "Submitted batch job $job."

wait_for_jobs 60 "${all_jobs_recalculation[@]}"
echo "End of recalculation loop."
echo " "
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