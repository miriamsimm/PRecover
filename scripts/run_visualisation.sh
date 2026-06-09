#!/bin/bash

#=====================================================================================
# Before running this script: set the variables and settings marked with INSERT below.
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
PLOT_TYPE="vertical_profiles"  # INSERT: set the plot type to generate ()"vertical_profiles", "spatial_distribution")
TIMESTEP="10min"  # INSERT: set the ICON output time step ("1min", "2min", "5min", "10min", "30min", "60min")
INTEGRATION_MODE="inst"  # INSERT: set whether the models are trained for instantaneous or accumulated process rates
SEED=42  # INSERT (optional): set the random seed for reproducibility

#=====================================================================================
# The names of the process rates correspond to the names used in the manuscript in 
# lowercase with a prefix "d_". For process rates that can take positive and negative
# values (Table B5), we train two models predicting only the positive (negative)
# values. This is indicated by a suffix "_pos" ("_neg").
# Note that the heterogeneous ice nucleation rate (QI\_HET) is named "d_qi_homhet".
#=====================================================================================
DATE="20230623" # INSERT: set the date of the ICON output you want to create the plot for.
# If you want to use case study data: "20180307" for ICEPOP, "20200903" for MOSAiC

PROCESS_RATES="d_qr_ac d_qr_acc d_qr_evap d_qi_homhet d_qr_rf d_qr_melt d_qx_riming d_qi_dep"
DOMAIN="icond2"  # INSERT: set the domain of the ICON output according to the data you want to create the plot for.
# If you want to use case study data: "icepop" for ICEPOP, "mosaic" for MOSAiC

# Option to only re-create the plots (works only if the data has already been generated in a previous run)
PLOTTING_ONLY=True 

# Settings for HoreKa HPC system at KIT
EMAIL="miriam.simm@kit.edu"  # INSERT: set your email address for job notifications
NOTIFICATIONS="END,FAIL,REQUEUE"  # INSERT (optional): set notifications
ACCOUNT=hk-project-test-p0027053  # INSERT: set the account to which the compute time should be charged
PARTITION=cpuonly  # INSERT: set the CPU partition
N_TASKS_PER_NODE=76  # INSERT: set the number of tasks per node (for HoreKa system with 2x38 cores per node)
CPU_PER_TASK=1  # INSERT: set the number of CPUs per task
SET_MEM=497500mb  # INSERT: set the memory per node (for HoreKa system with 512 GB per node, adjust for other systems)
BEGIN=now  # INSERT (optional): set when the job should begin

USE_LSDF=True  # specific setting for HoreKa system at KIT, set to False if not using LSDF storage
ASSIGN_ACCOUNT=True  # INSERT: set to True if the account should be assigned for job submission 

# INSERT: set the CUDA version and modules required for your system, e.g. for HoreKa system at KIT:
CUDA_VERSION="devel/cuda/12.4"
MODULES="compiler/intel/2025.1_llvm mpi/openmpi/5.0 numlib/mkl/2025.1 jupyter/base/2025-01-14"
VENV="${HOME}/Jupyter_Modules_2025/bin/activate"

# INSERT: set the job runtime (adjust based on the expected runtime and available resources)
RUNTIME="36:00:00"

# INSERT: paths for ICON input data and output workspaces (adjust for your HPC system)
# If you want to use case study data, set the ICON_INPUT_PATH accordingly
# IMPORTANT: The scripts assume that inside the ICON_INPUT_PATH, the data is organized in subdirectories named "icon_run_DATE_INTEGRATION_MODE_TIMESTEP" (e.g. "icon_run_20230623_inst_10min") and "icon_init_DATE" (e.g. "icon_init_20230623"). Please make sure that your data is organized in this way.
if [[ $DOMAIN = "icepop" ]]; then
	ICON_INPUT_PATH="/hkfs/work/workspace/scratch/pz4990-PRecover_case_studies/icepop"
elif [[ $DOMAIN = "mosaic" ]]; then
    ICON_INPUT_PATH="/hkfs/work/workspace/scratch/pz4990-PRecover_case_studies/mosaic"
else
	if [ "$TIMESTEP" = "1min" ] || [ "$TIMESTEP" = "2min" ]; then
		ICON_INPUT_PATH="${LSDF}/kit/imk-tro/projects/MOD/Gruppe_Hoose/pz4990/icon_output"
	else
		ICON_INPUT_PATH="/hkfs/work/workspace/scratch/pz4990-icon_output"
	fi
fi

OUTPUT_WS="/hkfs/work/workspace/scratch/pz4990-output_microphysical_analysis"  # INSERT: Output workspace

#=====================================================================================
# Directories
#=====================================================================================
PREDICTION_PATH="${OUTPUT_WS}/prediction/${INTEGRATION_MODE}_${TIMESTEP}_${DOMAIN}_${DATE}" # Directory with prediction results
OUTPUT_PATH="${PREDICTION_PATH}/visualisation/data" # Directory for visualisation output
PLOT_PATH="../outputs/plots"
CONFIG_PATH="../configs"
SLURM_PATH="${PREDICTION_PATH}/slurm_files" # Directory for slurm files
TMP_PATH="${PREDICTION_PATH}/tmp" # Directory for temporary files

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
if [ ! -d $PREDICTION_PATH ]; then
	if [ ! -d "$OUTPUT_WS" ]; then
		echo "Error: Output workspace not found."
		exit 1
	else
		mkdir -p $PREDICTION_PATH
	fi
fi
if [ ! -d $OUTPUT_PATH ]; then
	mkdir -p $OUTPUT_PATH
fi
if [ ! -d $SLURM_PATH ]; then
	mkdir -p $SLURM_PATH
fi
if [ ! -d $TMP_PATH ]; then
	mkdir -p $TMP_PATH
fi

#=====================================================================================
# Functions
#=====================================================================================
script_name=$(basename -- "$0")
cp "${script_name}" "$PREDICTION_PATH"

#=====================================================================================
# Run all tasks
#=====================================================================================
log_file="${SLURM_PATH}/log_${script_name%.*}.txt"

echo "Running script: $0: Visualization."
echo "Log file: $log_file"
echo " "
echo "Script started at $(date)" | tee "$log_file"
echo "Script name: $script_name" | tee -a "$log_file"
echo " " | tee -a "$log_file"
echo "Using workspace $ICON_INPUT_PATH for ICON input data." | tee -a "$log_file"
echo "Using workspace $OUTPUT_PATH for output." | tee -a "$log_file"
echo " " | tee -a "$log_file"
echo "Settings:" | tee -a "$log_file"
echo "  MODEL_TASK: $MODEL_TASK" | tee -a "$log_file"
echo "  INTEGRATION_MODE: $INTEGRATION_MODE" | tee -a "$log_file"
echo "  TIMESTEP: $TIMESTEP" | tee -a "$log_file"
echo "  PROCESS_RATES: $PROCESS_RATES" | tee -a "$log_file"
echo " " | tee -a "$log_file"

run_scripts() {
local DATE=$1

echo "Creating plot for ${PROCESS_RATES}, ${DATE}..."
cat > "${DATE}_${PLOT_TYPE}_visualisation.sh" << EOF_plot
#!/bin/bash
#SBATCH --job-name="visualisation_${DATE}_${PLOT_TYPE}"
#SBATCH --time=${RUNTIME}
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=${N_TASKS_PER_NODE}
#SBATCH --cpus-per-task=${CPU_PER_TASK}
#SBATCH --mem=${SET_MEM}
#SBATCH --begin=${BEGIN}
#SBATCH --partition=${PARTITION}
${ASSIGN_ACCOUNT}
${USE_LSDF}
#SBATCH --output=${SLURM_PATH}/%x_%j_out.txt
#SBATCH --mail-type=${NOTIFICATIONS}
#SBATCH --mail-user=${EMAIL}

module load ${CUDA_VERSION} ${MODULES}
source ${VENV}

export OMPI_MCA_coll_hcoll_enable=0
export PYTHONUNBUFFERED=TRUE

python -m PRecover.visualisation \
--plot_type="${PLOT_TYPE}" \
--timestep="${TIMESTEP}" \
--integration_mode="${INTEGRATION_MODE}" \
--seed="${SEED}" \
--date="${DATE}" \
--domain="${DOMAIN}" \
--process_rates="${PROCESS_RATES}" \
--output_path="${OUTPUT_PATH}" \
--plot_path="${PLOT_PATH}" \
--prediction_path="${PREDICTION_PATH}" \
--config="${CONFIG_PATH}" \
--plotting_only="${PLOTTING_ONLY}" \

EOF_plot

chmod +x "${DATE}_${PLOT_TYPE}_visualisation.sh"
job=$(sbatch --parsable "${DATE}_${PLOT_TYPE}_visualisation.sh")
echo "Submitted batch job $job."
rm "${DATE}_${PLOT_TYPE}_visualisation.sh"

}

export -f run_scripts

echo "Starting processing for process rates: $PROCESS_RATES" | tee -a "$log_file"
run_scripts "$DATE" > "$log_file" 2>&1 &
exit