# Evaluating Full Mixed-Size HPWL with DREAMPlace on Free Colab / Cheap GPU

This guide outlines the exact workflow to take the macro placement files generated locally on your MacBook (via your Coarse-to-Fine + Congestion-Aware WireMask optimizer) and evaluate their **Full Mixed-Size Half-Perimeter Wirelength (HPWL)** using **DREAMPlace**—matching the exact experimental protocol used in **Table 3 of Shi et al. (NeurIPS 2023)**.

---

## Overview of the Two-Machine Workflow

1. **Local MacBook (CPU / NumPy):** Run all 20 seeds of your `CoarseToFineCongestionWireMask` optimizer across the ISPD 2005 (`adaptec1–4`, `bigblue1–4`) and ICCAD 2004 benchmarks. Export the best macro coordinates for each circuit into standard `.pl` (Bookshelf placement) files.
2. **Cloud GPU (~30–60 Minutes Total):** Spin up a single GPU instance (free Google Colab T4 or a ~$0.20/hr RTX 3090/4090 pod on RunPod/Vast.ai), load the pre-built DREAMPlace Docker container, fix your macro coordinates, and run standard-cell placement + legalization to obtain **Full Mixed-Size HPWL**.

---

## Step 1: Export Macro Coordinates from Your MacBook

After running your optimizer locally, save the final macro positions in **Bookshelf `.pl` format** (the native format used by ISPD 2005 benchmarks and DREAMPlace).

Use the following helper function in your local Python script to export each circuit's best layout:

```python
def export_bookshelf_pl(benchmark_dir, circuit_name, macro_names, physical_coords, output_pl_path):
    """
    Updates the original Bookshelf .pl file with optimized macro coordinates
    and marks macros as /FIXED so DREAMPlace only places standard cells.
    
    Args:
        benchmark_dir: Path to original ISPD benchmark folder (e.g., './benchmarks/adaptec1')
        circuit_name: Name of circuit (e.g., 'adaptec1')
        macro_names: List of macro node names in order
        physical_coords: (M, 2) array of physical bottom-left (x, y) coordinates
        output_pl_path: Destination path for the generated .pl file
    """
    orig_pl = f"{benchmark_dir}/{circuit_name}.pl"
    macro_map = {
        name: (int(round(x)), int(round(y)))
        for name, (x, y) in zip(macro_names, physical_coords)
    }

    with open(orig_pl, "r") as fin, open(output_pl_path, "w") as fout:
        for line in fin:
            parts = line.strip().split()
            if len(parts) >= 5 and parts[0] in macro_map:
                new_x, new_y = macro_map[parts[0]]
                orientation = parts[4] if len(parts) >= 5 else "N"
                fout.write(f"{parts[0]}\t{new_x}\t{new_y}\t:\t{orientation}\t/FIXED\n")
            else:
                fout.write(line)
```

Zip all generated `.pl` files into a single archive (`my_macro_placements.zip`) ready for upload.

---

## Step 2: Launch a GPU Environment (Two Options)

### Option A: Cheap Cloud GPU (Recommended — Zero Compilation Needed)
Using **RunPod** or **Vast.ai** ($0.15–$0.30/hr for an RTX 3090 or T4) lets you pull the official pre-compiled **DREAMPlace Docker image**, saving ~25 minutes of C++/CUDA build time.

1. Rent any Linux GPU pod with **CUDA 11.8+** and **20 GB disk space**.
2. Select or pull the official DREAMPlace image:
   ```bash
   docker pull limbo018/dreamplace:cuda
   ```
3. Start an interactive container with GPU access and mount your workspace:
   ```bash
   docker run --gpus all -it -v $(pwd):/workspace limbo018/dreamplace:cuda bash
   ```

### Option B: Free Google Colab (T4 GPU)
If using Google Colab (**Runtime → Change runtime type → T4 GPU**), run the following setup cell to clone and build DREAMPlace:

```bash
!git clone --recursive https://github.com/limbo018/DREAMPlace.git
%cd DREAMPlace
!mkdir build && cd build && cmake .. -DCMAKE_INSTALL_PREFIX=/content/DREAMPlace/install && make -j4 && make install
```
*(Note: Building from source on Colab takes ~15–20 minutes, leaving ~40 minutes of free runtime to evaluate all 8 benchmarks.)*

---

## Step 3: Download ISPD Benchmarks & Upload Your `.pl` Files

Inside your DREAMPlace root directory (`/DREAMPlace/install` in Docker or `/content/DREAMPlace/install` in Colab):

1. Run the built-in benchmark download script to fetch the ISPD 2005 suite (`adaptec1–4`, `bigblue1–4`):
   ```bash
   python benchmarks/ispd2005/download.py
   ```
2. Upload `my_macro_placements.zip` and extract your `.pl` files into a dedicated directory:
   ```bash
   mkdir -p /workspace/custom_macros
   unzip my_macro_placements.zip -d /workspace/custom_macros/
   ```

---

## Step 4: Configure DREAMPlace for Fixed-Macro Evaluation

In Shi et al. (2023), **DREAMPlace** is configured to keep the placed macros fixed while running GPU-accelerated analytical placement + legalization (`NTUplace3` or `Abacus`) on all movable standard cells.

Create a Python evaluation runner (`eval_all_mixed_size.py`) inside `/DREAMPlace/install` that dynamically generates a `.json` config for each circuit pointing to your custom `.pl` file:

```python
import json
import os
import subprocess
import re

CIRCUITS = [
    "adaptec1", "adaptec2", "adaptec3", "adaptec4",
    "bigblue1", "bigblue2", "bigblue3", "bigblue4"
]

BASE_CONFIG_DIR = "test/ispd2005"
CUSTOM_PL_DIR = "/workspace/custom_macros"
RESULTS_FILE = "/workspace/mixed_size_hpwl_results.txt"

def run_dreamplace_eval(circuit):
    base_json_path = os.path.join(BASE_CONFIG_DIR, f"{circuit}.json")
    with open(base_json_path, "r") as f:
        cfg = json.load(f)

    # Point DREAMPlace to your custom .pl file where macros are marked /FIXED
    custom_pl = os.path.join(CUSTOM_PL_DIR, f"{circuit}.pl")
    cfg["pl_input"] = custom_pl
    
    # Ensure standard-cell global placement, legalization, and detailed placement run
    cfg["global_place_flag"] = 1
    cfg["legalize_flag"] = 1
    cfg["detailed_place_flag"] = 1
    cfg["gp_noise_ratio"] = 0.025
    cfg["result_dir"] = f"results/{circuit}_c2f_wm"

    temp_json = f"/tmp/{circuit}_eval.json"
    with open(temp_json, "w") as f:
        json.dump(cfg, f, indent=2)

    print(f"--- Running DREAMPlace on {circuit} ---")
    proc = subprocess.run(
        ["python", "dreamplace/Placer.py", temp_json],
        capture_output=True, text=True
    )

    # Parse final legalized / detailed placement HPWL from DREAMPlace stdout
    hpwl_matches = re.findall(r"detailed placement HPWL:\s*([0-9.eE+-]+)", proc.stdout)
    if not hpwl_matches:
        hpwl_matches = re.findall(r"legalization HPWL:\s*([0-9.eE+-]+)", proc.stdout)
    
    final_hpwl = float(hpwl_matches[-1]) if hpwl_matches else None
    return final_hpwl, proc.stdout

with open(RESULTS_FILE, "w") as out:
    out.write("Circuit\tFull_Mixed_Size_HPWL\n")
    for c in CIRCUITS:
        hpwl, log = run_dreamplace_eval(c)
        print(f"{c}: Full Mixed-Size HPWL = {hpwl}")
        out.write(f"{c}\t{hpwl}\n")
```

Run the batch evaluation across all 8 circuits:
```bash
python eval_all_mixed_size.py
```

---

## Step 5: Verify Runtime & Format Your Paper Table

* **Expected Runtime:** On a T4 or RTX 3090 GPU, DREAMPlace completes global placement, legalization, and detailed placement for `adaptec1–4` in **10–25 seconds per circuit**, and `bigblue1–4` (up to 2.1M cells) in **40–90 seconds per circuit**. All 8 circuits finish in **under 10 minutes**.
* **Sanity Check:** Verify in the log output that the macro coordinates in the final `.gp.pl` output file match your input `.pl` coordinates (confirming `/FIXED` was respected).
* **Table Comparison:** Record the resulting `Full_Mixed_Size_HPWL` values (typically reported in units of $\times 10^7$ or $\times 10^8$ to match Shi et al. Table 3) directly alongside the published numbers for **DREAMPlace**, **PRNet**, **MaskPlace**, and **WireMask-EA**.