# ===============================================================
# USAT Designer Lab - Random Parameter Sampling Generation Script
# ===============================================================

# Miscellaneous imports
import os
import numpy as np
import xml.etree.ElementTree as ET
import xml.dom.minidom as minidom
import time
import traceback
import argparse
import warnings
import secrets

# USAT Designer Lab imports
import parameter_sampling.utils.params as pu
import parameter_sampling.utils.directory as dir_utils
from parameter_sampling.utils.decode import decode_for_random_parameter_generation
from parameter_sampling.utils.parse import (
    parse_from_config,
    build_xml_config
)
# ==============================================================

def generate_decoding_data(args):

    yaml_file, seed = args
    if seed is not None:
        np.random.seed(seed)

    pretty_xml = None 

    print(f"Running in PID {os.getpid()} with seed {seed}")
    
    try:
        usat_state_parameters_dict  = parse_from_config(yaml_file)
        usat_state_parameters_xml   = build_xml_config(usat_state_parameters_dict)
        
        xml_bytes   = ET.tostring(usat_state_parameters_xml, encoding="utf-8", method="xml")
        parsed_xml  = minidom.parseString(xml_bytes)
        pretty_xml  = str(parsed_xml.toprettyxml(indent="  "))
        
        warnings.filterwarnings("ignore")
        output_dict = decode_for_random_parameter_generation(pretty_xml)
    
        return pretty_xml, output_dict
    
    except Exception as e:
        tb_str = traceback.format_exc()
        print(f"Error in PID {os.getpid()} with seed {seed}: {e}")
        print(f"Traceback:\n{tb_str}")
        output_dict = {
            "error_message": e,
            "traceback": tb_str 
        }
        return pretty_xml, output_dict


def main(num_decodings_targeted, yaml_path, bucket_name):
    start_time = time.time()

    if not yaml_path:
        print("No config file specified...")
        return

    # Create initial working directories
    dirs                = dir_utils.prepare_output_dir(yaml_path, bucket_name)
    config_base_name    = dirs[0] # Config name
    output_dir          = dirs[1] # Directory for this config file
    local_yaml_path     = dirs[2] # Path to yaml

    # Upload YAML to GC bucket if applicable 
    if bucket_name:
            yaml_blob = f"{config_base_name}/{config_base_name}.yaml"
            if not dir_utils.blob_exists(bucket_name, yaml_blob):
                dir_utils.upload_blob_to_gcs(local_file_path=local_yaml_path,
                                             bucket_name=bucket_name,
                                             destination_blob_name=yaml_blob)

    for i in range(1, num_decodings_targeted + 1):    
        print(f"Starting iteration {i}...")

        # Create directory for results
        seed        = secrets.randbits(32)
        results_dir = os.path.join(output_dir, f"seed_{seed}")

        # Generate data
        xml, output_dict = generate_decoding_data((local_yaml_path, seed))
        assert(isinstance(xml, str))

        # Save and serialise output data
        saved_dir = pu.save_output_data(xml, output_dict, seed, results_dir)
        print(f"Saved output files to: {saved_dir}")

        # Upload to GCS
        if bucket_name:
            print("Uploading to GCS...")
            gcs_dir = f"{config_base_name}/seed_{seed}"
            dir_utils.upload_directory_to_gcs(saved_dir, bucket_name, gcs_dir)

    elapsed = time.time() - start_time
    print(f"Elapsed time: {elapsed}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate random decoding data.")
    parser.add_argument(
        "-n", "--num",
        type=int,
        default=10,
        help="Number of decodings to generate"
    )
    parser.add_argument(
        "-c", "--config",
        type=str,
        required=True,
        help="Path to YAML config (local or gs://...)"
    )
    parser.add_argument(
        "-b", "--bucket_name",
        type=str,
        default=None,
        help="GCS bucket to upload results to (optional)"
    )

    args = parser.parse_args()
    main(args.num, args.config, args.bucket_name)