# ===============================================================
# USAT Designer Lab - Decode Callback for Parameter Generation
# ===============================================================

# Miscellaneous imports
import xml.etree.ElementTree as ET

# USAT Designer Common imports
from usat_designer_common.common.parse import parse_encoding_settings 
from usat_designer_common.common.optimize import optimize_for_usat_designer

# ===============================================================

def decode_for_random_parameter_generation(xml_string: str) -> dict:
    usat_state_parameters_xml   = ET.fromstring(xml_string)
    optimization_dict           = parse_encoding_settings(usat_state_parameters_xml)
    
    optimization_dict["show_results"]       = False
    optimization_dict["save_results"]       = False
    optimization_dict["results_file_name"]  = None
    
    output_data = optimize_for_usat_designer(optimization_dict) 
    print(output_data.keys())
    return output_data