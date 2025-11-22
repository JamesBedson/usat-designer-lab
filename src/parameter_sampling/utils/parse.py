# =============================================================================
# USAT Designer Lab - YAML Configuration Parser
# =============================================================================

# Miscellaneous imports
import xml.etree.ElementTree as ET
import yaml

# USAT Designer Common imports
from usat_designer_common.constants.io import *
import usat_designer_common.common.layouts as layouts 

# USAT Designer Lab imports 
import parameter_sampling.utils.params as params
from parameter_sampling.constants.smpl import *
from parameter_sampling.utils.sampling import (
    get_random_x_lambda, 
    get_y_i
)

# =============================================================================

def build_xml_config(usat_state_parameters):
    state_params_xml            = ET.Element(DSN_XML_USAT_STATE_PARAMETERS)
    encoding_settings_xml       = ET.SubElement(state_params_xml, DSN_XML_SETTINGS)
    input_ambisonics_xml        = ET.SubElement(state_params_xml, DSN_XML_INPUT_AMBISONICS)
    output_ambisonics_xml       = ET.SubElement(state_params_xml, DSN_XML_OUTPUT_AMBISONICS)
    input_speaker_layout_xml    = ET.SubElement(state_params_xml, DSN_XML_INPUT_SPEAKER_LAYOUT)
    output_speaker_layout_xml   = ET.SubElement(state_params_xml, DSN_XML_OUTPUT_SPEAKER_LAYOUT)
    input_layout_desc_xml       = ET.SubElement(state_params_xml, DSN_SMPL_INPUT_LAYOUT_DESC)
    output_layout_desc_xml      = ET.SubElement(state_params_xml, DSN_SMPL_OUTPUT_LAYOUT_DESC)
    coefficients_xml            = ET.SubElement(state_params_xml, DSN_XML_COEFFICIENTS)

    # ENCODING SETTINGS
    for key, val in usat_state_parameters.get(DSN_XML_SETTINGS, {}).items():
        encoding_settings_xml.set(key, str(val))

    for key, val in usat_state_parameters.get(DSN_XML_INPUT_AMBISONICS, {}).items():
        input_ambisonics_xml.set(key, str(val))

    for key, val in usat_state_parameters.get(DSN_XML_OUTPUT_AMBISONICS, {}).items():
        output_ambisonics_xml.set(key, str(val))

    input_layout_desc_xml.set(DSN_SMPL_INPUT_LAYOUT_DESC, usat_state_parameters[DSN_SMPL_INPUT_LAYOUT_DESC])
    output_layout_desc_xml.set(DSN_SMPL_OUTPUT_LAYOUT_DESC, usat_state_parameters[DSN_SMPL_OUTPUT_LAYOUT_DESC])

    # SPEAKER LAYOUTS
    params.speaker_layout_to_xml(input_speaker_layout_xml, usat_state_parameters.get(DSN_XML_INPUT_SPEAKER_LAYOUT, []))
    params.speaker_layout_to_xml(output_speaker_layout_xml, usat_state_parameters.get(DSN_XML_OUTPUT_SPEAKER_LAYOUT, []))

    # COEFFICIENTS
    for key, val in usat_state_parameters.get(DSN_XML_COEFFICIENTS, {}).items():
        coefficients_xml.set(key, str(val))

    return state_params_xml


def parse_from_config(yaml_file):

    with open(yaml_file, "r") as file:
        config = yaml.safe_load(file)
    
    # COEFFICIENTS
    coeff_config = config.get(DSN_XML_COEFFICIENTS, {})
    coeffs = {}

    for coeff_name, coeff_data in coeff_config.items():
        coeff_distribution = coeff_data.get(DSN_SMPL_DISTRIBUTION)
        coeff_range        = coeff_data.get(DSN_SMPL_DISTRIBUTION_ARGS)
        coeff_value        = round(get_y_i(coeff_distribution, coeff_range))
        coeffs[coeff_name] = coeff_value

    # FORMATS
    default_ambisonics_order = 1
    
    input_data  = get_random_x_lambda(config[DSN_SMPL_INPUT_FORMAT])
    output_data = get_random_x_lambda(config[DSN_SMPL_OUTPUT_FORMAT])

    encoding_settings = {
        DSN_XML_INPUT_TYPE: input_data[0],
        DSN_XML_OUTPUT_TYPE: output_data[0]
    }

    input_ambisonics    = {DSN_XML_AMBISONICS_ORDER_IN: default_ambisonics_order}
    output_ambisonics   = {DSN_XML_AMBISONICS_ORDER_OUT: default_ambisonics_order}

    input_speaker_layout    = []
    output_speaker_layout   = []
    input_layout_desc       = ""
    output_layout_desc      = ""

    if input_data[0] == DSN_XML_AMBISONICS:
        input_ambisonics[DSN_XML_AMBISONICS_ORDER_IN] = input_data[1]

    elif input_data[0] == DSN_XML_SPEAKER_LAYOUT:
        input_layout_desc = input_data[1]
        input_speaker_layout = layouts.SPEAKER_LAYOUTS.get(input_layout_desc)
        if input_speaker_layout is None:
            print(f"Warning: input layout '{input_layout_desc}' not found!")
    else:
        raise ValueError("Input format not supported.")

    if output_data[0] == DSN_XML_AMBISONICS:
        output_ambisonics[DSN_XML_AMBISONICS_ORDER_OUT] = output_data[1]

    elif output_data[0] == DSN_XML_SPEAKER_LAYOUT:
        output_layout_desc      = output_data[1]
        output_speaker_layout   = layouts.SPEAKER_LAYOUTS.get(output_layout_desc)
        
        if output_speaker_layout is None:
            print(f"Warning: output layout '{output_layout_desc}' not found!")

    else:
        raise ValueError("Output format not supported.")
    
    return {
        DSN_XML_SETTINGS: encoding_settings,
        DSN_XML_INPUT_AMBISONICS: input_ambisonics,
        DSN_XML_OUTPUT_AMBISONICS: output_ambisonics,
        DSN_XML_INPUT_SPEAKER_LAYOUT: input_speaker_layout,
        DSN_XML_OUTPUT_SPEAKER_LAYOUT: output_speaker_layout,
        DSN_SMPL_INPUT_LAYOUT_DESC: input_layout_desc,
        DSN_SMPL_OUTPUT_LAYOUT_DESC: output_layout_desc,
        DSN_XML_COEFFICIENTS: coeffs
    }